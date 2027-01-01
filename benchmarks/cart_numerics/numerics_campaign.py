"""Resolution-stratified CaRT numerics campaign; resumable per solver call.

Run with --pilot to verify current ten/37-coordinate native kernels, then
run without arguments. Preserve raw fixtures, row checkpoints and figures.
Timings are serial wall times, excluding file I/O and data preparation.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in (
    "Python/python", "Python/gui_python", "Native/models/cart",
    "Native/models/CaRTPlus")]
from cart_ode_cpu import simulate as ode
from cart_python import simulate as seq
import cart24_native as plus
from cartplus_basin_inputs import catalogue, prepare_cartplus_bands
from sage_parameter_scaling import defaults, derivative, normalized, physical

OUT = ROOT / "results/cart_numerics_campaign_20261222"
OUT.mkdir(exist_ok=True)
FIX = ROOT / "release_artifacts/cart_numerics_cross_language_20261221/fixtures"
REF = ("dop853", 1e-10, 1e-12)
TIGHT = ("dop853", 1e-12, 1e-14)
SETTINGS = [(s, t, t) for s in ("rk2", "rk23", "rk45")
            for t in (1e-2, 1e-3, 1e-4, 1e-6, 1e-8)] + [
    ("dop853", t, t / 100) for t in (1e-3, 1e-4, 1e-6, 1e-8)]
GROUPS = [(1, "CAMELS_GB", 8), (1, "CAMELS_US", 8),
          (1, "CAMELS_CH", 7), (1, "CAMELS_BR", 7),
          (24, "CAMELS_GB", 8), (24, "LAMAH_AT", 8),
          (24, "CAMELS_NZ", 7), (24, "CAMELS_US", 7),
          (96, "CAMELS_LUX", 12)]

def save(path, data):
    """Write JSON checkpoint; retain a backup of the preceding contents."""
    if path.exists():
        path.with_suffix(".bak").write_bytes(path.read_bytes())
    path.write_text(json.dumps(data, indent=2, allow_nan=False),
                    encoding="utf-8")

def load(path):
    """Recover a checkpoint, using the backup if a write was interrupted."""
    for p in (path, path.with_suffix(".bak")):
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {}

def parameter_design(model, trial):
    """Return parameter configuration, normalized coordinates and vector."""
    ident = 19 if model == "CaRT" else 31
    with np.load(FIX / f"{model}_CAMELS_GB_10002_reference.npz") as v:
        base = v["p"]
    rows = catalogue()[str(ident)]["parameters"]
    lo, hi = [[r[k] for r in rows] for k in ("lower", "upper")]
    assert len(base) == len(lo) == (10 if ident == 19 else 37)
    cfg = dict(model=ident, lower=lo, upper=hi,
               parameter_scales=defaults(ident, lo, hi))
    x = normalized(cfg, base)
    if trial:
        n = 10 if ident == 19 else 27
        design = qmc.LatinHypercube(n, seed=20261222 + ident).random(8)
        x[:n] = design[trial-1]
    return cfg, x, physical(cfg, x)

def solve(model, f, z, a, p, floor, res, form, joint, setting=REF,
          anchors=None, step=None):
    """Run native formulation; return interval depth, Jacobian, balance."""
    method, rt, at = setting
    if model == "CaRT":
        if form == "S":
            q,j,initial = seq(f,z,a,p,jacobian=joint,mcode=4,
                              uniform_input=True,resolution=res,
                              return_initial=True,initial=anchors)
            return q,j,None,initial
        q,j,d = ode(f,z,a,p,jacobian=joint,solver=method,rtol=rt,
                    atol=at,resolution=res,refinement=16,max_step=step,
                    return_diagnostics=True)
        return q,j,d["balance_residual_mm"],None
    cfg = dict(cartplus_training=f[:,3], resolution=res,
               cartplus_bands=dict(elevation_m=z,area_fraction=a),
               cartplus_infiltration_floor=floor)
    w,z,a,native,seed = plus.model_inputs(p,f[:,[0,2,1]],cfg,31)
    if form == "S":
        flux,j,initial = plus.native_daily(
            plus.entrypoint(31,res,joint),w,z,a,native,joint,anchors)
        balance = w[:,0]+flux[:,2]-flux[:,0]-flux[:,1]-flux[:,3]
        return flux[:,0],None if j is None else j*seed,balance,initial
    q,j,b = plus.continuous(w,z,a,native,model=31,resolution=res,
                           refinement=16,solver=method,rtol=rt,atol=at,
                           jacobian=joint,max_step=step)
    return q,None if j is None else j*seed,b,None

def rel(a,b):
    """Relative Euclidean/Frobenius error with a near-zero denominator."""
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))

def run_case(path,model,trial):
    """Checkpoint each solver call, including failures and comparisons."""
    with np.load(path) as v:
        f,z,a = [v[k] for k in ("f","z","a")]
        floor,res = float(v["floor"]),int(v["resolution"])
    cfg,x,p = parameter_design(model,trial)
    chain = derivative(cfg,p)
    dest = OUT / f"{path.stem}_{model}_v{trial:02d}.json"
    record = load(dest) or dict(case=path.stem,model=model,trial=trial,
        resolution=res,intervals=len(f),parameters=p.tolist(),rows={})
    rows = record["rows"]
    refpath = dest.with_suffix(".npz")
    arrays = {}
    if refpath.exists():
        with np.load(refpath) as d:
            arrays = {k:d[k] for k in d.files}
    def call(key,form,joint,setting=REF,step=None):
        if key in rows and (not key.startswith(("ref","seq")) or
                            rows[key]["status"] != "ok" or key+"_q" in arrays):
            return
        row = dict(form=form,joint=joint,solver=setting[0],
                   rtol=setting[1],atol=setting[2],step=step)
        start = time.perf_counter()
        try:
            q,j,b,initial = solve(model,f,z,a,p,floor,res,form,joint,
                                   setting,step=step)
            elapsed = time.perf_counter()-start
            if not np.isfinite(q).all() or (j is not None and
                                          not np.isfinite(j).all()):
                raise ValueError("Nonfinite discharge or Jacobian")
            if j is not None: j = j*chain
            row.update(status="ok",seconds=elapsed)
            if b is not None: row["balance_max_mm"] = float(abs(b).max())
            if key.startswith(("ref","seq")):
                arrays[key+"_q"] = q
                if j is not None: arrays[key+"_J"] = j
                if initial is not None: arrays[key+"_initial"] = initial
                np.savez_compressed(refpath,**arrays)
            rk = "ref_joint" if joint else "ref_q"
            if rk+"_q" in arrays:
                row["E_q"] = rel(q,arrays[rk+"_q"])
                row["max_q_mm"] = float(abs(q-arrays[rk+"_q"]).max())
                if j is not None: row["E_J"] = rel(j,arrays[rk+"_J"])
            if form=="S": row["comparison"]="formulation difference"
        except Exception as e:
            row.update(status="failed",error=repr(e),
                       seconds=time.perf_counter()-start)
        rows[key]=row
        save(dest,record)
        print(path.stem,model,trial,key,row,flush=True)
    for joint in (False,True):
        mode = "joint" if joint else "q"
        call("ref_"+mode,"O",joint)
        call("seq_"+mode,"S",joint)
        if trial==0:
            # Tight-reference verification before accepting reference error.
            call("tight_"+mode,"O",joint,TIGHT)
            for s,t,a0 in SETTINGS:
                call(f"{s}_{t:.0e}_{mode}","O",joint,(s,t,a0))
        else:
            for s,t,a0 in (("rk2",1e-3,1e-3),("rk2",1e-4,1e-4)):
                call(f"{s}_{t:.0e}_{mode}","O",joint,(s,t,a0))
    if trial==0:
        rng=np.random.default_rng(20261222)
        direction=rng.normal(size=len(x)); direction/=np.linalg.norm(direction)
        for form,key in (("S","seq_joint"),("O","ref_joint")):
            if key+"_J" not in arrays: continue
            initial=arrays.get(key+"_initial")
            for h in (1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8):
                name=f"fd_{form}_{h:.0e}"
                if name in rows: continue
                start=time.perf_counter()
                row=dict(form=form,h=h)
                try:
                    q1=solve(model,f,z,a,physical(cfg,x+h*direction),floor,
                             res,form,False,REF,anchors=initial)[0]
                    q2=solve(model,f,z,a,physical(cfg,x-h*direction),floor,
                             res,form,False,REF,anchors=initial)[0]
                    fd=(q1-q2)/(2*h)
                    row.update(status="ok",E_J=rel(fd,arrays[key+"_J"]@direction))
                except Exception as exc:
                    row.update(status="failed",error=repr(exc))
                row["seconds"]=time.perf_counter()-start
                rows[name]=row;save(dest,record)
        # Full central/forward FD cost on baseline vectors. This compares
        # the same detached sequential initialization convention.
        for form,key in (("S","seq_joint"),("O","ref_joint")):
            if key+"_J" not in arrays: continue
            initial=arrays.get(key+"_initial")
            for variant in (("forward","central") if path.stem.endswith("GB_10002") else ()):
                name=f"full_fd_{form}_{variant}"
                if name in rows: continue
                t0=time.perf_counter();row=dict(form=form,method=variant)
                try:
                    h=1e-5; cols=[]
                    q0=solve(model,f,z,a,p,floor,res,form,False,REF,
                             anchors=initial)[0]
                    for i in range(len(x)):
                        delta=np.zeros(len(x));delta[i]=h
                        q1=solve(model,f,z,a,physical(cfg,x+delta),floor,
                                 res,form,False,REF,anchors=initial)[0]
                        q2=(solve(model,f,z,a,physical(cfg,x-delta),floor,
                                  res,form,False,REF,anchors=initial)[0]
                            if variant=="central" else q0)
                        cols.append((q1-q2)/(2*h if variant=="central" else h))
                    row.update(status="ok",E_J=rel(np.column_stack(cols),
                                                 arrays[key+"_J"]))
                except Exception as e:row.update(status="failed",error=repr(e))
                row["seconds"]=time.perf_counter()-t0
                rows[name]=row;save(dest,record)
    record["complete"]=True;save(dest,record)

def candidates(region,res):
    """Read candidate gauge identifiers and order by geographic latitude."""
    root=ROOT.parent/"Data"/region
    if region=="CAMELS_GB":
        file=(root/"daily/CAMELS_GB_topographic_attributes.csv" if res==1
              else root/"hourly/camels_gb_v2_topographic_attributes.csv")
        delimiter=","
    else:
        file=root/"gauge_information.txt";delimiter="\t"
    with file.open(encoding="utf-8-sig",errors="replace") as stream:
        rows=list(csv.DictReader(stream,delimiter=delimiter))
    rows=[r for r in rows if r.get("gauge_id")]
    def latitude(r):
        try:return float(r["gauge_lat"])
        except (ValueError,KeyError):return 0.
    rows.sort(key=latitude)
    # Interleave quantile strata rather than picking neighboring basins.
    rng=np.random.default_rng(20261222+res)
    strata=np.array_split(np.arange(len(rows)),min(12,len(rows)))
    strata=[rng.permutation(s).tolist() for s in strata]
    while any(strata):
        for s in strata:
            if s:yield rows[s.pop()]["gauge_id"]

def prepare(region,gauge,res):
    """Read a complete observed forcing record and native elevation bands."""
    from regional_data import read_region
    root=ROOT.parent/"Data"/region
    sage=ROOT/"Python/resources/sage"
    cfg=dict(region=region,model=19 if res==96 else 31,resolution=res,data_root=str(root),
             sage_root=str(sage))
    if region=="CAMELS_US":gauge=gauge.zfill(8)
    # Dates provide a common, bounded workload at each resolution.
    end="2010-12-31" if res==1 else ("2010-03-31" if res==24 else "2010-01-31")
    split="2010-06-30" if res==1 else ("2010-02-28" if res==24 else "2010-01-15")
    ev="2010-07-01" if res==1 else ("2010-03-01" if res==24 else "2010-01-16")
    data=read_region(root,gauge,region=region,sage_root=sage,resolution=res,
                     spinup=0,train_start="2010-01-01",train_end=split,
                     eval_start=ev,eval_end=end)
    prepare_cartplus_bands(cfg,gauge,data)
    w=np.asarray(data["forcing"],float)
    expected=(365 if res==1 else 90 if res==24 else 31)*res
    if len(w)!=expected or not np.isfinite(w).all() or np.any(w[:,0]<0):
        raise ValueError(f"Incomplete or invalid record: {len(w)}/{expected}")
    if region=="CAMELS_LUX":w[:,1]=np.maximum(w[:,1],0)
    if np.any(w[:,1]<0):raise ValueError("Negative PET")
    mask=np.repeat(np.arange(len(w)//res)<(181 if res==1 else 59 if res==24 else 15),res)
    f=np.column_stack((w[:,0],w[:,2],w[:,1],mask))
    bands=data["cartplus_elevation_bands"]
    path=OUT/f"forcing_{res}_{region}_{gauge}.npz"
    np.savez_compressed(path,f=f,z=bands["elevation_m"],
         a=bands["area_fraction"],floor=data["cartplus_infiltration_floor"],
         resolution=res,observed=data["observed"])
    return path

def campaign():
    """Prepare a stratified cohort, run baseline then eight stress vectors."""
    cohort_path=OUT/"cohort.json"
    cohort=load(cohort_path)
    for res,region,n in GROUPS:
        key=f"{res}_{region}"
        info=cohort.setdefault(key,dict(target=n,accepted=[],rejected={}))
        if res==96:
            info["rejected"]={g:e for g,e in info["rejected"].items() if "CaRT27 supports" not in e}
        for gauge in candidates(region,res):
            if len(info["accepted"])>=n:break
            if gauge in info["rejected"] or gauge in info["accepted"]:continue
            if len(info["rejected"])>=n*4:break
            try:
                path=prepare(region,gauge,res)
                info["accepted"].append(gauge)
                print("PREPARED",path.name,flush=True)
            except Exception as e:
                info["rejected"][gauge]=repr(e)
                print("REJECTED",key,gauge,repr(e),flush=True)
            save(cohort_path,cohort)
    paths=sorted((p for p in OUT.glob("forcing_*.npz") if not p.stem.rsplit("_",1)[-1].startswith("v")),key=lambda p:(0 if p.stem.endswith("GB_10002") else 1,p.stem))
    for trial in range(9):
        for path in paths:
            for model in ("CaRT","CaRTplus"):
                cp=OUT/f"{path.stem}_{model}_v{trial:02d}.json"
                if load(cp).get("complete"):continue
                try:
                    done=subprocess.run([sys.executable,__file__,"--case",
                         str(path),model,str(trial)],timeout=1800)
                    print("CASE EXIT",path.name,model,trial,done.returncode,
                          flush=True)
                except subprocess.TimeoutExpired:
                    print("CASE TIMEOUT",path.name,model,trial,flush=True)
        subprocess.run([sys.executable,str(Path(__file__).with_name("numerics_campaign_report.py"))],check=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",nargs=3)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    if args.case:
        path,model,trial=args.case
        run_case(Path(path),model,int(trial));return
    if args.pilot:
        for model in ("CaRT","CaRTplus"):
            with np.load(FIX/f"{model}_CAMELS_GB_10002_reference.npz") as v:
                f,z,a,p,floor=[v[k] for k in ("f","z","a","p","floor")]
            for form in ("S","O"):
                for joint in (False,True):
                    q,j,b,_=solve(model,f[:30],z,a,p,float(floor),1,
                                   form,joint,("rk2",1e-3,1e-3))
                    print(model,form,joint,q.shape,None if j is None else j.shape,
                          flush=True)
        return
    # Keep Windows awake while benchmarking, without changing its power plan.
    # The request is released on exit. This cannot prevent lid closure,
    # system restart, power loss or termination of the agent session.
    if sys.platform == "win32":
        import ctypes
        import msvcrt
        lock = (OUT / "campaign.lock").open("a+b")
        if lock.tell() == 0:
            lock.write(b"0"); lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            lock.close()
            raise SystemExit("Campaign already running; refusing duplicate.")
        kernel = ctypes.windll.kernel32
        kernel.SetThreadExecutionState.argtypes = [ctypes.c_uint]
        kernel.SetThreadExecutionState.restype = ctypes.c_uint
        previous = kernel.SetThreadExecutionState(0x80000001)
        print("Windows system-awake request:", bool(previous), flush=True)
        try:
            campaign()
        finally:
            kernel.SetThreadExecutionState(0x80000000)
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            lock.close()
    else:
        campaign()

if __name__=="__main__":
    main()





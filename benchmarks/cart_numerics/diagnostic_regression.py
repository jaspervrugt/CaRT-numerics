"""Regression of independently integrated states and cumulative ODE fluxes.

Replay archived solver trials, including rejected trials. Instrument copies
in a temporary directory; never change solver equations or timing results.
Run from the repository with Python, NumPy, SciPy and the six compilers.
"""
from pathlib import Path
import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import savemat, loadmat

ROOT = Path(__file__).resolve().parents[2]
DLL_HANDLE = os.add_dll_directory("C:/Strawberry/c/bin") if os.name == "nt" else None
MESH = ROOT / "benchmarks/cart_numerics/mesh_harmonized"
PILOT = ROOT / "results/extended_cross_language_20261221/mesh_harmonized/pilot"
OUTPUT = ROOT / "results/cross_language_diagnostics_20261222"
ENGINES = ("cpp", "python", "julia", "r", "fortran", "matlab")


def change(path, old, new, count=1):
    """Replace a checked source marker; fail if its expected layout changed.

    Inputs: path to temporary source, old/new strings, replacement count.
    Output: updated temporary source (never an original model file).
    """
    s = path.read_text(encoding="utf-8")
    if s.count(old) != count:
        raise ValueError(f"{path}: expected {count} markers: {old!r}")
    path.write_text(s.replace(old, new), encoding="utf-8")


def command(args, cwd, timeout=180):
    """Run one compiler or interpreter; return its captured output."""
    env = os.environ.copy()
    if "matlab.exe" in str(args[0]).lower():
        pref = Path(cwd) / "matlab_prefs"
        pref.mkdir(exist_ok=True)
        env["MATLAB_PREFDIR"] = str(pref)
    r = subprocess.run(
        list(map(str, args)), cwd=cwd, capture_output=True, text=True,
        timeout=timeout, errors="replace", env=env
    )
    if r.returncode:
        raise RuntimeError(f"{args[0]} returned {r.returncode}:\n"
                           f"{r.stdout}\n{r.stderr}")
    return r.stdout


def prepare(work, engines):
    """Copy and instrument model sources, then compile native test binaries.

    Inputs: temporary work directory and requested engines.
    Output: map of native shared libraries and executable paths.
    """
    builds = {}
    if "cpp" in engines:
        native = work / "native"
        shutil.copytree(MESH / "native", native)
        for plus in (False, True):
            model = ("CaRTPlus/cartplus_continuous.cpp" if plus
                     else "cart/cart_ode.cpp")
            p = native / "models" / model
            ni = 7 if plus else 5
            old = "namespace cartplus::continuous {"
            new = """static double* regression_capture = nullptr;
extern "C" __declspec(dllexport) void
regression_set_capture(double* buffer) { regression_capture = buffer; }

namespace cartplus::continuous {"""
            change(p, old, new)
            init = ("auto y = initialize(false,reference);" if plus
                    else "auto y = initialize(false,gbar);")
            setup = (f"\n    if (regression_capture) "
                     f"for (int k=0;k<ns+{ni};++k) "
                     "regression_capture[k]=primal(y[k]);")
            change(p, init, init + setup)
            step = ("advance(y,i,false,reference);" if plus
                    else "advance(y,i,false,aquifer_scale,next_step);")
            capture = (f"\n        if (regression_capture) "
                       f"for (int k=0;k<ns+{ni};++k) "
                       f"regression_capture[(i+1)*(ns+{ni})+k]=primal(y[k]);")
            change(p, step, step + capture)
            dll = work / ("plus.dll" if plus else "cart.dll")
            args = ["g++", "-std=c++17", "-O3", "-march=x86-64-v3",
                    "-ffp-contract=off", "-DCART_FAST_SCALAR", "-shared",
                    "-static-libgcc", "-static-libstdc++"]
            if plus:
                args.append("-DCART27_ODE")
            command(args + [p, "-o", dll], work)
            builds["cpp", plus] = dll
    if "python" in engines:
        d = work / "python"
        d.mkdir()
        for name in ("cart_python_ode.py", "plus_python.py",
                     "matched_dop853.py"):
            shutil.copy2(MESH / name, d / name)
        for name, first in (("cart_python_ode.py", "start"),
                            ("plus_python.py", "first")):
            change(d / name, "diagnostics = dict(counters,",
                   f"diagnostics = dict(counters, endpoints=np.vstack(({first}, ends)),")
    if "julia" in engines:
        d = work / "julia"
        shutil.copytree(ROOT / "Julia/common_mesh", d)
        p = d / "CoupledCaRT.jl"
        change(p, "balance = similar(q)",
               "balance = similar(q)\n"
               "    endpoints = zeros(length(q)+1, length(state))\n"
               "    endpoints[1,:] = primal.(state)")
        change(p, "q[i] = primal(flow)",
               "q[i] = primal(flow)\n        endpoints[i+1,:] = primal.(state)")
        change(p, "return (; q, jacobian, balance)",
               "return (; q, jacobian, balance, endpoints)")
        p = d / "benchmark.jl"
        change(p, "balance=result.balance)",
               "balance=result.balance, endpoints=result.endpoints)")
        change(p, 'write(io, times, result.q, result.jacobian, result.balance)',
               'write(io, times, result.q, result.jacobian, result.balance)\n'
               '            write(output*".diag", result.endpoints)')
    if "r" in engines:
        d = work / "r"
        shutil.copytree(ROOT / "R/common_mesh", d)
        p = d / "cart.R"
        change(p, "out<-matrix(0,lim,L)",
               "out<-matrix(0,lim,L)\n"
               "    if(!pilot) endpoints<<-matrix(0,n+1,N)\n"
               "    if(!pilot) endpoints[1,]<<-y[,1]", 2)
        change(p, "else out[i,]<-y[ns+1,]-prev[ns+1,]",
               "else {out[i,]<-y[ns+1,]-prev[ns+1,];"
               "endpoints[i+1,]<<-y[,1]}", 2)
        change(p, "list(q=out[,1],j=J,steps=",
               "list(q=out[,1],j=J,endpoints=endpoints,steps=")
        p = d / "benchmark.R"
        change(p, "res<-run(f)", "res<-run(f)\n"
               'writeBin(as.double(res$endpoints),paste0(args[4],".diag"),'
               'size=8,endian="little")')
    if "fortran" in engines:
        for plus in (False, True):
            name = "cartplus" if plus else "cart"
            d = work / ("fortran_" + name)
            shutil.copytree(ROOT / "Fortran/common_mesh" / name, d)
            p = d / ("cartplus.f90" if plus else "cart10.f90")
            change(p, "real(dp),allocatable::mesh(:)",
                   "real(dp),allocatable::mesh(:),endpoints(:,:)")
            change(p, " do j=1,lim\n",
                   " if(.not.pilot)then\n"
                   "   if(allocated(endpoints))deallocate(endpoints)\n"
                   "   allocate(endpoints(n+1,Nstate))\n"
                   "   endpoints(1,:)=y%v\n endif\n do j=1,lim\n")
            change(p, "out(j)=y(ns+1)-prev(ns+1)",
                   "out(j)=y(ns+1)-prev(ns+1)\n"
                   "     endpoints(j+1,:)=y%v")
            b = d / "benchmark.f90"
            change(b, "write(v)times,q,returned\n close(v)",
                   "write(v)times,q,returned\n close(v)\n"
                   " open(newunit=v,file=trim(output)//'.diag',"
                   "access='stream',form='unformatted',status='replace')\n"
                   " write(v)endpoints\n close(v)")
            exe = d / "model.exe"
            command(["gfortran", "-O3", "-cpp",
                     "-DNLANE=" + ("42" if plus else "10"),
                     "-march=x86-64-v3", "-ffp-contract=off",
                     "-ffree-line-length-none", p, b, "-o", exe], d)
            builds["fortran", plus] = exe
    if "matlab" in engines:
        d = work / "matlab"
        d.mkdir()
        for name in ("cart10_mesh.m", "cartplus42_mesh.m"):
            p = d / name
            shutil.copy2(MESH / name, p)
            change(p, "[q,J,counts] =", "[q,J,counts,endpoints] =")
            change(p, "out=zeros(lim,L);",
                   "out=zeros(lim,L);\n"
                   "        if ~pilot,endpoints=zeros(n+1,N);"
                   "endpoints(1,:)=y(:,1).';end")
            change(p, "else,out(i,:)=y(ns+1,:)-prev(ns+1,:);end",
                   "else,out(i,:)=y(ns+1,:)-prev(ns+1,:);"
                   "endpoints(i+1,:)=y(:,1).';end")
        shutil.copy2(ROOT / "Matlab/models/cartplus/cartplus_dop853.m", d)
    return builds


def fixture(tag):
    """Read model inputs, recorded trials and parameter chain from disk."""
    d = PILOT / (tag + "_fortran_rep1")
    raw = (d / (tag + ".input")).read_bytes()
    model, n, np_, width = np.frombuffer(raw, "<i4", count=4)
    data = np.frombuffer(raw, "<f8", count=4*n+10+np_, offset=16)
    f = data[:4*n].reshape((n, 4), order="F").copy()
    z, a = data[4*n:4*n+5].copy(), data[4*n+5:4*n+10].copy()
    p = data[4*n+10:].copy()
    cp = d / (tag.removesuffix("_qj") + ".chain")
    chain = np.fromfile(cp, "<f8").reshape(42, 37, order="F") if model else None
    trace = np.fromfile(d / (tag+".mesh"), "<f8")
    return d, f, z, a, p, chain, trace


def run_case(engine, tag, work, builds, inputs):
    """Run one independently implemented model and return raw endpoints.

    Outputs: endpoints (N+1 rows, including initialized states); daily Q;
    coordinate-aligned analytical Jacobian; accepted/rejected/RHS counts.
    """
    d, f, z, a, p, chain, trace = inputs
    plus = chain is not None
    n, cols = len(f), (69 if plus else 61)
    ip = d / (tag+".input")
    mp = d / (tag+".mesh")
    cp = d / (tag.removesuffix("_qj")+".chain")
    target = work / (tag + "_" + engine)
    if engine == "cpp":
        sys.path.insert(0, str(MESH))
        import run_mesh
        lib = ctypes.CDLL(str(builds["cpp", plus]))
        lib.regression_set_capture.argtypes = [run_mesh.ptr]
        result = np.empty((n+1, cols))
        lib.regression_set_capture(run_mesh.addr(result))
        run_mesh.libs[plus] = lib
        lib.mesh_size.restype = lib.mesh_used.restype = ctypes.c_size_t
        lib.mesh_load.argtypes = [run_mesh.ptr, ctypes.c_size_t]
        lib.strict_get.argtypes = [ctypes.POINTER(ctypes.c_ulonglong)]
        q,j,counts,_,_=run_mesh.native(f,z,a,p,chain,True,trace)
        lib.regression_set_capture(None)
        return result,q,j,counts
    if engine == "python":
        for path in (ROOT/"Native/models/cart", ROOT/"Native/models/CaRTPlus",
                     ROOT/"Python/python", work/"python"):
            sys.path.insert(0, str(path))
        # run_mesh may have imported the original Python modules already.
        for mod in ("cart_python_ode", "plus_python", "matched_dop853"):
            sys.modules.pop(mod, None)
        import matched_dop853 as md
        import cart_python_ode, plus_python
        md.COUNTS[:]=0
        md.load_mesh(trace)
        solve = plus_python.simulate if plus else cart_python_ode.simulate
        opts = {"first_step": .001} if plus else {}
        q, j, diag = solve(f,z,a,p,jacobian=True,refinement=16,
                           rtol=1e-8,atol=1e-10,
                           return_diagnostics=True,**opts)
        assert md.POS == len(trace)
        return diag["endpoints"],q,j@chain if plus else j,md.COUNTS.tolist()
    if engine == "julia":
        target.mkdir()
        for path in (ip,mp,cp):
            if path.exists():
                shutil.copy2(path,target/path.name)
        julia = next((Path.home()/".julia/juliaup").glob(
            "julia-1.13*/bin/julia.exe"))
        log = command([julia, "--startup-file=no", "--threads=1",
                 work/"julia/benchmark.jl", target, "1"], work)
        target = target/(tag+".output")
    if engine == "r":
        r = Path("C:/Program Files/R/R-4.6.2/bin/Rscript.exe")
        log = command([r,"--vanilla",work/"r/benchmark.R",work/"r",
                 ip,cp,target,"0",mp], work)
    if engine == "fortran":
        log = command([builds["fortran",plus],ip,target,"one",cp,mp],work)
    if engine == "matlab":
        mat = target.with_suffix(".mat")
        dest = target.with_suffix(".out.mat")
        savemat(mat,dict(f=f,z=z,a=a,p=p,chain=chain if plus else [],
                         mesh=trace))
        func = "cartplus42_mesh" if plus else "cart10_mesh"
        ex = ",s.chain" if plus else ""
        cmd = (f"addpath('{(work/'matlab').as_posix()}'); "
               f"s=load('{mat.as_posix()}'); "
               f"[q,J,counts,endpoints]={func}(s.f,s.z,s.a,s.p,true,"
               f"1e-8,1e-10{ex},s.mesh(:)); "
               f"save('{dest.as_posix()}','endpoints','q','J','counts','-v7');")
        exe = Path("C:/Program Files/MATLAB/R2026a/bin/matlab.exe")
        command([exe,"-singleCompThread","-batch",cmd],work,180)
        result=loadmat(dest)
        return result["endpoints"],result["q"].ravel(),result["J"],result["counts"].ravel().tolist()
    endpoints = np.fromfile(str(target)+".diag","<f8").reshape(
        (n+1,cols),order="F")
    width = 37 if plus else 10
    offset = 3 if engine == "fortran" else 1
    raw = np.fromfile(target,"<f8")[offset:]
    q = raw[:n]
    j = raw[n:n+n*width].reshape((n,width),order="F")
    import re
    count = re.findall(r"counts\s*\[?\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)",log)
    if not count:
        raise ValueError(f"{engine}: solver workload counts missing")
    return endpoints,q,j,list(map(int,count[-1]))


def closure(endpoints, a, p):
    """Compute independent daily water-budget residuals from raw endpoints."""
    plus = len(p) == 42
    ns = 62 if plus else 56
    weights = np.ones(ns)
    weights[:5] = a
    if plus:
        weights[6:8] = 1-p[13], p[13]
        weights[[8,10,11]] = 0
    v = endpoints[:, :ns] @ weights
    q = endpoints[:, ns:]
    ledger = (q[:,3]+q[:,2]-q[:,1]-q[:,5]-q[:,0] if plus
              else q[:,3]-q[:,1]-q[:,2]-q[:,0])
    return np.diff(v-ledger)


def main():
    """Execute the pilot suite and record errors without hiding failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basins", nargs="+", default=["AU","GB","US"])
    parser.add_argument("--engines", nargs="+", default=ENGINES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    records = []
    with tempfile.TemporaryDirectory(prefix="sage_diagnostics_",
            dir=(Path.home()/"AppData/Local/Temp" if os.name=="nt" else None),
            ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        builds = prepare(work,args.engines)
        for model in ("CaRT","CaRTplus"):
            for basin in args.basins:
                tag = next(PILOT.glob(
                    f"{model}_CAMELS_{basin}_*_qj_fortran_rep1"
                )).name.removesuffix("_fortran_rep1")
                inputs = fixture(tag)
                _, f, z, a, p, chain, trace = inputs
                # Use the archived C++ Q/J/workload reference for all engines.
                with np.load(PILOT/(tag+"_reference.npz")) as old:
                    qref=old["q"].ravel()
                    jref=old["j"]
                    countref=old["counts"].tolist()
                reference = None
                if "cpp" not in args.engines:
                    with np.load(OUTPUT/(tag+"_cpp.npz")) as old:
                        reference=old["endpoints"].copy()
                for engine in args.engines:
                    record = dict(tag=tag,engine=engine)
                    try:
                        x,q,j,counts=run_case(engine,tag,work,builds,inputs)
                        assert all(np.isfinite(v).all() for v in (x,q,j))
                        if reference is None:
                            reference=x.copy()
                            record["reference"]=True
                        ns = 62 if chain is not None else 56
                        e = x-reference
                        state_error=float(np.max(abs(e[:,:ns])))
                        flux_error=float(np.max(abs(np.diff(e[:,ns:],axis=0))))
                        residual=float(np.max(abs(closure(x,a,p))))
                        dq=float(np.max(abs(q-qref)))
                        dj=float(np.linalg.norm(j-jref)/
                                 max(np.linalg.norm(jref),1e-30))
                        record.update(q_max_mm=dq,j_relative=dj,counts=counts,
                                      state_max_native_units=state_error,
                                      flux_max_mm=flux_error,
                                      closure_max_mm=residual,
                                      status="ok" if max(state_error,
                                      flux_error,residual,dq)<1e-7 and dj<1e-8
                                      and counts==countref else "failed")
                        np.savez_compressed(output/f"{tag}_{engine}.npz",
                                            endpoints=x,forcing=f,q=q,j=j,counts=counts)
                    except Exception as exc:
                        record.update(status="error",error=str(exc))
                    records.append(record)
                    print(json.dumps(record),flush=True)
                    (output/"summary.json").write_text(
                        json.dumps(records,indent=2),encoding="utf-8")
        return int(any(r["status"]!="ok" for r in records))


if __name__ == "__main__":
    sys.exit(main())




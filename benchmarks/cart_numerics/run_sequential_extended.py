"""Run independent sequential benchmarks after the existing timing queues.
Requires agreement with the archived current C++ sequential reference (not ODE).
"""
import os,time,json,subprocess,sys
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import current_discharge_benchmark as b
from current_sequential_python import simulate
OUT=b.ROOT/'results/extended_cross_language_20261221';H=OUT/'harmonized';HERE=Path(__file__).parent
J=OUT/'sequential_julia'
# Prior R and C++/Fortran/Julia harmonization job all run serially.
if '--now' not in sys.argv:
    while len(list(H.glob('*_cpp_*.json')))<24 or len(list(H.glob('*_julia_O_qj.json')))<3 or len(list(H.glob('*_fortran_O_qj.json')))<3:time.sleep(30)
def validate(q,j,qr,jr,joint):
    assert q.shape==qr.shape and np.isfinite(q).all()
    if joint: assert j.shape==jr.shape and np.isfinite(j).all()
    dq=float(np.max(abs(q[365:]-qr[365:])))
    dj=float(np.linalg.norm(j[365:]-jr[365:])/max(np.linalg.norm(jr[365:]),1e-30)) if joint else None
    if dq>1e-6 or (joint and dj>1e-5):raise ValueError(f'Sequential agreement failed: q={dq}, J={dj}')
    return dq,dj
def save(engine,stem,mode,q,j,times,qr,jr):
    joint=mode=='qj';dest=OUT/f'{stem}_{engine}_sequential_{mode}.json'
    rec=dict(stem=stem,engine=engine,formulation='sequential',workload=mode,repetitions=3,timing='warm 8 days; full pilot and simulation plus returned-coordinate transformation; excludes fixture load and serialization',times_s=list(map(float,times)),median_s=float(np.median(times)))
    try:
        dq,dj=validate(q,j,qr,jr,joint);rec.update(status='ok',max_q_error_mm=dq,relative_J_error=dj)
        np.savez_compressed(dest.with_suffix('.npz'),q=q,**({'j':j} if joint else {}))
    except Exception as e:rec.update(status='failed',error=repr(e))
    dest.write_text(json.dumps(rec,indent=2));print(rec,flush=True)
for path in sorted(OUT.glob('*_reference.npz')):
    stem=path.stem.removesuffix('_reference');model=stem.split('_')[0]
    with np.load(path) as x:f,z,a,p,floor=(x[k] for k in ('f','z','a','p','floor'))
    if model=='CaRTplus':
        f,z,a,p,seed=b.plus.model_inputs(p,f[:,[0,2,1]],dict(cartplus_training=f[:,3],cartplus_bands=dict(elevation_m=z,area_fraction=a),cartplus_infiltration_floor=float(floor)),31)
    else:seed=np.ones(len(p))
    for mode in ('q','qj'):
        dest=OUT/f'{stem}_python_sequential_{mode}.json'
        if dest.exists() and json.loads(dest.read_text()).get('status')=='ok':continue
        joint=mode=='qj'
        with np.load(OUT/f'{stem}_cpp_sequential_{mode}.npz') as x:qr=x['q'].ravel();jr=x['j'] if joint else None
        def run(ff):
            q,j=simulate(model,ff,z,a,p,jacobian=joint)
            return q,j*seed if joint else None
        try:
            run(f[:8]);ts=[]
            for repeat in range(3):
                start=time.perf_counter();q,j=run(f);ts.append(time.perf_counter()-start)
                print(stem,mode,repeat+1,ts[-1],flush=True)
            save('python',stem,mode,q,j,ts,qr,jr)
        except Exception as e:
            dest.write_text(json.dumps(dict(stem=stem,engine='python',workload=mode,formulation='sequential',status='failed',error=repr(e)),indent=2));print(repr(e),flush=True)
if len(list(J.glob('*.smoke')))==12: 
    exe=Path.home()/'.julia/juliaup/julia-1.13.3+0.x64.w64.mingw32/bin/julia.exe'
    with (J/'timing.log').open('w') as log:subprocess.run([str(exe),'--startup-file=no','--threads=1','--gcthreads=1',str(HERE/'current_julia/benchmark_sequential.jl'),str(J)],stdout=log,stderr=subprocess.STDOUT,check=True)
    for path in sorted(J.glob('*.output')):
        stem,mode=path.stem.rsplit('_',1);joint=mode=='qj'
        with np.load(OUT/f'{stem}_cpp_sequential_{mode}.npz') as x:qr=x['q'].ravel();jr=x['j'] if joint else None
        raw=np.fromfile(path,dtype='<f8');n=len(qr);q=raw[3:3+n];j=raw[3+n:].reshape(jr.shape,order='F') if joint else None
        save('julia',stem,mode,q,j,raw[:3],qr,jr)


"""Rebenchmark the remaining unlike timing boundaries once the R queue is finished.
Fortran and Julia return transformed coefficient Jacobians inside the timed interval.
C++ reruns both formulations on identical fixtures, serially, in adjacent calls.
"""
import os,sys,time,json,subprocess,shutil
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import current_discharge_benchmark as b
ROOT=b.ROOT;SRC=ROOT.parent/'SITEhydrology/results/current_cross_language_20261221';OUT=ROOT/'results/extended_cross_language_20261221';HERE=Path(__file__).parent
F=OUT/'harmonized';F.mkdir(exist_ok=True,parents=True)
while len(list(OUT.glob('*_r_ode_*.json')))<12:time.sleep(30)
for path in sorted(SRC.glob('*_reference.npz')):
    stem=path.stem.removesuffix('_reference');model=stem.split('_')[0]
    with np.load(path) as d:f,z,a,p,floor,q0,j0=(d[k] for k in ('f','z','a','p','floor','q','j'));q0=q0.ravel()
    for w in ('q','qj'):
        joint=w=='qj'
        for form in ('S','O'):
            dest=F/f'{stem}_cpp_{form}_{w}.json'
            if dest.exists():continue
            def run(ff):return b.solve(model,ff,z,a,p,float(floor),form,joint,('dop853',1e-8,1e-10))[:2]
            run(f[:8]);ts=[]
            for k in range(3):
                t=time.perf_counter();q,j=run(f);ts.append(time.perf_counter()-t);assert np.isfinite(q).all() and (not joint or np.isfinite(j).all());print(stem,form,w,k+1,ts[-1],flush=True)
            rec=dict(stem=stem,engine='cpp',formulation=form,workload=w,status='ok',times_s=ts,median_s=float(np.median(ts)),max_q_difference_ode_reference_mm=float(np.max(abs(q.ravel()[365:]-q0[365:]))),relative_J_difference_ode_reference=float(np.linalg.norm(j[365:]-j0[365:])/max(np.linalg.norm(j0[365:]),1e-30)) if joint else None)
            dest.write_text(json.dumps(rec,indent=2));np.savez_compressed(dest.with_suffix('.npz'),q=q,**({'j':j} if joint else {}))
J=F/'julia';J.mkdir(exist_ok=True)
for path in sorted((SRC/'julia').glob('CaRTplus_*_qj.input')):
    shutil.copy2(path,J/path.name);stem=path.stem.removesuffix('_qj')
    with np.load(SRC/f'{stem}_packed.npz') as d:np.asarray(d['chain'],dtype='<f8').ravel(order='F').tofile(J/f'{stem}.chain')
exe=Path.home()/'.julia/juliaup/julia-1.13.3+0.x64.w64.mingw32/bin/julia.exe'
with (J/'julia.log').open('w') as log:subprocess.run([str(exe),'--startup-file=no','--threads=1','--gcthreads=1',str(HERE/'current_julia/benchmark_harmonized.jl'),str(J),'3'],stdout=log,stderr=subprocess.STDOUT,check=True)
for path in sorted(J.glob('*.input')):
    stem=path.stem.removesuffix('_qj');q0,j0=(lambda d:(d['q'].ravel(),d['j']))(np.load(SRC/f'{stem}_reference.npz'));n=len(q0)
    for engine in ('julia','fortran'):
        dest=F/f'{stem}_{engine}_O_qj.json'
        if dest.exists():continue
        rec=dict(stem=stem,engine=engine,formulation='O',workload='qj')
        try:
            if engine=='julia':raw=np.fromfile(path.with_suffix('.output'),dtype='<f8')
            else:
                output=F/f'{stem}_fortran.output';proc=subprocess.run([str(HERE/'current_fortran/build/cartplus_qj.exe'),str(path),str(output),'three',str(J/f'{stem}.chain')],capture_output=True,text=True,timeout=28800);output.with_suffix('.log').write_text(proc.stdout+'\n'+proc.stderr);assert proc.returncode==0,proc.stderr;raw=np.fromfile(output,dtype='<f8')
            ts=raw[:3];q=raw[3:3+n];j=raw[3+n:3+n+n*37].reshape((n,37),order='F');assert np.isfinite(q).all() and np.isfinite(j).all() and (ts>0).all()
            dq=float(np.max(abs(q[365:]-q0[365:])));dj=float(np.linalg.norm(j[365:]-j0[365:])/max(np.linalg.norm(j0[365:]),1e-30));assert dq<1e-3 and dj<1e-3
            rec.update(status='ok',times_s=ts.tolist(),median_s=float(np.median(ts)),max_q_error_mm=dq,relative_J_error=dj);np.savez_compressed(dest.with_suffix('.npz'),q=q,j=j)
        except Exception as e:rec.update(status='failed',error=repr(e))
        dest.write_text(json.dumps(rec,indent=2));print(rec,flush=True)

"""Run MATLAB sequential smoke and full tests after R; compare C++ reference."""
import os,time,json,subprocess
from pathlib import Path
import numpy as np
import current_discharge_benchmark as b
HERE=Path(__file__).parent;OUT=b.ROOT/'results/extended_cross_language_20261221';F=OUT/'sequential_julia'
while len(list(OUT.glob('*_r_sequential_*.json')))<12:time.sleep(10)
mat=Path(r'C:/Program Files/MATLAB/R2026a/bin/matlab.exe')
mp=(HERE/'current_matlab').as_posix()
for phase in ('smoke','full'):
    command=f"addpath('{mp}'); benchmark_sequential('{F.as_posix()}','{phase}')"
    with (F/f'matlab_{phase}.log').open('w') as log:
        proc=subprocess.run([str(mat),'-batch',command,'-singleCompThread'],stdout=log,stderr=subprocess.STDOUT,timeout=28800)
    if proc.returncode:raise RuntimeError('MATLAB batch failure: '+str(proc.returncode))
    for file in sorted(F.glob('*.input')):
        stem,mode=file.stem.rsplit('_',1);joint=mode=='qj';model=stem.split('_')[0]
        dest=OUT/f'{stem}_matlab_sequential_{mode}.json'
        path=F/f'{file.stem}.matlab_{phase}'
        if not path.exists():
            print(stem,phase,mode,'missing',flush=True)
            if phase=='full':dest.write_text(json.dumps(dict(stem=stem,engine='matlab',formulation='sequential',workload=mode,status='failed',error='missing full output'),indent=2))
            continue
        if phase=='smoke':
            with np.load(OUT/f'{stem}_reference.npz') as x:f,z,a,p,floor=(x[k] for k in ('f','z','a','p','floor'))
            qr,jr,*_=b.solve(model,f[:30],z,a,p,float(floor),'S',joint);qr=qr.ravel()
        else:
            with np.load(OUT/f'{stem}_cpp_sequential_{mode}.npz') as x:qr=x['q'].ravel();jr=x['j'] if joint else None
        raw=np.fromfile(path,dtype='<f8');rep=1 if phase=='smoke' else 3;n=len(qr);q=raw[rep:rep+n];j=raw[rep+n:].reshape(jr.shape,order='F') if joint else None
        sl=slice(None) if phase=='smoke' else slice(365,None)
        dq=float(np.max(abs(q[sl]-qr[sl])));dj=float(np.linalg.norm(j[sl]-jr[sl])/max(np.linalg.norm(jr[sl]),1e-30)) if joint else None
        passed=np.isfinite(raw).all() and dq<1e-6 and (not joint or dj<1e-5)
        print(stem,phase,mode,'passed',passed,'q',dq,'J',dj,'times',raw[:rep],flush=True)
        if phase=='smoke' and not passed:raise RuntimeError(f'Smoke accuracy failed {stem} {mode}')
        if phase=='full':
            rec=dict(stem=stem,engine='matlab',formulation='sequential',workload=mode,repetitions=rep,times_s=raw[:rep].tolist(),median_s=float(np.median(raw[:rep])),status='ok' if passed else 'failed',max_q_error_mm=dq,relative_J_error=dj)
            dest.write_text(json.dumps(rec,indent=2))
            if passed:np.savez_compressed(dest.with_suffix('.npz'),q=q,**({'j':j} if joint else {}))
    if phase=='smoke' and len(list(F.glob('*.matlab_smoke')))!=12:raise RuntimeError('Some MATLAB smoke outputs are missing; inspect logs.')

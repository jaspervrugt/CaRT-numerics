import json,os,subprocess
from pathlib import Path
import numpy as np
import current_discharge_benchmark as b
HERE=Path(__file__).parent;OUT=b.ROOT/'results/extended_cross_language_20261221';F=OUT/'sequential_julia'
exe=HERE/'current_fortran/build/sequential.exe'
os.environ['PATH']=r'C:\Strawberry\c\bin'+os.pathsep+os.environ['PATH']
for phase in ('smoke','full'):
    for file in sorted(F.glob('*.input')):
        stem,mode=file.stem.rsplit('_',1);joint=mode=='qj';model=stem.split('_')[0]
        dest=OUT/f'{stem}_fortran_sequential_{mode}.json'
        if phase=='full' and dest.exists() and json.loads(dest.read_text()).get('status')=='ok':continue
        output=F/f'{file.stem}.fortran_{phase}'
        proc=subprocess.run([str(exe),str(file),str(output),phase],capture_output=True,text=True,timeout=300)
        if proc.returncode:raise RuntimeError(proc.stderr)
        if phase=='smoke':
            with np.load(OUT/f'{stem}_reference.npz') as x:f,z,a,p,floor=(x[k] for k in ('f','z','a','p','floor'))
            qr,jr,*_=b.solve(model,f[:30],z,a,p,float(floor),'S',joint);qr=qr.ravel()
        else:
            with np.load(OUT/f'{stem}_cpp_sequential_{mode}.npz') as x:qr=x['q'].ravel();jr=x['j'] if joint else None
        raw=np.fromfile(output,dtype='<f8');rep=1 if phase=='smoke' else 3;n=len(qr);q=raw[rep:rep+n];j=raw[rep+n:].reshape(jr.shape,order='F') if joint else None
        sl=slice(None) if phase=='smoke' else slice(365,None)
        dq=float(np.max(abs(q[sl]-qr[sl])));dj=float(np.linalg.norm(j[sl]-jr[sl])/max(np.linalg.norm(jr[sl]),1e-30)) if joint else None
        passed=np.isfinite(raw).all() and (raw[:rep]>0).all() and dq<1e-6 and (not joint or dj<1e-5)
        print(stem,phase,mode,passed,dq,dj,raw[:rep],flush=True)
        if phase=='smoke' and not passed:raise RuntimeError(f'Smoke accuracy failed {stem} {mode}')
        if phase=='full':
            rec=dict(stem=stem,engine='fortran',formulation='sequential',workload=mode,repetitions=rep,times_s=raw[:rep].tolist(),median_s=float(np.median(raw[:rep])),status='ok' if passed else 'failed',max_q_error_mm=dq,relative_J_error=dj)
            dest.write_text(json.dumps(rec,indent=2))
            if passed:np.savez_compressed(dest.with_suffix('.npz'),q=q,**({'j':j} if joint else {}))

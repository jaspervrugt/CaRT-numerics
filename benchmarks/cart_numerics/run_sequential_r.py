"""Run independent base-R sequential timing only after Python and Julia."""
import json,os,subprocess,time
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
HERE=Path(__file__).parent;OUT=HERE.parents[1]/'results/extended_cross_language_20261221';J=OUT/'sequential_julia';R=OUT/'r'
while len(list(OUT.glob('*_python_sequential_*.json')))<12 or len(list(OUT.glob('*_julia_sequential_*.json')))<12:time.sleep(30)
exe=Path(r'C:/Program Files/R/R-4.6.2/bin/Rscript.exe')
for p in sorted(J.glob('*.input')):
    stem,mode=p.stem.rsplit('_',1);joint=mode=='qj';dest=OUT/f'{stem}_r_sequential_{mode}.json'
    if dest.exists() and json.loads(dest.read_text()).get('status')=='ok':continue
    rec=dict(stem=stem,engine='r',formulation='sequential',workload=mode,repetitions=3,timing='warm 8 days; full pilot and simulation plus returned-coordinate transformation; excludes fixture load and serialization')
    try:
        assert (R/f'{p.stem}.sequential_smoke').exists()
        target=R/f'{p.stem}.sequential_output'
        proc=subprocess.run([str(exe),'--vanilla',str(HERE/'current_r/benchmark_sequential.R'),str(HERE/'current_r'),str(p),str(target),'full'],capture_output=True,text=True,timeout=28800)
        target.with_suffix('.sequential_log').write_text(proc.stdout+'\n'+proc.stderr);assert proc.returncode==0,proc.stderr
        with np.load(OUT/f'{stem}_cpp_sequential_{mode}.npz') as x:qr=x['q'].ravel();jr=x['j'] if joint else None
        raw=np.fromfile(target,dtype='<f8');n=len(qr);q=raw[3:3+n];j=raw[3+n:].reshape(jr.shape,order='F') if joint else None
        dq=float(np.max(abs(q[365:]-qr[365:])));dj=float(np.linalg.norm(j[365:]-jr[365:])/max(np.linalg.norm(jr[365:]),1e-30)) if joint else None
        rec.update(times_s=raw[:3].tolist(),median_s=float(np.median(raw[:3])),max_q_error_mm=dq,relative_J_error=dj)
        assert np.isfinite(raw).all() and (raw[:3]>0).all() and dq<1e-6 and (not joint or dj<1e-5),f'Accuracy/timing check {dq} {dj}'
        rec.update(status='ok');np.savez_compressed(dest.with_suffix('.npz'),q=q,**({'j':j} if joint else {}))
    except Exception as e:rec.update(status='failed',error=repr(e))
    dest.write_text(json.dumps(rec,indent=2));print(rec,flush=True)

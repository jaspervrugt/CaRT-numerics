"""Independent 1000-vector forward-accuracy stress test of joint production calls.

Complements, rather than replaces, the 100-vector full Jacobian references.
All intended parameter vectors and failed calls are retained. Two workers.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,hashlib,sys
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.stats import qmc
from controlled_experiments import SAGE,scenarios,initial,physical,Z,A
from cart_ode_cpu import simulate as cart
from cartplus_continuous_cpu import simulate as plus

OUT=SAGE/'results/numerical_parameter_domain_20261120'
ARCHIVE=SAGE/'results/numerical_verification_daily_20261119'
N=1000


def run(task):
    model,index,calibration=task
    native=cart if model=='CaRT' else plus
    p=physical(model,np.array(calibration));records=[]
    for name in ('pulse','snowmelt','wet_dry'):
        f=scenarios()[name];state,_=initial(model,name)
        base=dict(initial=state,refinement=4,return_diagnostics=True)
        record=dict(scenario=name,reference_status='not_attempted',production=[])
        try:
            start=perf_counter();ref,_,d=native(f,Z,A,p,**dict(base,solver='dop853',rtol=1e-9,atol=1e-11))
            record.update(reference_status='ok',reference_seconds=perf_counter()-start,
                reference_norm=float(np.linalg.norm(ref)),reference_max=float(np.max(ref)),
                reference_balance_max=float(np.max(np.abs(d['balance_residual_mm']))))
        except Exception as exc:
            ref=None;record.update(reference_status='failed',reference_error=str(exc))
        for tol in (1e-3,1e-4):
            result=dict(tolerance=tol,status='not_attempted')
            try:
                start=perf_counter()
                extra=dict(calibrated_only=True,sensitivity_coordinates='physical') if model=='CaRTplus' else {}
                q,j,d=native(f,Z,A,p,**dict(base,solver='rk2',rtol=tol,atol=tol,jacobian=True),**extra)
                result.update(status='ok',seconds=perf_counter()-start,minimum_q=float(q.min()),
                              balance_max=float(np.max(np.abs(d['balance_residual_mm']))))
                if ref is not None:
                    result.update(q_relative_l2=float(np.linalg.norm(q-ref)/max(np.linalg.norm(ref),1e-12)),
                        q_max_mm=float(np.max(np.abs(q-ref))),q_reference_floor=bool(np.linalg.norm(ref)<=1e-12),
                        volume_difference_mm=float(np.sum(q-ref)))
            except Exception as exc:result.update(status='failed',error=str(exc))
            record['production'].append(result)
        records.append(record)
    return dict(model=model,index=index,records=records)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    old=json.loads((ARCHIVE/'manifest.json').read_text());tasks=[];designs={}
    for model,seed in [('CaRT',2026112019),('CaRTplus',2026112018)]:
        d=old['designs'][model];unit=qmc.LatinHypercube(len(d['lower']),seed=seed).random(N)
        assert np.array_equal(np.sort((unit*N).astype(int),axis=0),np.tile(np.arange(N)[:,None],(1,unit.shape[1])))
        lower=np.array(d['lower']);upper=np.array(d['upper']);calibration=lower+unit*(upper-lower)
        designs[model]=dict(seed=seed,lower=d['lower'],upper=d['upper'],unit=unit.tolist(),bounds=d['bounds'])
        for index,cal in enumerate(calibration):
            path=OUT/f'{model}_{index:04d}.json'
            if not path.exists():tasks.append((model,index,cal.tolist()))
    manifest=dict(vectors_per_model=N,scenarios=['pulse','snowmelt','wet_dry'],intervals=12,
        designs=designs,reference='DOP853 discharge-only rtol1e-9 atol1e-11; m4',
        production='RK2 joint, equal tolerances 1e-3 and 1e-4; 11 CaRT/calibrated 35 physical CaRT+ tangents',
        distinction='Forward accuracy of joint calls only; Jacobian accuracy retains the separate 100-vector daily study.',
        worker_count=2,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=OUT/'manifest.json'
    if path.exists():assert json.loads(path.read_text())==manifest,'Refusing to mix designs or source versions'
    else:path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    completed=2000-len(tasks);print('Starting',len(tasks),'remaining parameter vectors',flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(run,t):t for t in tasks}
        for future in as_completed(futures):
            task=futures[future];value=future.result();(OUT/f'{task[0]}_{task[1]:04d}.json').write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
            completed+=1
            if completed%50==0:
                (OUT/'progress.json').write_text(json.dumps(dict(completed_vectors=completed,total_vectors=2000)),encoding='utf-8')
                print('Completed',completed,'of 2000 vectors',flush=True)
    print('All 2000 parameter vectors completed',flush=True)

if __name__=='__main__':main()

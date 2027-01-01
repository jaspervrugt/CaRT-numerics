"""Replay the archived independent CaRT Latin hypercube without its retired coordinate."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json, hashlib, sys, argparse
from pathlib import Path
import numpy as np
from time import perf_counter
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Native/models/cart'))
from cart_ode_cpu import simulate
OUT=ROOT/'results/cart_numerics_final_20261225/cart10_stress'
SOURCE=ROOT/'results/numerical_parameter_domain_20261120/manifest.json'
CONTROL=ROOT/'results/numerical_controls_20261120/manifest.json'
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=int,default=1000)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    d=json.loads(SOURCE.read_text())['designs']['CaRT']
    c=json.loads(CONTROL.read_text())
    u=np.array(d['unit'])[:,:10]
    p=np.array(d['lower'])[:10]+u*(np.array(d['upper'])[:10]-np.array(d['lower'])[:10])
    assert p.shape==(1000,10)
    z=np.array(c['elevation']); a=np.array(c['area'])
    state=np.zeros(20); state[7]=.001
    manifest=dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),control_sha256=hashlib.sha256(CONTROL.read_bytes()).hexdigest(),source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parameters=p.tolist(),reference='DOP853 discharge-only 1e-9/1e-11',production='joint RK2 1e-3 and 1e-4',refinement=4,initial=state.tolist(),scenarios=['pulse','snowmelt','wet_dry'])
    path=OUT/'manifest.json'
    if path.exists(): assert json.loads(path.read_text())==manifest
    else: path.write_text(json.dumps(manifest,indent=2))
    t=perf_counter()
    for i,par in enumerate(p[:args.limit]):
        path=OUT/f'CaRT_{i:04d}.json'
        if path.exists(): continue
        records=[]
        for name in manifest['scenarios']:
            f=np.array(c['forcing'][name]); base=dict(initial=state,refinement=4,return_diagnostics=True)
            row=dict(scenario=name,reference_status='failed',production=[])
            ref=None
            try:
                q,_,diag=simulate(f,z,a,par,solver='dop853',rtol=1e-9,atol=1e-11,**base)
                assert np.all(np.isfinite(q))
                ref=q
                row.update(reference_status='ok',reference_norm=float(np.linalg.norm(q)),reference_balance_max=float(np.max(np.abs(diag['balance_residual_mm']))))
            except Exception as e: row['reference_error']=str(e)
            for tol in (1e-3,1e-4):
                r=dict(tolerance=tol,status='failed')
                try:
                    q,j,diag=simulate(f,z,a,par,solver='rk2',rtol=tol,atol=tol,jacobian=True,**base)
                    assert j.shape==(12,10) and np.all(np.isfinite(q)) and np.all(np.isfinite(j))
                    r.update(status='ok',minimum_q=float(q.min()),balance_max=float(np.max(np.abs(diag['balance_residual_mm']))))
                    if ref is not None:
                        norm=float(np.linalg.norm(ref))
                        r.update(q_relative_l2=float(np.linalg.norm(q-ref)/max(norm,1e-12)),q_max_mm=float(np.max(np.abs(q-ref))),q_reference_floor=norm<=1e-12,volume_difference_mm=float(np.sum(q-ref)))
                except Exception as e: r.update(status='failed',error=str(e))
                row['production'].append(r)
            records.append(row)
        path.write_text(json.dumps(dict(model='CaRT',index=i,records=records),indent=2,allow_nan=False))
        if (i+1)%25==0 or i<3: print(i+1, 'vectors;',round(perf_counter()-t,2),'seconds',flush=True)
    print('Completed requested range',args.limit,flush=True)
if __name__=='__main__': main()

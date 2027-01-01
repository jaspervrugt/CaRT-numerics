"""Matched CaRT/CaRT27 discharge and Jacobian work–precision experiment.

Run with --samples 0 for the three archived baseline basin forcings, or
--samples 100 --workers 6 for the repeat of the daily parameter ensemble.
Each task writes its own JSON and NPZ. Tight references use current kernels;
no old 35-coordinate CaRT+ results are used. Sequential and ODE differences
are explicitly not numerical errors. Dates and forcing come from the original
daily experiment; only the second year is scored. Temperature is excluded.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
from scipy.special import expit
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
for path in ('Python/python', 'Python/gui_python', 'Native/models/cart', 'Native/models/CaRTPlus'):
    sys.path.insert(0, str(ROOT / path))
import cart24_native as plus
from cart_python import simulate as cart_s
from cart_ode_cpu import simulate as cart_o
from cartplus_basin_inputs import catalogue
from sage_parameter_scaling import defaults, derivative, normalized, physical

INPUT = ROOT / 'results/numerical_verification_daily_20261119'
OUT = ROOT / 'results/numerical_current_discharge_20261217'
OLD = json.loads((INPUT / 'manifest.json').read_text())
SETTINGS = [('rk2',1e-2,1e-2), ('rk2',1e-3,1e-3), ('rk2',1e-4,1e-4),
            ('rk23',1e-3,1e-3), ('dop853',1e-6,1e-8), ('dop853',1e-8,1e-10)]
REFERENCE = ('dop853',1e-10,1e-12)


def design(model, samples):
    ident = 19 if model == 'CaRT' else 31
    rows = catalogue()[str(ident)]['parameters']
    lo, hi = [[v[key] for v in rows] for key in ('lower','upper')]
    cfg = dict(model=ident, lower=lo, upper=hi, parameter_scales=defaults(ident,lo,hi))
    if ident == 19:
        with np.load(ROOT / 'release_artifacts/cart_numerics_cross_language_20261221/fixtures/CaRT_CAMELS_GB_10002_reference.npz') as fixture:
            base = fixture['p']
        assert len(base) == 10
    else:
        base = np.r_[[v['initial'] for v in plus.specification(31)['catchment']],
                     expit(plus.regional_initial(31))]
    baseline = normalized(cfg,base)
    nlocal = 10 if ident == 19 else 27
    points = np.broadcast_to(baseline, (samples,len(base))).copy()
    if samples:
        points[:,:nlocal] = qmc.LatinHypercube(nlocal,seed=20261217+ident).random(samples)
    return cfg, np.vstack((baseline,points))


def solve(model, f, z, a, p, floor, formulation, sensitivities, setting=REFERENCE, fixed=None):
    solver, rtol, atol = setting
    if model == 'CaRT':
        if formulation == 'S':
            q,j,anchors = cart_s(f,z,a,p,jacobian=sensitivities,mcode=4,uniform_input=True,
                                 return_initial=True,initial=fixed)
            return q,j,None,anchors
        q,j,diag = cart_o(f,z,a,p,jacobian=sensitivities,solver=solver,rtol=rtol,atol=atol,
                          refinement=16,return_diagnostics=True)
        return q,j,diag['balance_residual_mm'],None
    config = dict(cartplus_training=f[:,3],cartplus_bands=dict(elevation_m=z,area_fraction=a),
                  cartplus_infiltration_floor=floor)
    w,z,a,p_native,seed = plus.model_inputs(p,f[:,[0,2,1]],config,31)
    if formulation == 'S':
        flux,j,anchors = plus.daily(w,z,a,p_native,jacobian=sensitivities,fixed=fixed,model=31)
        balance = w[:,0]+flux[:,2]-flux[:,0]-flux[:,1]-flux[:,3]
        return flux[:,0], None if j is None else j*seed,balance,anchors
    q,j,balance = plus.continuous(w,z,a,p_native,jacobian=sensitivities,model=31,
                                refinement=16,solver=solver,rtol=rtol,atol=atol)
    return q,None if j is None else j*seed,balance,None


def norm_error(x, y):
    return float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-30))


def run_case(model, stem, index, samples, destination):
    cfg,points = design(model,samples)
    x = points[index+1]; p = physical(cfg,x); chain = derivative(cfg,p)
    case = next(v for v in OLD['cases'] if v['stem']==stem)
    with np.load(INPUT/(stem+'.npz')) as file:
        f,z,a = (file[k] for k in ('f','z','a'))
    score = slice(365,None)
    rows, arrays = [], {}
    path = destination / f'{model}_{stem}_{index:03d}.json'
    result = dict(model=model,case=case,index=index,coordinates=x.tolist(),rows=rows,complete=False)
    def save():
        path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    def call(form, joint, setting, label):
        row = dict(formulation=form,joint=joint,setting=setting,label=label)
        start,cpu = perf_counter(),process_time()
        try:
            q,j,balance,anchors = solve(model,f,z,a,p,case['floor'],form,joint,setting)
            row.update(status='ok',wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu)
            if not np.isfinite(q).all() or (j is not None and not np.isfinite(j).all()):
                raise ValueError('Nonfinite output')
            if balance is not None:
                row['balance_max_mm'] = float(np.max(np.abs(balance)))
            q=q[score]; j=None if j is None else j[score]*chain
            arrays[label+'_q']=q
            if j is not None: arrays[label+'_J']=j
            rows.append(row);save()
            return q,j,anchors,row
        except Exception as exc:
            row.update(status='failed',error=repr(exc),wall_seconds=perf_counter()-start)
            rows.append(row);save();return None
    s = call('S',True,REFERENCE,'sequential_joint')
    call('S',False,REFERENCE,'sequential_q')
    ref = call('O',True,REFERENCE,'reference')
    def compare(value,reference):
        if value is None or reference is None: return
        q,j,_,row=value; qr,jr,_,_=reference
        row.update(q_max_mm=float(np.max(np.abs(q-qr))),q_rmse_mm=float(np.sqrt(np.mean((q-qr)**2))),
                   q_relative=norm_error(q,qr))
        if j is not None:
            row['J_relative']=norm_error(j,jr)
            denom=np.linalg.norm(jr,axis=0); num=np.linalg.norm(j-jr,axis=0)
            row['columns_relative']=[float(v) if d>max(denom.max()*1e-10,1e-12) else None
                                     for v,d in zip(num/np.maximum(denom,1e-30),denom)]
    compare(s,ref)
    if s is not None and ref is not None: s[-1]['comparison']='formulation_difference_not_solver_error'
    for k,setting in enumerate(SETTINGS):
        for joint in (False,True):
            value=call('O',joint,setting,f'ode_{k}_{int(joint)}');compare(value,ref);save()
    # Independent directional FD checks. Retain the frozen sequential pilot
    # anchors; ODE uses its own full (parameter-dependent) initialization.
    if index == -1:
        rng=np.random.default_rng(20261217)
        for form,base in [('S',s),('O',ref)]:
            if base is None: continue
            q,j,anchors,_=base
            direction=rng.normal(size=len(x));direction/=np.linalg.norm(direction)
            for h in (1e-3,1e-4,1e-5,1e-6):
                row=dict(formulation=form,h=h,label='directional_fd')
                try:
                    a1=solve(model,f,z,a,physical(cfg,x+h*direction),case['floor'],form,False,fixed=anchors if form=='S' else None)[0][score]
                    a2=solve(model,f,z,a,physical(cfg,x-h*direction),case['floor'],form,False,fixed=anchors if form=='S' else None)[0][score]
                    fd=(a1-a2)/(2*h); analytical=j@direction
                    row.update(status='ok',relative=norm_error(analytical,fd))
                except Exception as exc: row.update(status='failed',error=repr(exc))
                rows.append(row);save()
    result['complete']=True;save();np.savez_compressed(path.with_suffix('.npz'),**arrays)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',type=int,default=0)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--timeout',type=int,default=240)
    parser.add_argument('--case',nargs=3)
    args=parser.parse_args()
    destination=OUT/f'n{args.samples:03d}'
    destination.mkdir(parents=True,exist_ok=True)
    if args.case:
        model,stem,index=args.case
        run_case(model,stem,int(index),args.samples,destination);return
    manifest=dict(compiler='current installed native DLLs',samples=args.samples,refinement=16,
                  inputs=OLD['cases'],reference=REFERENCE,settings=SETTINGS,
                  models={m:design(m,args.samples)[0] for m in ('CaRT','CaRTplus')},
                  hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (plus.CART27_LIBRARY,plus.CART27_ODE_LIBRARY,
                                    ROOT/'Native/models/cart/cart_daily_v2.dll',ROOT/'Native/models/cart/cart_continuous_cpu_v2.dll')})
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    jobs=[(m,c['stem'],i) for i in range(-1,args.samples) for c in OLD['cases'] for m in ('CaRT','CaRTplus')]
    def launch(job):
        m,c,i=job; stem=f'{m}_{c}_{i:03d}'; path=destination/(stem+'.json')
        if path.exists() and json.loads(path.read_text()).get('complete'): return stem,'cached'
        with (destination/(stem+'.log')).open('w',encoding='utf-8') as log:
            try:
                done=subprocess.run([sys.executable,__file__,'--samples',str(args.samples),'--case',m,c,str(i)],stdout=log,stderr=log,timeout=args.timeout)
                return stem,'complete' if done.returncode==0 else f'exit={done.returncode}'
            except subprocess.TimeoutExpired: return stem,'timeout'
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for status in pool.map(launch,jobs): print(*status,flush=True)


if __name__ == '__main__': main()

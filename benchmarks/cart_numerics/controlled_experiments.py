"""Controlled production-code experiments; no calibration or GUI jobs are modified.

Run with Python from any directory. Inputs, raw outputs, timings and library
hashes are checkpointed below results/numerical_controls_20261120.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import ctypes
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter
import numpy as np
from daily_verification import SAGE, physical, SPEC, CART_BASE
from daily_verification_checks import Z, A
from cart_ode_cpu import simulate as cart_ode
from cartplus_continuous_cpu import simulate as plus_ode
from cart_python import simulate as cart_sequential
from cartplus_cpu import _entrypoint
from cartplus_inputs import PARAMETER_MAP
from cartplus_basin_inputs import catalogue

OUT=SAGE/'results/numerical_controls_20261120'
DAYS=12
REFINEMENT=4

def save(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')

def scenarios():
    t=np.arange(DAYS)
    f=np.column_stack((np.zeros(DAYS),np.full(DAYS,15.),np.zeros(DAYS),np.ones(DAYS)))
    result={}
    for name in ('dry','recession','constant','pulse','snowmelt','wet_dry'):
        x=f.copy()
        if name=='constant': x[:,0]=6
        if name=='pulse': x[2:4,0]=30
        if name=='snowmelt':
            x[:4,0]=8; x[:4,1]=-5; x[4:,1]=10
        if name=='wet_dry': x[:3,0]=20; x[3:,2]=3
        result[name]=x
    return result

def initial(model, name):
    state=np.zeros((8 if model=='CaRT' else 14)+3*REFINEMENT)
    sequential=np.zeros(3 if model=='CaRT' else 7)
    # Sequential CaRT+ normalizes connectivity by its initial groundwater store.
    # A strictly positive matched store avoids an undefined 0/0 reference.
    state[7 if model=='CaRT' else 12]=1e-3
    sequential[2 if model=='CaRT' else 5]=1e-3
    if name=='recession':
        state[6 if model=='CaRT' else 13]=15
        sequential[1 if model=='CaRT' else 6]=15
    return state,sequential

def split(model, f, p, stores, uniform):
    if model=='CaRT':
        return cart_sequential(f,Z,A,p,initial=stores,mcode=4,uniform_input=uniform)[0]
    name='cartplus_uniform_f986af2.dll' if uniform else 'cartplus_cpu.dll'
    library=SAGE/'Native/models/CaRTPlus'/name
    call=_entrypoint(library)
    output=np.empty_like(f)
    fixed=(ctypes.c_double*7)(*stores)
    status=call(len(f),f,Z,A,p,output,fixed,None)
    if status: raise RuntimeError(f'{name} returned {status}')
    return output[:,0]

def relative(x,y):
    norm=float(np.linalg.norm(y))
    return float(np.linalg.norm(x-y)/norm) if norm>1e-12 else None

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    records=[]
    baselines={'CaRT':CART_BASE,'CaRTplus':np.array([v[2] for g in ('static','law') for v in SPEC[g].values()])}
    library_paths=['cart/cart_daily_v2.dll','cart/cart_continuous_cpu_v2.dll','cart/cart_numerics_v1.dll',
                   'CaRTPlus/cartplus_cpu.dll','CaRTPlus/cartplus_uniform_f986af2.dll',
                   'CaRTPlus/cartplus_continuous_cpu_v3.dll','CaRTPlus/cartplus_numerics_v1.dll']
    manifest=dict(days=DAYS,refinement=REFINEMENT,platform=platform.platform(),
                  calibration_parameters={k:v.tolist() for k,v in baselines.items()},
                  forcing={k:v.tolist() for k,v in scenarios().items()},elevation=Z.tolist(),area=A.tolist(),
                  libraries={name:hashlib.sha256((SAGE/'Native/models'/name).read_bytes()).hexdigest()
                             for name in library_paths if (SAGE/'Native/models'/name).exists()},
                  interpretation='Sequential/ODE gaps include routing and constitutive differences; they are not integration-error estimates.',
                  initialization='Prescribed empty hydrological stores and routing queues except groundwater 0.001 mm in both formulations; recession quick store 15 mm. Positive initial groundwater is required by the sequential CaRT+ connectivity reference. ODE memory states zero; sequential diagnostic memories retain their definitions.')
    save(OUT/'manifest.json',manifest)
    for model,cal in baselines.items():
        native=cart_ode if model=='CaRT' else plus_ode
        p=np.ascontiguousarray(physical(model,cal))
        for name,f in scenarios().items():
            state,stores=initial(model,name)
            base=dict(refinement=REFINEMENT,initial=state,return_diagnostics=True)
            options=dict(base,solver='dop853',rtol=1e-11,atol=1e-13)
            started=perf_counter(); ref,_,diag=native(f,Z,A,p,**options); elapsed=perf_counter()-started
            outputs={'forcing':f,'reference':ref,'initial_ode':state,'initial_sequential':stores}
            record=dict(model=model,scenario=name,reference_seconds=elapsed,
                        balance_max_mm=float(np.max(np.abs(diag['balance_residual_mm']))),
                        minimum_q=float(ref.min()),reference_volume_mm=float(ref.sum()),checks=[])
            # Two independent formulas at tighter tolerances, same equations.
            for method,resolution in [('rk45',1),('dop853',24),('dop853',96)]:
                sub=np.repeat(f,resolution,axis=0);sub[:,[0,2]]/=resolution
                started=perf_counter()
                q,_,d=native(sub,Z,A,p,**dict(base,solver=method,rtol=1e-11,atol=1e-13,resolution=resolution))
                wall=perf_counter()-started; daily=q.reshape(-1,resolution).sum(1)
                key=f'{method}_{resolution}';outputs[key]=daily
                record['checks'].append(dict(method=method,resolution=resolution,seconds=wall,
                    max_absolute_mm=float(np.max(np.abs(daily-ref))),relative_l2=relative(daily,ref),
                    balance_max_mm=float(np.max(np.abs(d['balance_residual_mm'])))))
            for uniform in (False,True):
                q=split(model,f,p,stores,uniform)
                key='uniform' if uniform else 'legacy';outputs[key]=q
                if np.isfinite(q).all():
                    record[key]=dict(status='ok',volume_mm=float(q.sum()),minimum_q=float(q.min()),
                        max_difference_mm=float(np.max(np.abs(q-ref))),relative_difference=relative(q,ref))
                else:
                    record[key]=dict(status='nonfinite',nonfinite_intervals=int((~np.isfinite(q)).sum()))
            for method in ('euler','heun_fixed'):
                for denominator in (16,32,64,128):
                    try:
                        start=perf_counter()
                        q,_,d=native(f,Z,A,p,**dict(base,solver=method,max_step=1/denominator,rtol=1e-11,atol=1e-13))
                        record['checks'].append(dict(method=method,step_days=1/denominator,status='ok',
                            seconds=perf_counter()-start,max_absolute_mm=float(np.max(np.abs(q-ref))),
                            relative_l2=relative(q,ref),balance_max_mm=float(np.max(np.abs(d['balance_residual_mm'])))))
                    except Exception as exc:
                        record['checks'].append(dict(method=method,step_days=1/denominator,status='failed',error=str(exc)))
            # Normalized-parameter gradient of a fixed synthetic squared-error loss.
            bounds=catalogue()['19' if model=='CaRT' else '18']['parameters']
            widths=np.array([item['upper']-item['lower'] for item in bounds])
            def normalized_jacobian(j):
                if model=='CaRT': return j*widths
                names=[name for g,name,_ in PARAMETER_MAP if g!=2]
                indices=[i for i,(g,_,_) in enumerate(PARAMETER_MAP) if g!=2]
                mapped=j[:,indices]*np.array([1 if PARAMETER_MAP[i][2] is None else p[i] for i in indices])
                order=[names.index(k) for group in ('static','law') for k in SPEC[group]]
                return mapped[:,order]*widths
            qstar,jstar,_=native(f,Z,A,p,**dict(options,jacobian=True))
            observed=ref*(1+.1*np.sin(np.arange(DAYS)+.4))+.05
            gradient_star=normalized_jacobian(jstar).T@(qstar-observed)/DAYS
            outputs['synthetic_observed']=observed
            outputs['reference_loss_gradient']=gradient_star
            if name in ('constant','pulse'):
                direction=np.cos(np.arange(len(cal))+.7);direction/=np.linalg.norm(direction)
                exact=float(gradient_star@direction);errors=[]
                for epsilon in (1e-4,1e-5,1e-6):
                    losses=[]
                    for sign in (-1,1):
                        perturbed=physical(model,cal+sign*epsilon*widths*direction)
                        prediction=native(f,Z,A,perturbed,**options)[0]
                        losses.append(float(.5*np.mean((prediction-observed)**2)))
                    fd=(losses[1]-losses[0])/(2*epsilon)
                    errors.append(dict(epsilon=epsilon,finite_difference=fd,analytic=exact,
                        relative_error=abs(fd-exact)/max(abs(exact),1e-12)))
                record['loss_gradient_directional_check']=errors
            # Production forward/joint consistency: same tolerances, distinct meshes.
            for tol in (1e-3,1e-5):
                results=[]
                for joint in (False,True):
                    start=perf_counter();q,j,d=native(f,Z,A,p,**dict(base,solver='rk2',rtol=tol,atol=tol,jacobian=joint))
                    results.append(q)
                    gradient = normalized_jacobian(j).T@(q-observed)/DAYS if joint else None
                    record['checks'].append(dict(method='rk2',joint=joint,tolerance=tol,
                        seconds=perf_counter()-start,max_absolute_mm=float(np.max(np.abs(q-ref))),
                        loss_gradient_relative_l2=relative(gradient,gradient_star) if joint else None,
                        relative_l2=relative(q,ref),balance_max_mm=float(np.max(np.abs(d['balance_residual_mm'])))))
                record.setdefault('forward_joint',[]).append(dict(tolerance=tol,
                    max_difference_mm=float(np.max(np.abs(results[0]-results[1])))))
            np.savez_compressed(OUT/f'{model}_{name}.npz',**outputs)
            records.append(record);save(OUT/'results.json',records)
            print(model,name,'completed',flush=True)
    save(OUT/'summary.json',dict(cases=len(records),
        max_reference_balance_mm=max(r['balance_max_mm'] for r in records),
        max_subdivision_mm=max(c['max_absolute_mm'] for r in records for c in r['checks'] if c.get('resolution',1)>1),
        max_independent_formula_mm=max(c['max_absolute_mm'] for r in records for c in r['checks'] if c['method']=='rk45'),
        failed_fixed_calls=[dict(model=r['model'],scenario=r['scenario'],**c) for r in records for c in r['checks'] if c.get('status')=='failed']))

if __name__=='__main__': main()

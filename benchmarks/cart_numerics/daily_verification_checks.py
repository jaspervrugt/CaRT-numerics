"""Independent checks accompanying the daily ensemble experiment."""

import ctypes
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from daily_verification import (OUT, SAGE, MODELS, physical, solve, relative,
                                CART_BASE, PLUS_BASE, SPEC, save)
from cart_python import simulate as cart_split
from cartplus_cpu import _entrypoint, simulate as plus_split
from cart_ode import simulate as python_cart_ode
from cartplus_continuous import simulate as python_plus_ode
from cart_ode_cpu import simulate as native_cart_ode
from cartplus_continuous_cpu import simulate as native_plus_ode

Z = np.array([100., 220., 350., 510., 740.])
A = np.array([.1, .2, .3, .25, .15])


def main():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    t = np.arange(8.)
    f = np.column_stack((2+np.sin(t), np.full(8, 20.), .7+.2*np.cos(t), t < 4))
    results = dict(independent=[], convergence=[], taylor=[], routing=[])
    for model in MODELS:
        design = manifest['designs'][model]
        calibration = np.array(design['baseline'])
        width = np.array(design['upper'])-np.array(design['lower'])
        p = physical(model, calibration)
        native_width = width
        if model == 'CaRTplus':
            from cartplus_inputs import PARAMETER_MAP
            calibration_names = [name for group in ('static', 'law') for name in SPEC[group]]
            native_width = width[[calibration_names.index(name)
                                  for group, name, _ in PARAMETER_MAP if group != 2]]
        native = native_cart_ode if model == 'CaRT' else native_plus_ode
        independent = python_cart_ode if model == 'CaRT' else python_plus_ode
        extra = {} if model == 'CaRT' else dict(calibrated_only=True,
                                               sensitivity_coordinates='calibration')
        python_extra = {} if model == 'CaRT' else dict(sensitivity_coordinates='calibration',
                                                       sensitivity_columns=np.array(
                                                           [i for i in range(42) if i not in (22,23,24,28,29,37,38)]))
        options = dict(refinement=2, rtol=1e-10, atol=1e-12, jacobian=True,
                       return_diagnostics=True)
        reference, jr, dr = independent(f, Z, A, p, **options, **python_extra)
        q, j, d = native(f, Z, A, p, **options, **extra)
        results['independent'].append(dict(model=model,
            q_relative_l2=relative(q,reference), j_relative_l2=relative(j,jr),
            q_max_mm=float(np.max(np.abs(q-reference))),
            minimum_store=float(dr['states'].min()),
            balance_max_mm=float(np.max(np.abs(d['balance_residual_mm'])))))
        qr45, jr45 = native(f,Z,A,p,solver='rk45',max_step=1/32,
                            refinement=2,rtol=1e-11,atol=1e-13,
                            jacobian=True,**extra)
        results['independent'][-1].update(rk45_q_relative_l2=relative(qr45,reference),
                                          rk45_j_relative_l2=relative(jr45,jr))
        for method in ('euler', 'heun_fixed'):
            for h in (1/16, 1/32, 1/64, 1/128, 1/256, 1/512, 1/1024, 1/2048, 1/4096, 1/8192):
                q, j, d = native(f,Z,A,p,solver=method,max_step=h,**options,**extra)
                results['convergence'].append(dict(model=model, solver=method, h=h,
                    q_error=float(np.linalg.norm(q-reference)),
                    j_error=float(np.linalg.norm((j-jr)*native_width)),
                    balance_max_mm=float(np.max(np.abs(d['balance_residual_mm'])))))
        # Fix pilot-derived stores when differentiating the sequential map.
        if model == 'CaRT':
            q, jac, stores = cart_split(f,Z,A,p,mcode=4,uniform_input=True,
                                       jacobian=True,return_initial=True)
            def forward(cal):
                return cart_split(f,Z,A,cal,mcode=4,uniform_input=True,initial=stores)[0]
            ju = jac*width
        else:
            library = SAGE/'Native/models/CaRTPlus/cartplus_uniform_f986af2.dll'
            output, jac = plus_split(library,f,Z,A,p,jacobian=True)
            q = output[:,0]
            forward_entry = _entrypoint(library)
            stores = (ctypes.c_double*7)()
            assert forward_entry(len(f),f,Z,A,p,np.empty_like(f),None,stores) == 0
            def forward(cal):
                out=np.empty_like(f)
                assert forward_entry(len(f),f,Z,A,physical(model,cal),out,stores,None) == 0
                return out[:,0]
            from cartplus_inputs import PARAMETER_MAP
            names=[name for g,name,_ in PARAMETER_MAP if g!=2]
            indices=[i for i,(g,_,_) in enumerate(PARAMETER_MAP) if g!=2]
            mapped=jac[:,indices]*np.array([1 if PARAMETER_MAP[i][2] is None else p[i]
                                           for i in indices])
            order=[names.index(k) for g in ('static','law') for k in SPEC[g]]
            ju=mapped[:,order]*width
        direction=np.cos(np.arange(len(width))+.37)
        direction/=np.linalg.norm(direction)
        for epsilon in (1e-3,3e-4,1e-4,3e-5,1e-5):
            shifted=forward(calibration+epsilon*width*direction)
            residual=float(np.linalg.norm(shifted-q-epsilon*(ju@direction)))
            results['taylor'].append(dict(model=model,formulation='uniform',
                                          epsilon=epsilon,remainder=residual))
        # This is a routing-representation sensitivity test, with solver tolerance fixed.
        for m in (8,16,32):
            q,j,d=native(f,Z,A,p,refinement=m,jacobian=True,rtol=1e-10,atol=1e-12,
                         return_diagnostics=True,**extra)
            results['routing'].append(dict(model=model,refinement=m,q=q.tolist(),
                                            normalized_jacobian=(j*native_width).tolist()))
        save(OUT/'component_checks.json',results)
        print(model,'independent, fixed-step, sequential Taylor and routing checks complete',flush=True)
    from test_cartplus_jacobian import check
    for library in ('cartplus_cpu.dll','cartplus_uniform_f986af2.dll'):
        error=check(1,4,library,1e-8)
        results.setdefault('sequential_all_columns',[]).append(
            dict(library=library,analytic_max_abs=float(error[0]),numerical_max_abs=float(error[1])))
    # One normalized direction per ensemble vector, with frozen sequential pilot stores.
    for model in MODELS:
        design=manifest['designs'][model]
        lo,hi=np.array(design['lower']),np.array(design['upper'])
        width=hi-lo
        for index,unit in enumerate(design['unit']):
            surface_at_capacity=False
            calibration=lo+np.array(unit)*width
            p=physical(model,calibration)
            if model=='CaRT':
                q,j,stores=cart_split(f,Z,A,p,mcode=4,uniform_input=True,
                                       jacobian=True,return_initial=True)
                def forward(cal):
                    return cart_split(f,Z,A,cal,mcode=4,uniform_input=True,initial=stores)[0]
                ju=j*width
            else:
                library=SAGE/'Native/models/CaRTPlus/cartplus_uniform_f986af2.dll'
                output,j=plus_split(library,f,Z,A,p,jacobian=True)
                q=output[:,0]
                entry=_entrypoint(library)
                stores=(ctypes.c_double*7)()
                assert entry(len(f),f,Z,A,p,np.empty_like(f),None,stores)==0
                surface_at_capacity=abs(stores[0]-p[6])<=1e-12*max(1.,p[6])
                def forward(cal):
                    out=np.empty_like(f)
                    assert entry(len(f),f,Z,A,physical(model,cal),out,stores,None)==0
                    return out[:,0]
                names=[name for group,name,_ in PARAMETER_MAP if group!=2]
                indices=[i for i,(group,_,_) in enumerate(PARAMETER_MAP) if group!=2]
                mapped=j[:,indices]*np.array([1 if PARAMETER_MAP[i][2] is None else p[i]
                                               for i in indices])
                order=[names.index(k) for group in ('static','law') for k in SPEC[group]]
                ju=mapped[:,order]*width
            v=np.cos(np.arange(len(width))+.37+index)
            v/=np.linalg.norm(v)
            analytic=ju@v
            errors=[]
            for epsilon in (1e-4,1e-5,1e-6):
                centered=(forward(calibration+epsilon*width*v)
                          -forward(calibration-epsilon*width*v))/(2*epsilon)
                errors.append(float(np.linalg.norm(centered-analytic)/max(np.linalg.norm(analytic),1e-12)))
            one_sided=[]
            if surface_at_capacity:
                capacity_index=[k for group in ('static','law') for k in SPEC[group]].index('lCu')
                orientation=1 if v[capacity_index]>0 else -1
                for epsilon in (1e-5,1e-6,1e-7):
                    derivative=(forward(calibration+orientation*epsilon*width*v)-q)/(orientation*epsilon)
                    one_sided.append(float(np.linalg.norm(derivative-analytic)/max(np.linalg.norm(analytic),1e-12)))
            results.setdefault('ensemble_sequential_directions',[]).append(
                dict(model=model,index=index,relative_errors=errors,
                     fixed_surface_at_capacity=bool(surface_at_capacity),
                     capacity_increasing_one_sided_errors=one_sided,
                     direction_norm=float(np.linalg.norm(analytic))))
        print(model,'100 sequential directional checks complete',flush=True)
    save(OUT/'component_checks.json',results)


if __name__=='__main__':
    main()

"""Verify installed Python dispatch and unchanged outputs against dense DLLs."""
import json
from pathlib import Path
import numpy as np
from benchmark_static import ROOT, OUT, opt
DEST=OUT/'broad_validation'
rows=[]
for model,mod,attr in [('CaRT',opt.cart,'_entrypoint'),('CaRTplus',opt.plus,'ode_entrypoint')]:
    orig=getattr(mod,attr)
    for resolution in (1,24):
        path=next(sorted((ROOT/'results/cart_numerics_campaign_20261222').glob(f'forcing_{resolution}_CAMELS_GB_*_{model}_v00.json')).__iter__())
        d=json.loads(path.read_text());p=np.array(d['parameters'])
        with np.load(path.parent/(d['case']+'.npz')) as v:f,z,a,floor=[v[k] for k in ('f','z','a','floor')]
        f=f.copy();f[:,3]=0.;f[:len(f)//(2*resolution)*resolution,3]=1
        for split in (False,True):
            for tol in (1e-3,3e-4):
                values=[]; traces=[]
                for force_dense in (False,True):
                    trace=[]
                    def bind(*args,**kwargs):
                        args=list(args); index=1
                        dll=Path(args[index]); chosen=dll
                        if force_dense and '_static_ode.dll' in dll.name:
                            chosen=dll.with_name(dll.name.replace('_static_ode.dll','_ode.dll'));args[index]=chosen
                        call=orig(*args,**kwargs)
                        def invoke(*v):
                            status=call(*v);trace.append((chosen.name,status));return status
                        return invoke
                    setattr(mod,attr,bind)
                    try:
                        if model=='CaRT':
                            result=mod.simulate(f,z,a,p,jacobian=True,solver='analytic_routing',rtol=tol,atol=tol,resolution=resolution,return_diagnostics=True,training_only=split,tail_solver='analytic_routing',tail_rtol=tol,tail_atol=tol)
                            result=(*result[:2],result[2]['balance_residual_mm'])
                        else:
                            cfg=dict(cartplus_training=f[:,3],cartplus_bands=dict(elevation_m=z,area_fraction=a),cartplus_infiltration_floor=float(floor),resolution=resolution)
                            w,z0,a0,physical,seed=mod.model_inputs(p,f[:,[0,2,1]],cfg,31)
                            result=mod.continuous(w,z0,a0,physical,model=31,refinement=16,jacobian=True,resolution=resolution,solver='analytic_routing',rtol=tol,atol=tol,training_only=split,tail_solver='analytic_routing',tail_rtol=tol,tail_atol=tol)
                        values.append(result);traces.append(trace)
                    finally:setattr(mod,attr,orig)
                row=dict(model=model,resolution=resolution,split=split,tol=tol,exact=all(np.array_equal(a,b) for a,b in zip(*values)),trace=traces)
                rows.append(row);print(row,flush=True)
                assert row['exact'] and len(traces[0])==1 and '_static_ode.dll' in traces[0][0][0] and traces[0][0][1]==0
(DEST/'dispatch.json').write_text(json.dumps(rows,indent=2))



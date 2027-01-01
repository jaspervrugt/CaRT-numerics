"""Broad native fixed-size vs dense RK2-AR regression on archived forcing."""
import json,sys
from pathlib import Path
import numpy as np
from benchmark_cart_static import CartSolver
from benchmark_static import ROOT, OUT, Solver, prepare, opt

DEST=OUT/'broad_validation'
DEST.mkdir(exist_ok=True)
solvers={
 'CaRT':(CartSolver(ROOT/'Native/models/CaRT/carta_ode.dll'),CartSolver(OUT/'cart_dense.dll'),CartSolver(DEST/'cart_static.dll')),
 'CaRTplus':(Solver(ROOT/'Native/models/CaRTPlus/cartaplus_ode.dll'),Solver(ROOT/'results/cart_sparse_experimental/dense.dll'),Solver(DEST/'cartplus_static.dll'))}
rows=[]
paths=sorted((ROOT/'results/cart_numerics_campaign_20261222').glob('forcing_24_CAMELS_*_v*.json'))
for path in paths:
    d=json.loads(path.read_text()); trial=d['trial']
    if trial not in (0,2,6): continue
    with np.load(path.parent/(d['case']+'.npz')) as v:
        f,z,a,floor=[v[k] for k in ('f','z','a','floor')]
    f=f.copy(); days=len(f)//24
    mask=np.zeros(days); mask[days//8:days//4]=1; mask[days//3:days//2]=1
    f[:,3]=np.repeat(mask,24)
    p=np.asarray(d['parameters']); model=d['model']
    if model=='CaRTplus': inputs,_=prepare(f,z,a,p,float(floor)); inputs=(*inputs[:-1],np.full(len(f),1/24))
    else: inputs=tuple(np.ascontiguousarray(v,dtype=float) for v in (f,z,a,p,np.full(len(f),1/24)))
    for tol in (1e-3,3e-4):
        row=dict(model=model,case=d['case'],trial=trial,tol=tol,n=len(f))
        try:
            baseline,mesh,candidate=[s.evaluate(inputs,tol) for s in solvers[model]]
            row.update(exact=all(np.array_equal(x,y) for x,y in zip(baseline[:3],candidate[:3])),
                       dense_mesh_exact=all(np.array_equal(x,y) for x,y in zip(baseline[:3],mesh[:3])),
                       mesh_exact=bool(np.array_equal(mesh[3][:3],candidate[3][:3])),
                       q_max=float(np.max(abs(baseline[0]-candidate[0]))),
                       j_max=float(np.max(abs(baseline[1]-candidate[1]))),
                       balance_max=float(np.max(abs(baseline[2]-candidate[2]))),
                       dense_seconds=baseline[5],static_seconds=candidate[5],speedup=baseline[5]/candidate[5])
        except Exception as e: row['error']=repr(e)
        rows.append(row); opt.save(DEST/'hourly.json',rows); print(row,flush=True)

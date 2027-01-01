"""Final adaptive C++ decade timings on original cross-language fixtures.
Do not replace DOP853 shared-mesh language timings with a different solver.
"""
import json,time,statistics
from pathlib import Path
import numpy as np
from final_paper_rebenchmark import ROOT,OUT,inputs,libraries,call,timed,opt,scale,Split,MODELS
D=OUT/'decade_adaptive';D.mkdir(exist_ok=True)
libs,_=libraries()
rows=json.loads((D/'rows.json').read_text()) if (D/'rows.json').exists() else []
def completed(row):
    keys=('model','case','method','tol','mode')
    return any(all(r[k]==row[k] for k in keys) and 'error' not in r for r in rows)
def record(row):
    keys=('model','case','method','tol','mode')
    rows[:]=[r for r in rows if not all(r[k]==row[k] for k in keys)]
    rows.append(row);opt.save(D/'rows.json',rows);print('DECADE',row,flush=True)
for model,case,f,z,a,p,floor in opt.fixtures(3652,None):
    inp,seed=inputs(model,f,z,a,p,floor,1);sc=scale(model,p)
    ref_path=D/(case+'_reference.npz')
    if ref_path.exists():
        with np.load(ref_path) as data:ref=(data['q'].copy(),data['J'].copy())
    else:
        ref=call(libs,model,'dop853',1e-10,1e-12,inp,seed);np.savez_compressed(ref_path,q=ref[0],J=ref[1])
    methods=[('rk2',1e-3),('analytic_dense',1e-3),('analytic_static',1e-3),('analytic_dense',3e-4),('analytic_static',3e-4),('analytic_static',1e-4)]
    for method,tol in methods:
        row=dict(model=model,case=case,method=method,tol=tol,n=len(f),mode='full_joint')
        if completed(row):continue
        try:
            q,j,b,cpu,wall,reps=timed(libs,model,method,tol,tol,inp,seed,repeats=3);row.update(cpu=cpu,wall=wall,repeats=reps,q_max=float(abs(q-ref[0]).max()),j_norm_rel=opt.rel(j*sc,ref[1]*sc),balance_max=float(abs(b).max()))
            if method=='analytic_static':d=call(libs,model,'analytic_dense',tol,tol,inp,seed);row['dense_exact']=all(np.array_equal(a,b) for a,b in zip((q,j,b),d[:3]))
        except Exception as e:row['error']=repr(e)
        record(row)
    folder,dense,static,_=MODELS[model];pair=[Split(ROOT/'Native/models'/folder/name,model) for name in (dense,static)]
    ff=f.copy();ff[:,3]=0.;ff[:len(f)//2,3]=1.;ip,ss=inputs(model,ff,z,a,p,floor,1)
    for tol in (1e-3,3e-4):
        row=dict(model=model,case=case,tol=tol,n=len(f),mode='training_split_half',method='analytic_static')
        if completed(row):continue
        try:
            a,b=[s.eval(ip,tol) for s in pair];row['dense_exact']=all(np.array_equal(x,y) for x,y in zip(a[:3],b[:3]));row['tail_zero']=bool(np.all(b[1][len(ff)//2:]==0));trials=[[],[]]
            for i in range(3):
                for k in ([0,1] if i%2==0 else [1,0]):trials[k].append(pair[k].eval(ip,tol)[3])
            row['dense_wall']=statistics.median(trials[0]);row['wall']=statistics.median(trials[1]);row['speedup']=row['dense_wall']/row['wall']
        except Exception as e:row['error']=repr(e)
        record(row)
print('DECADE COMPLETE',flush=True)

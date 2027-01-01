"""Independent exact routing and training-tail checks, plus work precision."""
from pathlib import Path
import json,sys
import numpy as np
import optimize_ode_native as opt
from cartplus_basin_inputs import prepare_cartplus_bands
from sage_parameter_scaling import physical,derivative
O=opt.OUT/'analytic_routing';rows=[]
def save(row):rows.append(row);opt.save(O/'extended.json',rows);print(row,flush=True)
def calls(model,f,z,a,p,floor,res,mode,tol,split=False):
    if model=='CaRT':
        q,j,d=opt.cart.simulate(f,z,a,p,solver=mode,rtol=tol,atol=tol if mode!='dop853' else tol/100,refinement=16,resolution=res,jacobian=True,return_diagnostics=True,training_only=split,tail_solver=mode,tail_rtol=tol,tail_atol=tol)
        return q,j,d['balance_residual_mm']
    cfg=dict(cartplus_training=f[:,3],cartplus_bands=dict(elevation_m=z,area_fraction=a),cartplus_infiltration_floor=floor,resolution=res)
    w,z,a,pp,seed=opt.plus.model_inputs(p,f[:,[0,2,1]],cfg,31)
    q,j,b=opt.plus.continuous(w,z,a,pp,model=31,jacobian=True,refinement=16,resolution=res,solver=mode,rtol=tol,atol=tol if mode!='dop853' else tol/100,training_only=split,tail_solver=mode,tail_rtol=tol,tail_atol=tol)
    return q,j*seed,b

def compare(model,case,f,z,a,p,floor,res,obs=None,scale=None):
    import time
    ref=opt.run(model,f,z,a,p,floor,'release','dop853',1e-8,1e-10,True,res)
    base=opt.run(model,f,z,a,p,floor,'release','rk2',1e-3,1e-3,True,res)
    for method,tol in [('rk2',1e-3),('analytic_routing',1e-4),('analytic_routing',3e-5),('analytic_routing',1e-5)]:
        row=dict(model=model,case=case,resolution=res,n=len(f),method=method,rtol=tol,x4=float(p[1]))
        try:
            v=base if method=='rk2' else opt.run(model,f,z,a,p,floor,'release',method,tol,tol,True,res)
            row.update(opt.compare(v,ref),seconds=v[3],reference_seconds=ref[3],q_p999=float(np.quantile(abs(v[0]-ref[0]),.999)))
            if obs is not None:
                mask=(f[:,3]>0)&np.isfinite(obs); j=v[1][mask];jr=ref[1][mask];
                if scale is not None:j=j*scale;jr=jr*scale
                row.update(normalized_j_rel=opt.rel(j,jr),gradient_rel=opt.rel(2*j.T@(v[0][mask]-obs[mask]),2*jr.T@(ref[0][mask]-obs[mask])))
            if method=='analytic_routing' and tol==1e-4:
                full=calls(model,f,z,a,p,floor,res,method,tol)
                split=calls(model,f,z,a,p,floor,res,method,tol,True)
                cut=int(np.flatnonzero(f[:,3])[-1])+1
                row.update(prefix_q_exact=bool(np.array_equal(full[0][:cut],split[0][:cut])),prefix_j_exact=bool(np.array_equal(full[1][:cut],split[1][:cut])),tail_j_zero=bool(np.all(split[1][cut:]==0)),tail_n=len(f)-cut,tail_q_max=float(np.max(abs(full[0][cut:]-split[0][cut:]))) if cut<len(f) else 0.,split_balance_max=float(np.max(abs(split[2]))))
        except Exception as e:row['error']=repr(e)
        save(row)
# Actual hourly CAMELS GB basin, saved parameter vector, including a tail.
C=opt.ROOT/'results/cart_numerics_campaign_20261222'
for model in ['CaRT','CaRTplus']:
    paths=sorted(C.glob(f'forcing_24_CAMELS_GB_*_{model}_v00.json'))
    path=paths[0];d=json.loads(path.read_text())
    with np.load(C/(d['case']+'.npz')) as v:f,z,a,floor,obs=[v[k] for k in ('f','z','a','floor','observed')]
    f=f[:30*24].copy();obs=obs[:len(f)].reshape(-1);f[:,3]=0;f[5*24:20*24,3]=1
    p=np.asarray(d['parameters']);p[1]=.082
    compare(model,d['case'],f,z,a,p,float(floor),24,obs)
# Japan slow late vector with original training interval and observed Q.
R=opt.ROOT;r=json.loads((R/'results/Python/20261224_153012_7bc86a/run.json').read_text());c=r['config'];c.setdefault('sage_root',str(R));snap=json.loads((opt.OUT/'japan_parameter_solver/snapshot.json').read_text());base=Path.home()/'AppData/Local/SAGEhydrology/Python/run_inputs/run_5b988cxz';paths={json.loads(p.read_text())['text']['gauge']:p.parent for p in base.glob('*/basin.json')}
g='055';d={k:np.load(paths[g]/(k+'.npy'),allow_pickle=False) for k in ('dates','forcing','observed','train','evaluation')};prepare_cartplus_bands(c,g,d);b=d['cartplus_elevation_bands'];f=d['forcing'];f=np.column_stack([f[:,0],f[:,2],f[:,1],d['train'].reshape(-1)]);ix=np.flatnonzero(f[:,3]>0)[0];sl=slice(ix-60,ix+365);p=physical(c,np.array(snap['late'][g]));compare('CaRTplus','Japan_055_late',f[sl],np.asarray(b['elevation_m']),np.asarray(b['area_fraction']),p,d['cartplus_infiltration_floor'],1,d['observed'][sl].reshape(-1),derivative(c,p))


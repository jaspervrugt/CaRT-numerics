"""Check DOP853 reference convergence and replay complete GB archive records."""
import json,time
from pathlib import Path
import numpy as np
import optimize_ode_native as opt
from cartplus_basin_inputs import prepare_cartplus_bands
from sage_parameter_scaling import derivative
from benchmark_carta_cohort import scale
P=opt.OUT/'carta_cohort'; design=json.loads((P/'design.json').read_text());out=[]
R=opt.ROOT; C=R/'results/cart_numerics_campaign_20261222';r=json.loads((R/'results/Python/20261224_153012_7bc86a/run.json').read_text());c=r['config'];c.setdefault('sage_root',str(R));base=Path.home()/'AppData/Local/SAGEhydrology/Python/run_inputs/run_5b988cxz';paths={json.loads(p.read_text())['text']['gauge']:p.parent for p in base.glob('*/basin.json')}
for job in design['vectors']:
    g,m,tag,reg=[job[k] for k in ('gauge','model','vector','region')]
    if not ((reg=='Japan' and g in [design['japan_gauges'][0],design['japan_gauges'][2]] and tag=='late') or (reg=='GB' and g=='10002' and tag.startswith('stress'))):continue
    p=np.asarray(job['p']);floor=job['floor'];n=design['days']
    if reg=='GB':
        with np.load(C/f'forcing_1_CAMELS_GB_{g}.npz') as d:f,z,a,obs=[d[k] for k in ('f','z','a','observed')]
        # Whole archived year for independent full-year check.
    else:
        d={k:np.load(paths[g]/(k+'.npy'),allow_pickle=False) for k in ('forcing','train','observed')};prepare_cartplus_bands(c,g,d);b=d['cartplus_elevation_bands'];z=np.asarray(b['elevation_m']);a=np.asarray(b['area_fraction']);f=d['forcing'];f=np.column_stack([f[:,0],f[:,2],f[:,1],d['train'].reshape(-1)]);ix=np.flatnonzero(f[:,3]>0)[0];sl=slice(ix-30,ix-30+n);f=f[sl].copy();obs=d['observed'][sl].reshape(-1)
    sc=scale(m,p);mask=(f[:,3]>0)&np.isfinite(obs)&(obs>=0)
    def run(method,tol,atol):return opt.run(m,f,z,a,p,floor,'release',method,tol,atol,True,1)
    try:ref=run('dop853',1e-10,1e-12);qr,jr=ref[:2];jr=jr[mask]*sc;gr=2*jr.T@(qr[mask]-obs[mask])
    except Exception as e:out.append(dict(region=reg,gauge=g,model=m,vector=tag,reference_error=repr(e)));opt.save(P/'reference_check.json',out);continue
    tests=[('dop853',1e-8,1e-10)] if reg=='Japan' else [('dop853',1e-8,1e-10),('rk2',1e-3,1e-3),('analytic_routing',1e-4,1e-4),('analytic_routing',3e-5,3e-5)]
    for method,tol,atol in tests:
        row=dict(region=reg,gauge=g,model=m,vector=tag,n=len(f),method=method,tol=tol,x4=p[1])
        try:v=run(method,tol,atol);q,j=v[:2];j=j[mask]*sc;row.update(wall=v[3],q_rel=opt.rel(q,qr),j_rel=opt.rel(j,jr),gradient_rel=opt.rel(2*j.T@(q[mask]-obs[mask]),gr),q_max=float(np.max(abs(q-qr))))
        except Exception as e:row['error']=repr(e)
        out.append(row);opt.save(P/'reference_check.json',out);print(row,flush=True)

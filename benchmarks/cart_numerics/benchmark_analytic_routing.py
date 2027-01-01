"""Compare opt-in CaRTA and CaRTA+ with unchanged reference solvers."""
import json, sys, time
from pathlib import Path
import numpy as np
import optimize_ode_native as opt
from cartplus_basin_inputs import prepare_cartplus_bands
from sage_parameter_scaling import physical, derivative
O=opt.OUT/'analytic_routing';O.mkdir(exist_ok=True)
rows=[]
def save(row):
    rows.append(row); opt.save(O/'benchmark.json',rows); print(row,flush=True)
def compare(model,case,f,z,a,p,floor,resolution=1):
    def run(method,tol,atol,stage='release'):
        return opt.run(model,f,z,a,p,floor,stage,method,tol,atol,True,resolution)
    try: ref=run('dop853',1e-8,1e-10)
    except Exception as e: save(dict(model=model,case=case,reference_error=str(e)));return
    for method,tol,atol in [('rk2',1e-3,1e-3),('analytic_routing',1e-3,1e-3),('analytic_routing',3e-4,3e-4),('analytic_routing',1e-4,1e-4)]:
        row=dict(model=model,case=case,resolution=resolution,n=len(f),method=method,rtol=tol,atol=atol,x4=float(p[1]))
        try:
            v=run(method,tol,atol); row.update(opt.compare(v,ref),seconds=v[3],reference_seconds=ref[3],q_p999=float(np.quantile(abs(v[0]-ref[0]),.999)))
        except Exception as e: row['error']=repr(e)
        save(row)
# Existing basin fixtures with deliberately short routing time and original vector.
for model,case,f,z,a,p,floor in opt.fixtures(120,None):
    if 'CAMELS_GB' not in case:continue
    for x4 in [float(p[1]),.082]:
        pp=p.copy();pp[1]=x4
        # All windows must contain training observations.
        ff=f.copy();ff[:,3]=1
        compare(model,case,ff,z,a,pp,floor)
        # Real forcing totals redistributed evenly to hourly intervals: numerical stress test.
        fh=np.repeat(ff,24,axis=0);fh[:,[0,2]]/=24
        compare(model,case+'_hourly_resampled',fh[:30*24],z,a,pp,floor,24)
# Actual Japan iteration 1 / 21 parameter vectors, one year of real forcing.
R=opt.ROOT
r=json.loads((R/'results/Python/20261224_153012_7bc86a/run.json').read_text());c=r['config'];c.setdefault('sage_root',str(R))
snap=json.loads((opt.OUT/'japan_parameter_solver/snapshot.json').read_text());early=np.array(snap['early']);base=Path.home()/'AppData/Local/SAGEhydrology/Python/run_inputs/run_5b988cxz'
paths={json.loads(p.read_text())['text']['gauge']:p.parent for p in base.glob('*/basin.json')}
for g in ['055','070']:
    if g not in paths:continue
    d={k:np.load(paths[g]/(k+'.npy'),allow_pickle=False) for k in ('dates','forcing','observed','train','evaluation')};prepare_cartplus_bands(c,g,d);b=d['cartplus_elevation_bands'];f=d['forcing'];f=np.column_stack([f[:,0],f[:,2],f[:,1],d['train'].reshape(-1)]);ix=np.flatnonzero(f[:,3]>0)[0];f=f[ix-60:ix+365]
    for tag,x in [('early',early),('late',np.array(snap['late'][g]))]:
        compare('CaRTplus','Japan_'+g+'_'+tag,f,np.asarray(b['elevation_m']),np.asarray(b['area_fraction']),physical(c,x),d['cartplus_infiltration_floor'])

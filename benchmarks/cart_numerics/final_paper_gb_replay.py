"""Replay archived SITE CaRT parameters with final analytic routing.
This is a fixed-parameter replay, not a recalibration. Preserve SITE outputs.
"""
import os,sys,json,time,traceback
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
from reevaluate_camels_gb_rk2 import SOURCE,ROOT,READ_KEYS,read,save,nse,relative,angle
OUT=ROOT/'results/cart_numerics_final_20261225/gb_replay';OUT.mkdir(exist_ok=True,parents=True)

def task(g):
    try:
        from xia_camels_us import read as reader
        from cartplus_basin_inputs import prepare_cartplus_bands,simulate_cart
        c=read(SOURCE/'config.json');r=read(SOURCE/'basins'/f'{g}.json');p=np.asarray(r['theta']);assert p.shape==(10,)
        dat=reader(c['data_root'],g,**{k:c[k] for k in READ_KEYS});prepare_cartplus_bands(c,g,dat)
        dates=np.asarray(dat['dates']);y=np.asarray(dat['observed']).reshape(-1);train=np.asarray(dat['train']).reshape(-1).astype(bool);ev=np.asarray(dat['evaluation']).reshape(-1).astype(bool);test=(dates>=np.datetime64(c['validation_start']))&(dates<=np.datetime64(c['validation_end']))&np.isfinite(y)
        with np.load(SOURCE/'series'/f'{g}.npz') as ar:
            assert np.array_equal(dates,ar['dates']) and np.array_equal(y,ar['observed'].reshape(-1),equal_nan=True);archived=ar['simulated'].reshape(-1).copy()
        base=dict(c['model_config'],resolution=1,cartplus_bands=dat['cartplus_elevation_bands'],cartplus_training=train);forcing=dat['forcing'];stop=int(np.flatnonzero(train)[-1])+1
        old=dict(base,cartplus_training=train[:stop]);q0,j0=simulate_cart(p,forcing[:stop],old,sensitivities=True);sc=np.asarray(c['upper'])-np.asarray(c['lower']);g0=2*(j0[train[:stop]]*sc).T@(q0[train[:stop]]-y[:stop][train[:stop]])
        rows=[]
        for tol in (1e-3,3e-4):
            conf=dict(base,cart_solver='analytic_routing',cart_rtol=tol,cart_atol=tol,cart_min_step=0.,cart_training_only=True,cart_tail_solver='analytic_routing',cart_tail_rtol=tol,cart_tail_atol=tol);conf.pop('cart_max_step',None)
            start=time.perf_counter();q,j=simulate_cart(p,forcing,conf,sensitivities=True);elapsed=time.perf_counter()-start;assert np.all(j[stop:]==0)
            qs,_=simulate_cart(p,forcing,conf,sensitivities=False);gradient=2*(j[train]*sc).T@(q[train]-y[train]);assert np.isfinite(gradient).all()
            row=dict(tol=tol,seconds=elapsed,gradient_relative=relative(gradient,g0),gradient_angle_deg=angle(gradient,g0),q_relative=relative(qs,archived),q_max_mm=float(abs(qs-archived).max()),joint_scalar_difference_mm=float(abs(q-qs).max()))
            for k,mask in [('train',train),('validation',test),('evaluation',ev)]:
                mask=mask&np.isfinite(y);row[k]=dict(old_nse=nse(archived[mask],y[mask]),new_nse=nse(qs[mask],y[mask]),delta_nse=nse(qs[mask],y[mask])-nse(archived[mask],y[mask])) if mask.sum()>1 and np.ptp(y[mask])>0 else None
            rows.append(row)
        return dict(gauge=g,status='ok',parameters=p.tolist(),rows=rows)
    except Exception:return dict(gauge=g,status='failed',error=traceback.format_exc())

def main():
    gauges=sorted(str(read(p)['gauge']) for p in (SOURCE/'basins').glob('*.json') if read(p)['status']=='completed'); assert len(gauges)==668
    pending=[g for g in gauges if not (OUT/(g+'.json')).exists()];print('GB fixed-vector replay',len(pending),'pending',flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(task,g):g for g in pending}
        for f in as_completed(futures):r=f.result();save(OUT/(r['gauge']+'.json'),r);print('GB',r['gauge'],r['status'],flush=True)
    results=[read(OUT/(g+'.json')) for g in gauges];summary=[]
    for t in (1e-3,3e-4):
        rows=[row for r in results if r['status']=='ok' for row in r['rows'] if row['tol']==t];s=dict(tol=t,completed=len(rows),attempted=len(gauges),failed=[r['gauge'] for r in results if r['status']!='ok'])
        for k in ('gradient_relative','gradient_angle_deg','q_relative','q_max_mm'):
            a=[r[k] for r in rows if r[k] is not None];s[k]=dict(median=float(np.median(a)),p95=float(np.quantile(a,.95)),maximum=max(a)) if a else None
        for k in ('train','validation','evaluation'):
            a=[r[k]['delta_nse'] for r in rows if r[k] is not None];s[k]=dict(median=float(np.median(a)),p95_abs=float(np.quantile(abs(np.array(a)),.95)),max_abs=max(abs(np.array(a)))) if a else None
        summary.append(s)
    save(OUT/'summary.json',summary);print('GB REPLAY COMPLETE',summary,flush=True)
if __name__=='__main__':main()

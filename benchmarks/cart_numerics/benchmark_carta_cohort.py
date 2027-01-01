"""Paired daily work-precision study of CaRT, CaRTA, CaRT+ and CaRTA+."""
import argparse, concurrent.futures, json, time
from pathlib import Path
import numpy as np
import optimize_ode_native as opt
from cartplus_basin_inputs import prepare_cartplus_bands, catalogue
from sage_parameter_scaling import physical, derivative, defaults

ROOT=opt.ROOT; OUT=opt.OUT/'carta_cohort'; OUT.mkdir(exist_ok=True)
METHODS=[('rk2',1e-3),('rk2',3e-4),('rk2',1e-4),
         ('analytic_routing',1e-3),('analytic_routing',3e-4),
         ('analytic_routing',1e-4),('analytic_routing',3e-5),
         ('analytic_routing',1e-5)]

def scale(model,p):
    m=19 if model=='CaRT' else 31
    cat=catalogue()[str(m)]['parameters'];lo,hi=[[v[k] for v in cat] for k in ('lower','upper')]
    return derivative(dict(model=m,lower=lo,upper=hi,parameter_scales=defaults(m,lo,hi)),p)

def make_jobs(days):
    jobs=[]; campaign=ROOT/'results/cart_numerics_campaign_20261222'
    # All nine archived GB basins. Original initial vector and the saved
    # minimum-X4 noninitial stress vector, separately for each model family.
    for path in sorted(campaign.glob('forcing_1_CAMELS_GB_*_CaRT_v00.json')):
        g=path.name.split('_')[4]; case='forcing_1_CAMELS_GB_'+g
        with np.load(campaign/(case+'.npz')) as d:f,z,a,floor,obs=[d[k] for k in ('f','z','a','floor','observed')]
        # Original mask; use full archive if requested, otherwise start at
        # first observation and retain the same prefix for both methods.
        f=f[:days].copy();obs=obs[:len(f)].reshape(-1)
        for model in ['CaRT','CaRTplus']:
            entries=[json.loads(p.read_text()) for p in campaign.glob(case+'_'+model+'_v*.json')]
            initial=next(d for d in entries if d['trial']==0)
            stress=min((d for d in entries if d['trial']!=0 and len(d['parameters'])==len(initial['parameters'])),key=lambda d:d['parameters'][1])
            for choice,d in [('initial',initial),('stress',stress)]:
                p=np.array(d['parameters']);jobs.append(dict(region='GB',gauge=g,model=model,vector=f'{choice}_v{d["trial"]:02}',f=f,z=z,a=a,p=p,floor=float(floor),obs=obs,scale=scale(model,p)))
    r=json.loads((ROOT/'results/Python/20261224_153012_7bc86a/run.json').read_text());c=r['config'];c.setdefault('sage_root',str(ROOT));field=r['iteration_parameter_field'];early=np.array(r['trace'][0]['quantiles'])[:,3];assert np.all(np.array(r['trace'][0]['quantiles'])==early[:,None])
    late={str(g):np.array(x) for g,x in zip(field['gauges'],field['normalized']) if str(g) in r['training_basins']}; ordered=sorted(late,key=lambda g:late[g][1]); gauges=[ordered[i] for i in np.linspace(0,len(ordered)-1,6).round().astype(int)]
    base=Path.home()/'AppData/Local/SAGEhydrology/Python/run_inputs/run_5b988cxz';paths={json.loads(p.read_text())['text']['gauge']:p.parent for p in base.glob('*/basin.json')}
    for g in gauges:
        d={k:np.load(paths[g]/(k+'.npy'),allow_pickle=False) for k in ('dates','forcing','observed','train','evaluation')};prepare_cartplus_bands(c,g,d);b=d['cartplus_elevation_bands'];f=d['forcing'];f=np.column_stack([f[:,0],f[:,2],f[:,1],d['train'].reshape(-1)]);ix=np.flatnonzero(f[:,3]>0)[0];sl=slice(ix-30,ix-30+days);f=f[sl].copy();obs=d['observed'][sl].reshape(-1)
        for tag,x in [('initial',early),('late',late[g])]:
            pp=physical(c,x); gamma=opt.plus.decode_regional(pp[27:],31)[0][0]
            # Japan has fitted CaRT+ only. Project its common physical
            # parameters onto CaRT's ten native coordinates, not a fit.
            pc=np.r_[pp[:9],gamma];pc[[0,2,3,5,7,9]]=np.log(pc[[0,2,3,5,7,9]])
            for model,p in [('CaRT',pc),('CaRTplus',pp)]:
                jobs.append(dict(region='Japan',gauge=g,model=model,vector=tag,f=f,z=np.asarray(b['elevation_m']),a=np.asarray(b['area_fraction']),p=p,floor=float(d['cartplus_infiltration_floor']),obs=obs,scale=scale(model,p) if model=='CaRT' else derivative(c,p)))
    # Reproducible interleaving, with representative cases first.
    jobs.sort(key=lambda j:(j['gauge'],j['vector'],j['model']))
    rng=np.random.default_rng(42); rng.shuffle(jobs)
    meta=dict(japan_source=field['source'],japan_gauges=gauges,days=days,methods=METHODS,case_count=len(jobs),vectors=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in j.items() if k not in ('f','z','a','obs','scale')} for j in jobs])
    opt.save(OUT/'design.json',meta)
    return jobs

def evaluate(job):
    m,g,region,tag=[job[k] for k in ('model','gauge','region','vector')]; f,z,a,p,floor,obs,sc=[job[k] for k in ('f','z','a','p','floor','obs','scale')]
    common=dict(model=m,gauge=g,region=region,vector=tag,x4=float(p[1]),n=len(f),train_n=int(f[:,3].sum()))
    def run(method,tol,atol):
        start=time.process_time(); v=opt.run(m,f,z,a,p,floor,'release',method,tol,atol,True,1);return v,time.process_time()-start
    try: ref,rcpu=run('dop853',1e-8,1e-10)
    except Exception as e:return [dict(common,reference_error=repr(e))]
    qr,jr,br=ref[:3]; mask=(f[:,3]>0)&np.isfinite(obs)&(obs>=0); jr=jr[mask]*sc; gr=2*jr.T@(qr[mask]-obs[mask]); rss=float(np.sum((qr[mask]-obs[mask])**2));rows=[]
    # Baseline first, then interleave methods at different tolerances.
    methods=METHODS.copy();rng=np.random.default_rng(sum(ord(c) for c in g+tag+m));rng.shuffle(methods)
    for method,tol in methods:
        row=dict(common,method=method,tol=tol,ref_wall=ref[3],ref_cpu=rcpu)
        try:
            v,cpu=run(method,tol,tol);times=[v[3]];cpus=[cpu]
            if cpu<.08:
                for _ in range(2):
                    _,cpu2=run(method,tol,tol);cpus.append(cpu2)
            q,j,b=v[:3]; j=j[mask]*sc; grad=2*j.T@(q[mask]-obs[mask]);err=np.abs(q-qr)
            row.update(cpu=float(np.median(cpus)),wall=float(np.median(times)),q_rel=opt.rel(q,qr),j_rel=opt.rel(j,jr),gradient_rel=opt.rel(grad,gr),q_p999=float(np.quantile(err,.999)),q_max=float(err.max()),q_over_01=int((err>.1).sum()),loss_rel=abs(float(np.sum((q[mask]-obs[mask])**2))-rss)/max(rss,1e-30),balance_max=float(np.max(abs(b))))
        except Exception as e:row['error']=repr(e)
        rows.append(row)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--days',type=int,default=180);ap.add_argument('--workers',type=int,default=2);args=ap.parse_args(); jobs=make_jobs(args.days); rows=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(evaluate,j) for j in jobs]
        for future in concurrent.futures.as_completed(futures):
            try:r=future.result()
            except Exception as e:r=[dict(error=repr(e))]
            rows.extend(r);opt.save(OUT/'results.json',rows);print('DONE',len(rows),r[0].get('region'),r[0].get('gauge'),r[0].get('model'),r[0].get('vector'),r[0].get('reference_error'),flush=True)
if __name__=='__main__':main()

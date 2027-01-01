"""Current-model decade runtime/accuracy experiment, serial warmed calls.
Native C++ references and independent Python CaRT. Other implementations need
porting and verification; never label a C++ binding an independent engine.
"""
import argparse, json, os, sys, time, hashlib, platform
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import current_discharge_benchmark as b
from current_decade_benchmark import load_forcing
from cart_ode import simulate as independent_cart
ROOT=b.ROOT
OUT=ROOT/'results/current_cross_language_20261220'
CASES=[('CAMELS_AU','912101A'),('CAMELS_GB','10002'),('CAMELS_US','01022500')]
TOL=('dop853',1e-8,1e-10)
REF=('dop853',1e-10,1e-12)

def parameters(model):
    if model=='CaRT':
        rows=b.catalogue()['19']['parameters']; assert len(rows)==10
        return np.asarray(b.OLD['designs']['CaRT']['baseline'][:10])
    cfg,x=b.design(model,0); p=b.physical(cfg,x[0]); assert len(p)==37; return p

def main():
    a=argparse.ArgumentParser(); a.add_argument('--engine',choices=['cpp','python'],default='cpp'); a.add_argument('--repetitions',type=int,default=3); args=a.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    models=['CaRT','CaRTplus'] if args.engine=='cpp' else ['CaRT']
    for model in models:
        p=parameters(model)
        for region,gauge in CASES:
            stem=f'{model}_{region}_{gauge}'; f,z,a,floor,_=load_forcing(region,gauge)
            refpath=OUT/(stem+'_reference.npz')
            if args.engine=='cpp':
                q,j,_,_=b.solve(model,f,z,a,p,floor,'O',True,REF)
                assert j.shape==(len(f),len(p)); np.savez_compressed(refpath,q=q,j=j,p=p,f=f,z=z,a=a,floor=floor)
            else:
                with np.load(refpath) as d:
                    assert all(np.array_equal(d[key],v) for key,v in [('p',p),('f',f),('z',z),('a',a)])
                    q,j=d['q'],d['j']
            def run(ff,joint):
                if args.engine=='cpp': return b.solve(model,ff,z,a,p,floor,'O',joint,TOL)[:2]
                return independent_cart(ff,z,a,p,jacobian=joint,rtol=TOL[1],atol=TOL[2],refinement=16)[:2]
            for joint in (False,True):
                key='qj' if joint else 'q'; dest=OUT/f'{stem}_{args.engine}_{key}.json'
                if dest.exists() and json.loads(dest.read_text()).get('status')=='ok':continue
                rec=dict(engine=args.engine,model=model,region=region,gauge=gauge,workload=key,parameter_count=len(p),rtol=TOL[1],atol=TOL[2],refinement=16,repetitions=args.repetitions,initialization='native',spinup=365,intervals=len(f),platform=platform.platform())
                try:
                    run(f[:8],joint); ts=[]
                    for i in range(args.repetitions):
                        t=time.perf_counter(); qq,jj=run(f,joint); ts.append(time.perf_counter()-t)
                        assert np.isfinite(qq).all() and (not joint or jj.shape==j.shape and np.isfinite(jj).all())
                        print(stem,args.engine,key,i+1,round(ts[-1],4),flush=True)
                    rec.update(status='ok',times_s=ts,median_s=float(np.median(ts)),max_q_error_mm=float(np.max(abs(qq[365:]-q[365:]))),relative_J_error=float(np.linalg.norm(jj[365:]-j[365:])/max(np.linalg.norm(j[365:]),1e-30)) if joint else None)
                    np.savez_compressed(dest.with_suffix('.npz'),q=qq,**({'j':jj} if joint else {}))
                except Exception as e: rec.update(status='failed',error=repr(e))
                dest.write_text(json.dumps(rec,indent=2,allow_nan=False)); print(rec,flush=True)
if __name__=='__main__':main()

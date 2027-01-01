"""Native CaRT ODE optimization: matched builds, accuracy and work precision.

Run from the SAGE root. Candidates are staged; no installed DLL is replaced.
Exact gates require array equality (including the full Jacobian, not only
training rows). Floating-point reformulations remain separate experiments.
"""
import argparse, concurrent.futures, ctypes, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
NATIVE=ROOT/'Native/models'
OUT=ROOT/'results/cart_ode_exact_optimization'
OUT.mkdir(exist_ok=True,parents=True)
for path in ('Python/python','Python/gui_python','Native/models/cart','Native/models/CaRTPlus'):
    sys.path.insert(0,str(ROOT/path))
import cart_ode_cpu as cart
import cart24_native as plus
import cart_cpu_selection as selection

MODELS={'CaRT':('cart/cart_ode.cpp','cart_numerics_v1.dll',[]),
        'CaRTplus':('CaRTPlus/cartplus_continuous.cpp','cart27_ode.dll',['-DCART27_ODE'])}
STAGES={'baseline':[], 'profile':['CART_PROFILE_RHS'],
        'workspace':['CART_REUSE_STAGES'], 'stage_major':['CART_STAGE_MAJOR'], 'unroll_dop':['CART_UNROLL_DOP'], 'warmstep':['CART_DOP_WARMSTEP'],
        'no_zero_init':['CART_UNINIT_CHAIN'],
        'sparse_blocks':['CART_SPARSE_BLOCKS'],
        'sparse_routing':['CART_SPARSE_ROUTING'],
        'precompute_exact':['CART_PRECOMPUTE_EXACT'], 'vector_error':['CART_VECTOR_ERROR'], 'constants':['CART_CACHE_CONSTANTS'], 'powers':['CART_FAST_POWERS']}
BASE_FLAGS=['-std=c++17','-O3','-march=x86-64-v3','-ffp-contract=off',
            '-DCART_FAST_SCALAR','-shared','-static']
SOLVERS={'rk2':(1e-3,1e-3),'rk23':(1e-6,1e-8),'rk45':(1e-6,1e-8),
         'dop853':(1e-8,1e-10)}
FIXTURES=ROOT/'release_artifacts/cart_numerics_cross_language_20261221/fixtures'

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    try: temp.replace(path)
    except PermissionError: path.write_text(json.dumps(data,indent=2,allow_nan=False))

def build(model,stage,flags=None):
    src,name,defs=MODELS[model]
    d=OUT/stage;d.mkdir(exist_ok=True)
    target=d/name
    if flags is None:
        if stage in ('combined','final','release','native','native512'):
            flags = ['CART_REUSE_STAGES','CART_UNINIT_CHAIN']
            flags += ['CART_STAGE_MAJOR'] if model=='CaRT' else ['CART_PRECOMPUTE_EXACT']
            if stage in ('final','release','native','native512'): flags += ['CART_UNROLL_DOP']
        else: flags=STAGES[stage]
    arch_flags = BASE_FLAGS.copy()
    if stage in ('native','native512'):
        arch_flags[arch_flags.index('-march=x86-64-v3')]='-march=native'
        if stage=='native512': arch_flags.append('-mprefer-vector-width=512')
    cmd=['g++',*arch_flags,*defs,*['-D'+f for f in flags],str(NATIVE/src),'-o',str(target)]
    dependencies=[NATIVE/src,*sorted((NATIVE/'CaRTPlus').glob('*.hpp'))]
    identity=dict(command=cmd,sources={str(p.relative_to(ROOT)):sha(p) for p in dependencies})
    meta=target.with_suffix('.json')
    if target.exists() and meta.exists():
        previous=json.loads(meta.read_text())
        if previous.get('identity')==identity and previous.get('sha256')==sha(target):
            return
    print('BUILD',model,stage,flush=True)
    subprocess.run(cmd,check=True)
    save(meta,dict(identity=identity,sha256=sha(target)))

def run(model,f,z,a,p,floor,stage,solver,rtol,atol,joint,resolution=1):
    original=selection.selected_cart_library
    if stage!='installed':
        path=OUT/stage/MODELS[model][1]
        selection.selected_cart_library=lambda *args: path
    stats=None
    try:
        if stage=='profile':
            dll=ctypes.CDLL(str(path))
            dll.cart_profile_reset.restype=None
            dll.cart_profile_read.argtypes=[ctypes.POINTER(ctypes.c_double)]
            dll.cart_profile_read.restype=None
            dll.cart_profile_reset()
        start=time.perf_counter()
        if model=='CaRT':
            q,j,d=cart.simulate(f,z,a,p,jacobian=joint,solver=solver,rtol=rtol,atol=atol,
                refinement=16,resolution=resolution,return_diagnostics=True,**({"max_step":1e100} if solver=="rk45" else {}))
            balance=d['balance_residual_mm']
        else:
            cfg=dict(cartplus_training=f[:,3],cartplus_bands=dict(elevation_m=z,area_fraction=a),
                     cartplus_infiltration_floor=float(floor),resolution=resolution)
            w,z,a,physical,seed=plus.model_inputs(p,f[:,[0,2,1]],cfg,31)
            q,j,balance=plus.continuous(w,z,a,physical,model=31,jacobian=joint,
                refinement=16,resolution=resolution,solver=solver,rtol=rtol,atol=atol,**({"max_step":1e100} if solver=="rk45" else {}))
            if j is not None: j*=seed
        elapsed=time.perf_counter()-start
        if stage=='profile':
            buf=(ctypes.c_double*2)()
            dll.cart_profile_read(buf)
            stats=dict(rhs_calls=int(buf[0]),rhs_seconds=float(buf[1]),wall_seconds=elapsed)
        return q,j,balance,elapsed,stats
    finally:
        selection.selected_cart_library=original

def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))

def compare(v,ref):
    q,j,b,*_=v; qr,jr,br,*_=ref
    return dict(q_exact=bool(np.array_equal(q,qr)),j_exact=j is None or bool(np.array_equal(j,jr)),
                balance_exact=bool(np.array_equal(b,br)),q_rel=rel(q,qr),
                q_max_mm=float(np.max(abs(q-qr))),j_rel=None if j is None else rel(j,jr),
                j_max=None if j is None else float(np.max(abs(j-jr))),
                balance_max_mm=float(np.max(abs(b))))

def timed(args,repeats):
    # First call warms DLL loading and the per-thread workspace.
    result=run(*args)
    values=[]
    for _ in range(repeats):
        result=run(*args);values.append(result[3])
    return (*result[:3],float(np.median(values)),result[4])

def fixtures(days,region):
    for path in sorted(FIXTURES.glob('*_reference.npz')):
        if region and region not in path.name: continue
        model=path.stem.split('_')[0]
        with np.load(path) as d: f,z,a,p,floor=[d[k] for k in ('f','z','a','p','floor')]
        yield model,path.stem,f[:days].copy(),z,a,p,float(floor)

def benchmark(args):
    rows=[]
    dest=OUT/f'stages_{args.days}_{args.region or "all"}_{args.tag}.json'
    for model,case,f,z,a,p,floor in fixtures(args.days,args.region):
        if args.model and model != args.model: continue
        for solver in args.solvers:
            rtol,atol=SOLVERS[solver]
            for joint in (False,True):
                inputs=(model,f,z,a,p,floor)
                try:
                    ref=timed((*inputs,'baseline',solver,rtol,atol,joint),args.repeats)
                except Exception as exc:
                    rows.append(dict(model=model,case=case,solver=solver,joint=joint,stage='baseline',error=repr(exc)))
                    save(dest,rows);continue
                for stage in args.stages:
                    row=dict(model=model,case=case,solver=solver,joint=joint,stage=stage,
                             n=len(f),baseline_seconds=ref[3])
                    try:
                        v=ref if stage=='baseline' else timed((*inputs,stage,solver,rtol,atol,joint),args.repeats)
                        row.update(compare(v,ref),seconds=v[3],speedup=ref[3]/v[3])
                        if v[4]: row.update(v[4])
                    except Exception as exc:row['error']=repr(exc)
                    rows.append(row);save(dest,rows)
                    print(row,flush=True)

def work_precision(args):
    rows=[];dest=OUT/f'work_precision_{args.days}_{args.region or "all"}.json'
    for model,case,f,z,a,p,floor in fixtures(args.days,args.region):
        if args.model and model != args.model: continue
        inputs=(model,f,z,a,p,floor)
        for joint in (False,True):
            try: ref=run(*inputs,'baseline','dop853',1e-10,1e-12,joint)
            except Exception as exc:
                rows.append(dict(model=model,case=case,joint=joint,reference_error=repr(exc)))
                save(dest,rows);continue
            for solver in ('rk2','rk23','rk45','dop853'):
                for tol in ((1e-3,1e-4,1e-5) if solver=='rk2' else (1e-4,1e-6,1e-8)):
                    atol=tol if solver=='rk2' else tol/100
                    row=dict(model=model,case=case,joint=joint,solver=solver,rtol=tol,atol=atol,stage=args.winner,n=len(f))
                    try:
                        v=timed((*inputs,args.winner,solver,tol,atol,joint),args.repeats)
                        row.update(compare(v,ref),seconds=v[3],reference_seconds=ref[3])
                    except Exception as exc:row['error']=repr(exc)
                    rows.append(row);save(dest,rows);print(row,flush=True)

def stress(args):
    from cartplus_basin_inputs import catalogue
    from sage_parameter_scaling import defaults,normalized,physical
    rng=np.random.default_rng(20261224)
    rows=[]; dest=OUT/f'stress_{args.days}_{args.region or "all"}{"_"+args.winner if args.winner!="release" else ""}.json'
    for model,case,f,z,a,p,floor in fixtures(args.days,args.region):
        if args.model and model != args.model: continue
        ident=19 if model=='CaRT' else 31
        cat=catalogue()[str(ident)]['parameters']
        lo,hi=[[v[k] for v in cat] for k in ('lower','upper')]
        config=dict(model=ident,lower=lo,upper=hi,parameter_scales=defaults(ident,lo,hi))
        x=normalized(config,p)
        for trial in range(3):
            xx=x.copy()
            if trial:
                local=10 if model=='CaRT' else 27
                xx[:local]=np.clip(.95*x[:local]+.05*rng.random(local),0,1)
            pp=p if trial==0 else physical(config,xx)
            for solver in args.solvers:
                rtol,atol=SOLVERS[solver]
                for joint in (False,True):
                    row=dict(model=model,case=case,solver=solver,joint=joint,trial=trial,n=len(f))
                    try:
                        ref=run(model,f,z,a,pp,floor,'baseline',solver,rtol,atol,joint)
                    except Exception as exc:
                        row['baseline_error']=repr(exc)
                    else:
                        try:
                            v=run(model,f,z,a,pp,floor,args.winner,solver,rtol,atol,joint)
                            row.update(compare(v,ref),seconds=v[3],baseline_seconds=ref[3])
                        except Exception as exc:row['candidate_error']=repr(exc)
                    rows.append(row);save(dest,rows);print(row,flush=True)

def subdaily(args):
    rows=[]; dest=OUT/('subdaily.json' if args.winner=='release' else f'subdaily_{args.winner}.json')
    for model,case,f,z,a,p,floor in fixtures(7,args.region):
        if args.model and model != args.model: continue
        hh=np.repeat(f,24,axis=0); hh[:,[0,2]]/=24
        for solver in ('rk2','dop853'):
            rtol,atol=SOLVERS[solver]
            for joint in (False,True):
                row=dict(model=model,case=case,solver=solver,joint=joint,n=len(hh),resolution=24)
                try:
                    ref=run(model,hh,z,a,p,floor,'baseline',solver,rtol,atol,joint,24)
                    cand=run(model,hh,z,a,p,floor,args.winner,solver,rtol,atol,joint,24)
                    row.update(compare(cand,ref),seconds=cand[3],baseline_seconds=ref[3])
                except Exception as exc:row['error']=repr(exc)
                rows.append(row);save(dest,rows);print(row,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('build','bench','precision','stress','subdaily'))
    parser.add_argument('--stages',nargs='+',default=list(STAGES))
    parser.add_argument('--solvers',nargs='+',choices=list(SOLVERS),default=['rk2','dop853'])
    parser.add_argument('--days',type=int,default=120)
    parser.add_argument('--region',default='')
    parser.add_argument('--model',choices=list(MODELS))
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--tag',default='initial')
    parser.add_argument('--winner',default='baseline')
    parser.add_argument('--combined-flags',nargs='*')
    args=parser.parse_args()
    if args.action=='build':
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(build,m,s,args.combined_flags if s=='combined' else None)
                  for s in args.stages for m in MODELS]
            for j in jobs:j.result()
    elif args.action=='bench':benchmark(args)
    elif args.action=='precision':work_precision(args)
    elif args.action=='stress':stress(args)
    else:subdaily(args)
if __name__=='__main__':main()

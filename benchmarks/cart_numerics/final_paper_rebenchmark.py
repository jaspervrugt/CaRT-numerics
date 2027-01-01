"""Resumable final 10/37-coordinate RK2-AR numerical paper rebenchmark.
Serial native timing; keep reference arrays and original experiments intact.
"""
import os,sys,time,json,ctypes as C,statistics,hashlib
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'benchmarks/cart_numerics/cart_sparse'),str(ROOT/'benchmarks/cart_numerics/cart_static')]
from benchmark import prepare,public_jacobian,pointer,P,opt,scale
from validate_hybrid import Split
OUT=ROOT/'results/cart_numerics_final_20261225';OUT.mkdir(exist_ok=True)
ARCHIVE=ROOT/'results/cart_numerics_campaign_20261222'
STAGE='three_solver_repeat_20261225'
METHODS=[(m,t,t) for m in ('rk2','analytic_dense','analytic_static') for t in (1e-3,3e-4,1e-4,3e-5,1e-5)]+[('dop853',t,a) for t,a in ((1e-3,1e-3),(3e-4,3e-4),(1e-4,1e-4),(1e-5,1e-5),(1e-6,1e-8),(1e-8,1e-10))]
MODELS={'CaRT':('CaRT','carta_ode.dll','carta_static_ode.dll','cart_numerics_v1.dll'), 'CaRTplus':('CaRTPlus','cartaplus_ode.dll','cartaplus_static_ode.dll','cart27_ode.dll')}

def libraries():
    out={}; hashes={}
    for model,(folder,dense,static,base) in MODELS.items():
        n=ROOT/'Native/models'/folder
        paths={'rk2':opt.OUT/STAGE/base,'dop853':opt.OUT/STAGE/base,'analytic_dense':n/dense,'analytic_static':n/static}
        plus=model=='CaRTplus';out[model]={}
        for k,path in paths.items():
            dll=C.CDLL(str(path));call=getattr(dll,'cartplus_configured_run' if plus else 'cart_configured_run');call.restype=C.c_int
            call.argtypes=([C.c_size_t,*([P]*6),C.c_int,*([P]*5),C.c_int,C.c_double,C.c_double] if plus else [C.c_size_t,*([P]*6),C.c_int,C.c_double,C.c_double,C.c_int,*([P]*3),C.c_double,C.c_double]);out[model][k]=(dll,call);hashes[str(path.relative_to(ROOT))]=opt.sha(path)
    return out,hashes

def inputs(model,f,z,a,p,floor,res):
    assert len(p)==(10 if model=='CaRT' else 37)
    if model=='CaRTplus':return prepare(f,z,a,p,floor,res)
    return tuple(np.ascontiguousarray(v,dtype=float) for v in (f,z,a,p,np.full(len(f),1/res))),None

def call(libs,model,method,rt,at,inp,seed,joint=True):
    n=len(inp[0]);plus=model=='CaRTplus';width=42 if plus else 10;q=np.empty(n);j=np.empty((n,width)) if joint else None;b=np.empty(n)
    code=0 if method=='dop853' else 1
    opts=np.array([rt,at,0.,.02,.01]);native_seed=np.ones(42) if joint else None
    args=(n,*map(pointer,(*inp,None)),16)
    args+=(*map(pointer,(opts,native_seed,q,j,b)),code,1e100,0.) if plus else (rt,at,code,*map(pointer,(q,j,b)),1e100,0.)
    cpu=time.process_time();wall=time.perf_counter();status=libs[model][method][1](*args);elapsed=time.perf_counter()-wall;cpu=time.process_time()-cpu
    if status or not all(np.isfinite(v).all() for v in (q,j,b) if v is not None):raise RuntimeError('integration status '+str(status))
    if plus and joint:j=public_jacobian(j,inp[3],seed)
    return q,j,b,cpu,elapsed

def timed(libs,model,method,rt,at,inp,seed,repeats=3,joint=True):
    # Warm one call, then repeat; wall and CPU reported separately.
    v=call(libs,model,method,rt,at,inp,seed,joint); cp=[];ws=[]
    for _ in range(repeats):
        u=call(libs,model,method,rt,at,inp,seed,joint);cp.append(u[3]);ws.append(u[4]);assert all(np.array_equal(x,y) for x,y in zip(v[:3],u[:3]) if x is not None)
    while sum(cp)<.10 and len(cp)<20:
        u=call(libs,model,method,rt,at,inp,seed,joint);cp.append(u[3]);ws.append(u[4])
    return *v[:3],statistics.mean(cp),statistics.median(ws),len(cp)

def error(v,qr,jr,sc,obs=None,mask=None):
    q,j,b=v[:3];e=abs(q-qr);jn=j*sc;jrn=jr*sc
    d=dict(q_max=float(e.max()),q_rel=opt.rel(q,qr),j_rel=opt.rel(j,jr),j_norm_rel=opt.rel(jn,jrn),q_p999=float(np.quantile(e,.999)),q_over_01=int((e>.1).sum()),balance_max=float(abs(b).max()))
    if obs is not None:
        ok=mask & np.isfinite(obs) & (obs>=0)
        if ok.any():
            g=2*jn[ok].T@(q[ok]-obs[ok]);gr=2*jrn[ok].T@(qr[ok]-obs[ok]);d['gradient_rel']=opt.rel(g,gr);d['gradient_cosine']=float(np.clip(g@gr/max(np.linalg.norm(g)*np.linalg.norm(gr),1e-30),-1,1))
    return d

def checkpoint(name,rows):opt.save(OUT/name,rows)
def previous(name):
    p=OUT/name;return json.loads(p.read_text()) if p.exists() else []

def paper(libs):
    name='paper_work_precision.json';rows=previous(name);done={(r['case'],r['variant'],r['method'],r['rtol']) for r in rows}
    for model,case,f,z,a,p,floor in opt.fixtures(365,None):
        for variant,x4 in [('nominal',float(p[1])),('short',.082)]:
            pp=p.copy();pp[1]=x4;sc=scale(model,pp);inp,seed=inputs(model,f,z,a,pp,floor,1)
            rp=OUT/(case+'_'+variant+'_reference.npz')
            if rp.exists():
                with np.load(rp) as d: qr,jr=d['q'],d['J']
            else:
                qr,jr,*_=call(libs,model,'dop853',1e-10,1e-12,inp,seed);np.savez_compressed(rp,q=qr,J=jr)
            methods=METHODS.copy();np.random.default_rng(sum(map(ord,case+variant))).shuffle(methods)
            for method,rt,at in methods:
                key=(case,variant,method,rt)
                if key in done:continue
                row=dict(model=model,case=case,variant=variant,method=method,rtol=rt,atol=at,n=len(f),x4=x4,train_n=int(f[:,3].sum()))
                try:
                    v=timed(libs,model,method,rt,at,inp,seed);row.update(cpu=v[3],wall=v[4],repeats=v[5],**error(v,qr,jr,sc))
                    if method=='analytic_static':
                        dense=call(libs,model,'analytic_dense',rt,at,inp,seed);row['dense_exact']=all(np.array_equal(x,y) for x,y in zip(v[:3],dense[:3]))
                except Exception as e:row['error']=repr(e)
                rows.append(row);checkpoint(name,rows);print('PAPER',row,flush=True)

def archive(libs):
    name='archive_work_precision.json';rows=previous(name);done={(r['case'],r['model'],r['trial'],r['rtol']) for r in rows}
    for path in sorted(ARCHIVE.glob('forcing_*_v*.json')):
        d=json.loads(path.read_text());res=d['resolution'];model=d['model'];trial=d['trial'];case=d['case']
        if res not in (1,24):continue
        with np.load(ARCHIVE/(case+'.npz')) as v:f,z,a,floor,obs=[v[k] for k in ('f','z','a','floor','observed')]
        f=f.copy();p=np.asarray(d['parameters']);sc=scale(model,p);inp,seed=inputs(model,f,z,a,p,float(floor),res)
        ref=path.with_suffix('.npz')
        if not ref.exists():continue
        with np.load(ref) as v:
            if not {'ref_joint_q','ref_joint_J'}<=set(v.files):continue
            qr=v['ref_joint_q'];jrn=v['ref_joint_J'];jr=np.divide(jrn,sc,out=np.zeros_like(jrn),where=sc!=0)
        for rt in (1e-3,3e-4):
            key=(case,model,trial,rt)
            if key in done:continue
            row=dict(model=model,case=case,trial=trial,resolution=res,rtol=rt,atol=rt,n=len(f),train_n=int(f[:,3].sum()))
            try:
                v=call(libs,model,'analytic_static',rt,rt,inp,seed);dense=call(libs,model,'analytic_dense',rt,rt,inp,seed);row.update(cpu=v[3],wall=v[4],dense_cpu=dense[3],dense_wall=dense[4],dense_exact=all(np.array_equal(x,y) for x,y in zip(v[:3],dense[:3])),**error(v,qr,jr,sc,obs.reshape(-1),f[:,3]>0))
                # Compare directly to archived normalized J (including zero chain columns).
                row['j_norm_rel']=opt.rel(v[1]*sc,jrn)
            except Exception as e:row['error']=repr(e)
            rows.append(row);checkpoint(name,rows);print('ARCHIVE',row,flush=True)
            if res==1 and rt==1e-3:
                # Save matched 10/37-dimensional trajectories for Figure 10
                # and event diagnostics without changing the historical sample.
                try:
                    with np.load(ref) as v:
                        if 'seq_joint_q' not in v or 'seq_joint_J' not in v:continue
                        seq=v['seq_joint_q'];js=v['seq_joint_J']
                    target=OUT/'event_trajectories';target.mkdir(exist_ok=True)
                    if 'error' not in row:np.savez_compressed(target/path.with_suffix('.npz').name,seq=seq,ode=locals()['v'][0] if False else dense[0],reference=qr,seq_J=js,ode_J=call(libs,model,'analytic_static',rt,rt,inp,seed)[1]*sc,reference_J=jrn)
                except Exception as e:print('EVENT FAILURE',key,repr(e),flush=True)

if __name__=='__main__':
    libs,hashes=libraries();opt.save(OUT/'design.json',dict(libraries=hashes,methods=METHODS,reference=[1e-10,1e-12],archive=str(ARCHIVE),models={k:10 if k=='CaRT' else 37 for k in MODELS},note='Full Q/J native timing; tighter static settings benchmarked directly, not production defaults. Archive uses saved normalized reference arrays.'))
    paper(libs);archive(libs);print('CAMPAIGN COMPLETE',flush=True)

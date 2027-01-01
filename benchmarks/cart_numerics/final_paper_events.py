"""Rebuild Figure 10 event and budget experiment using current 10/37 coordinates.
Preserve old three-basin, two-year forcing and 100-point LHS protocol.
Use full joint RK2-AR at 1e-3; no evaluation-tail truncation for event Jacobians.
"""
import json,sys,subprocess,shutil,time,hashlib,ctypes as C
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from scipy.signal import find_peaks
from final_paper_rebenchmark import ROOT,OUT,inputs,libraries,call,scale,opt,pointer,P,public_jacobian
from numerics_campaign import solve,parameter_design
from sage_parameter_scaling import physical,normalized
from current_discharge_benchmark import INPUT,OLD
from functools import lru_cache
D=OUT/'events';D.mkdir(exist_ok=True); RUN=D/'runs';RUN.mkdir(exist_ok=True)
SRC=ROOT/'benchmarks/cart_numerics/cart_static'

def replace(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)

def build():
    flags=['g++','-std=c++17','-O3','-march=x86-64-v3','-ffp-contract=off','-shared','-static','-DCART_FAST_SCALAR','-DCART_REUSE_STAGES','-DCART_UNINIT_CHAIN','-DCART_UNROLL_DOP']
    specs=[]
    for model,file in [('CaRT','cart_static.cpp'),('CaRTplus','cartplus_static.cpp')]:
        s=(SRC/file).read_text()
        if model=='CaRT':
            s=replace(s,'const auto before=full.y->Q;const double old=ledger(*full.y);','const auto before=full.y->Q;const double old=ledger(*full.y);\n        const double p0=full.y->P.value,e0=full.y->ET.value,l0=full.y->loss.value;')
            s=replace(s,'if(balance) balance[i]=ledger(*full.y)-old;', '''if(balance) {auto b=balance+7*i; const double P=full.y->P.value-p0,E=full.y->ET.value-e0,L=full.y->loss.value-l0,err=ledger(*full.y)-old; b[0]=P;b[1]=0.;b[2]=-L;b[3]=0.;b[4]=E;b[5]=err+P-E-L-q[i];b[6]=err;}''')
        else:
            s=replace(s,'const double volume=storage(*full.y),old_ledger=ledger(*full.y);','const double volume=storage(*full.y),old_ledger=ledger(*full.y);\n        const double p0=full.y->precipitation.value,e0=full.y->ET.value,x0=full.y->exchange.value,l0=full.y->loss.value;')
            s=replace(s,'if(balance) balance[i]=storage(*full.y)-volume-(ledger(*full.y)-old_ledger);','''if(balance) {auto b=balance+7*i;b[0]=full.y->precipitation.value-p0;b[1]=p.value[36]*dt[i];b[2]=full.y->exchange.value-x0-b[1];b[3]=full.y->loss.value-l0;b[4]=full.y->ET.value-e0;b[5]=storage(*full.y)-volume;b[6]=b[5]-(ledger(*full.y)-old_ledger);}''')
        target=D/(model+'_event_ode.cpp');target.write_text(s);dll=D/(model+'_event_ode.dll');specs.append((target,dll,['-I',str(SRC),'-I',str(ROOT/'Native/models/CaRTPlus')]))
    # Sequential diagnostic variants preserve the native ten-parameter ABI.
    src=ROOT/'Native/models/CaRT/cart_daily.cpp'; specs.append((src,D/'cart_event_seq.dll',['-DCART_WATER_TRACKING']))
    src=ROOT/'Native/models/CaRT24/cart27.cpp';s=src.read_text();s=replace(s,'const T values[]={fraction*f.discharge/dt,fraction*slow[i]/dt,heat_value(heat[i/spd],p[TG])};','const T values[]={T(external[i]),f.exchange,gross-q};');target=D/'cartplus_event_seq.cpp';target.write_text(s);specs.append((target,D/'cartplus_event_seq.dll',['-DCART27','-I',str(src.parent)]))
    manifest={}
    for src,dll,extra in specs:
        command=flags+extra+[str(src),'-o',str(dll)]
        if not dll.exists():subprocess.run(command,check=True)
        manifest[dll.name]=dict(command=command,sha256=opt.sha(dll),source=opt.sha(src))
    opt.save(D/'diagnostic_build.json',manifest)

@lru_cache(None)
def diagnostic(model):
    lib=C.CDLL(str(D/(model+'_event_ode.dll')));plus=model=='CaRTplus';fn=getattr(lib,'cartplus_configured_run' if plus else 'cart_configured_run');fn.restype=C.c_int;fn.argtypes=([C.c_size_t,*([P]*6),C.c_int,*([P]*5),C.c_int,C.c_double,C.c_double] if plus else [C.c_size_t,*([P]*6),C.c_int,C.c_double,C.c_double,C.c_int,*([P]*3),C.c_double,C.c_double]);return lib,fn

def budget_ode(model,inp,seed,tol):
    n=len(inp[0]);plus=model=='CaRTplus';q=np.empty(n);j=np.empty((n,42 if plus else 10));b=np.empty((n,7));opts=np.array([tol,tol,0.,.02,.01]);native_seed=np.ones(42);args=(n,*map(pointer,(*inp,None)),16);args+=(*map(pointer,(opts,native_seed,q,j,b)),1,1e100,0.) if plus else (tol,tol,1,*map(pointer,(q,j,b)),1e100,0.)
    if diagnostic(model)[1](*args):raise RuntimeError('event diagnostic ODE failure')
    if plus:j=public_jacobian(j,inp[3],seed)
    return q,j,b

def process(libs,budget,model,f,z,a,p,floor,label,row):
    dest=RUN/(label+'.npz');meta=dest.with_suffix('.json')
    if meta.exists():return
    try:
        sc=scale(model,p);inp,seed=inputs(model,f,z,a,p,floor,1)
        import time
        t=time.perf_counter();qs,js,*_=solve(model,f,z,a,p,floor,1,'S',True);seq_time=time.perf_counter()-t
        qo,jo,bo,cpu,wall=call(libs,model,'analytic_static',1e-3,1e-3,inp,seed)
        qsd,bs=budget.seq(model,f,z,a,p,floor);qod,jod,bod=budget_ode(model,inp,seed,1e-3)
        exact=bool(np.array_equal(qo,qod) and np.array_equal(jo,jod) and np.array_equal(bo,bod[:,6]));seqerr=float(abs(qsd-qs).max());closure=float(max(abs(bs[:,6]).max(),abs(bod[:,6]).max()))
        if not exact or seqerr>1e-8 or closure>1e-6:raise RuntimeError(f'budget replay mismatch: {exact}, {seqerr}, {closure}')
        qs,qo,js,jo,bs,bod=qs[365:],qo[365:],js[365:]*sc,jo[365:]*sc,bs[365:],bod[365:];avg=(qs+qo)/2;events=find_peaks(avg,height=np.percentile(avg,95),distance=7)[0];events=np.array([k for k in events if 5<=k<len(qs)-5 and qs[k-5:k+6].sum()>1e-10 and qs[k-2:k+3].max()>1e-10 and qo[k-2:k+3].sum()>1e-10],dtype=int)
        np.savez_compressed(dest,qs=qs,qo=qo,js=js,jo=jo,seq=bs,ode=bod,events=events);row.update(status='ok',events=len(events),ode_exact=exact,sequential_max_error=seqerr,closure_max=closure,seq_seconds=seq_time,ode_cpu=cpu,ode_wall=wall)
    except Exception as e:row.update(status='failed',error=repr(e))
    opt.save(meta,row);print('EVENT',label,row['status'],row.get('events'),row.get('error'),flush=True)
    return row

def collect():
    libs,_=libraries();build();import current_event_budget as budget;budget.DIR=D
    # First run the original baseline for each model and each basin. Abort
    # on a systematic diagnostic ABI/closure failure before the wide LHS.
    configs={}
    for model in ('CaRT','CaRTplus'):
        cfg,x,base=parameter_design(model,0);dims=10 if model=='CaRT' else 27;ident=19 if model=='CaRT' else 31
        sample=np.tile(x,(100,1));sample[:,:dims]=qmc.LatinHypercube(dims,seed=20261217+ident).random(100);configs[model]=(cfg,np.vstack((x,sample)))
    for model,(cfg,points) in configs.items():
        for case in OLD['cases']:
            with np.load(INPUT/(case['stem']+'.npz')) as d:f,z,a=[d[k] for k in ('f','z','a')]
            xx=points[0];label=f'ensemble_{model}_{case["stem"]}_-01';row=dict(model=model,kind='ensemble',case=case['stem'],sample=-1,coordinates=xx.tolist(),parameter_count=len(xx),rtol=1e-3)
            result=process(libs,budget,model,f,z,a,physical(cfg,xx),case['floor'],label,row)
            if result and result['status']!='ok':raise RuntimeError('Baseline failed: '+str(result))
    # The paper also distinguishes the independent decade-baseline sample.
    from current_decade_benchmark import CASES,load_forcing
    for region,gauge in CASES:
        f,z,a,floor,_=load_forcing(region,gauge)
        for model,(cfg,points) in configs.items():
            xx=points[0];label=f'decade_{model}_{region}_{gauge}';row=dict(model=model,kind='decade',case=region+'_'+gauge,sample=-1,coordinates=xx.tolist(),parameter_count=len(xx),rtol=1e-3)
            process(libs,budget,model,f,z,a,physical(cfg,xx),floor,label,row)
    for model,(cfg,points) in configs.items():
        for case in OLD['cases']:
            with np.load(INPUT/(case['stem']+'.npz')) as d:f,z,a=[d[k] for k in ('f','z','a')]
            for i,xx in enumerate(points[1:]):
                label=f'ensemble_{model}_{case["stem"]}_{i:03d}';row=dict(model=model,kind='ensemble',case=case['stem'],sample=i,coordinates=xx.tolist(),parameter_count=len(xx),rtol=1e-3)
                process(libs,budget,model,f,z,a,physical(cfg,xx),case['floor'],label,row)
    print('EVENT CAMPAIGN COMPLETE',flush=True)
if __name__=='__main__':collect()

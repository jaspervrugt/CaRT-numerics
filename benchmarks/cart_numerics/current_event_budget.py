"""Paired daily budgets for archived event selections, native initialization.
Diagnostic solver copies do not change production code or error controller.
Columns: corrected precipitation, external input, signed exchange, positive
channel loss, atmospheric loss, storage change, balance residual [mm].
"""
import argparse,ctypes,json,hashlib,sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from current_discharge_benchmark import ROOT,OUT,INPUT,OLD,physical,design,plus
from current_decade_benchmark import load_forcing
DIR=OUT/'event_budget'; RUN=DIR/'runs'; RUN.mkdir(exist_ok=True)
PTR=ctypes.POINTER(ctypes.c_double)
def ptr(x):return None if x is None else x.ctypes.data_as(PTR)
def arr(x):return np.ascontiguousarray(x,dtype=float)
@lru_cache(None)
def dll(name):return ctypes.CDLL(str(DIR/(name+'.dll')))
@lru_cache(None)
def forcing(stem):
    with np.load(INPUT/(stem+'.npz')) as f:return tuple(arr(f[k]) for k in ('f','z','a'))
@lru_cache(None)
def decade(region,gauge):return load_forcing(region,gauge)[:4]

def seq(model,f,z,a,p,floor):
    """Return sequential discharge and seven daily budget components.

    Inputs: model name, daily forcing, five elevations and area fractions,
    model parameter vector and infiltration floor. Native arrays must be
    C-contiguous even if the caller provides a Fortran-order fixture.
    Outputs: daily q (mm) and N-by-7 budget matrix (mm).
    """
    f,z,a,p=map(arr,(f,z,a,p))
    n=len(f); q=np.empty(n); b=np.zeros((n,7))
    if model=='CaRT':
        call=dll('cart_event_seq').cart_tracking_sequential;call.argtypes=[PTR,ctypes.c_int,*([PTR]*7),ctypes.c_int,ctypes.c_int];call.restype=ctypes.c_int
        tape=np.zeros((n,37));starts=np.zeros(7)
        status=call(ptr(f),n,*map(ptr,(z,a,p,q,tape,starts,None)),1,1)
        if status:raise RuntimeError('CaRT sequential diagnostic status '+str(status))
        d=lambda col:tape[:,col]
        b[:,0]=d(0)+d(2); b[:,4]=d(3)+d(12)
        route_change=d(24)+d(25)-d(26)-d(27)
        quick_change=np.diff(d(28),prepend=starts[6])
        b[:,2]=quick_change+d(29)+d(30)-d(26)-d(27)
        b[:,5]=np.diff(d(4)+d(9)+d(21)+d(28),prepend=starts[1]+starts[5]+starts[6])+route_change
    else:
        w,z,a,native,_=plus.model_inputs(p,f[:,[0,2,1]],dict(cartplus_training=f[:,3],cartplus_bands=dict(elevation_m=z,area_fraction=a),cartplus_infiltration_floor=floor),31)
        call=dll('cartplus_event_seq').cart27_thermal;call.argtypes=[ctypes.c_size_t,*([PTR]*7),ctypes.c_int,PTR,PTR,ctypes.c_int];call.restype=ctypes.c_int
        out=np.empty((n,4));extra=np.empty((n,3));anchors=np.zeros(7)
        status=call(n,*map(ptr,(w,z,a,native,out,None,anchors)),0,ptr(extra),None,1)
        if status:raise RuntimeError('CaRT+ sequential diagnostic status '+str(status))
        q=out[:,0]; b[:,0]=f[:,0]+extra[:,0];b[:,1]=native[20];b[:,2]=extra[:,1];b[:,3]=extra[:,2];b[:,4]=out[:,1];b[:,5]=out[:,3]
    b[:,6]=b[:,0]+b[:,1]+b[:,2]-b[:,3]-b[:,4]-b[:,5]-q
    return q,b

def ode(model,f,z,a,p,floor,joint=False,rtol=1e-8,atol=1e-10):
    """Return coupled ODE discharge and daily water-budget terms.

    Inputs: model, forcing, band heights/fractions, parameter vector, floor,
    joint-mode flag, relative and absolute integration tolerances.
    Outputs: daily q (mm) and N-by-7 budget matrix (mm).
    """
    f,z,a,p=map(arr,(f,z,a,p))
    n=len(f);q=np.empty(n);b=np.empty((n,7));dt=np.ones(n)
    if model=='CaRT':
        call=dll('cart_event_ode').cart_continuous_run;call.argtypes=[ctypes.c_size_t,*([PTR]*6),ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_int,*([PTR]*3)];call.restype=ctypes.c_int
        jac=np.empty((n,11)) if joint else None
        status=call(n,*map(ptr,(f,z,a,p,dt,None)),16,rtol,atol,0,*map(ptr,(q,jac,b)))
    else:
        w,z,a,native,_=plus.model_inputs(p,f[:,[0,2,1]],dict(cartplus_training=f[:,3],cartplus_bands=dict(elevation_m=z,area_fraction=a),cartplus_infiltration_floor=floor),31)
        packed=np.zeros(42);packed[plus.CART27_COLUMNS]=native;packed[9]*=(4./9.)**4;packed[35]*=(30./packed[34])**3.5;packed[17]=1.
        opt=np.array([rtol,atol,0.,.02,.01]);seed=np.ones(42);jac=np.empty((n,42)) if joint else None
        call=dll('cartplus_event_ode').cartplus_configured_run;call.argtypes=[ctypes.c_size_t,*([PTR]*6),ctypes.c_int,*([PTR]*5),ctypes.c_int,ctypes.c_double,ctypes.c_double];call.restype=ctypes.c_int
        status=call(n,*map(ptr,(w,z,a,packed,dt,None)),16,*map(ptr,(opt,seed,q,jac,b)),0,1e100,0.)
    if status or not np.isfinite(b).all() or not np.isfinite(q).all():raise RuntimeError('ODE diagnostic status '+str(status))
    return q,b

def run(path):
    kind=path.parent.name; label=kind+'_'+path.stem; dest=RUN/(label+'.npz'); meta=dest.with_suffix('.json')
    if dest.exists() and meta.exists():return label,'cached'
    rec=json.loads(path.with_suffix('.json').read_text());model=rec['model']
    if kind=='n100':
        cfg,_=design(model,100);p=arr(physical(cfg,np.asarray(rec['coordinates'])));case=rec['case'];f,z,a=forcing(case['stem']);floor=case['floor'];keys=('sequential_joint_q','reference_q')
    else:
        f,z,a,floor=decade(rec['region'],rec['gauge']);f,z,a=map(arr,(f,z,a));p=arr(rec['parameters']);keys=('sequential_1_q','reference_1_q')
    with np.load(path) as a0:s,o=[a0[k] for k in keys]
    try:
        qs,bs=seq(model,f,z,a,p,floor);err_s=float(np.max(abs(qs[365:]-s)))
        assert err_s<1e-8,('sequential discharge',err_s)
        mode='discharge-only';err_o=np.inf
        try:
            qo,bo=ode(model,f,z,a,p,floor);err_o=float(np.max(abs(qo[365:]-o)))
        except RuntimeError:pass
        if err_o>1e-5:
            mode='joint reference';qo,bo=ode(model,f,z,a,p,floor,True,1e-10,1e-12);err_o=float(np.max(abs(qo[365:]-o)))
        assert err_o<=1e-5,('ODE discharge',err_o)
        # Distinguish ODE implementation residual from independently summed budget.
        residuals=[float(np.max(abs(b[:,0]+b[:,1]+b[:,2]-b[:,3]-b[:,4]-b[:,5]-q))) for q,b in ((qs,bs),(qo,bo))]
        assert max(residuals)<1e-7,('water budget closure',residuals)
        avg=(s+o)/2; peaks=find_peaks(avg,height=np.percentile(avg,95),distance=7)[0];events=[]
        for pp in peaks:
            if pp<5 or pp+5>=len(s):continue
            sl=slice(pp-5,pp+6);win=slice(pp-2,pp+3)
            if s[sl].sum()<=1e-10 or s[win].max()<=1e-10 or o[win].sum()<=1e-10:continue
            events.append(pp)
        np.savez_compressed(dest,seq=bs[365:],ode=bo[365:],qs=qs[365:],qo=qo[365:],events=np.array(events,dtype=int),archived_qs=s,archived_qo=o)
        result=dict(status='ok',model=model,design=kind,events=len(events),ode_mode=mode,seq_replay_max_mm=err_s,ode_replay_max_mm=err_o,closure_max_mm=residuals)
    except Exception as exc:result=dict(status='failed',model=model,design=kind,error=repr(exc))
    meta.write_text(json.dumps(result,indent=2));return label,result

def main():
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    paths=[]
    for kind in ('decade_baseline','n100'):
        paths.extend(x for x in sorted((OUT/kind).glob('CaRT*.npz')) if 'pending' not in x.name and not x.stem.endswith('_-01'))
    if args.pilot: paths=[next(x for x in paths if x.parent.name=='n100' and x.stem.startswith(m+'_') and x.stem.endswith('_000')) for m in ('CaRT','CaRTplus')]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for k,r in pool.map(run,paths):print(k,r,flush=True)
if __name__=='__main__':main()

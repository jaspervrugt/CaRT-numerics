"""Rebuild Figure 10 CaRT event data for the current ten-coordinate model.

Use the exact original daily cohort and a fresh ten-dimensional LHS. Tight
DOP853 separates formulation differences from integration error; RK2-AR is
also evaluated on those same independently selected events. Diagnostic DLLs
are isolated from production, and every discharge and budget is checked.
"""
import argparse
import ctypes
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import qmc
import numerics_campaign as nc
import current_event_budget as eb
from current_decade_benchmark import CASES, load_forcing

OUT = nc.ROOT / 'results/cart_final_default_20261225/event_budget'
SRC = nc.ROOT / 'Native/models/cart'


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    source = (SRC / 'cart_ode.cpp').read_text(encoding='utf-8')
    anchor = '        const double old_ledger = balance ? ledger() : 0.;'
    assert source.count(anchor) == 1
    source = source.replace(anchor, '''        const auto water_storage = [&] {
            double v=0.;
            for(int b=0;b<5;++b) v += a[b]*primal(y[b]);
            for(int k=5;k<ns;++k) v += primal(y[k]);
            return v;
        };
        const double v0=water_storage(), e0=primal(y[ns+1]);
        const double l0=primal(y[ns+2]), p0=primal(y[ns+3]);''')
    anchor = '        if (balance) balance[i] = ledger()-old_ledger;'
    assert source.count(anchor) == 1
    source = source.replace(anchor, '''        if (balance) {
            double* b=balance+7*i;
            b[0]=primal(y[ns+3])-p0;
            b[1]=0.; b[2]=l0-primal(y[ns+2]); b[3]=0.;
            b[4]=primal(y[ns+1])-e0; b[5]=water_storage()-v0;
            b[6]=b[0]+b[2]-b[4]-b[5]-q[i];
        }''')
    diagnostic = OUT / 'cart_event_ode.cpp'
    diagnostic.write_text(source, encoding='utf-8')
    common = ['g++','-std=c++17','-O3','-march=x86-64-v3',
              '-ffp-contract=off','-shared','-static','-I',str(SRC)]
    flags = ['-DCART_FAST_SCALAR','-DCART_REUSE_STAGES',
             '-DCART_UNINIT_CHAIN','-DCART_UNROLL_DOP',
             '-DCART_STAGE_MAJOR','-DCART_ANALYTIC_MODEL']
    for name, src, defs in [('cart_event_ode',diagnostic,flags),
                            ('cart_event_seq',SRC/'cart_daily.cpp',
                             ['-DCART_WATER_TRACKING'])]:
        subprocess.run(common+defs+[str(src),'-o',str(OUT/(name+'.dll'))],
                       check=True)
    (OUT/'build.json').write_text(json.dumps({
        str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [SRC/'cart_ode.cpp',SRC/'cart_daily.cpp',diagnostic,
         OUT/'cart_event_ode.dll',OUT/'cart_event_seq.dll']},indent=2))


def diagnostic(f,z,a,p,setting):
    method,rt,at=setting
    f,z,a,p=map(eb.arr,(f,z,a,p)); n=len(f)
    dt=np.ones(n); q=np.empty(n); b=np.empty((n,7))
    call=eb.dll('cart_event_ode').cart_configured_run
    call.argtypes=[ctypes.c_size_t,*([eb.PTR]*6),ctypes.c_int,
                  ctypes.c_double,ctypes.c_double,ctypes.c_int,
                  *([eb.PTR]*3),ctypes.c_double,ctypes.c_double]
    call.restype=ctypes.c_int
    status=call(n,*map(eb.ptr,(f,z,a,p,dt,None)),16,rt,at,
                0 if method=='dop853' else 1,*map(eb.ptr,(q,None,b)),
                1e100,0.)
    assert status==0 and np.isfinite(b).all() and np.isfinite(q).all()
    return q,b


def run(label,f,z,a,p,floor):
    dest=OUT/(label+'.npz'); meta=dest.with_suffix('.json')
    if meta.exists() and dest.exists():return
    ref=('dop853',1e-10,1e-12); ar=('analytic_routing',.001,.001)
    qs,bs=eb.seq('CaRT',f,z,a,p,floor)
    qo,bo=diagnostic(f,z,a,p,ref); qa,ba=diagnostic(f,z,a,p,ar)
    errors=[]; closure=[]
    for q,b,form,setting in [(qs,bs,'S',ref),(qo,bo,'O',ref),
                              (qa,ba,'O',ar)]:
        expected=nc.solve('CaRT',f,z,a,p,floor,1,form,False,setting)[0]
        err=float(np.max(abs(q-expected))); errors.append(err)
        assert err<1e-7, ('diagnostic discrepancy',label,form,setting,err)
        residual=float(np.max(abs(b[:,0]+b[:,1]+b[:,2]-b[:,3]-b[:,4]-b[:,5]-q)))
        closure.append(residual); assert residual<1e-7,(label,residual)
    s,o=qs[365:],qo[365:]; avg=(s+o)/2
    peaks=find_peaks(avg,height=np.percentile(avg,95),distance=7)[0]
    events=[]
    for pp in peaks:
        if pp<5 or pp+5>=len(s):continue
        sl=slice(pp-5,pp+6); win=slice(pp-2,pp+3)
        if s[sl].sum()>1e-10 and s[win].max()>1e-10 and o[win].sum()>1e-10:
            events.append(pp)
    np.savez_compressed(dest,seq=bs[365:],ode=bo[365:],ar=ba[365:],
                        qs=s,qo=o,qa=qa[365:],events=np.array(events,int),p=p)
    meta.write_text(json.dumps(dict(label=label,events=len(events),
        parameters=p.tolist(),replay_max_mm=errors,closure_max_mm=closure),indent=2))
    print(label,len(events),'events',errors,closure,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true')
    args=ap.parse_args()
    if not (OUT/'build.json').exists():build()
    eb.DIR=OUT
    cfg,x,p=nc.parameter_design('CaRT',0)
    points=qmc.LatinHypercube(10,seed=20261217+19).random(100)
    for case in eb.OLD['cases']:
        f,z,a=eb.forcing(case['stem'])
        for i,xi in enumerate(points[:1] if args.pilot else points):
            run(f"n100_{case['stem']}_{i:03d}",f,z,a,nc.physical(cfg,xi),case['floor'])
    for region,gauge in CASES[:1] if args.pilot else CASES:
        f,z,a,floor,_=load_forcing(region,gauge)
        run(f'decade_{region}_{gauge}',f,z,a,p,floor)
    print('Event budget complete',flush=True)

if __name__=='__main__':main()

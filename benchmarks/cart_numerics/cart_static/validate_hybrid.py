"""Validate hybrid fixed-width training + unchanged dense scalar continuation."""
import ctypes as C
import sys
import time
import json
from pathlib import Path
import numpy as np
from benchmark_static import ROOT, OUT, prepare, opt
from benchmark import P, pointer
DEST=OUT/'broad_validation'
class Split:
    def __init__(self,path,model):
        self.dll=C.CDLL(str(path)); self.plus=model=='CaRTplus'
        self.call=getattr(self.dll,'cartplus_configured_training_run' if self.plus else 'cart_configured_training_run')
        self.call.argtypes=([C.c_size_t,*([P]*6),C.c_int,*([P]*5),C.c_int,C.c_double,C.c_double] if self.plus else [C.c_size_t,*([P]*6),C.c_int,C.c_double,C.c_double,C.c_int,*([P]*3),C.c_double,C.c_double])+[C.c_int,C.c_double,C.c_double]
        self.call.restype=C.c_int
    def eval(self,inputs,tol):
        n=len(inputs[0]); width=42 if self.plus else 10
        q=np.empty(n); j=np.empty((n,width)); b=np.empty(n)
        opts=np.array([tol,tol,0.,.02,.01]); seed=np.ones(42)
        args=(n,*map(pointer,(*inputs,None)),16)
        args+=(*map(pointer,(opts,seed,q,j,b)),1,1e100,0.) if self.plus else (tol,tol,1,*map(pointer,(q,j,b)),1e100,0.)
        start=time.perf_counter(); status=self.call(*args,1,tol,tol); elapsed=time.perf_counter()-start
        if status or not all(np.isfinite(v).all() for v in (q,j,b)): raise RuntimeError(f'Native integration failed: {status}')
        return q,j,b,elapsed

def main():
    pairs={m:(Split(ROOT/'Native/models'/p,m),Split(DEST/n,m)) for m,p,n in [('CaRT','CaRT/carta_ode.dll','cart_hybrid.dll'),('CaRTplus','CaRTPlus/cartaplus_ode.dll','cartplus_hybrid.dll')]}
    rows=[]
    preprocessed="--preprocessed" in sys.argv
    for resolution in ((24,) if preprocessed else (24,1)):
        paths=sorted((ROOT/'results/cart_numerics_campaign_20261222').glob(f'forcing_{resolution}_CAMELS_*_v*.json'))
        for path in paths:
            d=json.loads(path.read_text()); trial=d['trial']
            if trial not in (0,2,6):continue
            if preprocessed and d["model"]!="CaRTplus":continue
            with np.load(path.parent/(d['case']+'.npz')) as v:f,z,a,floor=[v[k] for k in ('f','z','a','floor')]
            f=f.copy();days=len(f)//resolution;mask=np.zeros(days);mask[days//8:days//4]=1;mask[days//3:days//2]=1;f[:,3]=np.repeat(mask,resolution)
            p=np.asarray(d['parameters']);model=d['model'];cutoff=np.flatnonzero(f[:,3])[-1]+1
            if model=='CaRTplus':inputs,_=prepare(f,z,a,p,float(floor),resolution if preprocessed else 1);inputs=(*inputs[:-1],np.full(len(f),1/resolution))
            else:inputs=tuple(np.ascontiguousarray(v,dtype=float) for v in (f,z,a,p,np.full(len(f),1/resolution)))
            for tol in (1e-3,3e-4):
                row=dict(model=model,case=d['case'],trial=trial,tol=tol,n=len(f),resolution=resolution,cutoff=int(cutoff))
                try:
                    dense,static=[s.eval(inputs,tol) for s in pairs[model]]
                    row.update(exact=all(np.array_equal(x,y) for x,y in zip(dense[:3],static[:3])),q_max=float(np.max(abs(dense[0]-static[0]))),j_max=float(np.max(abs(dense[1]-static[1]))),balance_max=float(np.max(abs(dense[2]-static[2]))),tail_zero=bool(np.all(static[1][cutoff:]==0)),dense_seconds=dense[3],static_seconds=static[3],speedup=dense[3]/static[3])
                except Exception as e:row['error']=repr(e)
                rows.append(row);opt.save(DEST/('hybrid_hourly_preprocessed.json' if preprocessed else 'hybrid_split.json'),rows);print(row,flush=True)
if __name__=='__main__':main()

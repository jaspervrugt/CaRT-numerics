"""Matched daily CaRT dense and static RK2-AR benchmark."""
import argparse
import ctypes as C
import time
import numpy as np
from benchmark_static import ROOT, OUT, opt, scale
from benchmark import pointer, P, U

class CartSolver:
    def __init__(self,path):
        self.dll=C.CDLL(str(path))
        self.run=self.dll.cart_configured_run
        self.run.argtypes=[C.c_size_t,*([P]*6),C.c_int,C.c_double,
                           C.c_double,C.c_int,*([P]*3),C.c_double,C.c_double]
        self.run.restype=C.c_int
        self.reset=getattr(self.dll,'cart_sparse_reset',None)
        self.read=getattr(self.dll,'cart_sparse_read',None)
        if self.read:
            self.read.argtypes=[U]
            self.read.restype=None
            self.reset.restype=None

    def evaluate(self,inputs,tol):
        n=len(inputs[0])
        q=np.empty(n); j=np.empty((n,10)); b=np.empty(n)
        mesh=np.zeros(3,dtype=np.uint64)
        if self.reset: self.reset()
        start=time.process_time(); wall=time.perf_counter()
        status=self.run(n,*map(pointer,(*inputs,None)),16,tol,tol,1,
                        *map(pointer,(q,j,b)),1e100,0.)
        cpu=time.process_time()-start; elapsed=time.perf_counter()-wall
        if status or not all(np.isfinite(v).all() for v in (q,j,b)):
            raise RuntimeError(f'Native integration failed: {status}')
        if self.read: self.read(mesh.ctypes.data_as(U))
        return q,j,b,mesh,cpu,elapsed

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--days',type=int,default=3652)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--tag',default='decade')
    parser.add_argument('--reference',action='store_true')
    parser.add_argument('--tol',nargs='+',type=float,default=[1e-3,1e-4])
    args=parser.parse_args()
    dense=CartSolver(opt.NATIVE/'cart/carta_ode.dll')
    static=CartSolver(OUT/'cart_static.dll')
    instrumented=CartSolver(OUT/'cart_dense.dll') if (OUT/'cart_dense.dll').exists() else None
    rows=[]
    for model,case,f,z,a,p,floor in opt.fixtures(args.days,None):
        if model!='CaRT': continue
        f=f.copy(); f[:,3]=1
        for variant,x4 in [('nominal',float(p[1])),('short',.082)]:
            pp=p.copy(); pp[1]=x4
            inputs=tuple(np.ascontiguousarray(v,dtype=float)
                         for v in (f,z,a,pp,np.ones(len(f))))
            ref=opt.run(model,f,z,a,pp,floor,'release','dop853',1e-10,1e-12,True,1) if args.reference else None
            for tol in args.tol:
                row=dict(case=case,variant=variant,n=len(f),tol=tol)
                try:
                    d=dense.evaluate(inputs,tol); s=static.evaluate(inputs,tol)
                    row.update(q_max=float(np.max(abs(d[0]-s[0]))),
                               j_max=float(np.max(abs(d[1]-s[1]))),
                               j_rel=opt.rel(s[1]*scale(model,pp),d[1]*scale(model,pp)),
                               balance_max=float(np.max(abs(d[2]-s[2]))),
                               exact=all(np.array_equal(a,b) for a,b in zip(d[:3],s[:3])))
                    if instrumented:
                        c=instrumented.evaluate(inputs,tol)
                        row.update(mesh_exact=bool(np.array_equal(c[3],s[3])),
                                   dense_mesh=c[3].tolist(),static_mesh=s[3].tolist(),
                                   instrumented_exact=all(np.array_equal(a,b) for a,b in zip(d[:3],c[:3])))
                    if ref is not None:
                        sc=scale(model,pp)
                        row.update(dense_q_ref=opt.rel(d[0],ref[0]),static_q_ref=opt.rel(s[0],ref[0]),
                                   dense_j_ref=opt.rel(d[1]*sc,ref[1]*sc),static_j_ref=opt.rel(s[1]*sc,ref[1]*sc))
                    trials={'dense':[],'static':[]}
                    for i in range(args.repeats):
                        pair=[('dense',dense),('static',static)]
                        if i%2: pair.reverse()
                        for k,solver in pair: trials[k].append(solver.evaluate(inputs,tol)[4:])
                    for k,v in trials.items():
                        row[k+'_cpu']=float(np.mean([x[0] for x in v]))
                        row[k+'_wall']=float(np.median([x[1] for x in v]))
                    row['speedup']=row['dense_wall']/row['static_wall']
                except Exception as exc: row['error']=repr(exc)
                rows.append(row); opt.save(OUT/('cart_'+args.tag+'.json'),rows)
                print(row,flush=True)
if __name__=='__main__':main()

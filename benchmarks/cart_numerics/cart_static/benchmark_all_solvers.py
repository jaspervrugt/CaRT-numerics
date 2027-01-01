"""Matched dense/sparse work-precision experiment for every ODE solver.

Use identical forcing, parameters, tolerances, native seeds and reporting
intervals. Time full-record Q/J integrations serially after one warm-up.
Fixed-step methods use a 15-minute maximum step, not an error tolerance.
"""
import argparse
import ctypes as C
import json
import math
import time
import numpy as np
from benchmark_static import ROOT, opt, scale, prepare, public_jacobian
from benchmark import pointer, P
from benchmark_cart_static import CartSolver
from benchmark import Solver

OUT = ROOT / 'results/cart_sparse_all_solvers'
METHODS = {'rk2': 1, 'rk2-ar': 1, 'rk23': 2, 'rk45': 9, 'dop853': 0,
           'fixed-heun': 10, 'fixed-euler': 11}


def evaluate(binding, inputs, model, method, rt, at, step):
    n = len(inputs[0]); width = 10 if model == 'CaRT' else 42
    q = np.empty(n); j = np.empty((n, width)); b = np.empty(n)
    opts = np.array([rt, at, 0., .02, .01]); seed = np.ones(42)
    if model == 'CaRT':
        args = (n, *map(pointer, (*inputs, None)), 16, rt, at, method,
                *map(pointer, (q,j,b)), step, 0.)
    else:
        args = (n, *map(pointer, (*inputs, None)), 16,
                *map(pointer, (opts,seed,q,j,b)), method, step, 0.)
    cpu = time.process_time(); wall = time.perf_counter()
    status = binding.run(*args)
    cpu = time.process_time()-cpu; wall = time.perf_counter()-wall
    if status or not all(np.isfinite(v).all() for v in (q,j,b)):
        raise RuntimeError(f'native status {status}')
    return q,j,b,cpu,wall


def relative(a, b):
    """Scaled norm to avoid overflow on divergent fixed-step trajectories."""
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-30)
    den = max(float(np.linalg.norm(b/scale)), 1e-30/scale)
    return float(np.linalg.norm(a/scale-b/scale)/den)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--days', type=int, default=3652)
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--tol', type=float, nargs='+', default=[1e-3])
    ap.add_argument('--tag', default='decade')
    ap.add_argument('--model'); ap.add_argument('--region')
    ap.add_argument('--methods', nargs='+', default=list(METHODS))
    ap.add_argument('--reference', action='store_true')
    ap.add_argument('--max-step', type=float, default=1e100)
    ap.add_argument('--atol-factor', type=float, default=1.)
    ap.add_argument('--resume', action='store_true')
    args=ap.parse_args(); target=OUT/(args.tag+'.json')
    rows=json.loads(target.read_text()) if args.resume and target.exists() else []
    # Retry a sparse-only failure after a kernel correction, retain other cases.
    rows=[r for r in rows if not ('sparse_error' in r and 'dense_error' not in r)]
    done={(r['case'],r['method'],r['tol']) for r in rows}
    for model,case,f,z,a,p,floor in opt.fixtures(args.days,args.region):
        if args.model and model!=args.model: continue
        f=f.copy(); f[:,3]=1
        if model=='CaRT':
            inputs=tuple(np.ascontiguousarray(v,dtype=float) for v in
                         (f,z,a,p,np.ones(len(f))))
            bind=CartSolver; stem='cart'; directory=opt.NATIVE/'cart'
            dense_path=opt.OUT/'release/cart_numerics_v1.dll'
            jacobian=lambda j:j*scale(model,p)
        else:
            inputs,seed=prepare(f,z,a,p,floor);bind=Solver
            stem='cartplus';directory=opt.NATIVE/'CaRTPlus'
            dense_path=opt.OUT/'release/cart27_ode.dll'
            jacobian=lambda j:public_jacobian(j,inputs[3],seed)*scale(model,p)
        dense=bind(dense_path); sparse=bind(OUT/(stem+'_sparse_ode.dll'))
        arstem='carta' if model=='CaRT' else 'cartaplus'
        ar_dense=bind(directory/(arstem+'_ode.dll'))
        ar_sparse=bind(directory/(arstem+'_static_ode.dll'))
        if all((case,name,tol) in done for name in args.methods
               for tol in (args.tol[:1] if name.startswith("fixed") else args.tol)):
            continue
        ref=None
        if args.reference:
            try:
                ref=evaluate(dense,inputs,model,0,1e-10,1e-12,1e100)
                print('Reference',case,ref[3],flush=True)
            except Exception as exc: print('Reference failure',case,exc,flush=True)
        for name in args.methods:
            fixed=name.startswith('fixed'); code=METHODS[name]
            for tol in (args.tol[:1] if fixed else args.tol):
                if (case,name,tol) in done: continue
                row=dict(model=model,case=case,n=len(f),method=name,
                         tol=tol,max_step=1/96 if fixed else args.max_step, atol=tol*args.atol_factor)
                db,sb=(ar_dense,ar_sparse) if name=='rk2-ar' else (dense,sparse)
                if fixed: rt,at=tol,tol
                else: rt,at=tol,tol*args.atol_factor
                def run(s):return evaluate(s,inputs,model,code,rt,at,row['max_step'])
                results={}
                for label,binding in [('dense',db),('sparse',sb)]:
                    try: results[label]=run(binding)
                    except Exception as exc: row[label+'_error']=str(exc)
                if len(results)==2:
                    d,s=results['dense'],results['sparse']
                    row.update(exact=all(np.array_equal(x,y) for x,y in zip(d[:3],s[:3])),
                        q_max=float(np.max(abs(d[0]-s[0]))),
                        j_native_max=float(np.max(abs(d[1]-s[1]))),
                        balance_max=float(np.max(abs(d[2]-s[2]))),
                        q_rel=relative(s[0],d[0]),j_rel=relative(jacobian(s[1]),jacobian(d[1])))
                    if ref is not None:
                        for label,v in results.items():
                            row[label+'_q_ref']=relative(v[0],ref[0])
                            row[label+'_j_ref']=relative(jacobian(v[1]),jacobian(ref[1]))
                    trials={'dense':[],'sparse':[]}
                    if args.repeats:
                        for repeat in range(args.repeats):
                            pair=[('dense',db),('sparse',sb)]
                            if repeat%2: pair.reverse()
                            for label,binding in pair: trials[label].append(run(binding)[3:])
                    else:
                        for label,v in results.items(): trials[label].append(v[3:])
                    for label,v in trials.items():
                        row[label+'_cpu']=float(np.median([a[0] for a in v]))
                        row[label+'_wall']=float(np.median([a[1] for a in v]))
                    row['speedup']=row['dense_wall']/row['sparse_wall']
                for key,value in list(row.items()):
                    if isinstance(value,float) and not math.isfinite(value):
                        row[key]=None
                rows.append(row); opt.save(target,rows)
                print(row,flush=True)
if __name__=='__main__':main()


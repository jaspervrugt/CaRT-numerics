"""Matched fixed-size vs installed dense RK2-AR work/accuracy benchmark."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'benchmarks/cart_numerics/cart_sparse'))
from benchmark import Solver, prepare, public_jacobian, opt, scale

OUT=ROOT/'results/cart_static_experimental'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--days',type=int,default=3652)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--tag',default='decade')
    parser.add_argument('--reference',action='store_true')
    parser.add_argument('--archived-split',action='store_true')
    parser.add_argument('--tol',nargs='+',type=float,default=[1e-3,1e-4])
    args=parser.parse_args()
    dense=Solver(opt.NATIVE/'CaRTPlus/cartaplus_ode.dll')
    instrumented=Solver(ROOT/'results/cart_sparse_experimental/dense.dll')
    static=Solver(OUT/'cartplus_static.dll')
    rows=[]
    for model,case,f,z,a,p,floor in opt.fixtures(args.days,None):
        if model!='CaRTplus':continue
        f=f.copy()
        if not args.archived_split:f[:,3]=1
        for label,x4 in [('nominal',float(p[1])),('short',.082)]:
            pp=p.copy();pp[1]=x4
            sc=scale(model,pp)
            inputs,seed=prepare(f,z,a,pp,floor)
            ref=None
            if args.reference:
                try:
                    ref=opt.run(model,f,z,a,pp,floor,'release','dop853',
                                1e-10,1e-12,True,1)
                except Exception as exc:
                    print('REFERENCE FAILURE',case,label,repr(exc),flush=True)
            for tol in args.tol:
                row=dict(case=case,variant=label,x4=x4,n=len(f),
                         train_n=int(f[:,3].sum()),tol=tol)
                try:
                    # Warm both implementations and obtain an independent
                    # instrumented dense run for the accepted mesh check.
                    baseline=dense.evaluate(inputs,tol)
                    check=instrumented.evaluate(inputs,tol)
                    candidate=static.evaluate(inputs,tol)
                    jr=public_jacobian(baseline[1],inputs[3],seed)
                    js=public_jacobian(candidate[1],inputs[3],seed)
                    row.update(q_exact=bool(np.array_equal(candidate[0],baseline[0])),
                        j_exact=bool(np.array_equal(candidate[1],baseline[1])),
                        balance_exact=bool(np.array_equal(candidate[2],baseline[2])),
                        q_max=float(np.max(abs(candidate[0]-baseline[0]))),
                        native_j_max=float(np.max(abs(candidate[1]-baseline[1]))),
                        j_rel=opt.rel(js*sc,jr*sc),
                        balance_max=float(np.max(abs(candidate[2]-baseline[2]))),
                        mesh_exact=bool(np.array_equal(check[3][:3],candidate[3][:3])),
                        dense_mesh=[int(x) for x in check[3][:3]],
                        static_mesh=[int(x) for x in candidate[3][:3]],
                        instrumented_exact=all(np.array_equal(a,b) for a,b in zip(check[:3],baseline[:3])))
                    if ref is not None:
                        row.update(dense_q_ref=float(np.max(abs(baseline[0]-ref[0]))),
                                   static_q_ref=float(np.max(abs(candidate[0]-ref[0]))),
                                   dense_j_ref=opt.rel(jr*sc,ref[1]*sc),
                                   static_j_ref=opt.rel(js*sc,ref[1]*sc))
                    # Alternate paired serial timings. Include native pilot,
                    # ground convolution, integration and Q/J export.
                    runs={'dense':[],'static':[]}
                    deterministic=True
                    for i in range(args.repeats):
                        pair=[('dense',dense,baseline),('static',static,candidate)]
                        if i%2: pair.reverse()
                        for name,solver,expected in pair:
                            v=solver.evaluate(inputs,tol)
                            runs[name].append(v[4:6])
                            deterministic &= all(np.array_equal(a,b) for a,b in zip(v[:3],expected[:3]))
                    for name,v in runs.items():
                        row[name+'_cpu']=float(np.mean([x[0] for x in v]))
                        row[name+'_wall']=float(np.median([x[1] for x in v]))
                        row[name+'_trials']=v
                    row['repeat_exact']=bool(deterministic)
                    row['speedup']=row['dense_cpu']/max(row['static_cpu'],1e-12)
                except Exception as exc:row['error']=repr(exc)
                rows.append(row)
                opt.save(OUT/('benchmark_'+args.tag+'.json'),rows)
                print(case,label,tol,{k:row.get(k) for k in ('q_max','native_j_max','mesh_exact','dense_cpu','static_cpu','speedup','error')},flush=True)
    print('COMPLETE',len(rows),flush=True)


if __name__=='__main__':main()

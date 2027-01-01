"""Compare dense, runtime-mask and fixed-size sensitivities on ten years."""
from pathlib import Path
import time
import argparse
import json
import numpy as np
from benchmark_static import ROOT, OUT, Solver, prepare, opt


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--no-wait',action='store_true')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    if not args.no_wait:
        log=OUT/'followup_australia.log'
        for _ in range(7200):
            if log.exists() and 'COMPLETE australia' in log.read_text(
                    encoding='utf-8',errors='replace'):
                break
            time.sleep(2)
        else:
            raise SystemExit('Australia campaign has not completed.')
        time.sleep(3)
    prior=ROOT/'results/cart_sparse_experimental'
    solvers={'dense':Solver(opt.NATIVE/'CaRTPlus/cartaplus_ode.dll'),
             'runtime_mask':Solver(prior/'sparse_blocks.dll'),
             'fixed_size':Solver(OUT/'cartplus_static.dll')}
    dest=OUT/'benchmark_three_way.json'
    rows=json.loads(dest.read_text()) if args.resume and dest.exists() else []
    completed={(r['case'],r['tol']) for r in rows}
    fixtures=sorted(opt.fixtures(3652,None),key=lambda x: 'CAMELS_AU' in x[1])
    for model,case,f,z,a,p,floor in fixtures:
        if model!='CaRTplus':
            continue
        f=f.copy()
        f[:,3]=1
        inputs,_=prepare(f,z,a,p,floor)
        for tol in (1e-3,1e-4):
            if (case,tol) in completed:
                continue
            row=dict(case=case,n=len(f),tol=tol)
            try:
                warm={k:s.evaluate(inputs,tol) for k,s in solvers.items()}
                times={k:[] for k in solvers}
                order=list(solvers)
                equal={k:all(np.array_equal(a,b) for a,b in zip(warm[k][:3],warm['dense'][:3])) for k in order}
                for i in range(3):
                    for k in order[i:]+order[:i]:
                        v=solvers[k].evaluate(inputs,tol)
                        times[k].append(v[4:6])
                        equal[k] &= all(np.array_equal(a,b) for a,b in
                                         zip(v[:3],warm['dense'][:3]))
                row['methods']={k:dict(cpu=float(np.mean([v[0] for v in x])),
                                       wall=float(np.median([v[1] for v in x])),
                                       trials=x, exact=bool(equal[k]))
                                for k,x in times.items()}
                row['same_mesh']=bool(np.array_equal(
                    warm['runtime_mask'][3][:3],warm['fixed_size'][3][:3]))
            except Exception as exc:
                row['error']=repr(exc)
            rows.append(row)
            opt.save(OUT/'benchmark_three_way.json',rows)
            print('DONE',json.dumps(row),flush=True)
    print('COMPLETE',len(rows),flush=True)


if __name__=='__main__':
    main()

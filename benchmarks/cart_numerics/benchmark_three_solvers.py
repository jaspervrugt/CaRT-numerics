"""Matched serial work-precision benchmark for three CaRT ODE solvers.

The nominal and short-X4 cases use identical archived daily forcing and
parameters for each solver. Full discharge and Jacobian are evaluated.
No installed libraries, GUI defaults, or existing benchmarks are modified.
"""
import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import optimize_ode_native as opt
from benchmark_carta_cohort import scale

OUT = opt.OUT / 'three_solver_comparison_20261225'
OUT.mkdir(exist_ok=True)
STAGE = OUT.name
METHODS = [(m, t, t) for m in ('rk2', 'analytic_routing')
           for t in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5)]
METHODS += [('dop853', t, a) for t, a in
            ((1e-3, 1e-3), (3e-4, 3e-4), (1e-4, 1e-4),
             (1e-5, 1e-5), (1e-6, 1e-8), (1e-8, 1e-10))]
REFERENCE = ('dop853', 1e-10, 1e-12)


def run_case(args, method, tol, atol, repeat):
    """Measure elapsed and process CPU time after initial DLL warm-up."""
    times, cpus = [], []
    for _ in range(repeat):
        start = time.process_time()
        v = opt.run(*args, STAGE, method, tol, atol, True, 1)
        cpus.append(time.process_time() - start)
        times.append(v[3])
    # Windows CPU clock is coarse. Average extra calls for very short runs.
    while sum(cpus) < .10 and len(cpus) < 20:
        start = time.process_time()
        v = opt.run(*args, STAGE, method, tol, atol, True, 1)
        cpus.append(time.process_time() - start)
        times.append(v[3])
    return v, statistics.mean(cpus), statistics.median(times), len(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--days', type=int, default=365)
    parser.add_argument('--repeats', type=int, default=2)
    cfg = parser.parse_args()
    # Build matching conventional optimized libraries in the result folder.
    for model in opt.MODELS:
        flags = ['CART_REUSE_STAGES', 'CART_UNINIT_CHAIN', 'CART_UNROLL_DOP']
        flags += ['CART_STAGE_MAJOR' if model == 'CaRT'
                  else 'CART_PRECOMPUTE_EXACT']
        opt.build(model, STAGE, flags)
    # The analytical solver explicitly selects its dedicated production DLL.
    ar = [opt.NATIVE/'cart/carta_ode.dll',
          opt.NATIVE/'CaRTPlus/cartaplus_ode.dll']
    provenance = dict(days=cfg.days, repeats=cfg.repeats, refinement=16,
                      reference=REFERENCE, methods=METHODS,
                      python=sys.version, platform=platform.platform(),
                      processor=os.environ.get('PROCESSOR_IDENTIFIER'),
                      analytic_libraries={str(p):opt.sha(p) for p in ar})
    opt.save(OUT/'design.json', provenance)
    rows = []
    for model, case, f, z, a, p, floor in opt.fixtures(cfg.days, None):
        for variant, x4 in [('nominal', float(p[1])), ('short', .082)]:
            pp = p.copy(); pp[1] = x4
            sc = scale(model, pp)
            args = (model, f, z, a, pp, floor)
            common = dict(model=model, case=case, variant=variant,
                          x4=x4, n=len(f), train_n=int(f[:, 3].sum()))
            try:
                # Warm up both libraries before the timed runs.
                for method in ('dop853', 'analytic_routing'):
                    opt.run(model, f[:5], z, a, pp, floor, STAGE,
                            method, 1e-3, 1e-3, True, 1)
                ref, cpu, wall, reps = run_case(args, *REFERENCE, 1)
                qr, jr = ref[:2]; jrn = jr*sc
                print('REFERENCE', common, 'wall', wall, flush=True)
            except Exception as exc:
                rows.append(dict(common, reference_error=repr(exc)))
                opt.save(OUT/'results.json', rows)
                print(rows[-1], flush=True)
                continue
            methods = METHODS.copy()
            np.random.default_rng(sum(map(ord,case+variant))).shuffle(methods)
            for method, tol, atol in methods:
                row = dict(common, method=method, rtol=tol, atol=atol,
                           ref_cpu=cpu, ref_wall=wall)
                try:
                    v, ct, wt, reps = run_case(args, method, tol, atol,
                                               cfg.repeats)
                    q, j, b = v[:3]; jn = j*sc
                    err = np.abs(q-qr)
                    col = np.linalg.norm(jn-jrn,axis=0)
                    cn = np.linalg.norm(jrn,axis=0)
                    active = cn > 1e-8*max(cn.max(),1e-30)
                    row.update(cpu=ct, wall=wt, repeats=reps,
                               q_rel=opt.rel(q,qr), q_max=float(err.max()),
                               j_rel=opt.rel(j,jr), j_norm_rel=opt.rel(jn,jrn),
                               j_col_max=float(max(col[active]/cn[active],
                                                   default=0.)),
                               balance_max=float(np.max(np.abs(b))))
                except Exception as exc:
                    row['error'] = repr(exc)
                rows.append(row)
                opt.save(OUT/'results.json',rows)
                print(model,case,variant,method,tol,
                      {k:row.get(k) for k in ('cpu','wall','q_max',
                                              'j_norm_rel','error')},flush=True)
    print('COMPLETE',len(rows),flush=True)


if __name__ == '__main__':
    main()

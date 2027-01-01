"""Summarize serial three-solver work-precision results by routing regime."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parents[2] / 'results/cart_ode_exact_optimization/three_solver_comparison_20261225'
rows = json.loads((P/'results.json').read_text())
if (P/'tight_cart.json').exists():
    rows += json.loads((P/'tight_cart.json').read_text())
groups = defaultdict(list)
for r in rows:
    if 'error' not in r and 'reference_error' not in r:
        for regime in (r['variant'], 'all'):
            groups[r['model'], regime, r['method'], r['rtol']].append(r)
summary = []
for (model, regime, method, tol), rr in sorted(groups.items()):
    n = len(rr)
    t = sum(r['cpu'] for r in rr)
    wall = sum(r['wall'] for r in rr)
    med = lambda k: float(np.median([r[k] for r in rr]))
    mx = lambda k: max(r[k] for r in rr)
    summary.append(dict(model=model, regime=regime, method=method,
                        rtol=tol, n=n, cpu_sum=t, cpu_mean=t/n,
                        wall_sum=wall, wall_mean=wall/n,
                        q_rel_median=med('q_rel'), q_rel_max=mx('q_rel'),
                        q_max=mx('q_max'), j_rel_median=med('j_rel'),
                        j_rel_max=mx('j_rel'),
                        j_norm_median=med('j_norm_rel'),
                        j_norm_max=mx('j_norm_rel'),
                        j_col_max=mx('j_col_max'),
                        balance_max=mx('balance_max')))
for r in summary:
    base = next((b for b in summary if b['model']==r['model'] and
                 b['regime']==r['regime'] and b['method']=='rk2' and
                 b['rtol']==1e-3 and b['n']==r['n']), None)
    r['speedup_baseline_cpu'] = (base['cpu_sum']/r['cpu_sum'] if base
                                and r['cpu_sum'] else None)
    r['passes_1percent_gate'] = (r['q_max'] < .01 and r['j_norm_max'] < .01)
    r['passes_0p1percent_gate'] = (r['q_max'] < .01 and r['j_norm_max'] < .001)
with (P/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
print('successful',sum('cpu' in r for r in rows),'of',len(rows))
for r in summary:
    if r['regime']=='all':
        print('%-8s %-16s %8.0e %d CPU %8.4f Qmax %9.2e Jmax %9.2e speed %s' %
              (r['model'],r['method'],r['rtol'],r['n'],r['cpu_mean'],
               r['q_max'],r['j_norm_max'],r['speedup_baseline_cpu']))


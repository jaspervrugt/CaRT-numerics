"""Summarize the current CaRT/CaRT+ numerical ensemble without pooling models.

Run with --preview while the job is working. The default requires every
planned basin/vector task to be complete and to have a readable NPZ. Counts
distinguish missing tasks, failed solver calls and unscorable gradients.
No legacy 35-coordinate records are read.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from current_discharge_benchmark import ROOT, OUT
from current_discharge_gradient_report import observations, loss_gradient, compare


def objective(q, y):
    mask = np.isfinite(y) & (y >= 0)
    y = y[mask]
    return float(np.sum((q[mask]-y)**2)/np.sum((y-y.mean())**2))


def stats(values):
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if not len(a):
        return {"n": 0, "median": None, "p95": None, "max": None}
    return dict(n=len(a), median=float(np.median(a)),
                p95=float(np.quantile(a, .95)), max=float(a.max()))


def tex_number(v):
    if v is None:
        return '--'
    if v == 0 or .01 <= abs(v) < 1000:
        return f'{v:.3g}'
    mantissa, exponent = f'{v:.2e}'.split('e')
    return rf'${float(mantissa):g}\times10^{{{int(exponent)}}}$'


def latex_table(result):
    names = [('sequential_joint', 'Sequential'), ('ode_0_1', 'RK2 ($10^{-2}$)'),
             ('ode_1_1', 'RK2 ($10^{-3}$)'), ('ode_2_1', 'RK2 ($10^{-4}$)'),
             ('ode_3_1', 'RK23 ($10^{-3}$)'),
             ('ode_4_1', 'DOP853 ($10^{-6},10^{-8}$)'),
             ('ode_5_1', 'DOP853 ($10^{-8},10^{-10}$)')]
    rows = []
    for model, report in result['models'].items():
        title = r'$\mathrm{CaRT}$' if model == 'CaRT' else r'$\mathrm{CaRT}^{+}$'
        for i, (key, name) in enumerate(names):
            s = report['settings'][key]
            fields = [title if i == 0 else '', name, f'{s["ok"]}/{report["planned"]}',
                      tex_number(s['q_max_mm']['p95']), tex_number(s['J_relative']['p95']),
                      tex_number(s['gradient_relative']['p95']), tex_number(s['gradient_angle']['p95']),
                      str(s['gradient_angle']['n'])]
            rows.append(' & '.join(fields) + r' \\')
        rows.append(r'\midrule')
    rows.pop()
    return (r'\begin{table}[!htbp]'+'\n'+r'\centering\small'+'\n'+
            r'\caption{Current-model daily work--precision experiment: 95th percentiles over non-baseline basin--vector pairs with successful reference comparisons. Sequential differences are formulation differences, not integration errors. The last column gives the number of scored gradient-angle comparisons. Equal tolerances apply to RK2/RK23; ordered pairs give relative and absolute DOP853 tolerances.}'+'\n'+
            r'\label{tab:current_ensemble_work_precision}'+'\n'+
            r'\resizebox{\linewidth}{!}{\begin{tabular}{llrrrrrr}'+'\n'+r'\toprule'+'\n'+
            r'Model & Method & Success & $\Delta q$ (mm) & $\Delta J$ & $\Delta g$ & $\phi$ ($^\circ$) & $n_\phi$ \\'+'\n'+r'\midrule'+'\n'+
            '\n'.join(rows)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}}'+'\n'+r'\end{table}'+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    folder = OUT / f'n{args.samples:03d}'
    manifest = json.loads((folder / 'manifest.json').read_text())
    for path, digest in manifest['hashes'].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Native library differs from experiment manifest: {path}')
    obs = observations()
    models = ('CaRT', 'CaRTplus')
    labels = ('sequential_joint', 'sequential_q', 'reference',
              *(f'ode_{i}_{j}' for i in range(len(manifest['settings'])) for j in (0, 1)))
    result = dict(samples=args.samples, preview=args.preview, models={})
    for model in models:
        tasks = []
        missing, incomplete, unusable = [], [], []
        for case in manifest['inputs']:
            stem = case['stem']
            for idx in range(args.samples):  # baselines reported separately
                name = f'{model}_{stem}_{idx:03d}'
                path = folder / (name + '.json')
                if not path.exists():
                    missing.append(name)
                    continue
                try:
                    rec = json.loads(path.read_text())
                    if not rec.get('complete') or not path.with_suffix('.npz').exists():
                        incomplete.append(name)
                        continue
                    with np.load(path.with_suffix('.npz')) as archive:
                        rows = {r['label']: dict(r) for r in rec['rows']}
                        if 'reference_J' in archive:
                            lr, gr, _ = loss_gradient(archive['reference_q'], archive['reference_J'], obs[stem])
                            for label, row in rows.items():
                                if label + '_J' not in archive:
                                    continue
                                loss, g, _ = loss_gradient(archive[label+'_q'], archive[label+'_J'], obs[stem])
                                err, ang = compare(g, gr)
                                row.update(gradient_relative=err, gradient_angle=ang,
                                           loss_discrepancy=float(abs(loss-lr)))
                        # The same model coefficients may produce different
                        # forward values when tangents are requested, because
                        # an adaptive controller also monitors sensitivities.
                        for k in range(len(manifest['settings'])):
                            key0, key1 = f'ode_{k}_0_q', f'ode_{k}_1_q'
                            if key0 in archive and key1 in archive:
                                q0, q1 = archive[key0], archive[key1]
                                rows[f'ode_{k}_1'].update(
                                    paired_workload_q_max=float(np.abs(q1-q0).max()),
                                    paired_workload_loss_abs=abs(objective(q1,obs[stem])-objective(q0,obs[stem])))
                    tasks.append(rows)
                except (OSError, ValueError, KeyError) as exc:
                    unusable.append(dict(task=name, error=str(exc)))
        planned = args.samples * len(manifest['inputs'])
        summary = dict(planned=planned, complete=len(tasks), missing=missing,
                       incomplete=incomplete, unusable=unusable, settings={})
        if not args.preview and len(tasks) != planned:
            raise RuntimeError(f'{model}: only {len(tasks)}/{planned} complete readable tasks')
        for label in labels:
            attempted = [t[label] for t in tasks if label in t]
            ok = [r for r in attempted if r['status'] == 'ok']
            one = dict(attempted=len(attempted), ok=len(ok),
                       failed=len(attempted)-len(ok), missing_call=len(tasks)-len(attempted))
            for key in ('q_max_mm', 'q_rmse_mm', 'J_relative', 'gradient_relative',
                        'gradient_angle', 'loss_discrepancy', 'wall_seconds', 'cpu_seconds',
                        'paired_workload_q_max', 'paired_workload_loss_abs'):
                one[key] = stats([r.get(key) for r in ok])
            summary['settings'][label] = one
        # Compare successive RK2 tolerances on the identical successful
        # subset, so changes in error are not caused by different failures.
        summary['paired_rk2'] = {}
        for key in ('q_max_mm', 'J_relative', 'gradient_relative', 'gradient_angle'):
            pairs = [(t['ode_1_1'].get(key), t['ode_2_1'].get(key)) for t in tasks
                     if all(t.get(l, {}).get('status') == 'ok' for l in ('ode_1_1', 'ode_2_1'))]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None
                     and np.isfinite(a) and np.isfinite(b)]
            summary['paired_rk2'][key] = dict(n=len(pairs),
                loose=stats([p[0] for p in pairs]), tight=stats([p[1] for p in pairs]),
                fraction_improved=(float(np.mean([b < a for a, b in pairs])) if pairs else None))
        result['models'][model] = summary
    name = 'ensemble_statistics_preview.json' if args.preview else 'ensemble_statistics.json'
    (folder / name).write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    if not args.preview:
        (folder / 'current_ensemble_work_precision.tex').write_text(latex_table(result), encoding='utf-8')
    for model, report in result['models'].items():
        print(f'{model}: {report["complete"]}/{report["planned"]} non-baseline tasks')
        for label in ('sequential_joint', 'ode_1_1', 'ode_2_1', 'ode_5_1'):
            s = report['settings'][label]
            print(label, 'ok', s['ok'], 'J p95', s['J_relative']['p95'],
                  'gradient angle p95', s['gradient_angle']['p95'])


if __name__ == '__main__':
    main()

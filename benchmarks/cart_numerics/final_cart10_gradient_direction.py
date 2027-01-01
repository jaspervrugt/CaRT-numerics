"""Evaluate projected NSE directions for the ten-parameter CaRT model.

Use the saved paired Q and normalized-coordinate Jacobians of the same
300 case designs. Verify forcing against the observation reader. Repeat
finite-step confirmation with a tightly integrated coupled loss. The
second year of the archived forcing is the scored interval.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from current_discharge_benchmark import ROOT, INPUT, physical, solve
from current_discharge_gradient_report import observations, loss_gradient, compare
from current_gradient_direction_experiment import objective, projected_direction

ARCHIVE = ROOT.parent / 'SITEhydrology/results/cart10_numerical_revisit_20261220/n100'
OUT = ROOT / 'results/cart_final_default_20261225/numerical/cart10_gradient_direction.json'


def main():
    """Record all 300 directions and 18 selected finite-step comparisons."""
    manifest = json.loads((ARCHIVE / 'manifest.json').read_text())
    cfg = manifest['config']
    assert len(cfg['lower']) == len(cfg['upper']) == 10
    yy = observations()
    rows, selected, groups = [], [], []
    for case in manifest['cases']:
        stem = case['stem']
        ys = yy[stem]
        forcing = INPUT / (stem + '.npz')
        with np.load(forcing) as data:
            assert hashlib.sha256(data['f'].tobytes()).hexdigest() == case['input_sha256']
        group = []
        for idx in range(100):
            path = ARCHIVE / f'CaRT_{stem}_{idx:03d}.json'
            meta = json.loads(path.read_text())
            assert meta['complete'] and meta['case'] == case
            x = np.asarray(meta['coordinates'])
            assert np.array_equal(x, manifest['points'][idx + 1])
            with np.load(path.with_suffix('.npz')) as file:
                js, jo = file['sequential_joint_J'], file['reference_J']
                assert js.shape == jo.shape == (len(ys), 10)
                _, gs, n = loss_gradient(file['sequential_joint_q'], js, ys)
                _, go, _ = loss_gradient(file['reference_q'], jo, ys)
            _, angle = compare(gs, go)
            step = projected_direction(x, gs, 1e-3)
            assert angle is not None and step is not None
            record = dict(basin=stem, index=idx, observations=n,
                          angle_deg=angle, predicted=float(go @ step),
                          projected_step_norm=float(np.linalg.norm(step)))
            rows.append(record)
            group.append((record, x, gs, go))
        group.sort(key=lambda t: t[0]['angle_deg'])
        angles = [r[0]['angle_deg'] for r in group]
        groups.append(dict(basin=stem, n=len(group), median=float(np.median(angles)),
                           p95=float(np.quantile(angles, .95)),
                           obtuse=sum(a > 90 for a in angles),
                           projected_ascent=sum(r[0]['predicted'] > 0 for r in group)))
        with np.load(forcing) as file:
            f, z, a = (file[k] for k in ('f', 'z', 'a'))

        def coupled_loss(coord):
            """Score the tight coupled model at the selected coordinates."""
            q, _, _, _ = solve('CaRT', f, z, a, physical(cfg, coord),
                               case['floor'], 'O', False)
            return objective(q[365:], ys)

        for label, item in zip(('minimum', 'median', 'maximum'),
                               (group[0], group[len(group)//2], group[-1])):
            record, x, gs, go = item
            base = coupled_loss(x)
            for h in (1e-4, 1e-3):
                step = projected_direction(x, gs, h)
                predicted = float(go @ step)
                observed = coupled_loss(x + step) - base
                selected.append(dict(basin=stem, index=record['index'],
                                     selection=label, h=h, predicted=predicted,
                                     observed=observed,
                                     sign_agrees=bool(np.sign(predicted) == np.sign(observed))))
    assert len(rows) == 300 and len(selected) == 18
    report = dict(archive=str(ARCHIVE), reference=manifest['reference'],
                  parameter_count=10, usable=len(rows), groups=groups,
                  projected_ascent=sum(r['predicted'] > 0 for r in rows),
                  finite_steps=selected, rows=rows)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    tmp = OUT.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.replace(OUT)
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()


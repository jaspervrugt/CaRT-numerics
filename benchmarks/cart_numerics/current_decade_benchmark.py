"""Repeat the six archived decade-long basin benchmarks with current kernels.

Native initialization, 2001--2010 forcing, 365-day spin-up, baseline parameter
vectors and m=16. Tight joint DOP853 is the same-equation reference; sequential
discrepancies are formulation differences. Results are checkpointed per call.
Run one process, not in the ensemble's worker pool, to limit CPU contention.
"""
import argparse
import hashlib
import json
from time import perf_counter, process_time

import numpy as np

from current_discharge_benchmark import ROOT, OUT, design, solve, norm_error, physical, derivative
from current_discharge_gradient_report import loss_gradient, compare
from regional_data import read_region
from cartplus_basin_inputs import prepare_cartplus_bands


CASES = [('CAMELS_US', '01022500'), ('CAMELS_US', '01031500'),
         ('CAMELS_GB', '10002'), ('CAMELS_GB', '10003'),
         ('CAMELS_AU', '912101A'), ('CAMELS_AU', '912105A')]
SETTINGS = [('sequential', 'S', ('dop853', 1e-10, 1e-12)),
            ('reference', 'O', ('dop853', 1e-10, 1e-12)),
            ('rk2_1e-3', 'O', ('rk2', 1e-3, 1e-3)),
            ('rk2_1e-4', 'O', ('rk2', 1e-4, 1e-4)),
            ('dop853_1e-8', 'O', ('dop853', 1e-8, 1e-10))]


def load_forcing(region, gauge):
    conf = dict(region=region, model=31, resolution=1,
                data_root=str(ROOT.parent/'Data'/region),
                sage_root=str(ROOT/'Python/resources/sage'))
    data = read_region(conf['data_root'], gauge, region=region, sage_root=conf['sage_root'],
                       spinup=0, train_start='2001-01-01', train_end='2008-12-31',
                       eval_start='2009-01-01', eval_end='2010-12-31')
    prepare_cartplus_bands(conf, gauge, data)
    f = np.column_stack((data['forcing'][:, [0, 2, 1]], np.zeros(len(data['forcing']))))
    if len(f) != 3652:
        raise ValueError(f'Unexpected length for {region} {gauge}: {len(f)}')
    f[:365, 3] = 1.
    bands = data['cartplus_elevation_bands']
    return f, bands['elevation_m'], bands['area_fraction'], data['cartplus_infiltration_floor'], np.asarray(data['observed'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--basin', nargs=2, metavar=('REGION', 'GAUGE'))
    p.add_argument('--model', choices=['CaRT', 'CaRTplus'])
    args = p.parse_args()
    folder = OUT/'decade_baseline'
    folder.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((OUT/'n100/manifest.json').read_text())
    for path, digest in manifest['hashes'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Native library has changed: {path}')
    for region, gauge in [tuple(args.basin)] if args.basin else CASES:
        f, z, a, floor, y = load_forcing(region, gauge)
        for model in [args.model] if args.model else ('CaRT', 'CaRTplus'):
            path = folder/f'{model}_{region}_{gauge}.json'
            cfg, x = design(model, 0)
            theta = physical(cfg, x[0]); chain = derivative(cfg, theta)
            record = dict(model=model, region=region, gauge=gauge, intervals=len(f), spinup=365,
                          initialization='native', refinement=16, parameters=theta.tolist(),
                          hashes=manifest['hashes'], rows={}, complete=False)
            if path.exists():
                previous = json.loads(path.read_text())
                if any(previous[k] != record[k] for k in ('hashes', 'parameters', 'spinup', 'intervals')):
                    raise RuntimeError(f'Checkpoint incompatible: {path}')
                record = previous
            arrays_path = path.with_suffix('.npz')
            arrays = {}
            if arrays_path.exists():
                with np.load(arrays_path) as saved:
                    arrays = {k: saved[k] for k in saved.files}
            def save():
                # The synchronized Windows workspace can forbid replace/rename
                # even though direct writes are permitted. Save arrays first.
                np.savez_compressed(arrays_path, **arrays)
                path.write_text(json.dumps(record, indent=2, allow_nan=False))
            for label, form, setting in SETTINGS:
                for joint in (False, True):
                    key = f'{label}_{int(joint)}'
                    if key in record['rows']:
                        continue
                    row = dict(formulation=form, setting=setting, joint=joint)
                    start, cpu = perf_counter(), process_time()
                    try:
                        q, j, b, _ = solve(model, f, z, a, theta, floor, form, joint, setting)
                        if not np.isfinite(q).all() or (j is not None and not np.isfinite(j).all()):
                            raise ValueError('Nonfinite numerical result')
                        if b is not None: row['balance_max_mm'] = float(np.max(np.abs(b)))
                        arrays[key+'_q'] = q[365:]
                        if j is not None: arrays[key+'_J'] = j[365:]*chain
                        row['status'] = 'ok'
                    except Exception as exc:
                        row.update(status='failed', error=repr(exc))
                    row.update(wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu)
                    record['rows'][key] = row
                    save()
                    print(model, region, gauge, key, row['status'], round(row['wall_seconds'], 3), flush=True)
            if 'reference_1_J' in arrays:
                qr, jr = arrays['reference_1_q'], arrays['reference_1_J']
                lr, gr, _ = loss_gradient(qr, jr, y[365:])
                for key, row in record['rows'].items():
                    if key+'_q' not in arrays: continue
                    q = arrays[key+'_q']
                    row.update(q_max_mm=float(np.abs(q-qr).max()), q_relative=norm_error(q, qr))
                    if key+'_J' in arrays:
                        j = arrays[key+'_J']; loss, g, n = loss_gradient(q, j, y[365:])
                        err, angle = compare(g, gr)
                        row.update(J_relative=norm_error(j, jr), gradient_relative=err,
                                   gradient_angle=angle, loss=float(loss), reference_loss=float(lr), observations=n)
            record['complete'] = True
            save()


if __name__ == '__main__':
    main()

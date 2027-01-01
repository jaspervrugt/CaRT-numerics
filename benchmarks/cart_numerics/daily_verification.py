"""Checkpointed daily q/q+J verification on a normalized parameter ensemble."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter, process_time, sleep

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
from scipy.stats import qmc

from continuous_cart import SAGE, ROOT, P as CART_BASE
from coupled_runtime import cases, P as PLUS_BASE
from cart_ode_cpu import simulate as cart_ode
from cart_python import simulate as cart_sequential
from cartplus_continuous_cpu import simulate as plus_ode, CALIBRATED_COLUMNS
from cartplus_cpu import simulate as plus_sequential
from cartplus_inputs import PARAMETER_MAP
from continuous_cartplus import SPEC

sys.path.insert(0, str(SAGE / 'Python/gui_python'))
from cartplus_basin_inputs import catalogue

OUT = SAGE / 'results/numerical_verification_daily_20261119'
MODELS = ('CaRT', 'CaRTplus')
SETTINGS = [('rk2', 1e-2, 1e-2), ('rk2', 1e-3, 1e-3),
            ('rk2', 1e-4, 1e-4), ('rk23', 1e-3, 1e-3),
            ('dop853', 1e-6, 1e-8)]


def save(path, value):
    content = json.dumps(value, indent=2, allow_nan=False)
    for attempt in range(20):
        try:
            path.write_text(content, encoding='utf-8')
            return
        except PermissionError:
            if attempt == 19:
                raise
            sleep(.1)


def designs(n):
    result = {}
    for model, number in zip(MODELS, (19, 18)):
        bounds = catalogue()[str(number)]['parameters']
        lo = np.array([p['lower'] for p in bounds])
        hi = np.array([p['upper'] for p in bounds])
        unit = qmc.LatinHypercube(len(lo), seed=20261119 + number).random(n)
        if model == 'CaRT':
            base = CART_BASE
        else:
            base = np.array([v[2] for g in ('static', 'law') for v in SPEC[g].values()])
        result[model] = dict(lower=lo.tolist(), upper=hi.tolist(),
                             unit=unit.tolist(), baseline=base.tolist(), bounds=bounds)
    return result


def prepare(n):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'manifest.json'
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest['sample_size'] != n:
            raise ValueError('Existing ensemble has a different sample size')
        return manifest
    selected = []
    for case in cases(all_decades=True):
        if case['window'] != '10-year':
            continue
        region = case['name'].split()[0]
        if any(c['region'] == region for c in selected):
            continue
        f = case['f'][:730].copy()
        f[:, 3] = 0
        f[:365, 3] = 1
        stem = case['name'].replace(' ', '_')
        np.savez_compressed(OUT / (stem + '.npz'), f=f, z=case['z'], a=case['a'])
        selected.append(dict(stem=stem, name=case['name'], region=region,
                             floor=case['infiltration_floor'], intervals=len(f),
                             input_sha256=hashlib.sha256(f.tobytes()).hexdigest()))
        if len(selected) == 3:
            break
    native = SAGE / 'Native/models'
    files = [native / 'cart/cart_daily_v2.dll', native / 'cart/cart_continuous_cpu_v2.dll',
             native / 'CaRTPlus/cartplus_uniform_f986af2_35.dll',
             native / 'CaRTPlus/cartplus_cpu_calibrated.dll',
             native / 'CaRTPlus/cartplus_continuous_cpu_35_v3.dll']
    manifest = dict(sample_size=n, seed=20261119, cases=selected, designs=designs(n),
                    spinup_days=365, scoring_days=365, refinement=16,
                    sequential_revision='f986af265633a7a980836c2e0f2124077d632420',
                    initialization='native defaults within each formulation; no cross-formulation error reference',
                    jacobian='derivative with respect to normalized calibration coordinates; sequential fixed spin-up',
                    machine=platform.platform(), processor=platform.processor(),
                    libraries={str(p.relative_to(native)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in files})
    save(path, manifest)
    return manifest


def physical(model, calibration):
    if model == 'CaRT':
        return calibration
    names = [k for g in ('static', 'law') for k in SPEC[g]]
    values = dict(zip(names, calibration))
    groups = values, values, SPEC['shared']
    return np.array([groups[g][name] if mult is None else mult * np.exp(groups[g][name])
                     for g, name, mult in PARAMETER_MAP])


def solve(model, formulation, f, z, a, calibration, floor, jacobian,
          solver='rk2', rtol=1e-3, atol=1e-3, refinement=16, coordinates='calibration'):
    p = physical(model, calibration)
    if formulation == 'ODE':
        options = dict(jacobian=jacobian, solver=solver, rtol=rtol, atol=atol,
                       refinement=refinement, return_diagnostics=True)
        if model == 'CaRT':
            return cart_ode(f, z, a, p, **options)
        q, j, diag = plus_ode(f, z, a, p, calibrated_only=True,
                              sensitivity_coordinates=coordinates,
                              infiltration_floor=floor, **options)
        if j is not None and coordinates == 'physical':
            j = j * np.array([1 if PARAMETER_MAP[k][2] is None else p[k]
                              for k in CALIBRATED_COLUMNS])
    elif model == 'CaRT':
        q, j = cart_sequential(f, z, a, p, jacobian=jacobian, mcode=4,
                               uniform_input=formulation == 'uniform')
        return q, j, {}
    else:
        dll = 'cartplus_uniform_f986af2_35.dll' if formulation == 'uniform' else 'cartplus_cpu_calibrated.dll'
        q, j = plus_sequential(SAGE / 'Native/models/CaRTPlus' / dll, f, z, a, p,
                               jacobian=jacobian, calibrated_only=True,
                               infiltration_floor=floor)
        q = q[:, 0]
        diag = {}
        if j is not None:
            j = j * np.array([1 if PARAMETER_MAP[k][2] is None else p[k]
                              for k in CALIBRATED_COLUMNS])
    if j is not None:
        names = [name for g, name, _ in PARAMETER_MAP if g != 2]
        order = [names.index(k) for g in ('static', 'law') for k in SPEC[g]]
        j = j[:, order]
    return q, j, diag


def relative(actual, reference):
    return float(np.linalg.norm(actual-reference) / max(np.linalg.norm(reference), 1e-30))


def run_case(model, stem, index):
    manifest = json.loads((OUT / 'manifest.json').read_text())
    case = next(c for c in manifest['cases'] if c['stem'] == stem)
    design = manifest['designs'][model]
    lo, hi = np.array(design['lower']), np.array(design['upper'])
    calibration = np.array(design['baseline']) if index < 0 else lo + np.array(design['unit'][index])*(hi-lo)
    with np.load(OUT / (stem + '.npz')) as data:
        f, z, a = (data[k] for k in ('f', 'z', 'a'))
    path = OUT / f'{model}_{stem}_{index:03d}.json'
    rows = []
    reference = None
    score = slice(365, None)
    def evaluate(formulation, jac, solver='', rtol=0., atol=0.):
        nonlocal reference
        row = dict(model=model, basin=case['name'], index=index,
                   formulation=formulation, mode='qJ' if jac else 'q',
                   solver=solver, rtol=rtol, atol=atol)
        start, cpu_start = perf_counter(), process_time()
        try:
            q, j, diag = solve(model, formulation, f, z, a, calibration, case['floor'], jac,
                               solver=solver or 'rk2', rtol=rtol or 1e-3, atol=atol or 1e-3)
            elapsed, cpu_elapsed = perf_counter()-start, process_time()-cpu_start
            if not np.isfinite(q).all() or (j is not None and not np.isfinite(j).all()):
                raise FloatingPointError('Nonfinite discharge or Jacobian')
            row.update(wall_seconds=elapsed, cpu_seconds=cpu_elapsed,
                       status='ok', minimum_q=float(q.min()), volume_mm=float(q[score].sum()))
            q = q[score]
            if j is not None:
                j = j[score] * (hi-lo)
            if diag:
                row['balance_max_mm'] = float(np.max(np.abs(diag['balance_residual_mm'])))
            if reference is not None and formulation == 'ODE':
                qr, jr = reference
                row.update(q_relative_l2=relative(q, qr), q_max_mm=float(np.max(np.abs(q-qr))),
                           q_rmse_mm=float(np.sqrt(np.mean((q-qr)**2))),
                           volume_error_mm=float((q-qr).sum()))
                if j is not None:
                    column_norm = np.linalg.norm(jr, axis=0)
                    active = column_norm > max(column_norm.max()*1e-8, 1e-10)
                    row.update(j_relative_l2=relative(j, jr),
                               j_max_abs=float(np.max(np.abs(j-jr))),
                               j_worst_active_column=float(np.max(
                                   np.linalg.norm(j-jr, axis=0)[active]/column_norm[active])))
            rows.append(row)
            return q, j
        except Exception as exc:
            row.update(status=type(exc).__name__ + ': ' + str(exc),
                       wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu_start)
            rows.append(row)
            return None
    # Warm native entry points separately from all reported measurements.
    for formulation in ('uniform', 'ODE'):
        try:
            solve(model, formulation, f[:2], z, a, calibration, case['floor'], True)
        except Exception:
            pass
    for formulation in ('legacy', 'uniform'):
        q = evaluate(formulation, False)
        qj = evaluate(formulation, True)
        if q is not None and qj is not None:
            rows[-1]['q_only_qJ_max_mm'] = float(np.max(np.abs(q[0]-qj[0])))
    save(path, dict(rows=rows, complete=False))
    reference = evaluate('ODE', True, 'dop853', 1e-10, 1e-12)
    if reference is not None:
        if model == 'CaRTplus':
            np.savez_compressed(OUT / f'reference_{model}_{stem}_{index:03d}.npz',
                                q=reference[0], normalized_jacobian=reference[1])
        check = evaluate('ODE', True, 'dop853', 1e-8, 1e-10)
        save(path, dict(rows=rows, complete=False))
        for solver, rtol, atol in SETTINGS:
            outputs = []
            for jac in (False, True):
                outputs.append(evaluate('ODE', jac, solver, rtol, atol))
            if all(o is not None for o in outputs):
                rows[-1]['q_only_qJ_max_mm'] = float(np.max(np.abs(outputs[0][0]-outputs[1][0])))
    save(path, dict(rows=rows, complete=True,
                    reference_available=reference is not None))


def launch(job):
    model, stem, index = job
    path = OUT / f'{model}_{stem}_{index:03d}.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get('complete') and not any(
                row['status'].startswith('PermissionError') for row in previous.get('rows', [])):
            return 'cached'
    command = [sys.executable, str(Path(__file__).resolve()), '--case', model, stem, str(index)]
    log = OUT / f'{model}_{stem}_{index:03d}.log'
    try:
        with log.open('w') as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=180)
        if result.returncode:
            return 'process_failure'
        return 'complete'
    except subprocess.TimeoutExpired:
        old = json.loads(path.read_text()) if path.exists() else dict(rows=[])
        old.update(complete=True, timed_out=True, timeout_seconds=180)
        save(path, old)
        return 'timeout'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=100)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--case', nargs=3)
    args = parser.parse_args()
    if args.case:
        run_case(args.case[0], args.case[1], int(args.case[2]))
        return
    manifest = prepare(args.n)
    jobs = [(model, case['stem'], index) for index in [-1, *range(args.n)]
            for case in manifest['cases'] for model in MODELS]
    if args.limit:
        jobs = jobs[:args.limit]
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(launch, job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            status = future.result()
            save(OUT / 'progress.json', dict(completed=done, total=len(jobs),
                                           last_job=futures[future], last_status=status))
            print(done, '/', len(jobs), futures[future], status, flush=True)


if __name__ == '__main__':
    main()

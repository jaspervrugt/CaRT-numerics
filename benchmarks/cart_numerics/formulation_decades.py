"""Compare paired native daily and coupled formulations over a shared decade."""

import argparse
import ctypes
import json
from pathlib import Path
import sys

from coupled_runtime import CALIBRATED_COLUMNS, P as PLUS, ROOT, SAGE, cpp_simulate
from continuous_cartplus import SPEC
from continuous_cart import P as CART
from cart_ode_cpu import simulate as cart_ode
from cart_python import simulate as cart_daily
from cartplus_cpu import _entrypoint, _jacobian_entrypoint
from cartplus_inputs import PARAMETER_MAP
import numpy as np
from scipy.stats import qmc

sys.path[:0] = [str(SAGE / "Python" / part) for part in ("gui_python", "python")]
from cartplus_basin_inputs import prepare_cartplus_bands
from regional_data import catalogue, read_region

START = np.datetime64("2001-01-01")
SCORE = np.datetime64("2002-01-01")
END = np.datetime64("2011-01-01")
DATES = np.arange(START, END, dtype="datetime64[D]")
SPINUP = DATES < SCORE
REFINEMENT = 16
SELECTION_SEED = 20261112
REGIONS = ("CAMELS_AU", "CAMELS_GB", "CAMELS_US")
PLUS_DLL = SAGE / "Native/models/CaRTPlus/cartplus_cpu.dll"


def sample_basins():
    random = np.random.default_rng(SELECTION_SEED)
    for region in REGIONS:
        root = ROOT / "Data" / region
        sage_root = SAGE / "Python/resources/sage"
        candidates = sorted({str(row[0]) for row in catalogue(root, region, sage_root)})
        selected = []
        rejected = []
        for gauge in random.permutation(candidates).tolist():
            try:
                data = read_region(
                    root, gauge, region=region, sage_root=sage_root, spinup=0,
                    train_start=str(START), train_end="2001-12-31",
                    eval_start=str(SCORE), eval_end="2010-12-31", meteo_only=True,
                )
                forcing = np.asarray(data["forcing"])
                if not np.array_equal(np.asarray(data["dates"], dtype="datetime64[D]"), DATES):
                    raise ValueError("Incomplete daily date coverage")
                if forcing.shape != (len(DATES), 3) or not np.isfinite(forcing).all():
                    raise ValueError("Incomplete meteorological forcing")
                prepare_cartplus_bands(
                    dict(data_root=str(root), sage_root=str(sage_root), region=region, model=18),
                    gauge, data,
                )
                bands = data["cartplus_elevation_bands"]
                f = np.ascontiguousarray(np.column_stack((forcing[:, [0, 2, 1]], SPINUP)))
                z, a = (np.ascontiguousarray(bands[k], dtype=float)
                        for k in ("elevation_m", "area_fraction"))
                if z.shape != (5,) or a.shape != (5,) or not np.isfinite([z, a]).all():
                    raise ValueError("Invalid elevation bands")
                if np.any(a < 0) or not np.isclose(a.sum(), 1):
                    raise ValueError("Invalid band area fractions")
            except (ValueError, FileNotFoundError) as exc:
                rejected.append((gauge, str(exc)))
                continue
            selected.append((gauge, f, z, a, data["cartplus_infiltration_floor"]))
            if len(selected) == 4:
                break
        if len(selected) != 4:
            raise RuntimeError(f"{region}: found only {len(selected)} eligible basins: {rejected[:10]}")
        language_gauge = selected[int(random.integers(len(selected)))][0]
        for gauge, f, z, a, floor in selected:
            yield region, gauge, f, z, a, floor, gauge == language_gauge, rejected


def pair(model, f, z, a, parameters, floor):
    f, z, a = (np.ascontiguousarray(value, dtype=float) for value in (f, z, a))
    p = np.ascontiguousarray(parameters, dtype=float)
    if model == "CaRT":
        stores = np.array([.7*np.exp(p[0]), .5*np.exp(p[2]), 10.])
        initial = np.zeros(8 + 3*REFINEMENT)
        initial[5:8] = stores
        q, j = cart_daily(f, z, a, p, initial=stores, mcode=4, jacobian=True)
        options = {}
        solve = cart_ode
    else:
        initial = np.zeros(14 + 3*REFINEMENT)
        initial[[5, 6, 7, 8, 9, 12, 13]] = [.5*p[6], .7*p[8], .3*p[14], .3*p[25],
                                              .5*p[16], 10., .5*p[34]]
        initial[10] = max(f[SPINUP, 0].mean(), .1)
        initial[11] = np.mean(1/(1 + np.exp(-(f[SPINUP, 1]-p[22])/p[23])))
        stores = (ctypes.c_double*7)(*initial[[5, 6, 7, 8, 9, 12, 13]])
        forward = _entrypoint(str(PLUS_DLL), bool(floor))
        tangent = _jacobian_entrypoint(str(PLUS_DLL), bool(floor))
        extra = (floor,) if floor else ()
        out = np.empty_like(f)
        j_full = np.empty((len(f), len(p)))
        if forward(len(f), f, z, a, p, out, stores, None, *extra):
            raise RuntimeError("CaRT+ daily forward failed")
        if tangent(len(f), f, z, a, p, j_full, stores, *extra):
            raise RuntimeError("CaRT+ daily Jacobian failed")
        q = out[:, 0]
        columns = np.asarray(CALIBRATED_COLUMNS)
        scale = np.array([value if multiplier is not None else 1.
                          for value, (_, _, multiplier) in zip(p, PARAMETER_MAP)])
        j = j_full[:, columns] * scale[columns]
        options = dict(infiltration_floor=floor, calibrated_only=True,
                       sensitivity_coordinates="calibration")
        solve = cpp_simulate
    qo, jo, diag = solve(
        f, z, a, p, initial=initial, refinement=REFINEMENT, jacobian=True,
        solver="dop853", rtol=2e-11, atol=2e-13, return_diagnostics=True, **options,
    )
    if not all(np.isfinite(value).all() for value in (q, j, qo, jo)):
        raise RuntimeError("Nonfinite discharge or Jacobian")
    if q.shape != qo.shape or j.shape != jo.shape:
        raise RuntimeError("Mismatched discharge or Jacobian shapes")
    if np.max(np.abs(diag["balance_residual_mm"])) > 1e-7:
        raise RuntimeError("Coupled water balance check failed")
    return q, j, qo, jo, initial


def cart_parameter_design():
    """Sample the central half of the published CaRT calibration bounds."""
    lo = np.array([np.log(25), .5, np.log(5), np.log(3), -20, -np.log(30),
                   -2.5, np.log(.5), .5, np.log(3), np.log(1e-4)])
    hi = np.array([np.log(1600), 6, np.log(1000), np.log(1460), 0, np.log(30),
                   2.5, np.log(10), 1.5, np.log(9), 0])
    unit = qmc.LatinHypercube(d=len(lo), seed=SELECTION_SEED+1).random(16)
    return lo + (.25 + .5*unit)*(hi-lo)


def run_cart_ensemble(output):
    manifest = json.loads((output/"manifest.json").read_text())
    vectors = cart_parameter_design()
    np.save(output/"cart_parameter_design.npy", vectors)
    for case in manifest:
        stem = f"{case['region']}_{case['gauge']}"
        with np.load(output/f"{stem}_inputs.npz") as source:
            f, z, a = (source[key] for key in ("f", "z", "a"))
        for k, vector in enumerate(vectors):
            target = output/f"{stem}_CaRT_ensemble_{k:02d}.npz"
            if target.exists():
                continue
            q, j, qo, jo, initial = pair("CaRT", f, z, a, vector, case["floor"])
            temporary = target.with_suffix(".staged.npz")
            np.savez_compressed(temporary, q=q, j=j, qo=qo, jo=jo, initial=initial,
                                parameters=vector)
            temporary.replace(target)
            print(stem, "ensemble", k, flush=True)


def run_plus_baseline(output):
    """Reuse the CaRT basin draw and forcing files for CaRT+."""
    for case in json.loads((output/"manifest.json").read_text()):
        stem = f"{case['region']}_{case['gauge']}"
        with np.load(output/f"{stem}_inputs.npz") as source:
            f, z, a = (source[key] for key in ("f", "z", "a"))
        q, j, qo, jo, initial = pair("CaRT+", f, z, a, PLUS, case["floor"])
        np.savez_compressed(output/f"{stem}_CaRT+.npz", q=q, j=j, qo=qo,
                            jo=jo, initial=initial, parameters=PLUS)
        print(stem, "CaRT+", np.sqrt(np.mean((qo[~SPINUP]-q[~SPINUP])**2)), flush=True)


def run_plus_ensemble(output, shard, shards):
    groups = SPEC["static"], SPEC["law"], SPEC["shared"]
    columns = np.asarray(CALIBRATED_COLUMNS)
    unit = qmc.LatinHypercube(d=len(columns), seed=SELECTION_SEED+2).random(16)
    vectors = np.tile(PLUS, (len(unit), 1))
    for coordinate, k in enumerate(columns):
        group, key, multiplier = PARAMETER_MAP[k]
        lo, hi, _ = groups[group][key]
        values = lo + (.25 + .5*unit[:,coordinate])*(hi-lo)
        vectors[:,k] = values if multiplier is None else multiplier*np.exp(values)
    if shard == 0:
        np.save(output/"cartplus_parameter_design.npy", vectors)
    for case in json.loads((output/"manifest.json").read_text())[shard::shards]:
        stem = f"{case['region']}_{case['gauge']}"
        with np.load(output/f"{stem}_inputs.npz") as source:
            f, z, a = (source[key] for key in ("f", "z", "a"))
        for k, vector in enumerate(vectors):
            target = output/f"{stem}_CaRT+_ensemble_{k:02d}.npz"
            if target.exists():
                continue
            q, j, qo, jo, initial = pair("CaRT+", f, z, a, vector, case["floor"])
            temporary = target.with_suffix(".staged.npz")
            np.savez_compressed(temporary, q=q, j=j, qo=qo, jo=jo,
                                initial=initial, parameters=vector)
            temporary.replace(target)
            print(stem, "CaRT+ ensemble", k, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--model", choices=("CaRT", "CaRT+"), default="CaRT")
    parser.add_argument("--cart-ensemble", action="store_true")
    parser.add_argument("--plus-ensemble", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.cart_ensemble:
        run_cart_ensemble(args.output)
        return
    if args.plus_ensemble:
        if not 0 <= args.shard < args.shards:
            parser.error("Expected 0 <= shard < shards.")
        run_plus_ensemble(args.output,args.shard,args.shards)
        return
    if args.model == "CaRT+" and not args.select_only:
        run_plus_baseline(args.output)
        return
    manifest = []
    for region, gauge, f, z, a, floor, language, rejected in sample_basins():
        item = dict(region=region, gauge=gauge, language=language, floor=floor,
                    rejected=rejected)
        manifest.append(item)
        print(region, gauge, "language subset" if language else "", flush=True)
        stem = f"{region}_{gauge}"
        np.savez_compressed(args.output/f"{stem}_inputs.npz", f=f, z=z, a=a)
        if args.select_only:
            continue
        q, j, qo, jo, initial = pair("CaRT", f, z, a, CART, floor)
        np.savez_compressed(args.output/f"{stem}_CaRT.npz", q=q, j=j, qo=qo,
                            jo=jo, initial=initial, parameters=CART)
        print(f"  CaRT: {np.sqrt(np.mean((qo[~SPINUP]-q[~SPINUP])**2)):.6f} mm RMSE",
              flush=True)
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    main()

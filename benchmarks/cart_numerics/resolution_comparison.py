"""Compare native discharge at three resolutions on common CAMELS-LUX records."""
import csv
import ctypes
from pathlib import Path
import sys

import numpy as np

from formulation_decades import (
    PLUS_DLL, ROOT, SAGE, REFINEMENT, cart_daily, cart_ode, cpp_simulate,
    prepare_cartplus_bands, read_region, _entrypoint,
)


def main(folder):
    root = ROOT / "Data/CAMELS_LUX"
    sage = SAGE / "Python/resources/sage"
    rows = []
    for gauge in ("1", "2"):
        data = read_region(
            root, gauge, region="CAMELS_LUX", sage_root=sage, resolution=96,
            spinup=0, train_start="2005-01-01", train_end="2005-01-31",
            eval_start="2005-02-01", eval_end="2005-03-31",
        )
        config = dict(data_root=str(root), sage_root=str(sage), region="CAMELS_LUX",
                      model=18, resolution=96)
        prepare_cartplus_bands(config, gauge, data)
        bands = data["cartplus_elevation_bands"]
        z, area = (np.ascontiguousarray(bands[key], dtype=float)
                   for key in ("elevation_m", "area_fraction"))
        floor = data["cartplus_infiltration_floor"]
        fine = np.asarray(data["forcing"], dtype=float)
        assert fine.shape == (90 * 96, 3) and np.isfinite(fine).all()
        for model, design in (("CaRT", "cart"), ("CaRT+", "cartplus")):
            vectors = np.load(folder / f"{design}_parameter_design.npy")
            for k, p in enumerate(vectors):
                results = {}
                for resolution in (96, 24, 1):
                    groups = fine.reshape(-1, 96 // resolution, 3)
                    rain = groups[:, :, 0].sum(axis=1)
                    pet = groups[:, :, 1].sum(axis=1)
                    temp = groups[:, :, 2].mean(axis=1)
                    f = np.ascontiguousarray(np.column_stack(
                        (rain, temp, pet, np.arange(len(rain)) < 31 * resolution)))
                    opts = dict(resolution=resolution, refinement=REFINEMENT,
                                solver="dop853", rtol=2e-11, atol=2e-13)
                    if model == "CaRT":
                        stores = np.array([.7*np.exp(p[0]), .5*np.exp(p[2]), 10.])
                        initial = np.zeros(8 + 3*REFINEMENT)
                        initial[5:8] = stores
                        split, _ = cart_daily(f, z, area, p, initial=stores,
                                              mcode=4, resolution=resolution)
                        ode, _ = cart_ode(f, z, area, p, initial=initial, **opts)
                    else:
                        initial = np.zeros(14 + 3*REFINEMENT)
                        mask = f[:, 3].astype(bool)
                        indices = [5, 6, 7, 8, 9, 12, 13]
                        initial[indices] = [.5*p[6], .7*p[8], .3*p[14], .3*p[25],
                                            .5*p[16], 10., .5*p[34]]
                        initial[10] = max(f[mask, 0].mean()*resolution, .1)
                        initial[11] = np.mean(1/(1+np.exp(-(f[mask, 1]-p[22])/p[23])))
                        stores = (ctypes.c_double*7)(*initial[indices])
                        subdaily = resolution != 1
                        forward = _entrypoint(str(PLUS_DLL), bool(floor), subdaily)
                        extra = (floor, 1/resolution) if subdaily else ((floor,) if floor else ())
                        out = np.empty_like(f)
                        if forward(len(f), f, z, area, p, out, stores, None, *extra):
                            raise RuntimeError(f"CaRT+ split failed: {gauge}, {k}, {resolution}")
                        split = out[:, 0]
                        ode, _ = cpp_simulate(f, z, area, p, initial=initial,
                                              infiltration_floor=floor, **opts)
                    assert np.isfinite([split, ode]).all(), (gauge, model, k, resolution)
                    results[resolution] = [q.reshape(-1, resolution).sum(axis=1)[31:]
                                           for q in (split, ode)]
                for resolution, (split, ode) in results.items():
                    rmse = lambda x: np.sqrt(np.mean(x**2))
                    rows.append((gauge, model, k, resolution, rmse(split-ode),
                                 rmse(split-results[96][0]), rmse(ode-results[96][1])))
                print(gauge, model, k, flush=True)
    with (folder / "resolution_comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("basin", "model", "vector", "resolution", "split_ode_rmse",
                         "split_resolution_rmse", "ode_resolution_rmse"))
        writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))


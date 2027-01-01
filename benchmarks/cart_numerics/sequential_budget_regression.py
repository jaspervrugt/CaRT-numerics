"""Check the sequential native water budget on all six short fixtures.

Uses the current CaRT tracking build and the archived CaRT+ diagnostic
kernel. Check discharge against the sequential regression reference before
accepting the budget residual. This is native-only diagnostic coverage.
"""
import ctypes
import json
import os
from pathlib import Path
import tempfile
import numpy as np

from diagnostic_regression import ROOT, OUTPUT, command
import current_event_budget as events


def main():
    """Compile the tracked native kernel and verify the six water budgets."""
    dest = OUTPUT / "sequential"
    source = ROOT / "Native/models/cart/cart_daily.cpp"
    data = ROOT / "results/extended_cross_language_20261221"
    results = []
    tempdir = Path.home() / "AppData/Local/Temp"
    with tempfile.TemporaryDirectory(
            dir=tempdir, prefix="sage_budget_", ignore_cleanup_errors=True
    ) as d:
        lib = Path(d) / "cart_diagnostic.dll"
        command(["g++", "-std=c++17", "-O3", "-march=x86-64-v3",
                 "-ffp-contract=off", "-DCART_FAST_SCALAR",
                 "-DCART_WATER_TRACKING", "-shared", "-static",
                 source, "-o", lib], Path(d))
        original = events.dll

        def load_kernel(name):
            """Return the current tracking build or archived CaRT+ kernel."""
            return ctypes.CDLL(str(lib)) if name == "cart_event_seq" else (
                original(name))

        events.dll = load_kernel
        try:
            for path in sorted(data.glob("CaRT*_reference.npz")):
                tag = path.stem.removesuffix("_reference")
                model = tag.split("_")[0]
                with np.load(path) as v:
                    # ctypes expects row-major buffers, not NumPy's
                    # Fortran-order views stored in the experiment fixture.
                    f,z,a,p=map(np.ascontiguousarray,(
                        v["f"][:30],v["z"],v["a"],v["p"]))
                    q,b=events.seq(model,f,z,a,p,float(v["floor"]))
                qr=np.load(dest/(tag+"_qj_cpp.npz"))["q"]
                dq=float(np.max(abs(q-qr)))
                budget=float(np.max(abs(b[:,6])))
                rec=dict(tag=tag,q_max_mm=dq,closure_max_mm=budget,
                         status="ok" if max(dq,budget)<1e-7 else "failed")
                results.append(rec)
                print(rec,flush=True)
                np.savez(dest/(tag+"_native_budget_current.npz"),q=q,budget=b)
        finally:
            events.dll = original
    (dest/"native_budget_current_summary.json").write_text(
        json.dumps(results,indent=2),encoding="utf-8")
    return int(any(x["status"]!="ok" for x in results))


if __name__=="__main__":
    raise SystemExit(main())

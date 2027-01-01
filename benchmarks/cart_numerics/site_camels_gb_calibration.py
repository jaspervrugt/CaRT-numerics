"""Run independent, paired SITE baseline CaRT calibrations using a fixed CAMELS-GB cohort."""
import argparse
import json
import os
from pathlib import Path
import sys
import threading
from datetime import datetime
import tempfile
import shutil

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT.parent / "SITEhydrology" / "Python"
sys.path[:0] = [str(SITE / "gui_python"), str(SITE / "python")]
sys.dont_write_bytecode = True
# Keep SITE temporary and prepared-input caches in the writable study workspace.
CACHE = Path("C:/Users/user/AppData/Local/Temp/SITE_CAMELS_GB_runtime")
CACHE.mkdir(parents=True, exist_ok=True)
os.environ["LOCALAPPDATA"] = str(CACHE)
os.environ["TEMP"] = os.environ["TMP"] = str(CACHE)
tempfile.tempdir = str(CACHE)

class Events:
    def put(self, event):
        if isinstance(event, dict):
            kind = event.get("type", event.get("event", ""))
            if kind not in ("iteration", "trial", "progress"):
                if "message" in event:
                    print(event["message"], flush=True)
        else:
            print(str(event)[:500], flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--solver", choices=["rk2", "dop853"], default="rk2")
    parser.add_argument("--starts", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--formulation", choices=["sequential", "ode", "both"], default="both")
    args = parser.parse_args()
    from engine import run
    from site_schema import session_defaults, worker_configuration
    from cartplus_basin_inputs import implementation_record
    source = ROOT / "results/Python/CAMELS_GB_CaRT_matched_20261117/daily_sequential_configuration.json"
    previous = json.loads(source.read_text())
    output = CACHE / "results" / (("pilot_" if args.pilot else "run_") + datetime.now().strftime("%Y%m%d_%H%M%S"))
    output.mkdir(parents=True)
    session = session_defaults()
    for key in ("region", "resolution", "data_root", "product", "pet", "split", "train_start", "train_end", "eval_start", "eval_end", "common_start", "common_end", "spinup", "model", "lower", "upper", "y0", "parameter_scales", "gauges", "loss"):
        session[key] = previous[key]
    session.update(application="SITE", output_root=str(output), sage_root=str(ROOT / "Python/resources/sage"), starts=1 if args.pilot else args.starts, max_iter=2 if args.pilot else args.max_iter, workers=1 if args.pilot else args.workers, max_pending=2 if args.pilot else args.workers*2, parallel=not args.pilot, start_best_known=False, evaluation_enabled=True)
    if args.pilot:
        session["gauges"] = session["gauges"][:1]
    formulations = ("sequential", "ode") if args.formulation == "both" else (args.formulation,)
    for formulation in formulations:
        branch = output / formulation
        branch.mkdir()
        session["output_root"] = str(branch)
        session["model_config"] = dict(cart_formulation=formulation, cart_uniform_input=True, cart_solver=args.solver, cart_rtol=1e-3 if args.solver=="rk2" else 1e-8, cart_atol=1e-3 if args.solver=="rk2" else 1e-10)
        c = worker_configuration(session)
        c["_verification_offline"] = True
        print("Formulation", formulation, implementation_record(c), "gauges",len(c["gauges"]), flush=True)
        (branch / "session.json").write_text(json.dumps(session, indent=2))
        run(c, branch / "calibration", Events(), threading.Event())
        report = json.loads((branch / "calibration/run.json").read_text())
        archive = ROOT / "results/Python/SITE_CAMELS_GB_CaRT" / output.name / formulation
        shutil.copytree(branch, archive, dirs_exist_ok=True)
        print("Archived", archive, "status", report.get("status"), "basins", len(report.get("basins", [])), flush=True)
        if not report.get("basins"):
            raise RuntimeError(f"SITE produced no successful {formulation} fits: {report.get('errors')}")

if __name__ == "__main__":
    main()





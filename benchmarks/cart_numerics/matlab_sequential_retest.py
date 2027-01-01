"""Run MATLAB sequential discharge/Jacobian/anchor regression separately.

Requires MATLAB R2026a and the C++ reference outputs produced by
sequential_diagnostic_regression.py. The independent solver is copied
and only its return signature is augmented to expose the anchors.
"""
from pathlib import Path
import json
import shutil
import tempfile
import numpy as np
from scipy.io import savemat, loadmat
from diagnostic_regression import ROOT, OUTPUT, command, change
from sequential_diagnostic_regression import FIX, read_fixture


def main():
    """Evaluate the six fixtures against the normalized C++ references."""
    dest = OUTPUT / "sequential"
    entries = []
    with tempfile.TemporaryDirectory(
            prefix="sage_matlab_seq_",
            dir=Path.home()/"AppData/Local/Temp",
            ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        for name in ("cart_sequential.m", "SeqDual.m"):
            shutil.copy2(ROOT/"benchmarks/cart_numerics/current_matlab"/name,
                         work/name)
        change(work/"cart_sequential.m", "function [q,J]=cart_sequential",
               "function [q,J,anchors]=cart_sequential")
        for path in sorted(FIX.glob("*qj.input")):
            tag = path.stem
            record = dict(tag=tag, engine="matlab")
            try:
                f,z,a,p,seed = read_fixture(path)
                inp, out = work/(tag+".mat"), work/(tag+".out.mat")
                savemat(inp,dict(f=f[:30],z=z,a=a,p=p,seed=seed))
                cmd = (f"addpath('{work.as_posix()}'); "
                       f"s=load('{inp.as_posix()}'); "
                       "[q,J,anchors]=cart_sequential("
                       "s.f,s.z,s.a,s.p,true,s.seed); "
                       "anchors=cellfun(@SeqDual.pr,anchors); "
                       f"save('{out.as_posix()}','q','J','anchors','-v7');")
                command([
                    Path("C:/Program Files/MATLAB/R2026a/bin/matlab.exe"),
                    "-singleCompThread","-batch",cmd
                ],work,180)
                m=loadmat(out)
                with np.load(dest/(tag+"_cpp.npz")) as ref:
                    dq=float(np.max(abs(m["q"].ravel()-ref["q"])))
                    dj=float(np.linalg.norm(m["J"]-ref["j"])/
                             max(np.linalg.norm(ref["j"]),1e-30))
                    da=float(np.max(abs(m["anchors"].ravel()-ref["anchors"])))
                record.update(q_max_mm=dq,j_relative=dj,anchor_max_mm=da,
                              status="ok" if max(dq,da)<1e-7 and
                              dj<1e-8 else "failed")
            except Exception as exc:
                record.update(status="error",error=str(exc))
            entries.append(record)
            print(record,flush=True)
            (dest/"matlab_retest.json").write_text(json.dumps(entries,indent=2))
    return int(any(r["status"]!="ok" for r in entries))


if __name__=="__main__":
    raise SystemExit(main())

"""Regression verification of the CaRT+ quarter-hour native extension.

Uses observed Luxembourg forcing, common model coordinates, and both
discharge-only and joint calls. Checks unchanged hourly and daily ABI,
water balance, tighter ODE reference and directional finite differences.
"""
import ctypes
import json
from pathlib import Path
import numpy as np
from numerics_campaign import OUT, FIX, solve, parameter_design, rel, plus
from sage_parameter_scaling import derivative, physical

def main():
    """Run and save verification; fail if any numerical gate fails."""
    results=[]
    cfg,x,p=parameter_design("CaRTplus",0)
    chain=derivative(cfg,p)
    rng=np.random.default_rng(42)
    direction=np.r_[rng.normal(size=27),np.zeros(10)]
    direction/=np.linalg.norm(direction)
    # Verify existing daily/hourly entries in new quarter-hour binary.
    new=ctypes.CDLL(str(plus.CART27_15MIN_LIBRARY))
    source=next(iter(sorted(OUT.glob("forcing_24_CAMELS_GB_10002.npz"))))
    for res,source in [(1,OUT/"forcing_1_CAMELS_GB_10002.npz"),(24,source)]:
        with np.load(source) as d:
            f=d["f"][:7*res]; z,a=d["z"],d["a"]; floor=float(d["floor"])
        w,z,a,native,seed=plus.model_inputs(p,f[:,[0,2,1]],dict(
            cartplus_training=f[:,3],resolution=res,
            cartplus_bands=dict(elevation_m=z,area_fraction=a),
            cartplus_infiltration_floor=floor),31)
        call=new.cart27_daily if res==1 else new.cart27_hourly
        ptr=ctypes.POINTER(ctypes.c_double)
        call.argtypes=[ctypes.c_size_t,*([ptr]*7),ctypes.c_int]
        call.restype=ctypes.c_int
        old,jold,_=plus.native_daily(plus.entrypoint(31,res,True),w,z,a,native,True,None)
        cur,jcur,_=plus.native_daily(call,w,z,a,native,True,None)
        row=dict(test="existing_resolution",resolution=res,
                 q_max=float(abs(cur-old).max()),J_relative=rel(jcur,jold))
        row["passed"]=row["q_max"]<1e-8 and row["J_relative"]<1e-8
        results.append(row); print(row,flush=True)
    for source in sorted(OUT.glob("forcing_96_CAMELS_LUX_*.npz"))[:3]:
        # Ignore archived result arrays, use input forcing files only.
        if "_v" in source.stem: continue
        with np.load(source) as d:
            f=d["f"][:7*96];z,a=d["z"],d["a"];floor=float(d["floor"])
        for form in ("S","O"):
            q,j,b,anchor=solve("CaRTplus",f,z,a,p,floor,96,form,True)
            q0=solve("CaRTplus",f,z,a,p,floor,96,form,False,anchors=anchor)[0]
            row=dict(test="quarter_hour",case=source.stem,form=form,
                     intervals=len(q),J_columns=j.shape[1],
                     balance_max=float(abs(b).max()),
                     q_only_vs_joint=float(abs(q-q0).max()))
            errors={}
            for h in (1e-4,1e-5,1e-6):
                q1=solve("CaRTplus",f,z,a,physical(cfg,x+h*direction),floor,
                         96,form,False,anchors=anchor)[0]
                q2=solve("CaRTplus",f,z,a,physical(cfg,x-h*direction),floor,
                         96,form,False,anchors=anchor)[0]
                errors[str(h)]=rel((q1-q2)/(2*h),(j*chain)@direction)
            row["FD_relative"]=errors
            if form=="O":
                qr,jr,_,_=solve("CaRTplus",f,z,a,p,floor,96,form,True,
                                ("dop853",1e-12,1e-14))
                row["tight_q_relative"]=rel(q,qr)
                row["tight_J_relative"]=rel(j*chain,jr*chain)
            row["passed"]=(j.shape==(len(f),37) and row["balance_max"]<1e-7
                and row["q_only_vs_joint"]<1e-7 and min(errors.values())<1e-3
                and row.get("tight_q_relative",0)<1e-6
                and row.get("tight_J_relative",0)<1e-3)
            results.append(row); print(row,flush=True)
    (OUT/"cartplus_15min_verification.json").write_text(
        json.dumps(results,indent=2,allow_nan=False))
    if not results or not all(r["passed"] for r in results):
        raise SystemExit(1)
if __name__=="__main__":
    main()

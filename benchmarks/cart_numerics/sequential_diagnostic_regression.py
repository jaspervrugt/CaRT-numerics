"""Regression of sequential discharge, Jacobian and spin-up anchors.

Inputs are 30-day slices of the three archived basin fixtures for each
model. Verify independent implementations against the native reference.
Generated executables and modified drivers are confined to a temp folder.
"""
from pathlib import Path
import json
import os
import shutil
import tempfile
import numpy as np
from diagnostic_regression import ROOT, OUTPUT, command, change
import current_discharge_benchmark as native
from current_sequential_python import simulate, cart10, cart27

DATA=ROOT/"results/extended_cross_language_20261221"
FIX=DATA/"sequential_julia"


def read_fixture(path):
    """Read the binary fixture and return daily inputs and decoder scales."""
    raw=path.read_bytes()
    n,np_,joint=np.frombuffer(raw,"<i4",count=3)
    v=np.frombuffer(raw,"<f8",offset=12)
    return (v[:n*4].reshape((n,4),order="F"),
            v[n*4:n*4+5],v[n*4+5:n*4+10],
            v[n*4+10:n*4+10+np_],v[-np_:])


def unpack(path,n,width):
    """Decode one timing value, Q, column-major J and spin-up anchors."""
    v=np.fromfile(path,"<f8")[1:]
    return v[:n],v[n:n+n*width].reshape((n,width),order="F"),v[n+n*width:]


def prepare(work):
    """Build temporary independent runners with detached-anchor capture."""
    for name in ("Julia","R","Fortran"):
        d=work/name
        if name=="Fortran":
            shutil.copytree(ROOT/name/"sequential",d)
        else:
            d.mkdir()
            for f in ROOT.joinpath(name).glob("*"):
                if f.is_file() and f.suffix in (".jl",".R"):
                    shutil.copy2(f,d/f.name)
    j=work/"Julia/benchmark_sequential.jl"
    change(j,"open(dest,\"w\") do io;write(io,samples,q,j);end",
           "solve=length(p)==10 ? SequentialCaRT.cart10 : "
           "SequentialCaRT.cart27\n"
           "            _,anchors=solve(smoke ? f[1:30,:] : f,z,a,p,nothing)\n"
           "            open(dest,\"w\") do io;write(io,samples,q,j,"
           "collect(anchors));end")
    r=work/"R/benchmark_sequential.R"
    change(r,"writeBin(as.double(c(times,result$q,result$j)),con,size=8,endian=\"little\")",
           "solve<-if(length(p)==10)cart10 else cart27\n"
           "anchors<-solve(if(smoke)f[1:30,,drop=FALSE] else f,z,a,as.list(p))[[2]]\n"
           "writeBin(as.double(c(times,result$q,result$j,unlist(anchors))),"
           "con,size=8,endian=\"little\")")
    d=work/"Fortran"
    change(d/"benchmark_sequential.f90","write(h)times,q,j",
           "write(h)times,q,j,anchors(:merge(3,7,np==10))")
    objects=[]
    for width,mod in ((0,"seq_primal"),(10,"seq_tangent10"),
                      (37,"seq_tangent37")):
        obj=d/(mod+".o")
        command(["gfortran","-O3","-cpp",f"-DNLANE={width}",
                 f"-DSEQ_MOD={mod}","-ffp-contract=off",
                 d/"cart_sequential.f90","-c","-o",obj],d)
        objects.append(obj)
    exe=d/"sequential.exe"
    command(["gfortran","-O3",d/"benchmark_sequential.f90",
             *objects,"-o",exe],d)
    return exe


def main():
    """Execute and record each 30-day comparison against native C++."""
    dest=OUTPUT/"sequential"
    dest.mkdir(parents=True,exist_ok=True)
    records=[]
    with tempfile.TemporaryDirectory(prefix="sage_seq_",
                                     dir=(Path.home()/"AppData/Local/Temp"
                                          if os.name=="nt" else None),
                                     ignore_cleanup_errors=True) as tmp:
        work=Path(tmp)
        exe=prepare(work)
        jd=work/"fixtures"
        jd.mkdir()
        paths=list(sorted(FIX.glob("*qj.input")))
        for f in paths:
            shutil.copy2(f,jd/f.name)
        julia=next((Path.home()/".julia/juliaup").glob(
            "julia-1.13*/bin/julia.exe"))
        command([julia,"--startup-file=no","--threads=1",
                 work/"Julia/benchmark_sequential.jl",jd,"smoke"],work)
        r=Path("C:/Program Files/R/R-4.6.2/bin/Rscript.exe")
        for path in paths:
            tag=path.stem
            stem=tag.removesuffix("_qj")
            model=stem.split("_")[0]
            f,z,a,p,seed=read_fixture(path)
            width=len(p)
            f=f[:30]
            with np.load(DATA/(stem+"_reference.npz")) as x:
                qref,jref,_,anchors=native.solve(
                    model,x["f"][:30],x["z"],x["a"],x["p"],
                    float(x["floor"]),"S",True)
            qref=np.ravel(qref)
            jref=np.asarray(jref)
            anchors=np.asarray(anchors).ravel()
            # Native enum Anchor is U,S,Z,D,W,R,TH. The independent
            # sequential kernels use U,S,Z,TH,D,W,R.
            if model=="CaRTplus":
                anchors=anchors[[0,1,2,6,3,4,5]]
            # Reference interface and benchmark use the same detached
            # spin-up ordering; preserve both in the output.
            np.savez(dest/(tag+"_cpp.npz"),q=qref,j=jref,anchors=anchors)
            for engine in ("python","julia","r","fortran"):
                rec=dict(tag=tag,engine=engine)
                try:
                    if engine=="python":
                        q,j=simulate(model,f,z,a,p,True)
                        j=j*seed
                        _,anc=(cart10 if model=="CaRT" else cart27)(f,z,a,p)
                        anc=np.asarray(anc)
                    else:
                        out=work/(tag+"_"+engine)
                        if engine=="julia":
                            out=jd/(tag+".smoke")
                        elif engine=="r":
                            command([r,"--vanilla",
                                     work/"R/benchmark_sequential.R",work/"R",
                                     path,out,"smoke"],work)
                        else:
                            command([exe,path,out,"smoke"],work)
                        q,j,anc=unpack(out,len(f),width)
                    dq=float(np.max(abs(q-qref)))
                    dj=float(np.linalg.norm(j-jref)/
                             max(np.linalg.norm(jref),1e-30))
                    if anc.shape != anchors.shape:
                        raise ValueError("Unexpected anchor layout")
                    da=float(np.max(abs(anc-anchors)))
                    rec.update(q_max_mm=dq,j_relative=dj,anchor_max_mm=da,
                               anchor_layout=list(anc.shape),
                               native_anchor_layout=list(anchors.shape),
                               status="ok" if dq<1e-7 and dj<1e-8 and
                               da<1e-7 else "failed")
                    np.savez(dest/(tag+"_"+engine+".npz"),q=q,j=j,anchors=anc)
                except Exception as e:
                    rec.update(status="error",error=str(e))
                records.append(rec)
                print(json.dumps(rec),flush=True)
                (dest/"summary.json").write_text(json.dumps(records,indent=2))
    return int(any(x["status"]!="ok" for x in records))


if __name__=="__main__":
    raise SystemExit(main())

"""Daily sequential state/flux replay in isolated diagnostic copies.

The original numerical kernels and benchmark files are not modified.
The diagnostic layout uses local storage depths and basin-weighted
routing branch flows; routing retention is obtained from their budgets.
"""
from pathlib import Path
import ctypes
import json
import shutil
import sys
import tempfile
import numpy as np
from scipy.io import savemat, loadmat
from diagnostic_regression import ROOT, OUTPUT, command, change
from sequential_diagnostic_regression import FIX, read_fixture

DEST = OUTPUT / "sequential_trajectories"
FIELDS = "snow1 snow2 snow3 snow4 snow5 liquid soil soil_runoff soil_recharge soil_et quick fast groundwater baseflow route_in bypass_in route_out bypass_out surface surface_out surface_et excess near near_runoff near_q near_et wetness active depression dep_runoff dep_recharge dep_et gw_et veg_memory demand heat gross channel_loss exterior".split()
WIDTH = len(FIELDS)
BASE = list(range(18))
PLUS = list(range(WIDTH))


def patch(path, pairs):
    """Apply checked observation-only edits to a diagnostic copy."""
    for old, new in pairs:
        change(path, old, new)


def capture_cpp(work):
    """Build two native diagnostic libraries, preserving source layout."""
    src = work / "Native/models"
    for folder in ("cart", "CaRTPlus", "CaRT24"):
        d = src / folder
        d.mkdir(parents=True, exist_ok=True)
        for f in (ROOT / "Native/models" / folder).iterdir():
            if f.suffix in (".hpp", ".cpp"):
                shutil.copy2(f, d / f.name)
    shutil.copy2(ROOT / "Native/models/diagnostic_hooks.hpp", src)
    header = src / "trace.hpp"
    header.write_text("#pragma once\ninline thread_local double* diag=nullptr;\n"
                      "template<class T> void tr(int i,int k,const T& x) {"
                      "if(diag) diag[i*39+k-1]=cartplus::primal(x); }\n"
                      "#ifdef _WIN32\nextern \"C\" __declspec(dllexport)\n"
                      "#else\nextern \"C\"\n#endif\n"
                      "void set_trace(double* p){diag=p;}\n")
    a = src / "cart/cart_daily.cpp"
    patch(a, [
        ('#include "../diagnostic_hooks.hpp"', '#include "../diagnostic_hooks.hpp"\n#include "../trace.hpp"'),
        ('liquid[i] += T(a[k])*(melt + T(cold ? 0 : f[4*i]));', 'liquid[i] += T(a[k])*(melt + T(cold ? 0 : f[4*i]));\n            tr(i,k+1,snow[k]);'),
        ('// Snow starts empty;', 'for(int i=0;i<n;++i) tr(i,6,liquid[i]);\n    // Snow starts empty;'),
        ('CART_TRACE(i, SOIL_END, store);', 'tr(i,7,store); tr(i,8,direct[i]); tr(i,9,recharge[i]); tr(i,10,evap+std::min(liquid[i],pet));\n                CART_TRACE(i, SOIL_END, store);'),
        ('if (capture) {\n                    CART_TRACE', 'if (capture) {\n                    tr(i,11,store); tr(i,12,flow);\n                    CART_TRACE'),
        ('CART_TRACE(i, ROUTE_IN, fraction*direct[i]);', 'tr(i,15,fraction*direct[i]); tr(i,16,(T(1)-fraction)*direct[i]); tr(i,17,fraction*main[i]); tr(i,18,(T(1)-fraction)*bypass[i]);\n        CART_TRACE(i, ROUTE_IN, fraction*direct[i]);'),
        ('CART_TRACE(i, GW_END, water); CART_TRACE(i, GW_Q, q[i]-fast[i]);', 'tr(i,13,water); tr(i,14,q[i]-fast[i]);\n            CART_TRACE(i, GW_END, water); CART_TRACE(i, GW_Q, q[i]-fast[i]);')])
    b = src / "CaRT24/cart27.cpp"
    patch(b, [
        ('#include <cmath>', '#include <cmath>\n#include "../trace.hpp"'),
        ('liquid[i]=f.liquid;', 'liquid[i]=f.liquid;\n        for(int k=0;k<5;++k) tr(i,k+1,snow[k]); tr(i,6,liquid[i]); tr(i,34,memory); tr(i,35,demand[i]); tr(i,36,heat_value(heat[i/spd],p[TG]));'),
        ('active_fraction[i]=p[AMIN]+(1.-p[AMIN])*logistic((theta-p[THC]+p[LAMS]*soil)/p[STH]);', 'active_fraction[i]=p[AMIN]+(1.-p[AMIN])*logistic((theta-p[THC]+p[LAMS]*soil)/p[STH]);\n            tr(i,27,wetness); tr(i,28,active_fraction[i]);'),
        ('runoff[i]=(1.-p[W])*root.runoff+p[W]*zone.runoff+excess;', 'runoff[i]=(1.-p[W])*root.runoff+p[W]*zone.runoff+excess;\n            tr(i,7,s); tr(i,8,root.runoff); tr(i,9,root.recharge); tr(i,10,root.evaporation); tr(i,19,u); tr(i,20,rain); tr(i,21,top.evaporation); tr(i,22,excess); tr(i,23,z); tr(i,24,zone.runoff); tr(i,25,zone.discharge); tr(i,26,zone.evaporation);'),
        ('runoff[i]=f.runoff;recharge[i]+=f.recharge;', 'tr(i,29,d); tr(i,30,f.runoff); tr(i,31,f.recharge); tr(i,32,f.evaporation);\n        runoff[i]=f.runoff;recharge[i]+=f.recharge;'),
        ('slow[i]+=f.discharge;', 'slow[i]+=f.discharge; tr(i,13,gw); tr(i,14,f.discharge); tr(i,33,f.uptake);'),
        ('const T r1=uh1.advance(routed),r2=uh2.advance(bypass);', 'const T r1=uh1.advance(routed),r2=uh2.advance(bypass);\n        tr(i,15,routed); tr(i,16,bypass); tr(i,17,r1); tr(i,18,r2);'),
        ('const T gross=f.discharge+slow[i],q=uniform_channel_flow(gross,dt*p[LOSS]);', 'const T gross=f.discharge+slow[i],q=uniform_channel_flow(gross,dt*p[LOSS]);\n        tr(i,11,r); tr(i,12,f.discharge); tr(i,37,gross); tr(i,38,gross-q); tr(i,39,dt*p[J]);')])
    libs = []
    for path, opts in ((a, []), (b, ["-DCART27"])):
        out = work / (path.stem + ".dll")
        command(["g++", "-std=c++17", "-O3", "-ffp-contract=off",
                 "-shared", "-static", *opts, path, "-o", out], work)
        libs.append(ctypes.CDLL(str(out)))
    return libs


def native_trace(libs, f, z, a, p):
    """Return native daily discharge and the common diagnostic matrix."""
    ptr = ctypes.POINTER(ctypes.c_double)
    f, z, a, p = [np.ascontiguousarray(v, dtype=float) for v in (f,z,a,p)]
    n = len(f)
    t = np.full((n,WIDTH), np.nan)
    lib = libs[int(len(p)!=10)]
    lib.set_trace.argtypes = [ptr]
    def cp(x): return x.ctypes.data_as(ptr) if x is not None else None
    lib.set_trace(cp(t))
    try:
        if len(p)==10:
            q = np.empty(n); anc = np.zeros(3)
            fn = lib.cart_uniform
            fn.argtypes = [ptr,ctypes.c_int,*([ptr]*6),ctypes.c_int,ctypes.c_int]
            status = fn(cp(f),n,cp(z),cp(a),cp(p),cp(q),None,cp(anc),0,1)
        else:
            out = np.empty((n,4)); anc = np.zeros(7)
            fn = lib.cart27_daily
            fn.argtypes = [ctypes.c_size_t,*([ptr]*7),ctypes.c_int]
            status = fn(n,cp(f),cp(z),cp(a),cp(p),cp(out),None,cp(anc),0)
            q = out[:,0]
        if status: raise RuntimeError(f"Native status {status}")
    finally:
        lib.set_trace(None)
    return q,t



def prepare_python(work):
    """Instrument the independent Python primal daily implementation."""
    path = work / "trace_python.py"
    shutil.copy2(ROOT / "benchmarks/cart_numerics/current_sequential_python.py", path)
    patch(path, [
        ("Tangent.sqrt =", "trace=None\ndef tr(i,k,*v):\n    trace[i,k-1:k-1+len(v)]=[primal(x) for x in v]\n\nTangent.sqrt ="),
        ("for rain,temp,pet,_ in f:", "for i,(rain,temp,pet,_) in enumerate(f):"),
        ("out.append(liquid)", "out.append(liquid);tr(i,1,*snow,liquid)"),
        ("direct.append(pn-add);recharge.append(g)", "direct.append(pn-add);recharge.append(g)\n            if not spin:tr(i,7,s,pn-add,g,evap+min(liquid[i],f[i,2]))"),
        ("r,q=quick(r,i)\n        g=max", "r,q=quick(r,i)\n        tr(i,11,r,q);tr(i,15,.9*direct[i],.1*direct[i],.9*main[i],.1*bypass[i])\n        g=max"),
        ("w=(w+g*ratio)/den", "w=(w+g*ratio)/den;tr(i,13,w,out[-1]-q)"),
        ("demand.append(f[i,2]*(1-kv*(1-min(max(start+memory,0.),1.))))", "demand.append(f[i,2]*(1-kv*(1-min(max(start+memory,0.),1.))))\n        tr(i,34,memory,demand[-1])"),
        ("u,rain,e,_,_=surface_series", "u,rain,e,et,_=surface_series"),
        ("return u,s,z,wet,(1-w)*rr", "tr(i,7,s,rr,g,ev);tr(i,19,u,rain,et[0],excess,z,zr,zq,ze,wet,active)\n        return u,s,z,wet,(1-w)*rr"),
        ("d,run[i],g,ev=depression(d,i);rech[i]+=g;rem[i]=max(rem[i]-ev,0.)", "d,run[i],g,ev=depression(d,i);rech[i]+=g;rem[i]=max(rem[i]-ev,0.)\n        tr(i,29,d,run[i],g,ev)"),
        ("gw,q,_=groundwater_step(gw,rech[i],rem[i],rate,le,gw0);slow[i]+=q", "gw,q,et=groundwater_step(gw,rech[i],rem[i],rate,le,gw0);slow[i]+=q\n        tr(i,13,gw,q);tr(i,33,et)"),
        ("r,q,_=quick(r,i);out.append(channel(q+slow[i],loss))", "r,q,_=quick(r,i);out.append(channel(q+slow[i],loss))\n        tr(i,11,r,q);tr(i,15,run[i]-bypass[i],bypass[i],routed[i],direct[i])\n        tr(i,36,heat[i],q+slow[i],q+slow[i]-out[-1],j)")])
    sys.path.insert(0,str(ROOT / "Native/models/CaRTPlus"))
    sys.path.insert(0,str(work))
    import trace_python
    return trace_python


def prepare_julia(work):
    """Create a Julia observation-only replay and binary output driver."""
    d=work / "Julia";d.mkdir(exist_ok=True)
    for path in (ROOT/"Julia").glob("*.jl"):
        shutil.copy2(path,d/path.name)
    p=d/"SequentialCaRT.jl"
    patch(p,[
        ("using Statistics", "using Statistics\ntrace=zeros(0,39)\ntr(i,k,v...)= (trace[i,k:k+length(v)-1].=primal.(v))"),
        ("out[i]+=a[k]*(flux+(cold ? 0. : f[i,1]))", "out[i]+=a[k]*(flux+(cold ? 0. : f[i,1]));tr(i,k,s[k]);tr(i,6,out[i])"),
        ("s-=g[i];d[i]=pn-add", "s-=g[i];d[i]=pn-add\n            if !spin;tr(i,7,s,d[i],g[i],evap+min(liquid[i],f[i,3]));end"),
        ("_,d,g=prodstore(s0,n,false);main=route(d,x4,false);bypass=route(d,x4,true);h=.5/x3^4", "_,d,g=prodstore(s0,n,false);main=route(d,x4,false);bypass=route(d,x4,true);h=.5/x3^4;runoff_trace=copy(d)"),
        ("r,q=quick(r,i);w,qg=groundwater(w,g[i],rate);out[i]=q+qg", "r,q=quick(r,i);w,qg=groundwater(w,g[i],rate);out[i]=q+qg\n        tr(i,11,r,q,w,qg,.9*runoff_trace[i],.1*runoff_trace[i],.9*main[i],.1*bypass[i])"),
        ("demand[i]=f[i,3]*(1-kv*(1-bound(start+mem)))", "demand[i]=f[i,3]*(1-kv*(1-bound(start+mem)));tr(i,34,mem,demand[i])"),
        ("function upstream(u,s,z,wet,i)\n        u,rain,e=", "function upstream(u,s,z,wet,i)\n        u,rain,e="),
        ("u,s,z,wet,(1-w)*rr+w*zr+excess,", "tr(i,7,s,rr,gg,ev);tr(i,19,u,rain,demand[i]-e,excess,z,zr,zq,ze,wet,act)\n        u,s,z,wet,(1-w)*rr+w*zr+excess,"),
        ("rem[i]=max(rem[i]-ev,0.);end", "rem[i]=max(rem[i]-ev,0.);tr(i,29,d,run[i],add,ev);end"),
        ("gw-=uptake(gw);gw,q=groundwater(gw,g[i],rate);gw-=uptake(gw);slow[i]+=q", "before=gw;gw-=uptake(gw);gw,q=groundwater(gw,g[i],rate);gw-=uptake(gw);slow[i]+=q;tr(i,13,gw,q);tr(i,33,before+g[i]-q-gw)"),
        ("for i=1:n;r,q=quick(r,i);out[i]=channel(q+slow[i],loss);end", "for i=1:n;r,q=quick(r,i);out[i]=channel(q+slow[i],loss);tr(i,11,r,q);tr(i,15,run[i]-bypass[i],bypass[i],routed[i],direct[i]);tr(i,36,heat[i],q+slow[i],q+slow[i]-out[i],j);end")])
    driver=d/"trace_driver.jl"
    driver.write_text('include("SequentialCaRT.jl")\nusing .SequentialCaRT\nfor path in ARGS\n    f,z,a,p=open(path) do io\n        n,np,j=read(io,Int32),read(io,Int32),read(io,Int32)\n        f=read!(io,Matrix{Float64}(undef,n,4))\n        z,a,p=(read!(io,Vector{Float64}(undef,k)) for k in (5,5,np))\n        f,z,a,p\n    end\n    SequentialCaRT.trace=fill(NaN,30,39)\n    solve=length(p)==10 ? SequentialCaRT.cart10 : SequentialCaRT.cart27\n    q,_=solve(f[1:30,:],z,a,p,nothing)\n    open(path*".jtrace","w") do io\n        write(io,q,SequentialCaRT.trace)\n    end\nend\n')
    return driver


def prepare_r(work):
    """Instrument the base R primal model and write its binary driver."""
    d=work/"R";d.mkdir(exist_ok=True)
    p=d/"sequential.R";shutil.copy2(ROOT/"R/sequential.R",p)
    patch(p,[
        ('dual <- function(v,g)', 'trace<-matrix(NA_real_,30,39)\ntr<-function(i,k,...) {v<-lapply(list(...),pr);trace[i,k+seq_along(v)-1]<<-unlist(v)}\ndual <- function(v,g)'),
        ('out[[i]]<-out[[i]]+a[k]*(flux+if(cold)0 else f[i,1])', 'out[[i]]<-out[[i]]+a[k]*(flux+if(cold)0 else f[i,1]);tr(i,k,s[[k]]);tr(i,6,out[[i]])'),
        ('d[[i]]<-pn-add', 'd[[i]]<-pn-add\n      if(!spin)tr(i,7,s,d[[i]],g[[i]],ev+mn(liquid[[i]],f[i,3]))'),
        ('out[[i]]<-v[[2]]+base[[2]]}', 'out[[i]]<-v[[2]]+base[[2]];tr(i,11,r,v[[2]],w,base[[2]],.9*rs[[2]][[i]],.1*rs[[2]][[i]],.9*main[[i]],.1*bypass[[i]])}'),
        ('demand[[i]]<-f[i,3]*(1-kv*(1-bound(start+mem)))}', 'demand[[i]]<-f[i,3]*(1-kv*(1-bound(start+mem)));tr(i,34,mem,demand[[i]])}'),
        ('list(u,s,zz,wet,(1-w)*root[[2]]', 'tr(i,7,s,root[[2]],root[[3]],root[[4]]);tr(i,19,u,rain,demand[[i]]-e,excess,zz,near[[2]],near[[3]],near[[4]],wet,active)\n      list(u,s,zz,wet,(1-w)*root[[2]]'),
        ('rem[[i]]<-mx(rem[[i]]-v[[4]],0)}', 'rem[[i]]<-mx(rem[[i]]-v[[4]],0);tr(i,29,d,run[[i]],v[[3]],v[[4]])}'),
        ('gw<-gw-uptake(gw)\n      v<-groundwater', 'before<-gw;gw<-gw-uptake(gw)\n      v<-groundwater'),
        ('slow[[i]]<-slow[[i]]+v[[2]]', 'slow[[i]]<-slow[[i]]+v[[2]];tr(i,13,gw,v[[2]]);tr(i,33,before+g[[i]]-v[[2]]-gw)'),
        ('out[[i]]<-channel(v[[2]]+slow[[i]],loss)}', 'out[[i]]<-channel(v[[2]]+slow[[i]],loss);tr(i,11,r,v[[2]]);tr(i,15,run[[i]]-bypass[[i]],bypass[[i]],routed[[i]],direct[[i]]);tr(i,36,heat[[i]],v[[2]]+slow[[i]],v[[2]]+slow[[i]]-out[[i]],j)}')])
    driver=d/"trace_driver.R"
    driver.write_text('args<-commandArgs(TRUE)\nsource(args[1],encoding="UTF-8")\nfor(path in args[-1]) {\n  con<-file(path,"rb")\n  v<-readBin(con,"integer",3,size=4,endian="little")\n  n<-v[1];np<-v[2]\n  f<-matrix(readBin(con,"double",n*4,size=8,endian="little"),n,4)\n  z<-readBin(con,"double",5);a<-readBin(con,"double",5)\n  p<-readBin(con,"double",np);close(con)\n  trace<-matrix(NA_real_,30,39)\n  solve<-if(np==10)cart10 else cart27\n  q<-solve(f[1:30,,drop=FALSE],z,a,as.list(p))[[1]]\n  con<-file(paste0(path,".rtrace"),"wb")\n  writeBin(as.double(c(unlist(q),trace)),con,size=8,endian="little")\n  close(con)\n}\n')
    return p,driver


def prepare_fortran(work):
    """Build a primal Fortran replay with a daily diagnostic matrix."""
    d=work/"Fortran";d.mkdir(exist_ok=True)
    p=d/"cart_sequential.f90"
    shutil.copy2(ROOT/"Fortran/sequential/cart_sequential.f90",p)
    patch(p,[
        ('integer,parameter::dp=real64,L=NLANE','integer,parameter::dp=real64,L=NLANE\nreal(dp),allocatable::trace(:,:)'),
        ('out(i)=out(i)+a(k)*(flux+rain)', 'out(i)=out(i)+a(k)*(flux+rain)\n   trace(i,k)=s(k)%v;trace(i,6)=out(i)%v'),
        ('d(ii)=pn-ad', 'd(ii)=pn-ad\n  if(.not.spin)trace(ii,7:10)=[s%v,d(ii)%v,g(ii)%v,ev%v+min(liquid(ii)%v,f(ii,3))]'),
        ('out(i)=q+qg', 'out(i)=q+qg\n  trace(i,11:18)=[r%v,q%v,w%v,qg%v,.9_dp*d(i)%v,.1_dp*d(i)%v, &\n    & .9_dp*main(i)%v,.1_dp*bypass(i)%v]'),
        ('demand(i)=f(i,3)*(1._dp-kv*(1._dp-bound(start+mem)))', 'demand(i)=f(i,3)*(1._dp-kv*(1._dp-bound(start+mem)))\n  trace(i,34:35)=[mem%v,demand(i)%v]'),
        ('slow(i)=w*zq', 'slow(i)=w*zq\n trace(i,7:10)=[s%v,rr%v,gg%v,ev0%v]\n trace(i,19:28)=[u%v,rain%v,demand(i)%v-e%v,excess%v,zz%v,zr%v,zq%v,ze%v,wet%v,active(i)%v]'),
        ('rem(i)=mx(rem(i)-ev,0._dp)', 'rem(i)=mx(rem(i)-ev,0._dp)\n  trace(i,29:32)=[d%v,run(i)%v,ad%v,ev%v]'),
        ('gw=gw-uptake(gw,i)\n  call groundwater', 'trace(i,33)=gw%v\n  gw=gw-uptake(gw,i)\n  call groundwater'),
        ('slow(i)=slow(i)+q', 'slow(i)=slow(i)+q\n  trace(i,13:14)=[gw%v,q%v];trace(i,33)=trace(i,33)+g(i)%v-q%v-gw%v'),
        ('out(i)=channel(q+slow(i),loss)', 'out(i)=channel(q+slow(i),loss)\n  trace(i,11:12)=[r%v,q%v]\n  trace(i,15:18)=[routein(i)%v,bypass(i)%v,routed(i)%v,direct(i)%v]\n  trace(i,36:39)=[heat(i)%v,q%v+slow(i)%v,q%v+slow(i)%v-out(i)%v,jext%v]')])
    driver=d/"trace_driver.f90"
    driver.write_text("program replay\n use seq_primal, only: simulate,trace\n use iso_fortran_env, only: real64,int32\n use ieee_arithmetic\n implicit none\n integer,parameter::dp=real64\n integer(int32)::n,np,joint\n integer::h,k\n real(dp),allocatable::f(:,:),p(:),seed(:)\n real(dp)::z(5),a(5),anchors(7),q(30),j(30,0)\n character(2048)::path\n do k=1,command_argument_count()\n  call get_command_argument(k,path)\n  open(newunit=h,file=trim(path),access='stream',form='unformatted',status='old')\n  read(h)n,np,joint\n  allocate(f(n,4),p(np),seed(np),trace(30,39))\n  read(h)f,z,a,p,seed\n  close(h)\n  trace=ieee_value(0._dp,ieee_quiet_nan)\n  call simulate(f(:30,:),z,a,p,.false.,anchors,q,j)\n  open(newunit=h,file=trim(path)//'.ftrace',access='stream',form='unformatted',status='replace')\n  write(h)q,trace\n  close(h)\n  deallocate(f,p,seed,trace)\n enddo\nend program\n")
    obj=d/"seq.o";exe=d/"trace.exe"
    command(["gfortran","-O3","-cpp","-DNLANE=0","-DSEQ_MOD=seq_primal",
             "-ffp-contract=off",p,"-c","-o",obj],d)
    command(["gfortran","-O3",driver,obj,"-o",exe],d)
    return exe


def prepare_matlab(folder):
    """Prepare desktop diagnostics independent of the MATLAB batch service."""
    folder.mkdir(parents=True,exist_ok=True)
    p=folder/"cart_sequential.m"
    src=ROOT/"benchmarks/cart_numerics/current_matlab"
    for name in ("cart_sequential.m","SeqDual.m"):
        shutil.copy2(src/name,folder/name)
    patch(p,[
        ('function [q,J]=cart_sequential(f,z,a,par,joint,seed)', 'function [q,J,trace]=cart_sequential(f,z,a,par,joint,seed)\nglobal SAGE_TRACE; SAGE_TRACE=nan(size(f,1),39);'),
        ('J=J.*seed(:).\';\nend\nend', 'J=J.*seed(:).\';\nend\ntrace=SAGE_TRACE;\nend\n\nfunction tr(i,k,varargin)\n% Record primal daily values in the shared diagnostic layout.\nglobal SAGE_TRACE;\nSAGE_TRACE(i,k:k+numel(varargin)-1)=cellfun(@SeqDual.pr,varargin);\nend'),
        ('s{k}=mx(s{k}-flux,0);out{i}=out{i}+a(k)*(flux+rain);', 's{k}=mx(s{k}-flux,0);out{i}=out{i}+a(k)*(flux+rain);tr(i,k,s{k});tr(i,6,out{i});'),
        ('s=s-gg{ii};d{ii}=pn-add;', 's=s-gg{ii};d{ii}=pn-add;\n            if ~spin,tr(ii,7,s,d{ii},gg{ii},ev+mn(liquid{ii},f(ii,3)));end'),
        ('for i=1:n,[r,q]=quick(r,i);[w,qg]=groundwater(w,g{i},rate);out{i}=q+qg;end', 'for i=1:n,[r,q]=quick(r,i);[w,qg]=groundwater(w,g{i},rate);out{i}=q+qg;\n    tr(i,11,r,q,w,qg,.9*direct{i},.1*direct{i},.9*main{i},.1*bypass{i});end'),
        ('demand{i}=f(i,3)*(1-kv*(1-bound(start+mem)));', 'demand{i}=f(i,3)*(1-kv*(1-bound(start+mem)));tr(i,34,mem,demand{i});'),
        ('rr=(1-w)*rootrun+w*zr+excess;gg=(1-w)*g0;ee=mx(e-((1-w)*ev0+w*ze),0);qq=w*zq;', 'rr=(1-w)*rootrun+w*zr+excess;gg=(1-w)*g0;ee=mx(e-((1-w)*ev0+w*ze),0);qq=w*zq;\n        tr(ii,7,ss,rootrun,g0,ev0);tr(ii,19,uu,rain,demand{ii}-e,excess,zs,zr,zq,ze,wet0,act);'),
        ('g{i}=g{i}+add;rem{i}=mx(rem{i}-ev,0);end', 'g{i}=g{i}+add;rem{i}=mx(rem{i}-ev,0);tr(i,29,d,run{i},add,ev);end'),
        ('for i=1:n,gw=gw-uptake(gw,i);[gw,q]=groundwater(gw,g{i},rate);gw=gw-uptake(gw,i);slow{i}=slow{i}+q;end', 'for i=1:n,before=gw;gw=gw-uptake(gw,i);[gw,q]=groundwater(gw,g{i},rate);gw=gw-uptake(gw,i);slow{i}=slow{i}+q;\n    tr(i,13,gw,q);tr(i,33,before+g{i}-q-gw);end'),
        ('for i=1:n,[r,q]=quick(r,i);out{i}=channel(q+slow{i},loss);end', 'for i=1:n,[r,q]=quick(r,i);out{i}=channel(q+slow{i},loss);\n    tr(i,11,r,q);tr(i,15,run{i}-bypass{i},bypass{i},routed{i},direct{i});\n    tr(i,36,heat{i},q+slow{i},q+slow{i}-out{i},j);end')])
    (folder/"run_trajectory_regression.m").write_text("% Compare sequential daily states and fluxes with the native fixtures.\nrunTrajectoryRegression(fileparts(mfilename('fullpath')));\n\nfunction runTrajectoryRegression(folder)\n% INPUT ARGUMENTS:\n% folder : Prepared diagnostic source and fixtures.\n% OUTPUT ARGUMENTS:\n% Per-fixture MAT-files with discharge and daily diagnostic matrices.\noldPath=path;\ncleanup=onCleanup(@()path(oldPath)); %#ok<NASGU>\naddpath(folder,'-begin');\nfiles=dir(fullfile(folder,'*_qj.mat'));\nassert(numel(files)==6,'Expected six fixtures.');\nfor i=1:numel(files)\n    [~,tag]=fileparts(files(i).name);\n    a=load(fullfile(folder,files(i).name));\n    [q,~,trace]=cart_sequential(a.f,a.z,a.a,a.p,false,a.seed);\n    err=max(abs(trace(:,a.cols)-a.ref(:,a.cols)),[],'all');\n    dq=max(abs(q(:)-a.qref(:)));\n    assert(all(isfinite(trace(:,a.cols)),'all') && err<1e-8 && dq<1e-8);\n    save(fullfile(folder,[tag,'.out.mat']),'q','trace','err','dq','-v7');\n    fprintf('%s | Q %.3e | trace %.3e\\n',tag,dq,err);\nend\nfprintf('MATLAB trajectory regression: 6/6 passed.\\n');\nend\n")


def compare(tag, engine, q, m, qref, ref, cols):
    """Compare finite daily entries and routing retention to native C++."""
    assert q.shape==qref.shape and m.shape==ref.shape
    assert np.isfinite(m[:,cols]).all()
    err=np.max(abs(m[:,cols]-ref[:,cols]),axis=0)
    qerr=float(np.max(abs(q-qref)))
    route=np.cumsum(m[:,14:16]-m[:,16:18],axis=0)
    route_ref=np.cumsum(ref[:,14:16]-ref[:,16:18],axis=0)
    routing=float(np.max(abs(route-route_ref)))
    return dict(tag=tag,engine=engine,q_max_mm=qerr,
                trace_max=float(max(err)),routing_storage_max=routing,
                fields=dict(zip([FIELDS[i] for i in cols],map(float,err))),
                status="ok" if max(qerr,max(err),routing)<1e-8 else "failed")


def daily_budget(f, z, a, p, q, m, anchors):
    """Reconstruct the physical daily water budget from captured values.

    Inputs: common forcing/parameter fixture, discharge, trace and
    detached initial anchors (normalized to independent-port order).
    Outputs: daily budget columns, five-band rain/snow/melt and the
    liquid-supply check. Exchange is inferred from the quick-store
    balance rather than an independently instrumented exchange rate.
    """
    plus = len(p) != 10
    lapse = p[27] if plus else np.exp(p[9])
    cold = f[:,1,None]-lapse*((z-(a*z).sum())/1000)-p[6] < 0
    snowfall = cold*f[:,0,None]*p[8]
    rain = (~cold)*f[:,0,None]
    melt = snowfall-np.diff(m[:,:5],axis=0,prepend=np.zeros((1,5)))
    corrected = (rain+snowfall)@a
    route_change = np.sum(m[:,14:16]-m[:,16:18],axis=1)
    if plus:
        u,s,zz,wet,d,gw,r = anchors
        storage = (m[:,:5]@a+m[:,18]+(1-p[9])*m[:,6]
                   +p[9]*m[:,22]+m[:,28]+m[:,12]+m[:,10])
        initial = u+(1-p[9])*s+p[9]*zz+d+gw+r
        et = m[:,20]+(1-p[9])*m[:,9]+p[9]*m[:,25]+m[:,31]+m[:,32]
        exterior,loss = m[:,38],m[:,37]
    else:
        s,r,gw = anchors
        storage = m[:,:5]@a+m[:,6]+m[:,12]+m[:,10]
        initial = s+r+gw
        et = m[:,9]
        exterior = loss = np.zeros(len(f))
    exchange = (np.diff(m[:,10],prepend=r)+m[:,11]
                -m[:,16]-m[:,17]-exterior)
    change = np.diff(storage,prepend=initial)+route_change
    residual = corrected+exterior+exchange-loss-et-change-q
    budget = np.column_stack((corrected,exterior,exchange,loss,et,
                              change,residual))
    return budget,rain,snowfall,melt,(rain+melt)@a-m[:,5]


def summarize():
    """Verify saved trajectory outputs, including MATLAB when available.

    No runtime is started here. The original C++ budget regression is
    an additional reference, and each engine uses its own saved anchors.
    """
    records=[]; missing=[]
    for path in sorted(FIX.glob("*qj.input")):
        tag=path.stem; f,z,a,p,seed=read_fixture(path);f=f[:30]
        cols=BASE if len(p)==10 else PLUS
        with np.load(DEST/(tag+"_cpp.npz")) as x:
            qref,ref=x["q"],x["trace"]
        old=np.load(OUTPUT/"sequential"/(tag.removesuffix("_qj")+
                    "_native_budget_current.npz"))["budget"]
        for engine in ("cpp","python","julia","r","fortran","matlab"):
            if engine=="matlab":
                file=DEST/"matlab_desktop"/(tag+".out.mat")
                if not file.exists():missing.append(tag);continue
                x=loadmat(file);q=x["q"].ravel();m=x["trace"]
                anchorfile=OUTPUT/"matlab_desktop"/("seq_"+tag+".out.mat")
                anchors=loadmat(anchorfile)["anchors"].ravel()
            else:
                x=np.load(DEST/(tag+"_"+engine+".npz"))
                q,m=x["q"],x["trace"]
                anchors=np.load(OUTPUT/"sequential"/(tag+"_"+engine+
                                ".npz"))["anchors"]
            record=compare(tag,engine,q,m,qref,ref,cols)
            b,rain,snowfall,melt,liquid=daily_budget(f,z,a,p,q,m,anchors)
            record.update(budget_max_mm=float(np.max(abs(b-old))),
                          closure_max_mm=float(np.max(abs(b[:,6]))),
                          liquid_balance_max_mm=float(np.max(abs(liquid))))
            if max(record[k] for k in ("budget_max_mm","closure_max_mm",
                                       "liquid_balance_max_mm"))>=1e-8:
                record["status"]="failed"
            np.savez(DEST/(tag+"_"+engine+"_ledger.npz"),budget=b,
                     rain=rain,snowfall=snowfall,melt=melt)
            records.append(record)
    report=dict(fields=FIELDS,records=records,missing_matlab=missing)
    (DEST/"combined_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(f"{sum(r['status']=='ok' for r in records)}/{len(records)} passed; "
          f"{len(missing)} MATLAB fixtures pending.")
    for key in ("q_max_mm","trace_max","routing_storage_max","budget_max_mm",
                "closure_max_mm","liquid_balance_max_mm"):
        print(key,max(r[key] for r in records))
    return int(any(r["status"]!="ok" for r in records))


def main():
    """Run five runtimes and prepare a sixth MATLAB desktop replay."""
    DEST.mkdir(parents=True,exist_ok=True)
    records=[]
    with tempfile.TemporaryDirectory(prefix="sage_trace_",
            dir=Path.home()/"AppData/Local/Temp",ignore_cleanup_errors=True) as tmp:
        w=Path(tmp)
        libs=capture_cpp(w)
        py=prepare_python(w)
        paths=[]
        for path in sorted(FIX.glob("*qj.input")):
            copy=w/path.name;shutil.copy2(path,copy);paths.append(copy)
        j=prepare_julia(w);r,rd=prepare_r(w);exe=prepare_fortran(w)
        julia=next((Path.home()/".julia/juliaup").glob("julia-1.13*/bin/julia.exe"))
        command([julia,"--startup-file=no","--threads=1",j,*paths],w)
        command(["C:/Program Files/R/R-4.6.2/bin/Rscript.exe","--vanilla",rd,r,*paths],w)
        command([exe,*paths],w)
        desktop=DEST/"matlab_desktop";prepare_matlab(desktop)
        for path in paths:
            f,z,a,p,seed=read_fixture(path);f=f[:30]
            tag=path.stem;cols=BASE if len(p)==10 else PLUS
            q,ref=native_trace(libs,f,z,a,p)
            archived=np.load(OUTPUT/"sequential"/(tag+"_cpp.npz"))["q"]
            assert np.max(abs(q-archived))<1e-8
            assert np.isfinite(ref[:,cols]).all()
            np.savez(DEST/(tag+"_cpp.npz"),q=q,trace=ref,fields=FIELDS)
            savemat(desktop/(tag+".mat"),dict(f=f,z=z,a=a,p=p,seed=seed,qref=q,ref=ref,cols=np.asarray(cols)+1))
            py.trace=np.full((30,WIDTH),np.nan)
            out,_=(py.cart10 if len(p)==10 else py.cart27)(f,z,a,p)
            for engine,suffix in (("python",None),("julia",".jtrace"),("r",".rtrace"),("fortran",".ftrace")):
                if suffix:
                    v=np.fromfile(str(path)+suffix,dtype="<f8");u=v[:30];m=v[30:].reshape((30,WIDTH),order="F")
                else:u=np.asarray(out);m=py.trace
                rec=compare(tag,engine,u,m,q,ref,cols);records.append(rec)
                np.savez(DEST/(tag+"_"+engine+".npz"),q=u,trace=m,fields=FIELDS)
                print(tag,engine,rec["status"],rec["trace_max"],flush=True)
    (DEST/"summary.json").write_text(json.dumps(records,indent=2)+"\n")
    return int(any(r["status"]!="ok" for r in records))


if __name__=="__main__":
    raise SystemExit(summarize() if "--summarize" in sys.argv else main())

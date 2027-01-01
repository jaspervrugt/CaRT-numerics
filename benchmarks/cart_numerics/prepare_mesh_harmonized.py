"""Build isolated common-mesh DOP853 implementations, never modifying production kernels.
Trace entries: zero, original segment duration, then signed normalized trial endpoints
(positive means accepted, negative means rejected); +1 ends a segment. All solvers
still evaluate embedded errors and controller factors; decisions and endpoints are replayed.
"""
from pathlib import Path
import shutil
P=Path(__file__).resolve().parent; D=P/'mesh_harmonized'; S=P/'strict_harmonized'; D.mkdir(exist_ok=True)
def write(name,s): (D/name).write_text(s,encoding='utf-8')
def rep(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
for name in ['cart_python_ode.py','plus_python.py','dop853_coefficients.R','dop853_coefficients.jl','CoupledCaRT.jl','cart.jl','cartplus.jl','dop853.inc']:
    shutil.copy2(S/name,D/name)
shutil.copytree(S/'native',D/'native',dirs_exist_ok=True)
h=D/'native/models/CaRTPlus/cartplus_runge_kutta.hpp';s=h.read_text()
s=rep(s,'inline unsigned long long strict_counts[3] = {0,0,0};','''inline unsigned long long strict_counts[3] = {0,0,0};
inline int mesh_mode=0;
inline std::vector<double> mesh_trace;
inline std::size_t mesh_pos=0;
inline double mesh_read(){if(mesh_pos>=mesh_trace.size())throw std::runtime_error("mesh exhausted");return mesh_trace[mesh_pos++];}
''')
s=rep(s,'    bool rejected = false;\n    for (int trial = 0; t < dt; ++trial) {','''    bool rejected = false;
    if(mesh_mode==1){mesh_trace.push_back(0);mesh_trace.push_back(dt);}
    if(mesh_mode==2){if(mesh_read()!=0 || std::abs(mesh_read()-dt)>1e-8)throw std::runtime_error("mesh segment mismatch");}
    for (int trial = 0; t < dt; ++trial) {''')
s=rep(s,'        const double end = t + bounded_step(h, dt-t);\n        h = end-t;','''        double recorded=mesh_mode==2?mesh_read():0.;
        const double end = mesh_mode==2?std::abs(recorded)*dt:std::min(dt,t+bounded_step(h,dt-t));
        h = end-t;
        if(h<=0 || end>dt)throw std::runtime_error("invalid mesh trial");''')
s=rep(s,'        if (error < 1) {\n            ++strict_counts[0];','''        if(mesh_mode==1)mesh_trace.push_back(error<1?end/dt:-end/dt);
        if (mesh_mode==2?recorded>0:error<1) {
            ++strict_counts[0];''')
h.write_text(s)
p=D/'native/models/CaRTPlus/cartplus_continuous.cpp';s=p.read_text();s=rep(s,'#ifndef CART24_ODE\n    if (solver == 1 || solver >= 7)\n#endif\n        while (pilot_end > 0 && !f[4*(pilot_end-1)+3]) --pilot_end;','    while (pilot_end > 0 && !f[4*(pilot_end-1)+3]) --pilot_end;');p.write_text(s)
for f in [D/'native/models/CaRTPlus/cartplus_continuous.cpp',D/'native/models/cart/cart_ode.cpp']:
    with f.open('a') as o:o.write('''
extern "C" __declspec(dllexport) void mesh_record(){using namespace cartplus::continuous;mesh_mode=1;mesh_trace.clear();mesh_pos=0;}
extern "C" __declspec(dllexport) std::size_t mesh_size(){return cartplus::continuous::mesh_trace.size();}
extern "C" __declspec(dllexport) void mesh_copy(double* dest){using namespace cartplus::continuous;std::copy(mesh_trace.begin(),mesh_trace.end(),dest);}
extern "C" __declspec(dllexport) void mesh_load(const double* src,std::size_t n){using namespace cartplus::continuous;mesh_mode=2;mesh_trace.assign(src,src+n);mesh_pos=0;}
extern "C" __declspec(dllexport) std::size_t mesh_used(){return cartplus::continuous::mesh_pos;}
''')
s=(S/'matched_dop853.py').read_text();s=rep(s,'COUNTS = np.zeros(3, dtype=np.int64)','''COUNTS = np.zeros(3, dtype=np.int64)
TRACE = None
POS = 0
def load_mesh(trace):
    global TRACE,POS
    TRACE=trace;POS=0
def read_mesh():
    global POS
    v=TRACE[POS];POS+=1;return v''')
s=rep(s,'    rejected = False\n    for _ in range(100000):','''    rejected = False
    if TRACE is not None:
        if read_mesh()!=0 or abs(read_mesh()-dt)>1e-8: raise RuntimeError('mesh segment mismatch')
    for _ in range(100000):''')
s=rep(s,'        stop = min(dt,t+h)','        trial=read_mesh() if TRACE is not None else None\n        stop=abs(trial)*dt if trial is not None else min(dt,t+h)')
s=rep(s,"        if h <= 0 or h < 10*(np.nextafter(t,dt+1)-t): raise RuntimeError('step underflow')","        if not (0 < h and stop <= dt): raise RuntimeError('invalid mesh/integration step')");s=rep(s,'        trial=read_mesh() if TRACE is not None else None',"        if TRACE is None and h < 10*(np.nextafter(t,dt+1)-t): raise RuntimeError('step underflow')\n        trial=read_mesh() if TRACE is not None else None")
s=rep(s,'        if err<1:','        if (trial>0 if trial is not None else err<1):');write('matched_dop853.py',s)
s=(S/'integration.jl').read_text();s=rep(s,'const STRICT_COUNTS=zeros(Int,3)','''const STRICT_COUNTS=zeros(Int,3)
const MESH=Ref(Float64[])
const MESH_POS=Ref(0)
readmesh()=(MESH_POS[]+=1;MESH[][MESH_POS[]])''');s=rep(s,'    rejected = false\n    for _ in 1:100000\n        h >= 10(nextfloat(t)-t) || break\n        endpoint = min(dt, t+h)','''    rejected = false
    replay=!isempty(MESH[])
    if replay
        readmesh()==0 && abs(readmesh()-dt)<=1e-8 || error("mesh segment mismatch")
    end
    for _ in 1:100000
        trial=replay ? readmesh() : 0.0
        endpoint=replay ? abs(trial)*dt : min(dt,t+h)''');s=rep(s,'        STRICT_COUNTS[3]+=12\n        if err < 1','        STRICT_COUNTS[3]+=12\n        if replay ? trial>0 : err<1');write('integration.jl',s)
s=(S/'benchmark.jl').read_text();s=rep(s,'        function run(forcing)\n','''        meshfile=replace(path,r"\\.input$"=>".mesh")
        trace=open(meshfile) do io; read!(io,Vector{Float64}(undef,filesize(meshfile)÷8));end
        function run(forcing; replay=true)
            CoupledCaRT.MESH[]=replay ? trace : Float64[]
            CoupledCaRT.MESH_POS[]=0
''');s=rep(s,'            return isnothing(chain) ? result','            replay && CoupledCaRT.MESH_POS[]!=length(trace) && error("mesh not fully used")\n            return isnothing(chain) ? result');s=rep(s,'            run(warm)','            run(warm;replay=false)');write('benchmark.jl',s)
s=(S/'cart.R').read_text();s=s.replace('cart_sim <- function(', 'cart_sim <- function(',1);print(s.splitlines()[0:8]);
# R: optional trace stored outside timed call; cursor belongs to each invocation.
s=rep(s,'  accepted<-0L; rejected_count<-0L; segments<-0L','  accepted<-0L; rejected_count<-0L; segments<-0L; mesh_pos<-0L\n  readmesh<-function(){mesh_pos<<-mesh_pos+1L; if(mesh_pos>length(mesh))stop("mesh exhausted");mesh[mesh_pos]}');s=rep(s,'    for(trial in seq_len(100000L)) {\n      stop<-min(dt,t+h);','    if(!is.null(mesh)){if(readmesh()!=0||abs(readmesh()-dt)>1e-8)stop("mesh segment mismatch")}\n    for(trial in seq_len(100000L)) {\n      endpoint<-if(is.null(mesh)) NA_real_ else readmesh();stop<-if(is.null(mesh))min(dt,t+h) else abs(endpoint)*dt;');s=rep(s,'if(is.finite(err)&&err<1) { accepted','if(if(is.null(mesh))is.finite(err)&&err<1 else endpoint>0) { accepted');s=rep(s,'list(q=out[,1],j=J,steps=', 'if(!is.null(mesh)&&mesh_pos!=length(mesh))stop("mesh not fully used");list(q=out[,1],j=J,steps=');
# tolerate exact signature formatting
import re
s,n=re.subn(r'(cart_sim\s*<-\s*function\([^\n]*?)(\)\s*\{)',r'\1,mesh=NULL\2',s,count=1);assert n==1;write('cart.R',s)
s=(S/'benchmark.R').read_text();s=rep(s,'run<-function(ff)cart_sim(ff,z,a,p,width>0,tol[1],tol[2],chain)','con<-file(args[6],"rb");mesh<-readBin(con,"double",file.info(args[6])$size/8,size=8,endian="little");close(con)\nrun<-function(ff,replay=TRUE)cart_sim(ff,z,a,p,width>0,tol[1],tol[2],chain,if(replay)mesh else NULL)');s=rep(s,'invisible(run(f[1:min(8,nrow(f)),,drop=FALSE]))','invisible(run(f[1:min(8,nrow(f)),,drop=FALSE],FALSE))');write('benchmark.R',s)
# Fortran and MATLAB in the same mesh convention.
for plus in (False,True):
    s=(S/'cartplus.f90' if plus else P/'current_fortran/cart10_harmonized.f90').read_text()
    if not plus:
        s=rep(s,' integer,parameter::m=16,ns=8+3*m',' integer,parameter::m=16,ns=8+3*m\n integer::counts(3)=0')
        s=rep(s,'call rates(y,k(:,1));steps=0','call rates(y,k(:,1));steps=0;counts(3)=counts(3)+1')
        s=rep(s,'   if(err<1)then\n     y=next;','   counts(3)=counts(3)+12\n   if(err<1)then\n     counts(1)=counts(1)+1\n     y=next;')
        s=rep(s,'   else\n     rejected=.true.\n   endif\n   h=h*factor','   else\n     counts(2)=counts(2)+1\n     rejected=.true.\n   endif\n   h=h*factor')
        s=rep(s,'   call system_clock(t0,tickrate);call simulate','   counts=0;call system_clock(t0,tickrate);call simulate')
        s=rep(s,"   print *, 'rep',i,times(i)","   print *, 'rep',i,times(i),'counts',counts")
    s=rep(s,' integer::counts(3)=0',' integer::counts(3)=0,mesh_pos=0\n real(dp),allocatable::mesh(:)\n logical::replay=.false.')
    s=rep(s,' t=0;h=min(dt,.001_dp);rejected=.false.;call rates(y,k(:,1));steps=0;counts(3)=counts(3)+1',''' t=0;h=min(dt,.001_dp);rejected=.false.;call rates(y,k(:,1));steps=0;counts(3)=counts(3)+1
 if(replay)then
   if(mesh_pos+2>size(mesh))error stop 'mesh exhausted'
   if(mesh(mesh_pos+1)/=0.or.abs(mesh(mesh_pos+2)-dt)>1e-8_dp)error stop 'mesh segment mismatch'
   mesh_pos=mesh_pos+2
 endif''')
    s=rep(s,"   stop=min(dt,t+h);h=stop-t;if(h<=0)error stop 'step underflow'","""   if(replay)then
     mesh_pos=mesh_pos+1
     if(mesh_pos>size(mesh))error stop 'mesh exhausted'
     stop=abs(mesh(mesh_pos))*dt
   else
     stop=min(dt,t+h)
   endif
   h=stop-t;if(h<=0)error stop 'step underflow'""")
    s=rep(s,'   if(err<1)then','   if(replay)then\n     if(mesh(mesh_pos)>0)then\n       err=0\n     else\n       err=2\n     endif\n   endif\n   if(err<1)then')
    s=rep(s,' character(1024)::input,output,arg,chainfile',' character(1024)::input,output,arg,chainfile,meshfile')
    s=rep(s,' integer(int64)::t0,t1,tickrate',' integer(int64)::t0,t1,tickrate,nbytes')
    s=rep(s,' allocate(out(nuse),q(nuse),jac(nuse,L),returned(nuse,nret));times=0',''' call get_command_argument(5,meshfile)
 inquire(file=trim(meshfile),size=nbytes)
 allocate(mesh(nbytes/8));open(newunit=u,file=trim(meshfile),access='stream',form='unformatted',status='old');read(u)mesh;close(u)
 replay=.true.
 allocate(out(nuse),q(nuse),jac(nuse,L),returned(nuse,nret));times=0''')
    s=rep(s,'   counts=0;call system_clock(t0,tickrate);call simulate','   counts=0;mesh_pos=0;call system_clock(t0,tickrate);call simulate')
    s=rep(s,'   call system_clock(t1);times(i)=','   if(mesh_pos/=size(mesh))error stop "mesh not fully used"\n   call system_clock(t1);times(i)=')
    write('cartplus.f90' if plus else 'cart10.f90',s)
for plus in (False,True):
    s=(S/'cartplus42_strict.m' if plus else P/'current_matlab/cart10_analytic.m').read_text()
    if plus:
        s=rep(s,'cartplus42_strict(f,z,a,p,withJac,rtol,atol,chain)','cartplus42_mesh(f,z,a,p,withJac,rtol,atol,chain,mesh)')
        s=rep(s,'counts=zeros(1,3);','counts=zeros(1,3);pos=0;')
        s=rep(s,'        for trial=1:100000\n            stop=min(1,t+h);','        if ~isempty(mesh),assert(mesh(pos+1)==0 && abs(mesh(pos+2)-1)<1e-8);pos=pos+2;end\n        for trial=1:100000\n            if isempty(mesh),endpoint=0;stop=min(1,t+h);else,pos=pos+1;endpoint=mesh(pos);stop=abs(endpoint);end;')
        s=rep(s,'counts(3)=counts(3)+12;if err<1,','counts(3)=counts(3)+12;if (~isempty(mesh)&&endpoint>0)||(isempty(mesh)&&err<1),')
        s=rep(s,'if withJac,J=J*chain;end;','if withJac,J=J*chain;end;if ~isempty(mesh),assert(pos==numel(mesh));end;')
    else:
        s=rep(s,'function [q,J] = cart10_analytic(f,z,a,p,withJac,rtol,atol)','function [q,J,counts] = cart10_mesh(f,z,a,p,withJac,rtol,atol,mesh)')
        s=rep(s,'L=1+10*withJac;','L=1+10*withJac;counts=zeros(1,3);pos=0;')
        s=rep(s,'J=out(:,2:end);','J=out(:,2:end);if ~isempty(mesh),assert(pos==numel(mesh));end;')
        s=rep(s,'t=0;h=min(dt,.001);rejected=false;','t=0;h=min(dt,.001);rejected=false;counts(3)=counts(3)+1;\n        if ~isempty(mesh),assert(mesh(pos+1)==0 && abs(mesh(pos+2)-dt)<1e-8);pos=pos+2;end')
        s=rep(s,'            stop=min(dt,t+h);','            if isempty(mesh),endpoint=0;stop=min(dt,t+h);else,pos=pos+1;endpoint=mesh(pos);stop=abs(endpoint)*dt;end;')
        s=rep(s,'            if err<1,y=next;','            counts(3)=counts(3)+12;if (~isempty(mesh)&&endpoint>0)||(isempty(mesh)&&err<1),counts(1)=counts(1)+1;y=next;')
        s=rep(s,'else,rejected=true;end;h=h*factor;','else,counts(2)=counts(2)+1;rejected=true;end;h=h*factor;')
    write('cartplus42_mesh.m' if plus else 'cart10_mesh.m',s)
s=(D/'cart_python_ode.py').read_text();s=rep(s,'        for interval, (rain, temperature, pet, _) in enumerate(f):','        pilot_end=np.flatnonzero(f[:,3])[-1]+1 if pilot else len(f)\n        for interval, (rain, temperature, pet, _) in enumerate(f[:pilot_end]):');s=rep(s,'mean = recharge[train].sum()/durations[train].sum()','mean = recharge[train[:len(recharge)]].sum()/durations[train].sum()');s=rep(s,'dg[train].sum(axis=0)','dg[train[:len(dg)]].sum(axis=0)');write('cart_python_ode.py',s)




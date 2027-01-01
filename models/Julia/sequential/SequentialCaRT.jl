# CaRT numerical paper: model implementation.
# INPUT ARGUMENTS:
# f : Daily forcing [precipitation, temperature, PET, training].
# z, a : Five elevation-band heights (m) and area fractions.
# p : Ten CaRT or 37 decoded CaRT+ model coordinates.
# OUTPUT ARGUMENTS:
# q : Simulated discharge (mm per reporting interval).
# J : Analytical discharge Jacobian in the input coordinates.
# Spin-up anchors are held fixed in derivative replays.

# Independent daily sequential model ports from the current native
# operators.
module SequentialCaRT
include("integration.jl")
using Statistics
Base.isless(x::Tangent,y::Tangent)=isless(x.value,y.value)
Base.isless(x::Real,y::Tangent)=isless(x,y.value)
Base.isless(x::Tangent,y::Real)=isless(x.value,y)

rel(s,c)=-s*expm1(-.25*log1p(c*s^4))
sig(x)=x>=0.0 ? 1/(1+exp(-x)) : exp(x)/(1+exp(x))
bound(x)=min(max(x,0.),1.)
function snow(f,z,a,tt,cf,sf,lapse,rp=zero(cf))
    T=typeof(cf);
    n=size(f,1);
    s=zeros(T,5);
    out=zeros(T,n)
    mean=sum(a.*z)
    for i=1:n,k=1:5
        warm=f[i,2]-lapse*((z[k]-mean)/1000)-tt
        cold=warm<0.
        if cold;
        s[k]+=sf*f[i,1];
        end
        melt=cold ? zero(T) : cf*warm+rp*f[i,3]
        flux=melt*(melt>s[k] ? s[k]/melt : 1.)
        s[k]=max(s[k]-flux,0.)
        out[i]+=a[k]*(flux+(cold ? 0. : f[i,1]))
    end
    out
end
function route(v,b,sym)
    T=eltype(v)
    function F(t)
        t<=0 && return zero(b)
        u=t/b
        if !sym;
        return u>1 ? t-b*(1-1/3.5) : b*u^3.5/3.5;
        end
        u<=1 && return b*u^3.5/7
        u<2 ? t-b+b*(2-u)^3.5/7 : t-b
    end
    n=ceil(Int,primal(b)*(sym ? 2 : 1))+1
    w=[F(i+1)-2*F(i)+F(i-1) for i=0:n-1]
    out=zeros(T,length(v))
    for i in eachindex(v), k=1:min(i,n);
    out[i]+=w[k]*v[i-k+1];
    end
    out
end
function groundwater(s,g,r)
    g=max(g,0.);
    y=g*r
    comp=y<.04 ? y*(1/3-y*(2/15-y*(17/315-y*62/2835))) : 1-tanh(y^.5)/y^.5
    ratio=1-comp;
    den=1+r*s*ratio
    (s+g*ratio)/den,(r*s*s*ratio+y*s*ratio+g*comp)/den
end
function cart10(f,z,a,p,fixed)
    T=eltype(p);
    n=size(f,1);
    lc,x4,lx3,ltau,x2,rkp,tt,lcf,sf,lgam=p
    c,x3,tau,cf,lapse=exp.((lc,lx3,ltau,lcf,lgam))
    liquid=snow(f,z,a,tt,cf,sf,lapse);
    half=.5*(4/9)^4*exp(rkp)/c^4
    function prodstore(s,steps,spin)
        d=zeros(T,steps);
        g=zeros(T,steps)
        for i=1:steps
            if spin;
            s-=rel(s,half);
            end
            pn=max(liquid[i]-f[i,3],0.);
            en=max(f[i,3]-liquid[i],0.)
            v=s/c;
            tp=tanh(pn/c);
            te=tanh(en/c)
            add=c*(1-v*v)*tp/(1+v*tp);
            evap=s*(2-v)*te/(1+(1-v)*te)
            s=s-evap+add;
            g[i]=rel(s,spin ? half : 2*half);
            s-=g[i];
            d[i]=pn-add
        end
        s,d,g
    end
    s0=isnothing(fixed) ? prodstore(.7*c,min(n,1460),true)[1] : convert(T,
        fixed[1])
    _,d,g=prodstore(s0,n,false);
    main=route(d,x4,false);
    bypass=route(d,x4,true);
    h=.5/x3^4
    function chain10(s,u,v,e,h,ns)
        q=zero(s);
        d=zero(s)
        for _=1:ns
            before=rel(s,h);
            s-=before;
            x=e*(s/x3)^3.5
            m=max(s+.5*(u+.9*x),0.);
            x=e*(m/x3)^3.5
            s=max(s+u+.9*x,0.);
            after=rel(s,h);
            s-=after
            direct=max(v+(1-.9)*x,0.);
            d+=direct;
            q+=before+after+direct
        end
        s,q,d
    end
    function quick(s,i)
        u=.9*main[i];
        v=(1-.9)*bypass[i]
        fine=chain10(s,u/4,v/4,x2/4,h/4,4);
        coarse=chain10(s,u/2,v/2,x2/2,h/2,2)
        nxt,q,d=(4 .*fine .-coarse)./3
        if x2<=0. && (nxt<0. || d<0. || q<d || d>v || nxt+q-d>s+u);
        nxt,q,d=fine;
        end
        max(nxt,0.),q
    end
    if isnothing(fixed)
        r=.5*x3
        for i=1:min(n,730);
        r,_=quick(r,i);
        end
        r0=r
    else;
    r0=convert(T,fixed[2]);
    end
    train=f[:,4].!=0.;
    gb=max(sum(g[train])/sum(train),1e-6);
    rate=1/(gb*tau*tau)
    w0=isnothing(fixed) ? gb*tau : convert(T,fixed[3]);
    w=w0;
    r=r0;
    out=zeros(T,n)
    for i=1:n
        r,q=quick(r,i);
        w,qg=groundwater(w,g[i],rate);
        out[i]=q+qg
    end
    out,(s0,r0,w0)
end
function surface(s,rain,demand,cap,b)
    net=rain-demand;
    eb=-expm1(-b);
    free=s*(1-eb)+net*eb/b
    over=net>=0. && free>cap;
    spill=max(net-b*cap,1e-12)
    tc=min(log1p(b*max(cap-s,0.)/spill)/b,1.)
    t0=log1p(b*s/max(-net,1e-12))/b;
    empty=net<0. && t0<1.
    t=over ? tc : empty ? t0 : 1.;
    x=b*t
    psi=x<.05 ? x*(.5-x*(1/6-x*(1/24-x/120))) : 1+expm1(-x)/x
    drainage=-s*expm1(-x)+net*t*psi+(over ? b*cap*(1-tc) : 0.)
    overflow=over ? spill*(1-tc) : 0.;
    ev=empty ? demand*t0+rain*(1-t0) : demand
    (over ? cap : empty ? zero(s) : free),overflow+drainage,max(demand-ev,
        0.)
end
function pareto(s,rain,demand,cap,perc,shape,net)
    input=net ? max(rain-demand,0.) : rain
    pot=net ? max(demand-rain,0.) : demand
    inter=net ? min(rain,demand) : 0.
    def=max(1-bound(s/cap),1e-7);
    ex=shape+1
    ratio=input/(ex*cap*exp(log(def)/ex))
    retained=min(ratio>=1. ? cap*def : -cap*def*expm1(ex*log1p(-ratio)),
        input)
    d2=def*def;
    resp=tanh(pot/cap)
    ev=min(cap*(1-d2)*resp/(1+d2/def*resp),s)
    s+=retained-ev;
    g=rel(s,perc/cap^4)
    s-g,input-retained,g,ev+inter
end
decay(r)=r<1e-3 ? r*(1-r/2+r*r/6) : -expm1(-r)
function zone(s,rain,demand,c,t)
    v=s/c;
    rec=1/t;
    inp=max(rain-demand,0.)
    if demand>rain
        d=(demand-rain)/c;
        rate=2*d+rec;
        de=decay(rate);
        x=v*(d/rate)*de
        nxt=v*(1-de)/(1-x);
        fac=abs(primal(x))<1e-3 ? 1+x/2+x*x/3 : -log1p(-x)/x
        integ=v*(de/rate)*fac;
        run=zero(s)
    else
        wet=inp/c;
        rate=(rec*rec+4*wet*wet)^.5;
        eq=2*wet/(rec+rate)
        den=2*wet*v+rec+rate;
        ratio=2*wet*(v-eq)/den;
        de=decay(rate)
        nxt=eq+(v-eq)*(1-ratio)*(1-de)/(1-ratio*(1-de))
        y=ratio*de/(1-ratio);
        fac=abs(primal(y))<1e-3 ? 1-y/2+y*y/3 : log1p(y)/y
        integ=eq+2*(v-eq)*de/(den*(1-ratio))*fac
        run=inp-c*(nxt-v)-c*rec*integ
    end
    q=c*rec*integ;
    c*nxt,run,q,rain-run-q-(c*nxt-s)
end
function channel(q,c)
    q<0. && return q
    x=q/c;
    x<.001 ? .5*q*x : q+c*expm1(-x)
end
function soilheat(f,tg)
    n=size(f,1);
    mean=Statistics.mean(f[f[:,4].!=0.,2]);
    ground=fill(mean,n);
    d=zeros(n)
    old=0.;
    oldd=0.;
    t=primal(tg)
    for k=1:min(n,365)
        v=ccall((:erfc,Base.Math.libm),Cdouble,(Cdouble,),sqrt(t/k))
        dv=-exp(-t/k)/sqrt(pi*t*k)
        for i=k:n
            an=f[i-k+1,2]-mean;
            ground[i]+=(v-old)*an;
            d[i]+=(dv-oldd)*an
        end
        old=v;
        oldd=dv
    end
    tg isa Tangent ? [chain(x,tg,y) for (x,y) in zip(ground,d)] : ground
end
function cart27(f,z,a,p,fixed)
    T=eltype(p);
    n=size(f,1);
    spin=min(n,1460)
    c,x4,x3,tau,x2,kp,tt,cf,sfcf,w,cz,tz,kv,le,b,cu,tu,loss,cd,gamma,j,rp,
        pstar,af,ct,tth,lams,lapse,amin,thc,sth,tf,sf,tg,tv,sv,tauv=p
    kp=(4/9)^4*kp;
    veg=[sig((t-tv)/sv) for t in f[:,2]]
    year=min(n,365);
    start=sum(v/year for v in veg[1:year]);
    mem=zero(T);
    demand=zeros(T,n)
    de=exp(-1/tauv);
    gain=1-de;
    tail=gain*exp(-2048/tauv)
    for i=1:n
        mem=de*mem+gain*(veg[i]-start)
        if i>2048;
        mem-=tail*(veg[i-2048]-start);
        end
        demand[i]=f[i,3]*(1-kv*(1-bound(start+mem)))
    end
    liquid=snow(f,z,a,tt,cf,sfcf,lapse,rp);
    heat=soilheat(f,tg)
    function upstream(u,s,z,wet,i)
        u,rain,e=surface(u,liquid[i],demand[i],cu,1/tu);
        excess=channel(max(rain-e,0.),pstar)
        sb=s;
        wb=wet;
        s,rr,gg,ev=pareto(s,rain-excess,e,c,kp,b,true)
        z,zr,zq,ze=zone(z,rain-excess,e,cz,tz);
        wet=zone(wet,rain-excess,e,ct,tth)[1]
        act=amin+(1-amin)*sig((.5*(wb+wet)/ct-thc+lams*bound(.5*(sb+s)/
            c))/sth)
        u,s,z,wet,(1-w)*rr+w*zr+excess,(1-w)*gg,max(e-((1-w)*ev+w*ze),0.),
            w*zq,act
    end
    if isnothing(fixed)
        u,s,zz,wet=.5*cu,.7*c,.3*cz,.3*ct
        for i=1:spin;
        u,s,zz,wet=upstream(u,s,zz,wet,i)[1:4];
        end
        anchors=(u,min(s,c),zz,wet)
    else;
    anchors=map(x->convert(T,x),fixed[1:4]);
    end
    u,s,zz,wet=anchors
    run=zeros(T,n);
    g=zeros(T,n);
    rem=zeros(T,n);
    slow=zeros(T,n);
    active=zeros(T,n)
    for i=1:n;
    u,s,zz,wet,run[i],g[i],rem[i],slow[i],active[i]=upstream(u,s,zz,wet,i);
    end
    dep(d,i)=pareto(d,run[i],rem[i],cd,0.,1.,false)
    if isnothing(fixed)
        d=.5*cd
        for i=1:spin;
        d=dep(d,i)[1];
        end
        d0=d
    else;
    d0=convert(T,fixed[5]);
    end
    d=d0
    for i=1:n;
    d,run[i],add,ev=dep(d,i);
    g[i]+=add;
    rem[i]=max(rem[i]-ev,0.);
    end
    train=f[:,4].!=0.;
    gb=max(sum(g[train])/sum(train),1e-6);
    rate=1/(gb*tau*tau)
    gw0=isnothing(fixed) ? gb*tau : convert(T,fixed[6]);
    gw=gw0
    for i=1:n
        uptake(s)=-s*expm1(-.5*le*rem[i]/(s*exp(-.25*le*rem[i]/(s+gw0))+
            gw0))
        gw-=uptake(gw);
        gw,q=groundwater(gw,g[i],rate);
        gw-=uptake(gw);
        slow[i]+=q
    end
    bypass=[r*gamma*v for (r,v) in zip(run,active)];
    routed=route(run-bypass,x4,false);
    direct=route(bypass,x4,true)
    mult=[log(active[i])-log(10.)*247.8*(1/(max(heat[i],0.)+133.15)-1/
        153.15)-af*sig((tf-f[i,2])/sf) for i=1:n]
    release=.25/x3^4;
    exchange=x2*(30/x3)^3.5
    function quick(s,i)
        u=routed[i]+.9*j;
        v=direct[i]+.1*j
        function chain27(s,ns)
            q=zero(s);
            a=u/ns;
            b=v/ns;
            e=exchange/ns;
            h=.5*release/ns
            lrel(s)=-s*expm1(-log1p(4*h*exp(6*tanh(mult[i]/6))*s^4)/4)
            for _=1:ns
                q1=lrel(s);
                s-=q1
                e1=e*(max(s,0.)/30)^3.5
                ex=e*(max(s+.5*(a+.9*e1),0.)/30)^3.5
                nxt=max(s+a+.9*ex,0.);
                d=max(b+.1*ex,0.)
                q2=lrel(nxt);
                s=nxt-q2;
                q+=q1+q2+d
            end
            s,q
        end
        fine=chain27(s,4);
        coarse=chain27(s,2);
        nxt,q=(4 .*fine .-coarse)./3
        nxt+max(-nxt,0.),q
    end
    if isnothing(fixed)
        r=.5*x3
        for i=1:min(n,730);
        r,_=quick(r,i);
        end
        r0=r
    else;
    r0=convert(T,fixed[7]);
    end
    r=r0;
    out=zeros(T,n)
    for i=1:n;
    r,q=quick(r,i);
    out[i]=channel(q+slow[i],loss);
    end
    out,(anchors...,d0,gw0,r0)
end
# Simulate daily CaRT or CaRT+ with the sequential interval maps.
# INPUT ARGUMENTS:
# f: N-by-4 daily driving data (P, T, PET, training indicator).
# z, a: Five elevation-band heights (m) and area fractions.
# p: Ten encoded or 37 physical model coordinates.
# joint: True to calculate analytical forward sensitivities.
# OUTPUT ARGUMENTS:
# q: Daily discharge depths (mm); J: native parameter Jacobian.
function simulate(f,z,a,p,joint)
    solve=length(p)==10 ? cart10 : cart27
    q,anchors=solve(f,z,a,p,nothing)
    joint || return q,zeros(length(q),0)
    seeded=seed_parameters(p,ntuple(i->(i,1.),length(p)))
    out,_=solve(f,z,a,seeded,anchors)
    q,[out[i].slope[k] for i=eachindex(q), k=eachindex(p)]
end
end





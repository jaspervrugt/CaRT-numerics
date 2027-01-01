"""Independent daily sequential ports of cart_daily.cpp and cart27.cpp.

No native solver calls. Exact tangents use the Python forward scalar,
with spin-up anchors detached, as in the native reference.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.special import erfc

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/ \
    'Native/models/CaRTPlus'))
from cartplus_uniform_python import (Tangent, primal, release, pareto,
    groundwater_step, quick_step, hydrograph, surface_series)

Tangent.sqrt = lambda self: self**.5

# Stable logistic response
#
# INPUT ARGUMENTS:
# x: scalar or forward tangent.
#
# OUTPUT ARGUMENTS:
# Bounded response.
def logistic(x):
    if x>=0:
        return 1/(1+np.exp(-x))
    y=np.exp(x)
    return y/(1+y)

# Partition and melt precipitation in five elevation bands.
#
# INPUT ARGUMENTS:
# f: daily forcing; z, a: heights and fractions; threshold: rain/snow
#   temperature; cf: melt factor; sf: snowfall correction; lapse: lapse
#   rate; rp: PET-related melt coefficient.
#
# OUTPUT ARGUMENTS:
# Area-weighted liquid supply series (mm).
def snow_series(f,z,a,threshold,cf,sf,lapse,rp=0.):
    snow=[0.]*5;
    out=[];
    mean=sum(a[k]*z[k] for k in range(5))
    for rain,temp,pet,_ in f:
        liquid=0.
        for k in range(5):
            warm=temp-lapse*((z[k]-mean)/1000)-threshold
            cold=warm<0
            if cold:
                snow[k]+=sf*rain
            melt=0. if cold else cf*warm+rp*pet
            flux=melt*(snow[k]/melt if melt>snow[k] else 1.)
            snow[k]=max(snow[k]-flux,0.)
            liquid+=a[k]*(flux+(0. if cold else rain))
        out.append(liquid)
    return out

# Sequential CaRT interval model.
#
# INPUT ARGUMENTS:
# f: daily forcing; z, a: band inputs; p: 10 encoded parameters; fixed:
#   optional detached spin-up anchors.
#
# OUTPUT ARGUMENTS:
# Discharge and three initial stores.
def cart10(f,z,a,p,fixed=None):
    lc,x4,lx3,ltau,x2,rkp,tt,lcf,sf,lgam=p
    c,x3,tau,cf,gamma=map(np.exp,(lc,lx3,ltau,lcf,lgam))
    kp=(4/9)**4*np.exp(rkp)
    liquid=snow_series(f,z,a,tt,cf,sf,gamma)
    n=len(f);
    half=.5*kp/c**4
    # Advance the production store through the requested intervals.
    #
    # INPUT ARGUMENTS:
    # s: initial storage; steps: interval count; spin: spin-up mode.
    #
    # OUTPUT ARGUMENTS:
    # Ending storage, direct runoff, recharge.
    def production(s,steps,spin):
        direct=[];
        recharge=[]
        for i in range(steps):
            if spin:
                s-=release(s,half)
            pn=max(liquid[i]-f[i,2],0.);
            en=max(f[i,2]-liquid[i],0.)
            v=s/c;
            tp=np.tanh(pn/c);
            te=np.tanh(en/c)
            add=c*(1-v*v)*tp/(1+v*tp)
            evap=s*(2-v)*te/(1+(1-v)*te)
            s=s-evap+add
            g=release(s,half if spin else 2*half);
            s-=g
            direct.append(pn-add);
            recharge.append(g)
        return s,direct,recharge
    s0=production(.7*c,min(n,1460),True)[0] if fixed is None else fixed[0]
    _,direct,recharge=production(s0,n,False)
    main=hydrograph(direct,x4,1.,False);
    bypass=hydrograph(direct,x4,1.,True)
    h=.5/x3**4
    # Advance quick storage and bypass through split substeps.
    #
    # INPUT ARGUMENTS:
    # s: initial storage; u, v: branch inputs; e: exchange; half: release
    #   coefficient; steps: substep count.
    #
    # OUTPUT ARGUMENTS:
    # Updated storage, discharge and bypass.
    def chain(s,u,v,e,half,steps):
        flow=direct=0.
        for _ in range(steps):
            before=release(s,half);
            s-=before
            x=e*(s/x3)**3.5
            m=max(s+.5*(u+.9*x),0.)
            x=e*(m/x3)**3.5
            s=max(s+u+.9*x,0.)
            after=release(s,half);
            s-=after
            d=max(v+(1-.9)*x,0.);
            direct+=d;
            flow+=before+after+d
        return s,flow,direct
    # Evaluate the quick-store update.
    #
    # INPUT ARGUMENTS:
    # s or r: current quick storage; i: zero-based daily index.
    #
    # OUTPUT ARGUMENTS:
    # Updated storage and discharge terms.
    def quick(s,i):
        u,v=.9*main[i],(1-.9)*bypass[i]
        fine=chain(s,u/4,v/4,x2/4,h/4,4)
        coarse=chain(s,u/2,v/2,x2/2,h/2,2)
        nxt,q,d=[(4*x-y)/3 for x,y in zip(fine,coarse)]
        if x2<=0 and (nxt<0 or d<0 or q<d or d>v or nxt+q-d>s+u):
            nxt,q,d=fine
        return max(nxt,0.),q
    if fixed is None:
        r=.5*x3
        for i in range(min(n,730)):
            r,_=quick(r,i)
        r0=r
    else:
        r0=fixed[1]
    gbar=max(sum(g for g,t in zip(recharge,f[:,3]) if t)/sum(f[:,3]!=0), \
        1e-6)
    w0=gbar*tau if fixed is None else fixed[2]
    w,r=w0,r0;
    rate=1/(gbar*tau*tau);
    out=[]
    for i,g in enumerate(recharge):
        r,q=quick(r,i)
        g=max(g,0.);
        y=g*rate
        comp=y*(1/3-y*(2/15-y*(17/315-y*62/2835))) if y<.04 else 1- \
            np.tanh(np.sqrt(y))/np.sqrt(y)
        ratio=1-comp;
        den=1+rate*w*ratio
        out.append(q+(rate*w*w*ratio+y*w*ratio+g*comp)/den)
        w=(w+g*ratio)/den
    return out,(s0,r0,w0)

# Stable exponential decrement.
#
# INPUT ARGUMENTS:
# r: dimensionless decay argument.
#
# OUTPUT ARGUMENTS:
# 1 - exp(-r).
def decay(r):
    return r*(1-r/2+r*r/6) if r<1e-3 else -np.expm1(-r)

# Advance near-stream storage and drainage.
#
# INPUT ARGUMENTS:
# s: initial store; rain, demand: input and PET; c: capacity; t: residence
#   time.
#
# OUTPUT ARGUMENTS:
# Updated storage, runoff, drainage, evaporation.
def zone(s,rain,demand,c,t):
    v=s/c;
    rec=1/t;
    inp=max(rain-demand,0.)
    if demand>rain:
        d=(demand-rain)/c;
        rate=2*d+rec;
        de=decay(rate);
        x=v*(d/rate)*de
        nxt=v*(1-de)/(1-x)
        fac=1+x/2+x*x/3 if -1e-3<x<1e-3 else -np.log1p(-x)/x
        integ=v*(de/rate)*fac;
        run=0.
    else:
        wet=inp/c;
        rate=np.sqrt(rec*rec+4*wet*wet);
        eq=2*wet/(rec+rate)
        den=2*wet*v+rec+rate;
        ratio=2*wet*(v-eq)/den;
        de=decay(rate)
        nxt=eq+(v-eq)*(1-ratio)*(1-de)/(1-ratio*(1-de))
        y=ratio*de/(1-ratio)
        fac=1-y/2+y*y/3 if -1e-3<y<1e-3 else np.log1p(y)/y
        integ=eq+2*(v-eq)*de/(den*(1-ratio))*fac
        run=inp-c*(nxt-v)-c*rec*integ
    q=c*rec*integ
    return c*nxt,run,q,rain-run-q-(c*nxt-s)

# Apply smooth channel loss.
#
# INPUT ARGUMENTS:
# q: incoming discharge depth; cap: channel-loss scale.
#
# OUTPUT ARGUMENTS:
# Reported discharge depth.
def channel(q,cap):
    if q<0:
        return q
    x=q/cap
    return .5*q*x if x<1e-3 else q+cap*np.expm1(-x)

# Evaluate causal soil temperature convolution.
#
# INPUT ARGUMENTS:
# f: forcing with temperature and training flag; tg: thermal time scale.
#
# OUTPUT ARGUMENTS:
# Ground-temperature series with optional tangent lanes.
def ground_temp(f,tg):
    train=f[:,3]!=0;
    temp=f[:,1];
    m=temp[train].mean();
    n=len(f)
    t=primal(tg);
    k=np.arange(1,min(n,365)+1)
    cumulative=erfc(np.sqrt(t/k))
    derivative=-np.exp(-t/k)/np.sqrt(np.pi*t*k)
    h=m+np.convolve(temp-m,np.diff(np.r_[0.,cumulative]))[:n]
    if isinstance(tg,Tangent):
        d=np.convolve(temp-m,np.diff(np.r_[0.,derivative]))[:n]
        return [Tangent(x,y*tg.slope) for x,y in zip(h,d)]
    return h

# Sequential CaRT+ with decoded physical coefficients.
#
# INPUT ARGUMENTS:
# f: daily forcing; z, a: band inputs; p: 27 basin and 10 shared values;
#   fixed: optional seven detached spin-up anchors.
#
# OUTPUT ARGUMENTS:
# Discharge and seven initial stores.
def cart27(f,z,a,p,fixed=None):
    (c,x4,x3,tau,x2,kp,tt,cf,sfcf,w,cz,tz,kv,le,b,cu,tu,loss,cd,
     gamma,j,rp,pstar,af,ct,tth,lams,lapse,amin,thc,sth,tf,sf,tg,tv,sv, \
         tauv)=p
    n=len(f);
    spin=min(n,1460);
    kp=(4/9)**4*kp
    veg=[logistic((t-tv)/sv) for t in f[:,1]]
    year=min(n,365);
    start=sum(v/year for v in veg[:year]);
    demand=[]
    de=np.exp(-1/tauv);
    gain=1-de;
    tail=gain*np.exp(-2048/tauv);
    memory=0.
    for i,v in enumerate(veg):
        memory=de*memory+gain*(v-start)
        if i>=2048:
            memory-=tail*(veg[i-2048]-start)
        demand.append(f[i,2]*(1-kv*(1-min(max(start+memory,0.),1.))))
    liquid=snow_series(f,z,a,tt,cf,sfcf,lapse,rp)
    heat=ground_temp(f,tg)
    # Advance surface, soil, near-stream and wetness operators.
    #
    # INPUT ARGUMENTS:
    # u, s, z: storage depths; wet: wetness diagnostic; i: interval index.
    #
    # OUTPUT ARGUMENTS:
    # Updated stores and runoff, recharge, demand, slow flow and activity.
    def upstream(u,s,z,wet,i):
        # reuse the exact uniform surface operator on one interval
        u,rain,e,_,_=surface_series(u,[liquid[i]],[demand[i]],cu,1/tu)
        rain,e=rain[0],e[0]
        excess=channel(max(rain-e,0.),pstar)
        sb,wb=s,wet
        s,rr,g,ev=pareto(s,rain-excess,e,c,kp,b,1.,True,False)
        z,zr,zq,ze=zone(z,rain-excess,e,cz,tz)
        wet=zone(wet,rain-excess,e,ct,tth)[0]
        active=amin+(1-amin)*logistic((.5*(wb+wet)/ct-thc+lams*min(max(.5* \
            (sb+s)/c,0.),1.))/sth)
        return u,s,z,wet,(1-w)*rr+w*zr+excess,(1-w)*g,max(e-((1-w)*ev+w* \
            ze),0.),w*zq,active
    if fixed is None:
        u,s,zz,wet=.5*cu,.7*c,.3*cz,.3*ct
        for i in range(spin):
            u,s,zz,wet,*_=upstream(u,s,zz,wet,i)
        anchors=(u,min(s,c),zz,wet)
    else:
        anchors=fixed[:4]
    u,s,zz,wet=anchors
    run=[];
    rech=[];
    rem=[];
    slow=[];
    active=[]
    for i in range(n):
        u,s,zz,wet,r,g,e,q,v=upstream(u,s,zz,wet,i)
        run.append(r);
        rech.append(g);
        rem.append(e);
        slow.append(q);
        active.append(v)
    # Advance depression storage.
    #
    # INPUT ARGUMENTS:
    # d: initial depression storage; i: interval index.
    #
    # OUTPUT ARGUMENTS:
    # Updated storage, runoff, recharge, evaporation.
    def depression(d,i):
        return pareto(d,run[i],rem[i],cd,0.,1.,1.,False,False)
    if fixed is None:
        d=.5*cd
        for i in range(spin):
            d=depression(d,i)[0]
        d0=d
    else:
        d0=fixed[4]
    d=d0
    for i in range(n):
        d,run[i],g,ev=depression(d,i);
        rech[i]+=g;
        rem[i]=max(rem[i]-ev,0.)
    mean=max(sum(g for g,t in zip(rech,f[:,3]) if t)/sum(f[:,3]!=0),1e-6)
    rate=1/(mean*tau*tau);
    gw0=mean*tau if fixed is None else fixed[5];
    gw=gw0
    for i in range(n):
        gw,q,_=groundwater_step(gw,rech[i],rem[i],rate,le,gw0);
        slow[i]+=q
    bypass=[r*gamma*v for r,v in zip(run,active)]
    routed=hydrograph([r-v for r,v in zip(run,bypass)],x4,1.,False)
    direct=hydrograph(bypass,x4,1.,True)
    mult=[np.log(v)-np.log(10.)*247.8*(1/(max(h,0.)+133.15)-1/153.15)-af* \
        logistic((tf-t)/sf) for v,h,t in zip(active,heat,f[:,1])]
    rel=.25*x3**-4;
    exchange=x2*(30/x3)**3.5
    # Evaluate the quick-store update.
    #
    # INPUT ARGUMENTS:
    # s or r: current quick storage; i: zero-based daily index.
    #
    # OUTPUT ARGUMENTS:
    # Updated storage and discharge terms.
    def quick(r,i):
        return quick_step(r,routed[i]+.9*j,direct[i]+.1*j,rel,exchange,x3, \
            mult[i],0.)
    if fixed is None:
        r=.5*x3
        for i in range(min(n,730)):
            r=quick(r,i)[0]
        r0=r
    else:
        r0=fixed[6]
    r=r0;
    out=[]
    for i in range(n):
        r,q,_=quick(r,i);
        out.append(channel(q+slow[i],loss))
    return out,(*anchors,d0,gw0,r0)

# Evaluate discharge and analytic parameter sensitivities.
#
# INPUT ARGUMENTS:
# model: CaRT or CaRTplus; f: daily forcing; z, a: band inputs; p: 10
#   encoded or 37 physical values; jacobian: enable forward derivatives.
#
# OUTPUT ARGUMENTS:
# Discharge and Jacobian in input coordinates, or None.
def simulate(model,f,z,a,p,jacobian=True):
    solve=cart10 if model=='CaRT' else cart27
    q,anchors=solve(f,z,a,p)
    if not jacobian:
        return np.array(q,dtype=float),None
    seed=[Tangent(x,y) for x,y in zip(p,np.eye(len(p)))]
    result,_=solve(f,z,a,seed,tuple(map(primal,anchors)))
    return np.array(q,dtype=float),np.stack([Tangent.lift( \
        x).slope for x in result])


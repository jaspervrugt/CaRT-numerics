"""Independent analytically differentiated sparse RK2-AR, daily CaRT models.

Each jet stores a sorted, dependency-supported parameter index tuple and a
compact derivative array. No derivative magnitude is used to drop a lane.
Only the public Jacobian is expanded to all native parameter coordinates.
"""
from functools import lru_cache
import math
import numpy as np


# Merge structural dependency supports.
# INPUT: a,b: sorted native-coordinate tuples.
# OUTPUT: Union tuple and operand index arrays.
@lru_cache(maxsize=None)
def merge_keys(a,b):
    """Return structural union and matching operand positions."""
    keys=tuple(sorted(set(a)|set(b)))
    return keys,np.array([keys.index(i) for i in a],int),np.array([ \
        keys.index(i) for i in b],int)


class Jet:
    """Primal scalar and packed derivatives in native coordinates."""
    __slots__=('v','keys','d')
    # Construct a sparse forward scalar.
    # INPUT: v: primal; keys: sorted native slots; d: matching derivatives.
    # OUTPUT: Initialized Jet.
    def __init__(self,v,keys=(),d=()):
        self.v=float(v)
        self.keys=keys
        self.d=np.asarray(d,dtype=float)

    # Apply the unary chain rule.
    # INPUT: value: transformed primal; scale: local derivative.
    # OUTPUT: Jet with the same structural support.
    def chain(self,value,scale):
        """Apply a scalar chain rule without changing structural support."""
        return Jet(value,self.keys,scale*self.d)

    # Apply the binary chain rule.
    # INPUT: other: second jet; value: primal result; a,b: local partial
    #   derivatives.
    # OUTPUT: Jet on the union of both supports.
    def combine(self,other,value,a,b):
        """Propagate binary derivatives over the structural union only."""
        if self.keys==other.keys:
            return Jet(value,self.keys,a*self.d+b*other.d)
        keys,i,j=merge_keys(self.keys,other.keys)
        d=np.zeros(len(keys))
        d[i]=a*self.d
        d[j]+=b*other.d
        return Jet(value,keys,d)

    # Apply addition to a sparse forward scalar.
    # INPUT: self: Jet; x: second numeric or Jet operand.
    # OUTPUT: Primal result with exact derivative support.
    def __add__(self,x):
        return self.combine(x,self.v+x.v,1.,1.) if isinstance(x, \
            Jet) else Jet(self.v+x,self.keys,self.d)
    __radd__=__add__
    # Apply subtraction to a sparse forward scalar.
    # INPUT: self: Jet; x: second numeric or Jet operand.
    # OUTPUT: Primal result with exact derivative support.
    def __sub__(self,x):
        return self.combine(x,self.v-x.v,1.,-1.) if isinstance(x, \
            Jet) else Jet(self.v-x,self.keys,self.d)
    # Apply reverse subtraction to a sparse forward scalar.
    # INPUT: self: Jet; x: second numeric or Jet operand.
    # OUTPUT: Primal result with exact derivative support.
    def __rsub__(self,x):
        return (-self)+x
    # Apply negation to a sparse forward scalar.
    # INPUT: self: Jet; no second operand.
    # OUTPUT: Primal result with exact derivative support.
    def __neg__(self):
        return self.chain(-self.v,-1.)
    # Apply multiplication to a sparse forward scalar.
    # INPUT: self: Jet; x: second numeric or Jet operand.
    # OUTPUT: Primal result with exact derivative support.
    def __mul__(self,x):
        return self.combine(x,self.v*x.v,x.v,self.v) if isinstance(x, \
            Jet) else self.chain(self.v*x,x)
    __rmul__=__mul__
    # Apply division to a sparse forward scalar.
    # INPUT: self: Jet; x: second numeric or Jet operand.
    # OUTPUT: Primal result with exact derivative support.
    def __truediv__(self,x):
        if isinstance(x,Jet):
            v=self.v/x.v
            return self.combine(x,v,1/x.v,-v/x.v)
        return self.chain(self.v/x,1/x)
    # Apply reverse division to a sparse forward scalar.
    # INPUT: self: Jet; x: second numeric or Jet operand.
    # OUTPUT: Primal result with exact derivative support.
    def __rtruediv__(self,x):
        return Jet(x)/self
    # Apply power to a sparse forward scalar.
    # INPUT: self: Jet; p: scalar exponent.
    # OUTPUT: Primal result with exact derivative support.
    def __pow__(self,p):
        return self.chain(self.v**p,p*self.v**(p-1) if p else 0.)
    # Compare primal values to choose the active branch.
    # INPUT: self: Jet; x: numeric or Jet operand.
    # OUTPUT: Boolean comparison; no derivative of the branch.
    def __lt__(self,x):
        return self.v<value(x)
    # Compare primal values to choose the active branch.
    # INPUT: self: Jet; x: numeric or Jet operand.
    # OUTPUT: Boolean comparison; no derivative of the branch.
    def __le__(self,x):
        return self.v<=value(x)
    # Compare primal values to choose the active branch.
    # INPUT: self: Jet; x: numeric or Jet operand.
    # OUTPUT: Boolean comparison; no derivative of the branch.
    def __gt__(self,x):
        return self.v>value(x)
    # Compare primal values to choose the active branch.
    # INPUT: self: Jet; x: numeric or Jet operand.
    # OUTPUT: Boolean comparison; no derivative of the branch.
    def __ge__(self,x):
        return self.v>=value(x)


# Extract the primal scalar.
# INPUT: x: numeric value or Jet.
# OUTPUT: Float primal value.
def value(x):
    return x.v if isinstance(x,Jet) else float(x)
# Evaluate the exponential.
# INPUT: x: numeric or Jet operand.
# OUTPUT: Transformed primal and exact chain-rule derivative.
def exp(x):
    return x.chain(math.exp(x.v),math.exp(x.v)) if isinstance(x, \
        Jet) else math.exp(x)
# Evaluate the exponential minus one.
# INPUT: x: numeric or Jet operand.
# OUTPUT: Transformed primal and exact chain-rule derivative.
def expm1(x):
    return x.chain(math.expm1(x.v),math.exp(x.v)) if isinstance(x, \
        Jet) else math.expm1(x)
# Evaluate the natural logarithm.
# INPUT: x: numeric or Jet operand.
# OUTPUT: Transformed primal and exact chain-rule derivative.
def log(x):
    return x.chain(math.log(x.v),1/x.v) if isinstance(x, \
        Jet) else math.log(x)
# Evaluate the logarithm of one plus x.
# INPUT: x: numeric or Jet operand.
# OUTPUT: Transformed primal and exact chain-rule derivative.
def log1p(x):
    return x.chain(math.log1p(x.v),1/(1+x.v)) if isinstance(x, \
        Jet) else math.log1p(x)
# Evaluate the hyperbolic tangent.
# INPUT: x: numeric or Jet operand.
# OUTPUT: Transformed primal and exact chain-rule derivative.
def tanh(x):
    v=math.tanh(value(x))
    return x.chain(v,1-v*v) if isinstance(x,Jet) else v

# Evaluate the logistic response.
# INPUT: x: numeric or Jet operand.
# OUTPUT: Transformed primal and exact chain-rule derivative.
def sigmoid(x):
    return 1/(1+exp(-x)) if x>=0 else exp(x)/(1+exp(x))

# Restrict wetness to [0,1].
# INPUT: x: numeric or Jet wetness.
# OUTPUT: Clipped value and active derivatives.
def bound(x):
    return min(max(x,0.),1.)

# Evaluate smooth excess liquid.
# INPUT: water: available liquid; capacity: smoothing scale.
# OUTPUT: Excess flow and derivatives.
def excess(water,capacity):
    x=water/capacity
    return capacity*(x*x/2-x**3/6+x**4/24-x**5/120) if x<.001 else water+ \
        capacity*expm1(-x)

# Evaluate production or depression water balance rates.
# INPUT: s: store; rain,pet: input and demand; cap: capacity; shape,perc:
#   coefficients; net: interception flag.
# OUTPUT: Runoff, evaporation and recharge rates.
def production(s,rain,pet,cap,shape,perc,net):
    """Production/depression runoff, evaporation, recharge (mm/day)."""
    wet=bound(s/cap)
    deficit=1-wet
    intercepted=min(rain,pet) if net else 0.
    nu=shape/(1+shape)
    retain=deficit/.01*exp(nu*math.log(.01)) if deficit<.01 else exp(nu* \
        log(deficit))
    return ((rain-intercepted)*(1-retain),intercepted+(pet-intercepted)*( \
        1-deficit*deficit),.25*max(s,0.)*log1p(perc*wet**4))

# Evaluate near-stream or wetness store rates.
# INPUT: s: storage; rain,pet: forcing rates; cap: capacity; days: time
#   constant.
# OUTPUT: Runoff, evaporation and drainage.
def zone(s,rain,pet,cap,days):
    """Near-stream or hillslope runoff, evaporation, drainage (mm/day)."""
    wet=bound(s/cap)
    intercepted=min(rain,pet)
    return ((rain-intercepted)*wet*wet,intercepted+(pet-intercepted)*wet*( \
        2-wet),max(s,0.)/days)


# Calculate routing stage collector fractions.
# INPUT: m: stage count per time base; symmetric: UH branch flag.
# OUTPUT: Array of collector fractions.
def exits(m,symmetric):
    """Fraction of stage release collected from each routing reservoir."""
    t=np.arange(m*(2 if symmetric else 1)+1)/m
    h=np.where(t<=1,.5*t**2.5,1-.5*np.maximum(2-t, \
        0.)**2.5) if symmetric else t**2.5
    w=np.diff(h)
    return w/np.cumsum(w[::-1])[::-1]


# Evaluate analytical routing coefficients and sensitivities.
# INPUT: rate: cascade release rate; h: substep duration; m: stage count.
# OUTPUT: Coefficient arrays and derivative terms.
def route_coeff(rate,h,m):
    """Exact Poisson and integrated-inflow coefficients and derivatives."""
    x=h*value(rate)
    p=[math.exp(-x)]
    for j in range(1,m+1):
        p.append(p[-1]*x/j)
    tail=[]
    cdf=0.
    for j in range(m+1):
        cdf+=p[j]
        if j<x:
            tail.append(max(0.,1-cdf))
            continue
        term=p[j]*x/(j+1)
        total=term
        for k in range(j+2,10000):
            term*=x/k
            total+=term
            if term<=np.finfo(float).eps*total:
                break
        tail.append(total)
    a=[]
    b=[]
    pp=[]
    for j in range(m):
        v=p[j]
        dv=-v if j==0 else p[j-1]-v
        aa=h*tail[j]/x
        bb=h*(tail[j]-(j+1)*tail[j+1]/x)/x
        da=(h*v-aa)/x
        db=(aa-2*bb)/x
        if isinstance(rate,Jet):
            pp.append(rate.chain(v,h*dv))
            a.append(rate.chain(aa,h*da))
            b.append(rate.chain(bb,h*db))
        else:
            pp.append(v)
            a.append(aa)
            b.append(bb)
    return pp,a,b


# Advance two approximations to the routed states.
# INPUT: start: initial stages; eta: collector fractions; left,right: input
#   rates; h: duration; rate: release rate.
# OUTPUT: Euler and second-order routed states and collected flow.
def route_pair(start,eta,left,right,h,rate):
    """Advance constant/linear inlets; collect by conservation."""
    p,a,b=route_coeff(rate,h,len(start))
    e=[]
    q=[]
    se=h*left
    sh=h/2*(left+right)
    survive=1.
    change=right-left
    for j in range(len(start)):
        base=0.
        s=1.
        for k in range(j,-1,-1):
            base+=s*p[j-k]*start[k]
            if k>0:
                s*=1-eta[k-1]
        base+=survive*a[j]*left
        e.append(base)
        q.append(base+survive*b[j]*change)
        se+=start[j]-e[-1]
        sh+=start[j]-q[-1]
        survive*=1-eta[j]
    return e,q,se/h,sh/h


# Evaluate instantaneous cascade rates.
# INPUT: start: stage storages; eta: fraction collected; inlet: input rate;
#   rate: release rate.
# OUTPUT: Stage derivatives and total collector rate.
def cascade(start,eta,inlet,rate):
    """Instantaneous routing rates for the CaRT snow event jump."""
    out=[]
    collector=0.
    for z,frac in zip(start,eta):
        release=rate*z
        out.append(inlet-release)
        collector+=frac*release
        inlet=(1-frac)*release
    return out,collector


# Accumulate the normalized local error.
# INPUT: total: squared error; x,y: candidate and estimate; rtol,atol:
#   tolerances.
# OUTPUT: Updated squared error accumulator.
def step_error(total,x,y,rtol,atol):
    """Accumulate error on the primal and structural derivative union."""
    er=(value(x)-value(y))/(atol+rtol*abs(value(x)))
    total+=er*er
    if not isinstance(x,Jet) and not isinstance(y,Jet):
        return total
    if not isinstance(x,Jet):
        x=Jet(x)
    if not isinstance(y,Jet):
        y=Jet(y)
    keys,i,j=merge_keys(x.keys,y.keys)
    a=np.zeros(len(keys))
    b=a.copy()
    a[i]=x.d
    b[j]=y.d
    for er in (a-b)/(atol+rtol*np.abs(a)):
        total+=er*er
    return total


# Advance one interval by adaptive sparse RK2-AR.
# INPUT: y: state; rhs: rate callback; dt,next_h: durations; rate,eta:
#   routing parameters; offset,ns: state indices; pilot,plus: flags; np_:
#   native count; rtol,atol: tolerances.
# OUTPUT: Updated state and next step size.
def integrate(y,rhs,dt,next_h,rate,eta,offset,ns,pilot,plus,np_,rtol,atol):
    """RK2-AR: compact jets and the dense RMS denominator."""
    t=0.
    for _ in range(100000):
        endpoint=t+min(next_h,dt-t)
        h=endpoint-t
        if pilot:
            first,_=rhs(y,None)
            e=[v+h*k for v,k in zip(y,first)]
            second,_=rhs(e,None)
            q=[v+.5*h*k+.5*h*l for v,k,l in zip(y,first,second)]
        else:
            first,left=rhs(y,(0.,0.))
            e=[v+h*k for v,k in zip(y,first)]
            _,right=rhs(e,(0.,0.))
            split=offset+len(eta[0])
            e9,q9,c9,d9=route_pair(y[offset:split],eta[0],left[0],right[ \
                0],h,rate)
            e1,q1,c1,d1=route_pair(y[split:ns],eta[1],left[1],right[1],h, \
                rate)
            first,_=rhs(y,(c9,c1))
            e=[v+h*k for v,k in zip(y,first)]
            e[offset:ns]=e9+e1
            first,_=rhs(y,(d9,d1))
            saved=e[offset-1]
            if plus:
                e[offset-1]=y[offset-1]+h*first[offset-1]
            second,_=rhs(e,(d9,d1))
            e[offset-1]=saved
            q=[v+.5*h*k+.5*h*l for v,k,l in zip(y,first,second)]
            q[offset:ns]=q9+q1
        squared=0.
        for a,b in zip(q,e):
            squared=step_error(squared,a,b,rtol,atol)
        error=math.sqrt(squared/(len(y)*(1+np_)))
        next_h=h*(min(5.,max(.2,.9/math.sqrt( \
            error))) if error>0 and math.isfinite( \
            error) else 5. if error==0 else .2)
        if error<=1:
            y=q
            t=endpoint
            if dt-t<=10*np.finfo(float).eps*dt:
                return y,next_h
    raise RuntimeError('RK2-AR step limit')


def simulate(f,z,a,parameters,plus=False,rtol=.001,atol=.001,
             jacobian=True):
    """Return daily discharge and optionally the native-coordinate J.

    INPUT ARGUMENTS:
    f : N-by-4 daily forcing (P, T, PET, training indicator).
    z, a : Five snow-band elevations (m) and area fractions.
    parameters : 10 CaRT or 42 CaRT+ native coordinates.
    plus : True for CaRT+, false for CaRT.
    rtol, atol : Relative and absolute integration tolerances.
    jacobian : True for analytical forward sensitivities.
    OUTPUT ARGUMENTS:
    q : N daily discharge depths (mm).
    J : N-by-10 or N-by-42 native Jacobian, or N-by-0 if disabled.

    With jacobian=False, propagate primal scalars only and use the
    primal-only adaptive error norm. The returned J has zero columns.
    """
    n=len(f)
    width=len(parameters)
    assert width==(42 if plus else 10)
    np_=width if jacobian else 0
    p=[None]+[Jet(v,(i,),[1.]) if jacobian else float(v)
              for i,v in enumerate(parameters)]
    train=f[:,3]==1
    nd=sum(train)
    offset=14 if plus else 8
    ns=offset+48
    eta=exits(16,False),exits(16,True)
    band=(z-a@z)/1000
    if plus:
        rate=16/p[34]
        upland=1-p[14]
        veg=[sigmoid((t-p[23])/p[24]) for t in f[:,1]]
        veg0=sum(veg[:365])/min(n,365)
        mt=float(f[train,1].mean())
        mr=max(float(f[train,0].mean()),.1)
        ground=np.full(n,mt)
        dg=np.zeros(n)
        old=dold=0.
        tg=value(p[13])
        for lag in range(1,min(n,365)+1):
            v=math.erfc(math.sqrt(tg/lag))
            d=-math.exp(-tg/lag)/math.sqrt(math.pi*tg*lag)
            anomaly=f[:n-lag+1,1]-mt
            ground[lag-1:]+=(v-old)*anomaly
            dg[lag-1:]+=(d-dold)*anomaly
            old=v
            dold=d
        if jacobian:
            ground=[p[13].chain(v,d) for v,d in zip(ground,dg)]
    else:
        cap=exp(p[1])
        rate=16/p[2]
        x3=exp(p[3])
        tau=exp(p[4])
        kp=(4/9)**4*exp(p[6])
        cf=exp(p[8])
        gamma=exp(p[10])
    q=np.zeros(n)
    J=np.zeros((n,np_))
    ref=0.
    for pilot in (True,False):
        if plus:
            y=[0.]* (13 if pilot else ns+7)
            y[5:12]=[.5*p[7],.7*p[9],.3*p[15],.3*p[26],.5*p[17],mr,veg0]
            if not pilot:
                y[12:14]=[ref,.5*p[35]]
        else:
            y=[0.]* (7 if pilot else ns+5)
            y[5]=.7*cap
            if not pilot:
                y[6:8]=[.5*x3,ref*tau]
        next_h=.001
        recharge=0.
        for i in range(np.flatnonzero(train)[-1]+1 if pilot else n):
            rain,temp,pet=map(float,f[i,:3])
            before=y[-1] if pilot else y[ns]
            if plus:
                warm=[temp-p[6]*float(b)-p[1] for b in band]
                snow=[p[3]*rain if w<0 else 0. for w in warm]
                melt=[0. if w<0 else p[2]*w+p[5]*pet for w in warm]
                liquid_rain=sum(float(a[b])*rain for b in range( \
                    5) if warm[b]>=0)
                effective=rain+(p[3]-1)*rain*sum(float(a[ \
                    b]) for b in range(5) if warm[b]<0)
                tk=max(ground[i],0.)+273.15
                thermal=-math.log(10)*247.8*(1/(tk-140)-1/153.15)-p[40]* \
                    sigmoid((p[38]-temp)/p[39])
                # Evaluate model rates for the current forcing interval.
                # INPUT: x: augmented state; collectors: analytical routing
                #   rates or None.
                # OUTPUT: State rates and routing inlets (None during
                #   pilot).
                def rhs(x,collectors):
                    out=[0.]*len(x)
                    liquid=liquid_rain
                    snow_et=0.
                    for b in range(5):
                        available=max(x[b],0.)/.02
                        sub=min(p[4]*pet,available)
                        thaw=min(max(available-sub,0.),melt[b])
                        out[b]=snow[b]-sub-thaw
                        liquid+=float(a[b])*thaw
                        snow_et+=float(a[b])*sub
                    demand=pet*(1-p[22]*(1-bound(x[11])))
                    eh=min(demand,max(x[5],0.)/.02)
                    qh=max(x[5],0.)/p[8]
                    fh=qh+max(liquid-eh-qh,0.)*bound((x[5]/p[7]-.99)/.01)
                    ep=max(demand-eh,0.)
                    qx=excess(max(fh-ep,0.),p[12])
                    ps=fh-qx
                    qs,es,ds=production(x[6],ps,ep,p[9],p[11],p[10],True)
                    qn,en,fn=zone(x[7],ps,ep,p[15],p[16])
                    qw,ew,fw=zone(x[8],ps,ep,p[26],p[27])
                    ez=upland*es+p[14]*en
                    fast=qx+upland*qs+p[14]*qn
                    qa,ea,da=production(x[9],fast,max(ep-ez,0.),p[17],p[ \
                        18],p[19],False)
                    dr=upland*ds+da
                    out[5:12]=[liquid-eh-fh,ps-qs-es-ds,ps-qn-en-fn,ps-qw- \
                        ew-fw,fast-qa-ea-da,0.,(veg[i]-x[11])/p[25]]
                    if pilot:
                        out[12]=dr
                        return out,None
                    gw=max(x[12],0.)
                    r=max(x[13],0.)
                    qg=gw*gw/(ref*p[20])
                    eg=p[21]*gw*max(ep-ez-ea,0.)/(gw+ref)
                    conn=p[28]+(1-p[28])*sigmoid((x[8]/p[26]-p[29]+p[31]* \
                        bound(x[6]/p[9]))/p[30])
                    bypass=p[33]*conn*qa
                    inlets=(qa-bypass,bypass)
                    u9,u1=collectors
                    exchange=p[36]*(r/p[35])**3.5
                    ir=u9+.9*(p[37]+exchange)
                    if r<=0:
                        ir=max(ir,0.)
                    qb=max(u1+.1*(p[37]+exchange),0.)
                    modulation=log(max(conn,1e-12))+thermal+p[41]*log(max( \
                        r,1e-3)/p[35])
                    qr=.25*r*(r/p[35])**4*exp(6*tanh(modulation/6))
                    preloss=qr+qb+p[14]*fn+qg
                    reported=excess(preloss,p[42])
                    out[12:14]=[dr-qg-eg,ir-qr]
                    out[ns:]=[reported,eh+ez+ea+eg+snow_et,ir+qb-u9-u1, \
                        effective,dr,preloss-reported,preloss]
                    return out,inlets
                y,next_h=integrate(y,rhs,1.,next_h,rate,eta,offset,ns, \
                    pilot,plus,np_,rtol,atol)
            else:
                warm=[temp-gamma*float(b)-p[7] for b in band]
                snow=[p[9]*rain if w<0 else 0. for w in warm]
                melt=[0. if w<0 else cf*w for w in warm]
                active=[y[b]>0 or snow[b]-melt[b]>0 for b in range(5)]
                liquid_rain=sum(float(a[b])*rain for b in range( \
                    5) if warm[b]>=0)
                effective=rain+(p[9]-1)*rain*sum(float(a[ \
                    b]) for b in range(5) if warm[b]<0)
                # Recompute liquid supply after a snow depletion event.
                # INPUT: No explicit arguments; uses active bands and daily
                #   forcing.
                # OUTPUT: Snow rates, net liquid, remaining demand and
                #   evaporation.
                def force():
                    thaw=[melt[b] if active[b] else min(melt[b],max(snow[ \
                        b],0.)) for b in range(5)]
                    sr=[s-m for s,m in zip(snow,thaw)]
                    liquid=liquid_rain+sum(float(a[b])*thaw[ \
                        b] for b in range(5))
                    e=min(liquid,pet)
                    return sr,liquid-e,pet-e,e
                sr,pn,en,atm=force()
                # Evaluate model rates for the current forcing interval.
                # INPUT: x: augmented state; collectors: analytical routing
                #   rates or None.
                # OUTPUT: State rates and routing inlets (None during
                #   pilot).
                def rhs(x,collectors):
                    out=[0.]*len(x)
                    out[:5]=sr
                    ratio=x[5]/cap
                    s2=ratio*ratio
                    infil=(1-s2)*pn
                    evap=ratio*(2-ratio)*en
                    dr=.25*kp*x[5]*s2*s2
                    out[5]=infil-evap-dr
                    if pilot:
                        out[6]=dr
                        return out,None
                    direct=pn-infil
                    inlets=(.9*direct,.1*direct)
                    if collectors is None:
                        out[8:24],u9=cascade(x[8:24],eta[0],inlets[0],rate)
                        out[24:ns],u1=cascade(x[24:ns],eta[1],inlets[1], \
                            rate)
                    else:
                        u9,u1=collectors
                    r=max(x[6],0.)
                    g=max(x[7],0.)
                    loss=-p[5]*(r/x3)**3.5
                    qr=.25*r*(r/x3)**4
                    qb=max(u1-.1*loss,0.)
                    qg=g*g/(ref*tau*tau)
                    out[6:8]=[u9-qr-.9*loss,dr-qg]
                    out[ns:]=[qr+qb+qg,atm+evap,.9*loss+min(u1,.1*loss), \
                        effective,dr]
                    return out,inlets
                t=0.
                while t<1:
                    hits=[max(0.,value(y[b]))/(-value(sr[b])) if active[ \
                        b] and sr[b]<0 else math.inf for b in range(5)]
                    h=min(1-t,min(hits))
                    if h>0:
                        y,next_h=integrate(y,rhs,h,next_h,rate,eta,offset, \
                            ns,pilot,plus,np_,rtol,atol)
                    t+=h
                    for b in range(5):
                        if abs(hits[b]-h)>1e-11:
                            continue
                        f0,_=rhs(y,None)
                        event=y[b]
                        active[b]=False
                        y[b]=0.
                        sr,pn,en,atm=force()
                        f1,_=rhs(y,None)
                        for k in range(len(y)):
                            jump=value(f0[k])-value(f1[k])
                            if jump and isinstance(event,Jet):
                                y[k]+=event.chain(0.,-jump/value(f0[b]))
                        y[b]=0.
                    if 1-t<1e-14:
                        break
            if pilot:
                if train[i]:
                    recharge+=y[-1]-before
            else:
                flow=y[ns]-before
                q[i]=value(flow)
                if isinstance(flow,Jet):
                    J[i,list(flow.keys)]=flow.d
        if pilot:
            ref=max(recharge/nd,1e-6)*(p[20] if plus else 1.)
    return q,J

"""Packed matrix form of the exact cascade update (independent Python)."""
from functools import lru_cache
import numpy as np
from scipy.special import gammainc
from python_sparse_ar import Jet, value


@lru_cache(maxsize=8)
def geometry(eta):
    """Fixed cascade transition geometry (survival and lag indices)."""
    m = len(eta)
    survival = np.r_[1., np.cumprod(1-np.asarray(eta)[:-1])]
    lag = np.arange(m)[:, None]-np.arange(m)
    weights = np.tril(survival[:, None]/survival)
    return survival, weights, np.maximum(lag, 0)


def coefficients(rate, h, m):
    """Vectorized exact Poisson coefficients and rate derivatives."""
    x = h*rate
    # The recurrence avoids powers or factorial overflow. Gamma CDFs
    # evaluate the Poisson upper tails without subtractive cancellation.
    p = np.empty(m)
    p[0] = np.exp(-x)
    p[1:] = p[0]*np.cumprod(x/np.arange(1, m))
    j = np.arange(1, m+1)
    tail = gammainc(np.arange(1, m+2), x)
    a = h*tail[:-1]/x
    b = h*(tail[:-1]-j*tail[1:]/x)/x
    dp = h*(np.r_[0., p[:-1]]-p)
    da = h*(h*p-a)/x
    db = h*(a-2*b)/x
    return p, dp, a, da, b, db


def route_pair(start,eta,left,right,h,rate):
    """Use a local structural support and vectorized linear-cascade maps.

    INPUT ARGUMENTS:
    start : Routing stores and their compact tangent vectors (mm).
    eta : Collector fractions per stage.
    left,right : Inflow endpoint rates (mm/day).
    h,rate : Step duration and routing rate.
    OUTPUT ARGUMENTS:
    Euler/Heun exact endpoints, and average collector rates for both.
    """
    m=len(start)
    terms=[*start,left,right,rate]
    keys=tuple(sorted({k for x in terms if isinstance(x, \
        Jet) for k in x.keys}))
    survival, weights, index = geometry(tuple(eta))
    p, pd, av, ad, bv, bd = coefficients(value(rate), h, m)
    mat = weights*p[index]
    if not keys:
        a, b = av, bv
        z=np.array([value(x) for x in start])
        l,r=value(left),value(right)
        ev=mat@z+survival*np.array(a)*l
        hv=ev+survival*np.array(b)*(r-l)
        return list(ev),list(hv),(h*l+np.sum(z-ev))/h, \
            (h/2*(l+r)+np.sum(z-hv))/h
    pos={k:j for j,k in enumerate(keys)}
    # INPUT: jet or numeric scalar x. OUTPUT: local derivative vector.
    def slope(x):
        d=np.zeros(len(keys))
        if isinstance(x,Jet):
            d[[pos[i] for i in x.keys]]=x.d
        return d
    dm = weights*pd[index]
    z=np.array([value(x) for x in start])
    dz=np.array([slope(x) for x in start])
    rate_d=slope(rate)
    l,r=value(left),value(right)
    l_d,r_d=slope(left),slope(right)
    av*=survival
    ad*=survival
    bv*=survival
    bd*=survival
    ev=mat@z+av*l
    ed=mat@dz+(dm@z+ad*l)[:,None]*rate_d+av[:,None]*l_d
    hv=ev+bv*(r-l)
    hd=ed+bd[:,None]*(r-l)*rate_d+bv[:,None]*(r_d-l_d)
    e=[Jet(v,keys,d) for v,d in zip(ev,ed)]
    q=[Jet(v,keys,d) for v,d in zip(hv,hd)]
    ue=Jet(h*l+np.sum(z-ev),keys,h*l_d+np.sum(dz-ed,axis=0))/h
    uh=Jet(h/2*(l+r)+np.sum(z-hv),keys,h/2*(l_d+r_d)+np.sum(dz-hd,axis=0))/h
    return e,q,ue,uh

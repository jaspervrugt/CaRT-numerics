# ========================================================================
# SAGEhydrology | Model source
# File: Python/sequential/cartplus_uniform_python.py
#
# CaRT / CaRT+ numerical model and supporting routines.
#
# SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
# Upstream model: Xia (2026). Preserve the adjacent license notices.
# ========================================================================

"""
Sequential model operators adapted from Xia f986af2 (MIT).
"""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
from math import ceil
import numpy as np
_spec=spec_from_file_location('_cartplus_shared_scalar',Path(__file__).
    with_name('cartplus_python.py'))
_shared=module_from_spec(_spec)
_spec.loader.exec_module(_shared)
Tangent,primal=_shared.Tangent,_shared.primal



def release(water, coefficient):
    """
    Evaluate stable nonlinear release over a split step.

    SYNOPSIS:
        release(...)

    INPUT ARGUMENTS:
    water : Available water or store depth (mm).
    coefficient : Release-law coefficient in the current interval time base.

    OUTPUT ARGUMENTS:
    Water released by the nonlinear split-step operator (mm).
    """
    return -water*np.expm1(-.25*np.log1p(coefficient*water**4))


def surface_series(store, rain, pet, capacity, b):
    """
    Advance surface storage, overflow, drainage, and evaporation.

    SYNOPSIS:
        surface_series(...)

    INPUT ARGUMENTS:
    store : Current water store (mm).
    rain : Liquid input depth/rate on this operator time base.
    pet : Potential evaporation depth/rate on this operator time base.
    capacity : Store or infiltration capacity in this operator.
    b : Surface-store drainage rate (1/day).

    OUTPUT ARGUMENTS:
    Final store and interval runoff, residual demand, evaporation, and
    storage-change series.
    """
    dtype=object if any(isinstance(x,Tangent) for x in (store,capacity,b)) \
        else float
    runoff,demand,et,change=np.zeros((4,len(rain)),dtype=dtype)
    for i,(p,e) in enumerate(zip(rain,pet)):
        before=store
        net=p-e
        eb=-np.expm1(-b)
        free=store*(1-eb)+net*eb/b
        over=net>=0 and free>capacity
        spill=max(net-b*capacity,1e-12)
        tc=min(np.log1p(b*max(capacity-store,0)/spill)/b,1.)
        t0=np.log1p(b*store/max(-net,1e-12))/b
        empty=net<0 and t0<1
        time=tc if over else t0 if empty else 1.
        x=b*time
        psi=x*(.5-x*(1/6-x*(1/24-x/120))) if x<.05 else 1+np.expm1(-x)/x
        drainage=-store*np.expm1(-x)+net*time*psi+(b*capacity*(1-tc) if
            over else 0)
        overflow=spill*(1-tc) if over else 0
        et[i]=e*t0+p*(1-t0) if empty else e
        store=capacity if over else 0. if empty else free
        runoff[i]=overflow+drainage
        demand[i]=max(e-et[i],0)
        change[i]=store-before
    return store,runoff,demand,et,change




def pareto(store,rain,demand,cap,percolation,shape,dt,net,symmetric=False):
    """
    Advance the Pareto production-store water balance.

    SYNOPSIS:
        pareto(...)

    INPUT ARGUMENTS:
    store : Current water store (mm).
    rain : Liquid input depth/rate on this operator time base.
    demand : Evaporation demand on this operator time base.
    cap : Store capacity (mm).
    percolation : Percolation coefficient in the model parameterization.
    shape : Dimensionless storage/infiltration shape parameter.
    dt : Integration or observation interval duration (days).
    net : Whether to remove interception before the production update.
    symmetric : Whether to split the production update symmetrically.

    OUTPUT ARGUMENTS:
    Updated storage, runoff, recharge, and evaporation for the interval; the
    continuous helper returns flux rates.
    """
    water=max(rain-demand,0) if net else rain
    potential=max(demand-rain,0) if net else demand
    interception=min(rain,demand) if net else 0
    coefficient=dt*percolation/cap**4
    recharge=0.
    if symmetric:
        recharge=release(store,.5*coefficient)
        store-=recharge
    def wet(s):
        """
        Retain liquid input according to the production deficit.

        INPUT ARGUMENTS:
        s: present production-store depth (mm); capacity, input and shape
        are captured from pareto.

        OUTPUT ARGUMENTS:
        Retained liquid input (mm).
        """
        deficit=max(1-np.clip(s/cap,0,1),1e-7)
        exponent=shape+1
        ratio=water/(exponent*cap*np.exp(np.log(deficit)/exponent))
        return min(cap*deficit if ratio>=1 else -cap*deficit*np.expm1(
            exponent*np.log1p(-ratio)),water)
    def dry(s,depth):
        """
        Evaluate soil evaporation for the specified demand.

        INPUT ARGUMENTS:
        s: present production-store depth (mm); depth: evaporation demand
        (mm).

        OUTPUT ARGUMENTS:
        Evaporation depth (mm), bounded by available storage.
        """
        deficit=max(1-np.clip(s/cap,0,1),1e-7)
        d2=deficit**2
        response=np.tanh(depth/cap)
        return min(cap*(1-d2)*response/(1+d2/deficit*response),s)
    if symmetric and not net:
        evap=dry(store,.5*potential)
        store-=evap
        retained=wet(store)
        store+=retained
        add=dry(store,.5*potential)
        store-=add
        evap+=add
    else:
        retained=wet(store)
        evap=dry(store,potential)
        store+=retained-evap
    g=release(store,coefficient*(.5 if symmetric else 1))
    return store-g,water-retained,recharge+g,evap+interception


def groundwater_step(store,recharge,demand,rate,lam,reference):
    """
    Advance groundwater storage, discharge, and uptake.

    SYNOPSIS:
        groundwater_step(...)

    INPUT ARGUMENTS:
    store : Current water store (mm).
    recharge : Recharge supplied to the groundwater store.
    demand : Evaporation demand on this operator time base.
    rate : Recession or cascade release rate (1/day).
    lam : Groundwater evaporation-uptake coefficient.
    reference : Pilot mean recharge or reference storage used by the caller.

    OUTPUT ARGUMENTS:
    Updated groundwater store, discharge, and uptake depths.
    """
    half=.5*lam
    def uptake(w):
        """
        Evaluate groundwater uptake for one split half-step.

        INPUT ARGUMENTS:
        w: current groundwater storage (mm); demand, half and reference are
        captured from groundwater_step.

        OUTPUT ARGUMENTS:
        Groundwater uptake depth (mm).
        """
        return -w*np.expm1(-half*demand/(w*np.exp(-.5*half*demand/(w+
            reference))+reference))
    e1=uptake(store)
    store-=e1
    g=max(recharge,0)
    y=g*rate
    om=y*(1/3-y*(2/15-y*(17/315-y*62/2835))) if y<.04 else 1-np.tanh(np.
        sqrt(y))/np.sqrt(y)
    tc=1-om
    den=1+rate*store*tc
    q=(rate*store*store*tc+y*store*tc+g*om)/den
    store=(store+g*tc)/den
    e2=uptake(store)
    return store-e2,q,e1+e2


def quick_step(store,u1,u2,p1,p2,cap,c0,c1):
    """
    Advance quick routing, exchange, and bypass discharge.

    SYNOPSIS:
        quick_step(...)

    INPUT ARGUMENTS:
    store : Current water store (mm).
    u1 : Input depth to the quick-routing branch.
    u2 : Input depth to the direct/bypass branch.
    p1 : Quick-store release coefficient for the split operator.
    p2 : Quick-store exchange coefficient for the split operator.
    cap : Store capacity (mm).
    c0 : Connectivity multiplier in the quick-release law.
    c1 : Storage-dependent quick-release exponent coefficient.

    OUTPUT ARGUMENTS:
    Updated quick store, outlet discharge, and exchange depth.
    """
    def lrel(w,half):
        """
        Evaluate nonlinear quick-store release during a split substep.

        INPUT ARGUMENTS:
        w: quick storage (mm); half: split-step release coefficient.

        OUTPUT ARGUMENTS:
        Released water depth (mm).
        """
        th=np.tanh((c0+c1*np.log(max(w,1e-3)/cap))/6)
        a=half*np.exp(6*th)
        nu=4+c1*(1-th*th)
        return -w*np.expm1(-np.log1p(nu*a*w**4)/nu)
    def chain(w,ns):
        """
        Advance quick storage and bypass flow over split substeps.

        INPUT ARGUMENTS:
        w: initial quick storage (mm); ns: number of substeps. Inlet and
        exchange depths are captured from quick_step.

        OUTPUT ARGUMENTS:
        Updated storage w, discharge q, net exchange ex (all mm).
        """
        q=ex=0.
        a,b,j=u1/ns,u2/ns,p2/ns
        half=.5*p1/ns
        for _ in range(ns):
            q1=lrel(w,half)
            w-=q1
            e1=j*(max(w,0)/30)**3.5
            flux=j*(max(w+.5*(a+.9*e1),0)/30)**3.5
            v=max(w+a+.9*flux,0)
            direct=max(b+.1*flux,0)
            ex+=v-w-a+direct-b
            q2=lrel(v,half)
            w=v-q2
            q+=q1+q2+direct
        return w,q,ex
    a,b=chain(store,4),chain(store,2)
    w,q,ex=[(4*x-y)/3 for x,y in zip(a,b)]
    correction=max(-w,0)
    return w+correction,q,ex+correction


def hydrograph(inflow,days,dt,symmetric):
    """
    Route input depths through the selected unit hydrograph.

    SYNOPSIS:
        hydrograph(...)

    INPUT ARGUMENTS:
    inflow : Input series to be routed, in interval depths (mm).
    days : Residence time (days).
    dt : Integration or observation interval duration (days).
    symmetric : Whether to use the symmetric two-time-base hydrograph.

    OUTPUT ARGUMENTS:
    Routed interval depths (mm), with the input series length.
    """
    def integral(t):
        """
        Evaluate the time integral of a unit-hydrograph S-curve.

        INPUT ARGUMENTS:
        t: elapsed time (days); days and symmetry are captured from
        hydrograph.

        OUTPUT ARGUMENTS:
        Integrated unit-hydrograph response (days).
        """
        if t<=0:
            return 0.
        u=t/days
        if not symmetric:
            return t-days*(1-1/3.5) if u>1 else days*u**3.5/3.5
        if u<=1:
            return days*u**3.5/7
        return t-days+days*(2-u)**3.5/7 if u<2 else t-days
    length=ceil(primal(days)*(2 if symmetric else 1)/dt)+1
    cumulative=[(integral((i+1)*dt)-integral(i*dt))/dt for i in range(
        length)]
    return np.convolve(inflow,np.diff([0.,*cumulative]))[:len(inflow)]


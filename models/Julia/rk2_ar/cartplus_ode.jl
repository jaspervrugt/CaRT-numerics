# ========================================================================
# SAGEhydrology | Julia model source
# File: Julia/rk2_ar/cartplus_ode.jl
#
# Independent CaRT / CaRT+ hydrologic model and supporting routines.
#
# SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
# Upstream model: Xia (2026). See the native model license notices.
# ========================================================================

"""
    sigmoid(...)

Evaluate the dimensionless logistic response.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
function sigmoid(x)
    x >= 0 && return 1/(1+exp(-x))
    e = exp(x)
    return e/(1+e)
end

"""
    Base.:>=(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.:>=(x::Tangent, y::Real) = x.value >= y
"""
    bounded(...)

Clip a scalar while retaining the selected tangent branch.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
bounded(x) = min(max(x, 0.0), 1.0)

"""
    excess_rate(...)

Evaluate smooth infiltration-excess runoff.

INPUT ARGUMENTS:
water : Available water or store depth (mm).
capacity : Store or infiltration capacity in this operator.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
function excess_rate(water, capacity)
    x = water/capacity
    if x < 0.001
        return capacity*(x*x/2-x^3/6+x^4/24-x^5/120)
    end
    return water+capacity*expm1(-x)
end

"""
    production(...)

Evaluate production-store runoff, evaporation, and recharge.

INPUT ARGUMENTS:
store : Current water store (mm).
rain : Liquid input depth/rate on this operator time base.
pet : Potential evaporation depth/rate on this operator time base.
capacity : Store or infiltration capacity in this operator.
shape : Dimensionless storage/infiltration shape parameter.
perc : Percolation coefficient in the model parameterization.
net : Whether to remove interception before the production update.
transition : Transition used by this numerical operator.

OUTPUT ARGUMENTS:
Model flux/rate tuple in the argument time base.
"""
function production(store, rain, pet, capacity, shape, perc, net,
    transition)
    wet = bounded(store/capacity)
    deficit = 1-wet
    intercept = net ? min(rain, pet) : zero(rain)
    nu = shape/(1+shape)
    retain = deficit < transition ? deficit/transition*exp(nu*log(
        transition)) :
             exp(nu*log(deficit))
    return ((rain-intercept)*(1-retain),
            intercept+(pet-intercept)*(1-deficit*deficit),
            0.25max(store, 0.0)*log1p(perc*wet^4))
end

"""
    zone(...)

Evaluate near-stream runoff, evaporation, and drainage.

INPUT ARGUMENTS:
store : Current water store (mm).
rain : Liquid input depth/rate on this operator time base.
pet : Potential evaporation depth/rate on this operator time base.
capacity : Store or infiltration capacity in this operator.
days : Residence time (days).

OUTPUT ARGUMENTS:
Model flux/rate tuple in the argument time base.
"""
function zone(store, rain, pet, capacity, days)
    wet = bounded(store/capacity)
    intercept = min(rain, pet)
    return ((rain-intercept)*wet*wet,
            intercept+(pet-intercept)*wet*(2-wet), max(store, 0.0)/days)
end

"""
    setup(...)

Prepare parameter-dependent constants and reference forcing.

INPUT ARGUMENTS:
p : 42 physical CaRT+ parameters in native order.
f : Forcing [P, T, PET, training] in the caller layout.
durations : Positive observation interval durations (days).
train_days : Total duration of training intervals (days).
m : Positive routing refinement: stages per X4 time base.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Named tuple of parameter-dependent constants and reference forcing.
"""
function setup(::Val{:plus}, p, f, durations, train_days, m)
    rainfall = sum(f[i, 1] for i in axes(f, 1) if f[i, 4] == 1)
    vegetation = [sigmoid((f[i, 2]-p[23])/p[24]) for i in axes(f, 1)]
    time, year = 0.0, 0.0
    veg0 = zero(eltype(p))
    for i in eachindex(durations)
        w = min(durations[i], max(365-time, 0.0))
        veg0 += w*vegetation[i]
        year += w
        time += durations[i]
    end
    all(==(1.0), durations) || error(
        "Current benchmark supports daily forcing only")
    n = size(f,1)
    mean_temp = sum(f[i,2] for i in 1:n if f[i,4] == 1)/train_days
    ground = fill(mean_temp,n)
    derivative = zeros(n)
    previous, previous_derivative = 0.0, 0.0
    tg = primal(p[13])
    for lag in 1:min(n,365)
        value = ccall((:erfc, Base.Math.libm), Cdouble, (Cdouble,), sqrt(
            tg/lag))
        d = -exp(-tg/lag)/sqrt(pi*tg*lag)
        for i in lag:n
            anomaly = f[i-lag+1,2]-mean_temp
            ground[i] += (value-previous)*anomaly
            derivative[i] += (d-previous_derivative)*anomaly
        end
        previous,previous_derivative = value,d
    end
    ground_temp = p[13] isa SparseJet ? [chain(ground[i],p[13],derivative[
        i]) for i in 1:n] : ground
    return (; vegetation, ground_temp, veg0=veg0/year, mean_rain=max(
        rainfall/
        train_days, 0.1),
            upland=1-p[14], rate=m/p[34], availability=0.02,
                transition=0.01)
end

"""
    groundwater_reference(...)

Construct the groundwater reference from pilot recharge.

INPUT ARGUMENTS:
p : Model parameter vector;
CaRT calibration or CaRT+ physical units.
recharge : Recharge supplied to the groundwater store.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
groundwater_reference(::Val{:plus}, p, recharge) = recharge*p[20]

"""
    initialize!(...)

Initialize model water stores in place.

INPUT ARGUMENTS:
y : Numerical state/operand;
augmented with sensitivities when enabled.
p : Model parameter vector;
CaRT calibration or CaRT+ physical units.
c : Prepared model constants for the selected parameter vector.
reference : Pilot mean recharge or reference storage used by the caller.
pilot : Whether to run the reference-recharge initialization pass.
initial : Initial stores (mm), or None/empty to use the spin-up policy.
stores : Store count, state vector, or caller-owned state buffer.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Mutates the supplied state/output arrays;
any returned flux is in model
units.
"""
function initialize!(::Val{:plus}, y, p, c, reference, pilot, initial,
    stores)
    if initial !== nothing
        copyto!(y, 1, initial, 1, stores)
    else
        y[6] = 0.5p[7]
        y[7] = 0.7p[9]
        y[8] = 0.3p[15]
        y[9] = 0.3p[26]
        y[10] = 0.5p[17]
        y[11] = c.mean_rain
        y[12] = c.veg0
        if !pilot
            y[13] = reference
            y[14] = 0.5p[35]
        end
    end
end

"""
    ledger(...)

Evaluate the water-balance ledger from storage and integrals.

INPUT ARGUMENTS:
y : Numerical state/operand;
augmented with sensitivities when enabled.
a : First numerical operand or elevation-band fractions.
p : Model parameter vector;
CaRT calibration or CaRT+ physical units.
ns : Number of hydrological state entries.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Water-balance ledger (mm), including cumulative flux integrals.
"""
function ledger(::Val{:plus}, y, a, p, ns)
    water = primal(y[6]+(1-p[14])*y[7]+p[14]*y[8]+y[10]+y[13]+y[14])
    water += sum(a[b]*primal(y[b]) for b in 1:5)
    water += sum(primal(y[j]) for j in 15:ns)
    return water-primal(y[ns+4]+y[ns+3]-y[ns+2]-y[ns+6]-y[ns+1])
end

"""
    plus_rhs!(...)

Write the coupled CaRT+ state and flux derivatives in place.

INPUT ARGUMENTS:
out : Flux/state output;
modified in place for mutating routines.
x : Numerical operand;
scalar, vector, or forward-mode scalar.
p : Model parameter vector;
CaRT calibration or CaRT+ physical units.
c : Prepared model constants for the selected parameter vector.
a : Five nonnegative band fractions, summing to one.
eta9 : Exit fractions of the 90-percent routing branch.
eta1 : Exit fractions of the 10-percent routing branch.
ns : Number of hydrological state entries.
reference : Pilot mean recharge or reference storage used by the caller.
pilot : Whether to run the reference-recharge initialization pass.
weather : Current meteorological forcing rates.

OUTPUT ARGUMENTS:
Mutates the supplied state/output arrays;
any returned flux is in model
units.
"""
function plus_rhs!(out, x, p, c, a, eta9, eta1, ns, reference, pilot,
    weather, collectors=nothing)
    snowfall, melt_demand, pet, sub_demand, liquid_rain, effective,
        thermal, vegetation = weather
    liquid = liquid_rain
    snow_et = zero(eltype(x))
    for b in 1:5
        available = max(x[b], 0.0)/c.availability
        sub = min(sub_demand, available)
        melt = min(max(available-sub, 0.0), melt_demand[b])
        out[b] = snowfall[b]-sub-melt
        liquid += a[b]*melt
        snow_et += a[b]*sub
    end
    demand = pet*(1-p[22]*(1-bounded(x[12])))
    eh = min(demand, max(x[6], 0.0)/c.availability)
    qh = max(x[6], 0.0)/p[8]
    fh = qh+max(liquid-eh-qh, 0.0)*bounded((x[6]/p[7]-(1-c.transition))/
        c.transition)
    ep = max(demand-eh, 0.0)
    capacity = p[12]
    qx = excess_rate(max(fh-ep, 0.0), capacity)
    ps = fh-qx
    qs, es, ds = production(x[7], ps, ep, p[9], p[11], p[10], true,
        c.transition)
    qn, en, fn = zone(x[8], ps, ep, p[15], p[16])
    qw, ew, fw = zone(x[9], ps, ep, p[26], p[27])
    ez = c.upland*es+p[14]*en
    fast = qx+c.upland*qs+p[14]*qn
    qa, ea, da = production(x[10], fast, max(ep-ez, 0.0), p[17], p[18],
        p[19],
                            false, c.transition)
    recharge = c.upland*ds+da
    out[6] = liquid-eh-fh
    out[7] = ps-qs-es-ds
    out[8] = ps-qn-en-fn
    out[9] = ps-qw-ew-fw
    out[10] = fast-qa-ea-da
    out[11] = zero(eltype(x))
    out[12] = (vegetation-x[12])/p[25]
    if pilot
        out[13] = recharge
        return
    end
    gw, quick = max(x[13], 0.0), max(x[14], 0.0)
    qg = gw*gw/(reference*p[20])
    eg = p[21]*gw*max(ep-ez-ea, 0.0)/(gw+reference)
    connected = p[28]+(1-p[28])*sigmoid((x[9]/p[26]-p[29]+
        p[31]*bounded(x[7]/p[9]))/p[30])
    bypass = p[33]*connected*qa
    i9, i1 = qa-bypass, bypass
    if collectors === nothing
        u9 = cascade!(out,x,14,eta9,i9,c.rate)
        u1 = cascade!(out,x,14+length(eta9),eta1,i1,c.rate)
    else
        u9,u1 = collectors
        fill!(view(out,15:ns),zero(eltype(x)))
    end
    exchange = p[36]*(quick/p[35])^3.5
    ir = u9+0.9*(p[37]+exchange)
    if quick <= 0
        ir = max(ir, 0.0)
    end
    qb = max(u1+0.1*(p[37]+exchange), 0.0)
    modulation = log(max(connected, 1e-12))+thermal+p[41]*log(max(quick,
        1e-3)/p[35])
    qr = 0.25quick*(quick/p[35])^4*exp(6tanh(modulation/6))
    preloss = qr+qb+p[14]*fn+qg
    reported = excess_rate(preloss, p[42])
    out[13] = recharge-qg-eg
    out[14] = ir-qr
    out[ns+1] = reported
    out[ns+2] = eh+ez+ea+eg+snow_et
    out[ns+3] = ir+qb-u9-u1
    out[ns+4] = effective
    out[ns+5] = recharge
    out[ns+6] = preloss-reported
    out[ns+7] = preloss
    return i9, i1
end

"""
    advance!(...)

Advance model states and cumulative fluxes by one interval.

INPUT ARGUMENTS:
y : Numerical state/operand;
augmented with sensitivities when enabled.
w : Integration workspace or scalar operand in this helper.
i : Observation/state index.
f : Forcing [P, T, PET, training] in the caller layout.
dt : Integration or observation interval duration (days).
offsets : Elevation-dependent temperature offsets (deg C).
a : Five nonnegative band fractions, summing to one.
c : Prepared model constants for the selected parameter vector.
p : 42 physical CaRT+ parameters in native order.
eta9 : Exit fractions of the 90-percent routing branch.
eta1 : Exit fractions of the 10-percent routing branch.
ns : Number of hydrological state entries.
reference : Pilot mean recharge or reference storage used by the caller.
pilot : Whether to run the reference-recharge initialization pass.
rtol : Positive relative integration-error tolerance (-).
atol : Positive absolute integration-error tolerance for augmented states.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Mutates the supplied state/output arrays;
any returned flux is in model
units.
"""
function advance!(::Val{:plus}, y::Vector{T}, w, i, f, dt, offsets, a, c, p,
                  eta9, eta1, ns, reference, pilot, rtol, atol) where {T}
    rain, temp, pet = f[i, 1]/dt, f[i, 2], f[i, 3]/dt
    warm = ntuple(b -> temp-p[6]*offsets[b]-p[1], 5)
    snowfall = ntuple(b -> warm[b] < 0 ? p[3]*rain : zero(T), 5)
    melt = ntuple(b -> warm[b] < 0 ? zero(T) : p[2]*warm[b]+p[5]*pet, 5)
    liquid = sum(warm[b] < 0 ? 0.0 : a[b]*rain for b in 1:5)
    cold_area = sum(warm[b] < 0 ? a[b] : 0.0 for b in 1:5)
    effective = rain+(p[3]-1)*rain*cold_area
    tk = max(c.ground_temp[i], 0.0)+273.15
    thermal = -log(10.0)*247.8*(1/(tk-140)-1/153.15)-p[40]*sigmoid((
        p[38]-temp)/p[39])
    weather = (snowfall, melt, pet, p[4]*pet, liquid, effective,
        thermal, c.vegetation[i])
    # Evaluate the captured right-hand side for this interval.
    rhs!(out, x) = plus_rhs!(out, x, p, c, a, eta9, eta1, ns, reference,
        pilot, weather)
    if !pilot && w.solver in (Val(:rk2_ar),Val(:rk2_ar_sparse))
        ar_rhs!(out,state,collectors) = plus_rhs!(out,state,p,c,a,
            eta9,eta1,ns,reference,pilot,weather,collectors)
        integrate_ar!(Val(:plus),y,ar_rhs!,dt,w,rtol,atol,
            c.rate,eta9,eta1,ns,w.solver === Val(:rk2_ar_sparse))
    else
        integrate!(y,rhs!,dt,w,rtol,atol,pilot ? 12 : ns)
    end
    check_stores(y, pilot ? 12 : ns, atol)
end
"""
    valid_parameters(...)

Check physical parameter constraints for the model.

INPUT ARGUMENTS:
p : Model parameter vector;
CaRT calibration or CaRT+ physical units.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
function valid_parameters(::Val{:plus}, p)
    positive = (2, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 20,
                24, 25, 26, 27, 30, 34, 35, 39, 42)
    nonnegative = (3, 4, 5, 13, 21, 31, 32, 37, 40, 41)
    fractions = (14, 22, 28, 33)
    return all(i -> p[i] > 0, positive) && all(i -> p[i] >= 0,
        nonnegative) &&
           all(i -> 0 <= p[i] <= 1, fractions) && p[36] <= 0
end

"""
    valid_initial(...)

Construct a valid detached initial state for a test.

INPUT ARGUMENTS:
y : Numerical state/operand;
augmented with sensitivities when enabled.
p : Model parameter vector;
CaRT calibration or CaRT+ physical units.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
valid_initial(::Val{:plus}, y, p) =
    all(y[s] <= p[c] for (s, c) in zip(6:10, (7, 9, 15, 26, 17))) &&
        y[12] <= 1

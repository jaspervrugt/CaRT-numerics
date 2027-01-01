# ========================================================================
# SAGEhydrology | Julia model source
# File: Julia/rk2_ar/cart_ode.jl
#
# Independent CaRT / CaRT+ hydrologic model and supporting routines.
#
# SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
# Upstream model: Xia (2026). See the native model license notices.
# ========================================================================

"""
    setup(...)

Prepare parameter-dependent constants and reference forcing.

INPUT ARGUMENTS:
p : 10 CaRT calibration coordinates, including logarithmic entries.
f : Forcing [P, T, PET, training] in the caller layout.
durations : Positive observation interval durations (days).
train_days : Total duration of training intervals (days).
m : Positive routing refinement: stages per X4 time base.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Named tuple of parameter-dependent constants and reference forcing.
"""
function setup(::Val{:cart}, p, f, durations, train_days, m)
    return (; capacity=exp(p[1]), quick_scale=exp(p[3]), tau=exp(p[4]),
            kp=(4/9)^4*exp(p[6]), melt=exp(p[8]), lapse=exp(p[10]),
            rate=m/p[2])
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
groundwater_reference(::Val{:cart}, p, recharge) = recharge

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
function initialize!(::Val{:cart}, y, p, c, reference, pilot, initial,
    stores)
    if initial !== nothing
        copyto!(y, 1, initial, 1, stores)
    else
        y[6] = 0.7*c.capacity
        if !pilot
            y[7] = 0.5*c.quick_scale
            y[8] = reference*c.tau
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
function ledger(::Val{:cart}, y, a, p, ns)
    water = sum(a[b]*primal(y[b]) for b in 1:5)
    water += sum(primal(y[j]) for j in 6:ns)
    return water-primal(y[ns+4]-y[ns+2]-y[ns+3]-y[ns+1])
end

"""
    cart_rates(...)

Partition rainfall, snowfall, sublimation, and snowmelt rates.

INPUT ARGUMENTS:
snowfall : Band snowfall depth/rate on the selected time base.
melt : Band melt depth/rate on the selected time base.
active : Flags for snow bands with an active snow store.
sub_demand : Potential sublimation rate for each band.
liquid_rain : Liquid precipitation rate supplied to the snow calculation.
pet : Potential evaporation depth/rate on this operator time base.
a : First numerical operand or elevation-band fractions.

OUTPUT ARGUMENTS:
Model flux/rate tuple in the argument time base.
"""
function cart_rates(snowfall, melt, active, sub_demand, liquid_rain, pet, a)
    subs = ntuple(b -> active[b] ? sub_demand : min(sub_demand,
        snowfall[b]), 5)
    thaw = ntuple(b -> active[b] ? melt[b] : min(melt[b], max(
        snowfall[b]-subs[b], 0.0)), 5)
    snow_rate = ntuple(b -> snowfall[b]-subs[b]-thaw[b], 5)
    liquid = liquid_rain
    sub_total = zero(sub_demand)
    for b in 1:5
        liquid += a[b]*thaw[b]
        sub_total += a[b]*subs[b]
    end
    intercepted = min(liquid, pet)
    return snow_rate, liquid-intercepted, pet-intercepted, intercepted+
        sub_total
end

"""
    cart_rhs!(...)

Write the coupled CaRT state and flux derivatives in place.

INPUT ARGUMENTS:
out : Flux/state output;
modified in place for mutating routines.
y : Numerical state/operand;
augmented with sensitivities when enabled.
rates : Prepared forcing/state rates for the current interval.
c : Prepared model constants for the selected parameter vector.
p : Model parameter vector;
CaRT calibration or CaRT+ physical units.
eta9 : Exit fractions of the 90-percent routing branch.
eta1 : Exit fractions of the 10-percent routing branch.
ns : Number of hydrological state entries.
reference : Pilot mean recharge or reference storage used by the caller.
pilot : Whether to run the reference-recharge initialization pass.
input : Forcing/storage input for the current operator.

OUTPUT ARGUMENTS:
Mutates the supplied state/output arrays;
any returned flux is in model
units.
"""
function cart_rhs!(out, y, rates, c, p, eta9, eta1, ns, reference,
    pilot, input, collectors=nothing)
    snow_rate, pn, en, atmospheric = rates
    for b in 1:5
        out[b] = snow_rate[b]
    end
    ratio = y[6]/c.capacity
    ratio2 = ratio*ratio
    infiltration = (1-ratio2)*pn
    evap = ratio*(2-ratio)*en
    recharge = 0.25*c.kp*y[6]*ratio2*ratio2
    out[6] = infiltration-evap-recharge
    if pilot
        out[7] = recharge
        return
    end
    direct = pn-infiltration
    i9, i1 = 0.9direct, 0.1direct
    if collectors === nothing
        u9 = cascade!(out, y, 8, eta9, i9, c.rate)
        u1 = cascade!(out, y, 8+length(eta9), eta1, i1, c.rate)
    else
        u9, u1 = collectors
        fill!(view(out,9:ns),zero(eltype(y)))
    end
    quick, groundwater = max(y[7], 0.0), max(y[8], 0.0)
    loss = -p[5]*(quick/c.quick_scale)^3.5
    qr = 0.25quick*(quick/c.quick_scale)^4
    qb = max(u1-0.1loss, 0.0)
    qg = groundwater*groundwater/(reference*c.tau*c.tau)
    out[7] = u9-qr-0.9loss
    out[8] = recharge-qg
    out[ns+1] = qr+qb+qg
    out[ns+2] = atmospheric+evap
    out[ns+3] = 0.9loss+min(u1, 0.1loss)
    out[ns+4] = input
    out[ns+5] = recharge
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
p : 10 CaRT calibration coordinates, including logarithmic entries.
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
function advance!(::Val{:cart}, y::Vector{T}, w, i, f, dt, offsets, a, c, p,
                  eta9, eta1, ns, reference, pilot, rtol, atol) where {T}
    rain, temp, pet = f[i, 1]/dt, f[i, 2], f[i, 3]/dt
    warm = ntuple(b -> temp-c.lapse*offsets[b]-p[7], 5)
    snowfall = ntuple(b -> warm[b] < 0 ? p[9]*rain : zero(T), 5)
    melt = ntuple(b -> warm[b] < 0 ? zero(T) : c.melt*warm[b], 5)
    sub_demand = zero(T)
    active = ntuple(b -> y[b] > 0 || snowfall[b]-sub_demand-melt[b] > 0, 5)
    liquid_rain = sum(warm[b] < 0 ? 0.0 : a[b]*rain for b in 1:5)
    cold_area = sum(warm[b] < 0 ? a[b] : 0.0 for b in 1:5)
    input = rain+(p[9]-1)*rain*cold_area
    t = 0.0
    while t < dt
        rates = cart_rates(snowfall, melt, active, sub_demand,
            liquid_rain, pet, a)
        rhs! = let segment_rates = rates
            (out, state) -> cart_rhs!(out, state, segment_rates, c, p,
                eta9, eta1,
                                       ns, reference, pilot, input)
        end
        candidates = ntuple(b -> active[b] && rates[1][b] < 0 ?
                            primal(y[b])/(-primal(rates[1][b])) : Inf, 5)
        segment = min(dt-t, minimum(candidates))
        segment > 0 || error("Invalid CaRT snow event")
        if !pilot && w.solver in (Val(:rk2_ar),Val(:rk2_ar_sparse))
            ar_rhs!(out,state,collectors) = cart_rhs!(out,state,
                rates,c,p,eta9,eta1,ns,reference,pilot,input,collectors)
            integrate_ar!(Val(:cart),y,ar_rhs!,segment,w,rtol,atol,
                c.rate,eta9,eta1,ns,w.solver === Val(:rk2_ar_sparse))
        else
            integrate!(y,rhs!,segment,w,rtol,atol)
        end
        t += segment
        for b in 1:5
            abs(candidates[b]-segment) < 1e-11*max(1.0, dt) || continue
            # Depletion changes the vector field. Correct the tangents for
            # the derivative of the event time before continuing the
            # interval.
            if T <: SparseJet
                before, after = w.stage, w.candidate
                cart_rhs!(before, y, rates, c, p, eta9, eta1, ns,
                    reference, pilot, input)
                event = y[b]
                drain = primal(before[b])
                active = Base.setindex(active, false, b)
                y[b] = zero(T)
                rates = cart_rates(snowfall, melt, active, sub_demand,
                    liquid_rain, pet, a)
                cart_rhs!(after, y, rates, c, p, eta9, eta1, ns,
                    reference, pilot, input)
                for j in eachindex(y)
                    jump = primal(before[j])-primal(after[j])
                    if jump != 0
                        correction = chain(0.,event,-jump/drain)
                        y[j] = y[j]+correction
                    end
                end
            else
                active = Base.setindex(active, false, b)
            end
            y[b] = zero(T)
        end
        dt-t < 1e-14 && break
    end
    check_stores(y, pilot ? 6 : ns, atol)
    primal(y[6]) <= primal(c.capacity)+max(1e-7, 100atol) ||
        error("CaRT soil exceeds capacity")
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
valid_parameters(::Val{:cart}, p) = p[2] > 0 && p[5] <= 0 && p[9] >= 0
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
valid_initial(::Val{:cart}, y, p) = y[6] <= exp(p[1])

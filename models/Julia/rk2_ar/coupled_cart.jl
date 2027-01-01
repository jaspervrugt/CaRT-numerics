# ========================================================================
# SAGEhydrology | Julia model source
# File: Julia/rk2_ar/coupled_cart.jl
#
# Independent CaRT / CaRT+ hydrologic model and supporting routines.
#
# SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
# Upstream model: Xia (2026). See the native model license notices.
# ========================================================================

module SparseCaRT

export simulate_cart, simulate_cartplus

include("dop853_coefficients.jl")
include("integration.jl")
include("sparse_jet.jl")
include("analytic_cascade.jl")
const CART_ROUTE_KEYS = (1, 2, 6, 7, 8, 9, 10)
const PLUS_ROUTE_KEYS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15,
    16, 17, 18, 19, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 33, 34)
include("rk2_ar.jl")

"""
    exits(...)

Construct the cascade exit fractions for a unit hydrograph.

INPUT ARGUMENTS:
m : Positive routing refinement: stages per X4 time base.
symmetric : Whether to use the symmetric two-time-base hydrograph.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
function exits(m, symmetric)
    weights = zeros(symmetric ? 2m : m)
    previous = 0.0
    for j in eachindex(weights)
        x = j/m
        h = symmetric ? (x <= 1 ? 0.5*x^2.5 : 1-0.5*(2-x)^2.5) : x^2.5
        weights[j] = h-previous
        previous = h
    end
    survival = 0.0
    for j in reverse(eachindex(weights))
        survival += weights[j]
        weights[j] /= survival
    end
    return weights
end

"""
    cascade!(...)

Advance routing-cascade derivatives in place.

INPUT ARGUMENTS:
out : Flux/state output;
modified in place for mutating routines.
state : State vector (including tangent lanes when enabled).
offset : Offset of a routing-state block in the full state vector.
eta : Routing-stage exit fractions (-).
incoming : Water entering the current routing stage or store.
rate : Recession or cascade release rate (1/day).

OUTPUT ARGUMENTS:
Mutates the supplied state/output arrays;
any returned flux is in model
units.
"""
function cascade!(out, state, offset, eta, incoming, rate)
    collected = zero(incoming)
    @inbounds for j in eachindex(eta)
        release = rate*state[offset+j]
        out[offset+j] = incoming-release
        collected += eta[j]*release
        incoming = (1-eta[j])*release
    end
    return collected
end

"""
    check_stores(...)

Reject nonfinite or materially negative accepted water stores.

INPUT ARGUMENTS:
y : Numerical state/operand;
augmented with sensitivities when enabled.
count : Number of intervals or state entries in this helper.
atol : Positive absolute integration-error tolerance for augmented states.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
function check_stores(y, count, atol)
    limit = max(1e-7, 100atol)
    for i in 1:count
        v = primal(y[i])
        isfinite(v) && v >= -limit || error(
            "Invalid accepted storage at index $i")
    end
end

"""
    simulate(...)

Simulate model fluxes and optional discharge sensitivities.

INPUT ARGUMENTS:
model : Model used by this numerical operator.
forcing : N-by-4 forcing [P, T, PET, training];
depths mm/interval, T deg C.
elevation : Five elevation-band heights (m).
area : Five nonnegative band fractions, summing to one.
parameters : 10 encoded CaRT coordinates or 42 packed CaRT+ values.
seeds : Parameter-index and derivative-scale pairs for tangent directions.
refinement : Positive number of routing stages per X4 time base.
interval_days : Positive interval duration (days), scalar or length N.
initial : Initial stores (mm), or None/empty to use the spin-up policy.
solver : Integration method or solver-control object.
rtol : Positive relative integration-error tolerance (-).
atol : Positive absolute integration-error tolerance for augmented states.
infiltration_floor : Minimum infiltration capacity (mm/day).

OUTPUT ARGUMENTS:
Named tuple: q (mm/interval), jacobian (selected parameter directions),
balance (mm). Disabled sensitivities have zero columns.
"""
function simulate(model, forcing, elevation, area, parameters, seeds;
                  refinement=16, interval_days=1.0, initial=nothing,
                  solver=:dop853, rtol=1e-8, atol=1e-10,
                      infiltration_floor=0.0)
    n = size(forcing, 1)
    np = model === Val(:cart) ? 10 : 42
    pilot_stores = model === Val(:cart) ? 6 : 12
    integrals = model === Val(:cart) ? 5 : 7
    size(forcing) == (n, 4) && n > 0 && length(parameters) == np &&
        length(elevation) == length(area) == 5 || throw(ArgumentError(
            "Invalid input dimensions"))
    all(isfinite, forcing) && all(isfinite, parameters) && all(isfinite,
        elevation) &&
        all(>=(0), area) && isapprox(sum(area), 1; atol=1e-10, rtol=0) &&
        all(>=(0), view(forcing, :, [1, 3])) ||
        throw(ArgumentError(
            "Invalid forcing, elevation, area or parameters"))
    solver in (:rk2, :rk23, :dop853, :rk2_ar, :rk2_ar_sparse) &&
        refinement isa Integer &&
        refinement > 0 &&
        isfinite(rtol) && isfinite(atol) && min(rtol, atol) > 0 ||
        throw(ArgumentError("Invalid integration settings"))
    stores = pilot_stores+2+3refinement
    valid_parameters(model, parameters) || throw(ArgumentError(
        "Invalid model parameters"))
    durations = interval_days isa Real ? fill(Float64(interval_days),
        n) : Float64.(interval_days)
    length(durations) == n && all(t -> isfinite(t) && t > 0, durations) ||
        throw(ArgumentError(
            "Expected positive observation interval durations"))
    train = view(forcing, :, 4)
    all(t -> t == 0 || t == 1, train) && any(==(1), train) ||
        throw(ArgumentError("Expected a nonempty binary training mask"))
    initial === nothing || (length(initial) == stores &&
        all(t -> isfinite(t) && t >= 0, initial) &&
        valid_initial(model, initial, parameters)) || throw(
            ArgumentError("Invalid initial stores"))
    all(s -> 1 <= s[1] <= np && isfinite(s[2]), seeds) ||
        throw(ArgumentError("Invalid sensitivity seed"))
    if solver == :rk2_ar_sparse && !isempty(seeds)
        [s[1] for s in seeds] == collect(1:np) ||
            error("Sparse trial requires every native seed in model order")
    end
    p = if isempty(seeds)
        Float64.(parameters)
    else
        @assert [s[1] for s in seeds] == collect(1:np)
        [seedjet(Float64(parameters[i]),i,seeds[i][2],Val(
            np)) for i in 1:np]
    end
    isfinite(infiltration_floor) && infiltration_floor >= 0 ||
        throw(ArgumentError("Invalid infiltration floor"))
    return run_model(model, forcing, elevation, area, p, durations, initial,
                     refinement, stores, pilot_stores, integrals,
                         solver, rtol, atol,
                     infiltration_floor)
end

"""
    run_model(...)

Integrate the selected model over all forcing intervals.

INPUT ARGUMENTS:
model : Model used by this numerical operator.
f : Forcing [P, T, PET, training] in the caller layout.
z : Five elevation-band heights (m).
a : Five nonnegative band fractions, summing to one.
p : 10 encoded CaRT coordinates or 42 packed CaRT+ values.
durations : Positive observation interval durations (days).
initial : Initial stores (mm), or None/empty to use the spin-up policy.
m : Positive routing refinement: stages per X4 time base.
stores : Store count, state vector, or caller-owned state buffer.
pilot_stores : Pilot stores used by this numerical operator.
integrals : Integrals used by this numerical operator.
solver : Integration method or solver-control object.
rtol : Positive relative integration-error tolerance (-).
atol : Positive absolute integration-error tolerance for augmented states.
infiltration_floor : Minimum infiltration capacity (mm/day).

OUTPUT ARGUMENTS:
Named tuple: q (mm/interval), jacobian (selected parameter directions),
balance (mm). Disabled sensitivities have zero columns.
"""
function run_model(model, f, z, a, p::Vector{T}, durations, initial, m,
                   stores, pilot_stores, integrals, solver, rtol, atol,
                       infiltration_floor) where {T}
    mean_elevation = sum(a[b]*z[b] for b in 1:5)
    offsets = [(z[b]-mean_elevation)/1000 for b in 1:5]
    eta9, eta1 = exits(m, false), exits(m, true)
    train_days = sum(durations[i] for i in axes(f, 1) if f[i, 4] == 1)
    context = setup(model, p, f, durations, train_days, m)
    if model === Val(:plus)
        context = merge(context, (; infiltration_floor))
    end
    pilot = zeros(T, pilot_stores+1)
    initialize!(model, pilot, p, context, zero(T), true, initial,
        pilot_stores)
    workspace = Workspace(pilot, solver)
    recharge = zero(T)
    pilot_end = findlast(==(1), view(f, :, 4))
    for i in 1:pilot_end
        before = pilot[end]
        advance!(model, pilot, workspace, i, f, durations[i], offsets,
            a, context,
                 p, eta9, eta1, stores, zero(T), true, rtol, atol)
        if f[i, 4] == 1
            recharge += pilot[end]-before
        end
    end
    reference = groundwater_reference(model, p, max(recharge/train_days,
        1e-6))
    state = zeros(T, stores+integrals)
    initialize!(model, state, p, context, reference, false, initial, stores)
    workspace = Workspace(state, solver)
    q = zeros(size(f, 1))
    jacobian = zeros(size(f, 1), width(T)-1)
    balance = similar(q)
    previous_ledger = ledger(model, state, a, p, stores)
    for i in eachindex(q)
        before = state[stores+1]
        advance!(model, state, workspace, i, f, durations[i], offsets,
            a, context,
                 p, eta9, eta1, stores, reference, false, rtol, atol)
        flow = state[stores+1]-before
        q[i] = primal(flow)
        for j in axes(jacobian, 2)
            jacobian[i, j] = component(flow, j+1)
        end
        current_ledger = ledger(model, state, a, p, stores)
        balance[i] = current_ledger-previous_ledger
        previous_ledger = current_ledger
    end
    all(isfinite, q) && all(isfinite, jacobian) || error(
        "Nonfinite model output")
    return (; q, jacobian, balance)
end

"""
    simulate_cart(forcing, elevation, area, parameters; jacobian=false,
    options...)

Run coupled CaRT with 10 calibration-coordinate parameters. Forcing columns
are precipitation depth (mm), temperature (°C), PET depth (mm) and training
mask. Elevation and area give the five band elevations (m) and area
fractions.
Return interval discharge, its Jacobian (zero columns if disabled), and the
water-balance residual, all in observation order.

Options include `solver=:dop853`, `:rk2`, or `:rk23`, `rtol`, `atol`,
`refinement=16`, `interval_days=1.0` (scalar or vector), and detached
`initial` stores in the native model's order.
"""
function simulate_cart(f, z, a, p; jacobian=false, options...)
    seeds = jacobian ? ntuple(i -> (i, 1.0), 10) : ()
    return simulate(Val(:cart), f, z, a, p, seeds; options...)
end

"""
    simulate_cartplus(forcing, elevation, area, parameters; seeds=(),
    options...)

Run coupled CaRT+ with 42 packed internal physical coefficients.
These represent 27 local and 10 shared values, not 42 fitted parameters.
Each `(parameter_index, derivative_scale)` seed gives a Jacobian column.
Indices are one-based. Use a scale of 1 for a physical parameter direction
and the parameter value for a log-coordinate direction. Inputs, outputs
and solver options otherwise follow `simulate_cart`.
"""
function simulate_cartplus(f, z, a, p; seeds=(), options...)
    columns = Tuple((Int(i), Float64(scale)) for (i, scale) in seeds)
    return simulate(Val(:plus), f, z, a, p, columns; options...)
end

include("cart_ode.jl")
include("cartplus_ode.jl")

end

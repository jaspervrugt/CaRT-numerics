# ========================================================================
# SAGEhydrology | Julia model source
# File: Julia/rk2_ar/integration.jl
#
# Independent CaRT / CaRT+ hydrologic model and supporting routines.
#
# SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
# Upstream model: Xia (2026). See the native model license notices.
# ========================================================================

struct Tangent{N}
    value::Float64
    slope::NTuple{N,Float64}
end

"""
    primal(...)

Extract the real/primal value without derivative lanes.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
primal(x::Real) = x
"""
    primal(...)

Extract the real/primal value without derivative lanes.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
primal(x::Tangent) = x.value
"""
    width(...)

Return the number of primal and tangent components.

INPUT ARGUMENTS:
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
width(::Type{Float64}) = 1
"""
    width(...)

Return the number of primal and tangent components.

INPUT ARGUMENTS:
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
width(::Type{Tangent{N}}) where {N} = N+1
"""
    component(...)

Extract one primal/derivative component of a tangent.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
_ : Reserved/unused callback argument.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
component(x::Float64, _) = x
"""
    component(...)

Extract one primal/derivative component of a tangent.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
i : Observation/state index.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
component(x::Tangent, i) = i == 1 ? x.value : x.slope[i-1]

"""
    Base.convert(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.convert(::Type{Tangent{N}}, x::Real) where {N} =
    Tangent{N}(x, ntuple(_ -> 0.0, Val(N)))
"""
    Base.zero(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.zero(::Type{Tangent{N}}) where {N} = convert(Tangent{N}, 0.0)
"""
    Base.zero(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.zero(x::Tangent) = zero(typeof(x))
"""
    Base.:+(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline Base.:+(x::Tangent{N}, y::Tangent{N}) where {N} =
    Tangent(x.value+y.value, ntuple(i -> x.slope[i]+y.slope[i], Val(N)))
"""
    Base.:-(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline Base.:-(x::Tangent{N}, y::Tangent{N}) where {N} =
    Tangent(x.value-y.value, ntuple(i -> x.slope[i]-y.slope[i], Val(N)))
"""
    Base.:-(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline Base.:-(x::Tangent) = chain(-x.value, x, -1.0)
"""
    Base.:*(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline Base.:*(x::Tangent{N}, y::Tangent{N}) where {N} =
    Tangent(x.value*y.value, ntuple(i -> x.slope[i]*y.value+x.value*
        y.slope[i], Val(N)))
"""
    Base.:/(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline function Base.:/(x::Tangent{N}, y::Tangent{N}) where {N}
    value = x.value/y.value
    inv_y = inv(y.value)
    factor = -value*inv_y
    return Tangent(value, ntuple(i -> inv_y*x.slope[i]+factor*
        y.slope[i], Val(N)))
end
"""
    chain(...)

Combine scalar values with chain-rule derivative lanes.

INPUT ARGUMENTS:
value : Primal scalar or numerical operand.
x : Numerical operand;
scalar, vector, or forward-mode scalar.
factor : Multiplicative derivative or flux scaling factor.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline chain(value, x::Tangent{N}, factor) where {N} =
    Tangent(value, ntuple(i -> factor*x.slope[i], Val(N)))
"""
    Base.:+(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.:+(x::Tangent, y::Real) = Tangent(x.value+y, x.slope)
"""
    Base.:+(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.:+(x::Real, y::Tangent) = y+x
"""
    Base.:-(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.:-(x::Tangent, y::Real) = Tangent(x.value-y, x.slope)
"""
    Base.:-(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.:-(x::Real, y::Tangent) = -(y-x)
"""
    Base.:*(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline Base.:*(x::Tangent, y::Real) = chain(x.value*y, x, y)
"""
    Base.:*(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.:*(x::Real, y::Tangent) = y*x
"""
    Base.:/(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline Base.:/(x::Tangent, y::Real) = chain(x.value/y, x, inv(Float64(y)))
"""
    Base.:/(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.:/(x::Real, y::Tangent) = convert(typeof(y), x)/y
"""
    Base.:<(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.:<(x::Tangent, y::Real) = x.value < y
"""
    Base.:<=(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.:<=(x::Tangent, y::Real) = x.value <= y
"""
    Base.:>(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.:>(x::Tangent, y::Real) = x.value > y
"""
    Base.min(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.min(x::T, y::T) where {T<:Tangent} = y.value < x.value ? y : x
"""
    Base.max(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.max(x::T, y::T) where {T<:Tangent} = x.value < y.value ? y : x
"""
    Base.min(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.min(x::T, y::Real) where {T<:Tangent} = y < x.value ? convert(T, y) : x
"""
    Base.max(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
y : Numerical state/operand;
augmented with sensitivities when enabled.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
Base.max(x::T, y::Real) where {T<:Tangent} = x.value < y ? convert(T, y) : x
"""
    Base.exp(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline function Base.exp(x::Tangent)
    v = exp(x.value)
    chain(v, x, v)
end
"""
    Base.expm1(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline Base.expm1(x::Tangent) = chain(expm1(x.value), x, exp(x.value))
"""
    Base.log(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline Base.log(x::Tangent) = chain(log(x.value), x, inv(x.value))
"""
    Base.log1p(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline Base.log1p(x::Tangent) = chain(log1p(x.value), x, inv(1+x.value))
"""
    Base.tanh(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline function Base.tanh(x::Tangent)
    v = tanh(x.value)
    chain(v, x, 1-v*v)
end
"""
    Base.:^(...)

Apply the Julia scalar operation with forward derivative propagation.

INPUT ARGUMENTS:
x : Numerical operand;
scalar, vector, or forward-mode scalar.
p : Model parameter vector;
CaRT calibration or CaRT+ physical units.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline function Base.:^(x::Tangent, p::Real)
    value = x.value^p
    factor = p == 0 ? 0.0 : p*x.value^(p-1)
    return chain(value, x, factor)
end

"""
    seed_parameters(...)

Seed the selected physical parameter derivative directions.

INPUT ARGUMENTS:
p : Model parameter vector;
CaRT calibration or CaRT+ physical units.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
seed_parameters(p, ::Tuple{}) = p
"""
    seed_parameters(...)

Seed the selected physical parameter derivative directions.

INPUT ARGUMENTS:
p : Model parameter vector;
CaRT calibration or CaRT+ physical units.
seeds : Parameter-index and derivative-scale pairs for tangent directions.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
function seed_parameters(p, seeds::NTuple{N,Tuple{Int,Float64}}) where {N}
    return [Tangent(p[i], ntuple(j -> seeds[j][1] == i ? seeds[j][2] :
        0.0, Val(N)))
            for i in eachindex(p)]
end

mutable struct Workspace{T,S}
    stages::Vector{Vector{T}}
    stage::Vector{T}
    candidate::Vector{T}
    step::Float64
    solver::S
end

"""
    Workspace(...)

Allocate the explicit Runge-Kutta integration workspace.

INPUT ARGUMENTS:
y : Numerical state/operand;
augmented with sensitivities when enabled.
solver : Integration method or solver-control object.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
function Workspace(y, solver)
    stages = solver in (:rk2,:rk2_ar,
        :rk2_ar_sparse) ? 2 : solver == :rk23 ? 4 : 13
    return Workspace([similar(y) for _ in 1:stages],
                     similar(y), similar(y), 0.001, Val(solver))
end

"""
    integrate!(...)

Integrate an augmented state over the requested duration.

INPUT ARGUMENTS:
y : Numerical state/operand;
augmented with sensitivities when enabled.
rhs! : Rhs! used by this numerical operator.
dt : Integration or observation interval duration (days).
w : Integration workspace or scalar operand in this helper.
rtol : Positive relative integration-error tolerance (-).
atol : Positive absolute integration-error tolerance for augmented states.
stores : Store count, state vector, or caller-owned state buffer.

OUTPUT ARGUMENTS:
Mutates the supplied state/output arrays;
any returned flux is in model
units.
"""
integrate!(y, rhs!, dt, w, rtol, atol, stores=0) =
    integrate!(w.solver, y, rhs!, dt, w, rtol, atol, stores)

"""
    integrate!(...)

Integrate an augmented state over the requested duration.

INPUT ARGUMENTS:
y : Numerical state/operand;
augmented with sensitivities when enabled.
rhs! : Rhs! used by this numerical operator.
dt : Integration or observation interval duration (days).
w : Integration workspace or scalar operand in this helper.
rtol : Positive relative integration-error tolerance (-).
atol : Positive absolute integration-error tolerance for augmented states.
_ : Reserved/unused callback argument.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Mutates the supplied state/output arrays;
any returned flux is in model
units.
"""
function integrate!(::Val{:rk2}, y::Vector{T}, rhs!, dt, w, rtol, atol,
    _) where {T}
    first, second = w.stages
    euler, heun = w.stage, w.candidate
    rhs!(first, y)
    t = 0.0
    for _ in 1:100000
        endpoint = min(dt, t+w.step)
        h = endpoint-t
        h > 0 || break
        @inbounds for j in eachindex(y)
            euler[j] = y[j]+h*first[j]
        end
        rhs!(second, euler)
        squared = 0.0
        @inbounds for j in eachindex(y)
            heun[j] = y[j]+(0.5h)*first[j]+(0.5h)*second[j]
            if T <: SparseJet
                squared = sparse_error(squared,heun[j],euler[j],rtol,atol)
            else
            for c in 1:width(T)
                estimate = component(heun[j], c)
                err = (estimate-component(euler[j], c))/(atol+rtol*abs(
                    estimate))
                squared += err*err
            end
            end
        end
        err = sqrt(squared/(length(y)*width(T)))
        w.step = h*(isfinite(err) ? clamp(0.9/sqrt(err), 0.2, 5.0) : 0.2)
        if err <= 1
            copyto!(y, heun)
            t = endpoint
            dt-t <= 10eps(Float64)*dt && return
            rhs!(first, y)
        end
    end
    error("RK2 step limit")
end

"""
    integrate!(...)

Integrate an augmented state over the requested duration.

INPUT ARGUMENTS:
y : Numerical state/operand;
augmented with sensitivities when enabled.
rhs! : Rhs! used by this numerical operator.
dt : Integration or observation interval duration (days).
w : Integration workspace or scalar operand in this helper.
rtol : Positive relative integration-error tolerance (-).
atol : Positive absolute integration-error tolerance for augmented states.
stores : Store count, state vector, or caller-owned state buffer.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Mutates the supplied state/output arrays;
any returned flux is in model
units.
"""
function integrate!(::Val{:rk23}, y::Vector{T}, rhs!, dt, w, rtol, atol,
    stores) where {T}
    k1, k2, k3, k4 = w.stages
    stage, candidate = w.stage, w.candidate
    floor = -max(1e-7, 100atol)
    rhs!(k1, y)
    t = 0.0
    for _ in 1:100000
        endpoint = min(dt, t+w.step)
        h = endpoint-t
        h > 0 || break
        @inbounds for j in eachindex(y)
            stage[j] = y[j]+(h*0.5)*k1[j]
        end
        rhs!(k2, stage)
        @inbounds for j in eachindex(y)
            stage[j] = y[j]+(h*0.75)*k2[j]
            candidate[j] = y[j]+(h*(2/9))*k1[j]+(h/3)*k2[j]
        end
        rhs!(k3, stage)
        @inbounds for j in eachindex(y)
            candidate[j] += (h*(4/9))*k3[j]
        end
        if !all(j -> primal(candidate[j]) >= floor, 1:stores)
            w.step = 0.5h
            continue
        end
        rhs!(k4, candidate)
        squared = 0.0
        @inbounds for j in eachindex(y)
            delta = (h*(5/72))*k1[j]-(h/12)*k2[j]-(h/9)*k3[j]+(h/8)*k4[j]
            for c in 1:width(T)
                scale = atol+rtol*max(abs(component(y[j], c)), abs(
                    component(candidate[j], c)))
                squared += (component(delta, c)/scale)^2
            end
        end
        err = sqrt(squared/(length(y)*width(T)))
        w.step = h*(isfinite(err) ? clamp(0.9*err^(-1/3), 0.2, 5.0) : 0.2)
        if err <= 1
            copyto!(y, candidate)
            k1, k4 = k4, k1
            t = endpoint
            dt-t <= 10eps(Float64)*dt && return
        end
    end
    error("RK23 step limit")
end

"""
    weighted_sum(...)

Accumulate weighted terms in an integration stage.

INPUT ARGUMENTS:
weights : Dimensionless quadrature or band weights.
stages : Routing or Runge-Kutta stage count.
j : J used by this numerical operator.
n : Number of intervals or state entries in this helper.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Computed numerical value with forward derivative lanes when applicable.
"""
@inline function weighted_sum(weights, stages, j, n, ::Type{T}) where {T}
    result = zero(T)
    @inbounds for s in 1:n
        weight = weights[s]
        if weight != 0
            result += weight*stages[s][j]
        end
    end
    return result
end

"""
    integrate!(...)

Integrate an augmented state over the requested duration.

INPUT ARGUMENTS:
y : Numerical state/operand;
augmented with sensitivities when enabled.
rhs! : Rhs! used by this numerical operator.
dt : Integration or observation interval duration (days).
w : Integration workspace or scalar operand in this helper.
rtol : Positive relative integration-error tolerance (-).
atol : Positive absolute integration-error tolerance for augmented states.
_ : Reserved/unused callback argument.
Type/Val arguments select the model and scalar dispatch.

OUTPUT ARGUMENTS:
Mutates the supplied state/output arrays;
any returned flux is in model
units.
"""
function integrate!(::Val{:dop853}, y::Vector{T}, rhs!, dt, w, rtol,
    atol, _) where {T}
    k, next = w.stages, w.candidate
    rhs!(k[1], y)
    t, h = 0.0, min(dt, 0.001)
    rejected = false
    for _ in 1:100000
        h >= 10(nextfloat(t)-t) || break
        endpoint = min(dt, t+h)
        h = endpoint-t
        @inbounds for s in 2:13
            weights = s == 13 ? DOP_B : DOP_A[s]
            for j in eachindex(y)
                next[j] = y[j]+h*weighted_sum(weights, k, j, s-1, T)
            end
            rhs!(k[s], next)
        end
        norm5, norm3 = 0.0, 0.0
        @inbounds for j in eachindex(y)
            e5 = weighted_sum(DOP_E5, k, j, 13, T)
            e3 = weighted_sum(DOP_E3, k, j, 13, T)
            for c in 1:width(T)
                scale = atol+rtol*max(abs(component(y[j], c)), abs(
                    component(next[j], c)))
                norm5 += (component(e5, c)/scale)^2
                norm3 += (component(e3, c)/scale)^2
            end
        end
        err = norm5 == norm3 == 0 ? 0.0 :
              h*norm5/sqrt((norm5+0.01norm3)*length(y)*width(T))
        factor = isfinite(err) ? clamp(0.9*err^(-1/8), 0.2, 10.0) : 0.2
        if err < 1
            copyto!(y, next)
            t = endpoint
            t == dt && return
            k[1], k[13] = k[13], k[1]
            h *= rejected ? min(factor, 1.0) : factor
            rejected = false
        else
            h *= factor
            rejected = true
        end
    end
    error("DOP853 step limit")
end

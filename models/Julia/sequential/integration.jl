# ========================================================================
# SAGEhydrology | Julia model-release source
# File: Julia/sequential/integration.jl
#
# CaRT / CaRT+ numerical model and supporting routines.
#
# SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
# Upstream model: Xia (2026). Preserve the adjacent license notices.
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


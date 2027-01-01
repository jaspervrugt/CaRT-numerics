# ========================================================================
# Full structurally sparse forward-mode scalar, independent Julia code.
# Retain a parameter lane by dependency, never by derivative magnitude.
# A compact derivative vector follows the set bits in its support mask.
# ========================================================================

struct SparseJet{N}
    value::Float64
    mask::UInt64
    d::Vector{Float64}
end

# INPUT: native coordinate i and derivative seed s; OUTPUT: one-lane jet.
seedjet(p, i, s, ::Val{N}) where N =
    SparseJet{N}(p, UInt64(1) << (i-1), [s])

primal(x::SparseJet) = x.value
width(::Type{SparseJet{N}}) where N = N+1
Base.zero(::Type{SparseJet{N}}) where N = SparseJet{N}(0.,0,Float64[])
Base.convert(::Type{SparseJet{N}}, x::Real) where N =
    SparseJet{N}(Float64(x),0,Float64[])
Base.zero(x::SparseJet) = zero(typeof(x))

"""
Return a derivative in the native coordinate order.

INPUT ARGUMENTS:
x : Sparse scalar with primal value and packed derivatives.
i : One-based parameter coordinate.
OUTPUT ARGUMENTS:
Derivative at coordinate i (zero if structurally absent).
"""
@inline function derivative(x::SparseJet, i)
    bit = UInt64(1) << (i-1)
    x.mask & bit == 0 && return 0.
    return x.d[count_ones(x.mask & (bit-1))+1]
end
component(x::SparseJet,i) = i == 1 ? x.value : derivative(x,i-1)

"""
Merge the dependency supports of two operands and propagate exact slopes.

INPUT ARGUMENTS:
x,y : Sparse operands in the same native parameter space.
v   : Primal result.
a,b : Partial derivative of the scalar operation with respect to x,y.
OUTPUT ARGUMENTS:
SparseJet with the union of both supports and complete chain rule.
"""
@inline function combine(x::SparseJet{N}, y::SparseJet{N}, v, a, b) where N
    mask = x.mask | y.mask
    d = Vector{Float64}(undef,count_ones(mask))
    todo = mask
    ix = iy = k = 1
    while todo != 0
        bit = todo & (-todo)
        dx = dy = 0.
        if x.mask & bit != 0
            dx = x.d[ix];
            ix += 1
        end
        if y.mask & bit != 0
            dy = y.d[iy];
            iy += 1
        end
        d[k] = a*dx+b*dy
        k += 1
        todo &= todo-1
    end
    return SparseJet{N}(v,mask,d)
end

# Apply a unary chain rule.
# INPUT: v (new primal), x (jet), a (local derivative).
# OUTPUT: jet with the unchanged structural support.
@inline chain(v,x::SparseJet{N},a) where N =
    SparseJet{N}(v,x.mask,a .* x.d)
# Arithmetic overloads below accept numeric or jet operands x and y.
# OUTPUT: a jet containing the exact primal and forward derivatives.
# Comparisons return a Boolean based only on primal values.
Base.:+(x::SparseJet,y::SparseJet) = combine(x,y,x.value+y.value,1.,1.)
Base.:-(x::SparseJet,y::SparseJet) = combine(x,y,x.value-y.value,1.,-1.)
Base.:*(x::SparseJet,y::SparseJet) = combine(x,y,x.value*y.value,y.value,
    x.value)
function Base.:/(x::SparseJet,y::SparseJet)
    v = x.value/y.value
    a = inv(y.value)
    return combine(x,y,v,a,-v*a)
end
Base.:-(x::SparseJet) = chain(-x.value,x,-1.)
Base.:+(x::SparseJet,y::Real) = typeof(x)(x.value+y,x.mask,x.d)
Base.:+(x::Real,y::SparseJet) = y+x
Base.:-(x::SparseJet,y::Real) = typeof(x)(x.value-y,x.mask,x.d)
Base.:-(x::Real,y::SparseJet) = -(y-x)
Base.:*(x::SparseJet,y::Real) = chain(x.value*y,x,y)
Base.:*(x::Real,y::SparseJet) = y*x
Base.:/(x::SparseJet,y::Real) = chain(x.value/y,x,inv(Float64(y)))
Base.:/(x::Real,y::SparseJet) = convert(typeof(y),x)/y
Base.:<(x::SparseJet,y::Real) = x.value<y
Base.:<=(x::SparseJet,y::Real) = x.value<=y
Base.:>(x::SparseJet,y::Real) = x.value>y
Base.:>=(x::SparseJet,y::Real) = x.value>=y
Base.min(x::SparseJet,y::SparseJet) = y.value<x.value ? y : x
Base.max(x::SparseJet,y::SparseJet) = x.value<y.value ? y : x
Base.min(x::SparseJet,y::Real) = y<x.value ? convert(typeof(x),y) : x
Base.max(x::SparseJet,y::Real) = x.value<y ? convert(typeof(x),y) : x
function Base.exp(x::SparseJet)
    v = exp(x.value)
    chain(v,x,v)
end
Base.expm1(x::SparseJet) = chain(expm1(x.value),x,exp(x.value))
Base.log(x::SparseJet) = chain(log(x.value),x,inv(x.value))
Base.log1p(x::SparseJet) = chain(log1p(x.value),x,inv(1+x.value))
function Base.tanh(x::SparseJet)
    v = tanh(x.value)
    chain(v,x,1-v*v)
end
function Base.:^(x::SparseJet,p::Real)
    v=x.value^p
    return chain(v,x,p==0 ? 0. : p*x.value^(p-1))
end

"""
Compare two trial states over their structural union only. Preserve the
original dense RMS denominator in the caller, including omitted zeros.
"""
function sparse_error(total,x::SparseJet,y::SparseJet,rtol,atol)
    r=(x.value-y.value)/(atol+rtol*abs(x.value))
    total+=r*r
    todo=x.mask|y.mask
    while todo!=0
        i=trailing_zeros(todo)+1
        a=derivative(x,i);
        b=derivative(y,i)
        r=(a-b)/(atol+rtol*abs(a))
        total+=r*r
        todo &= todo-1
    end
    return total
end


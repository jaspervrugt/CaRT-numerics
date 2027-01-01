# ========================================================================
# SAGEhydrology | independent Julia analytical routing candidate
# Exact linear-cascade updates with constant and linearly varying inflow.
# This component does not select or change the production ODE integrator.
# ========================================================================

"""
    routing_coefficients(rate, h, m)

Return the dimensionless Poisson and integrated-inflow coefficients.
Tail probabilities are accumulated from the upper tail when subtraction
from one would lose accuracy. Tangents are differentiated analytically.

INPUT ARGUMENTS:
rate : Positive cascade residence rate (1/day), scalar or Tangent.
h    : Positive trial duration (day), held fixed for sensitivities.
m    : Number of cascade stages.

OUTPUT ARGUMENTS:
p    : Coefficients for water initially in the cascade.
a, b : Coefficients multiplying left inflow and its endpoint change.
"""
function routing_coefficients(rate, h, m)
    x = h*primal(rate)
    0 < x <= 700 || error("Unsupported routing trial rate-duration")
    p = zeros(m+1)
    tail = similar(p)
    p[1] = exp(-x)
    for j in 1:m
        p[j+1] = p[j]*x/j
    end
    cdf = 0.0
    for j in 0:m
        cdf += p[j+1]
        if j < x
            tail[j+1] = max(0.0, 1-cdf)
        else
            term = p[j+1]*x/(j+1)
            total = term
            for k in j+2:10000
                term *= x/k
                total += term
                term <= eps(Float64)*total && break
            end
            tail[j+1] = total
        end
    end
    T = typeof(rate)
    out_p, out_a, out_b = (Vector{T}(undef,m) for _ in 1:3)
    for j in 0:m-1
        v = p[j+1]
        dv = j == 0 ? -v : p[j]-v
        aa = h*tail[j+1]/x
        bb = h*(tail[j+1]-(j+1)*tail[j+2]/x)/x
        da = (h*v-aa)/x
        db = (aa-2*bb)/x
        out_p[j+1] = routing_chain(v, rate, h*dv)
        out_a[j+1] = routing_chain(aa, rate, h*da)
        out_b[j+1] = routing_chain(bb, rate, h*db)
    end
    return out_p, out_a, out_b
end

# Preserve the existing forward-mode scalar convention.
routing_chain(value, rate::Float64, derivative) = value
routing_chain(value, rate::SparseJet, derivative) = chain(value, rate,
    derivative)
routing_chain(value, rate::Tangent, derivative) = chain(value, rate,
    derivative)

"""
    routing_pair!(euler, heun, start, eta, left, right, rate, h)

Advance the linear stores exactly under a constant or linear inflow and
obtain collected runoff by mass conservation, not numerical quadrature.

INPUT ARGUMENTS:
start       : Initial cascade stores (mm), scalar or tangent elements.
eta         : Fractions of release collected from each stage.
left, right : Inflow rates at the trial endpoints (mm/day).
rate        : Positive stage release rate (1/day).
h           : Positive step duration (day).

OUTPUT ARGUMENTS:
euler, heun : Mutated endpoint stores (mm) for the two inflow histories.
Returned pair : Corresponding interval-average collected flux (mm/day).
"""
function routing_pair!(euler, heun, start, eta, left, right, rate, h)
    m = length(start)
    @assert m == length(eta) == length(euler) == length(heun)
    p, a, b = routing_coefficients(rate,h,m)
    change = right-left
    sum_e = h*left
    sum_h = (h/2)*(left+right)
    survival_in = 1.0
    for j in 1:m
        base = zero(rate)
        survival = 1.0
        for k in j:-1:1
            base += survival*p[j-k+1]*start[k]
            k > 1 && (survival *= 1-eta[k-1])
        end
        base += survival_in*a[j]*left
        euler[j] = base
        heun[j] = base+survival_in*b[j]*change
        sum_e += start[j]-euler[j]
        sum_h += start[j]-heun[j]
        survival_in *= 1-eta[j]
    end
    return sum_e/h, sum_h/h
end

"""
    routing_pair_sparse!(euler, heun, start, eta, left, right, rate, h,
        keys)

Use a statically sized tuple of structurally reachable parameter lanes
in the cascade computation. Re-expand only at the model interface. No
small derivative is discarded: excluded lanes must be exactly zero.

INPUT/OUTPUT ARGUMENTS:
As in routing_pair!, with keys the one-based retained tangent lanes.
"""
function routing_pair_sparse!(euler, heun, start, eta, left, right, rate,
                              h, keys::NTuple{K,Int}) where {K}
    N = length(rate.slope)
    @assert issorted(keys) && allunique(keys) && all(k->1<=k<=N,keys)
    compress(x) = Tangent(x.value, ntuple(i->x.slope[keys[i]],Val(K)))
    expand(x) = Tangent(x.value, ntuple(i->begin
        j = findfirst(==(i),keys)
        j === nothing ? 0.0 : x.slope[j]
    end,Val(N)))
    for x in (start...,left,right,rate), j in 1:N
        j in keys || iszero(x.slope[j]) || error(
            "Missing routing dependency")
    end
    packed = compress.(start)
    pe, ph = similar(packed), similar(packed)
    ue, uh = routing_pair!(pe,ph,packed,eta,compress(left),compress(right),
                           compress(rate),h)
    euler .= expand.(pe)
    heun .= expand.(ph)
    return expand(ue), expand(uh)
end

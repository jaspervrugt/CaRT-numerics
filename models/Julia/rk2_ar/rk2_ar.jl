# Experimental RK2-AR integrator for the independent Julia model.
# Full non-routing RHS and stage arrays remain dense. The sparse variant
# restricts only the analytic cascade calculation to structural lanes.

"""
    integrate_ar!(model, y, rhs!, dt, w, rtol, atol, rate, eta9, eta1,
                  ns, sparse)

Integrate one forcing segment using the Euler/Heun pair with exact
linear-cascade endpoints and mass-conservative mean collector rates.
The upper-store predictor does not depend on downstream routing water.

INPUT ARGUMENTS:
model     : Val(:cart) or Val(:plus).
y         : Augmented state vector, changed only on accepted steps.
rhs!      : RHS callback with optional prescribed collector rates;
it
            also returns the two cascade inflows.
dt        : Segment duration (day).
w         : Existing two-stage workspace.
rtol,atol : Relative/absolute tolerances for the complete augmented state.
rate      : Cascade release rate (1/day), with analytical tangents.
eta9,eta1 : Collector fractions of the two routing cascades.
ns        : Number of physical stores, excluding flux integrals.
sparse    : Restrict routing tangents to fixed structural support.

OUTPUT ARGUMENTS:
y and w   : Updated accepted state and proposed next trial duration.
"""
function integrate_ar!(model, y::Vector{T}, rhs!, dt, w, rtol, atol,
                       rate, eta9, eta1, ns, sparse) where {T}
    first, second = w.stages
    euler, heun = w.stage, w.candidate
    offset = model === Val(:cart) ? 8 : 14
    i9 = offset+1:offset+length(eta9)
    i1 = last(i9)+1:ns
    @assert length(i1)==length(eta1)
    keys = model === Val(:cart) ? CART_ROUTE_KEYS : PLUS_ROUTE_KEYS
    t = 0.0
    for trial in 1:100000
        endpoint = t+min(w.step,dt-t)
        h = endpoint-t
        h > 0 || error("RK2-AR step underflow")
        zero_collectors = (zero(T),zero(T))
        incoming_left = rhs!(first,y,zero_collectors)
        @inbounds for j in eachindex(y)
            euler[j] = y[j]+h*first[j]
        end
        incoming_right = rhs!(second,euler,zero_collectors)
        function advance_route(indices, eta, b)
            ee, hh, zz = view(euler,indices),view(heun,indices),view(y,
                indices)
            left, right = incoming_left[b],incoming_right[b]
            if sparse && T <: Tangent
                return routing_pair_sparse!(ee,hh,zz,eta,left,right,rate,
                    h,keys)
            end
            return routing_pair!(ee,hh,zz,eta,left,right,rate,h)
        end
        e9,r9 = advance_route(i9,eta9,1)
        e1,r1 = advance_route(i1,eta1,2)
        rhs!(first,y,(e9,e1))
        @inbounds for j in eachindex(y)
            offset < j <= ns && continue
            euler[j] = y[j]+h*first[j]
        end
        rhs!(first,y,(r9,r1))
        # CaRT+ evaluates the corrector's quick-store rate at the predictor
        # associated with the linearly varying collector, not the Euler
        # collector. Keep the original Euler candidate for error control.
        saved = euler[offset]
        if model === Val(:plus)
            euler[offset] = y[offset]+h*first[offset]
        end
        rhs!(second,euler,(r9,r1))
        euler[offset] = saved
        squared = 0.0
        @inbounds for j in eachindex(y)
            if !(offset < j <= ns)
                heun[j] = y[j]+(0.5h)*first[j]+(0.5h)*second[j]
            end
            if T <: SparseJet
                squared = sparse_error(squared,heun[j],euler[j],rtol,atol)
            else
            for c in 1:width(T)
                value = component(heun[j],c)
                err = (value-component(euler[j],c))/(atol+rtol*abs(value))
                squared += err*err
            end
            end
        end
        err = sqrt(squared/(length(y)*width(T)))
        w.step = h*(isfinite(err) ? clamp(0.9/sqrt(err),0.2,5.0) : 0.2)
        if err <= 1
            copyto!(y,heun)
            t = endpoint
            dt-t <= 10eps(Float64)*dt && return
        end
    end
    error("RK2-AR step limit")
end

# The upper-only recharge pilot has no cascades. Use the RK2 integrator.
for solver in (:rk2_ar,:rk2_ar_sparse)
    @eval integrate!(::Val{$(QuoteNode(solver))}, y, rhs!, dt, w, rtol,
                     atol, stores) =
        integrate!(Val(:rk2), y, rhs!, dt, w, rtol, atol, stores)
end


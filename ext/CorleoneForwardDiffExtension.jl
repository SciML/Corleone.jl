module CorleoneForwardDiffExtension

import ForwardDiff
import ChainRulesCore: NoTangent, AbstractZero, AbstractThunk, unthunk
import SciMLBase: remake, solve
import Corleone

# Reverse mode through one DAE segment from its dense sensitivity matrix.
#
# A segment maps (u0, p) to its few saved states, so the Jacobian is small
# (saved states x (nu + np)) and one forward-mode solve per segment yields it
# directly. The pullback is then a matrix-vector product. Compared to routing the
# pullback through the generic sensitivity machinery (the fallback in `shooting.jl`),
# this skips the per-segment integrator setup and the sensitivity bookkeeping, and
# costs about half as much per segment. It applies to plain vector states and
# parameters, with an optional size limit (`Corleone.DENSE_SEGMENT_JACOBIAN_MAX`); other
# segments keep the generic route.
#
# As in the generic rule, `carry` and `du0` get no tangent: the converged solution
# of a consistent index-1 DAE is fixed by (u0, p).
Corleone.dense_segment_jacobian(prob, u0::Vector{<:Real}, p::Vector{<:Real}) =
    Val(!haskey(prob.kwargs, :sensealg) && length(u0) + length(p) <= Corleone.DENSE_SEGMENT_JACOBIAN_MAX[])

function Corleone.segment_pullback(
        ::Val{true}, config, result, prob, alg, u0, du0, p, tspan, save_options
    )
    function solve_dae_segment_pullback(Δ)
        Δsol = Δ isa AbstractZero ? Δ : Δ[1]
        Δsol isa AbstractZero && return ntuple(_ -> NoTangent(), 9)
        nu = length(u0)
        nsaved = length(first(result).u)
        Δy = flat_state_cotangent(Δsol, nsaved, nu)
        segment = remake(prob; du0, tspan)
        saved_states(x) = reduce(
            vcat,
            solve(
                segment, alg; u0 = x[1:nu], p = x[(nu + 1):end], save_everystep = false,
                dense = false, save_start = true, save_end = true, save_options...
            ).u
        )
        J = ForwardDiff.jacobian(saved_states, vcat(u0, p))
        # A segment that stopped early saves fewer states than the forward pass expected: it
        # has no usable sensitivity. Its gradient is zero, which an optimizer cannot tell from
        # a stationary point, so say so.
        if size(J, 1) != length(Δy)
            @warn "DAE segment returned $(size(J, 1) ÷ max(nu, 1)) saved states where $nsaved were expected \
                (solver failure or early stop?); its contribution to the gradient is set to zero." tspan maxlog = 5
            return ntuple(_ -> NoTangent(), 9)
        end
        g = J' * Δy
        return NoTangent(), NoTangent(), NoTangent(), NoTangent(), g[1:nu], NoTangent(), g[(nu + 1):end], NoTangent(), NoTangent()
    end
    return solve_dae_segment_pullback
end

# Cotangent of the saved states as one vector; entries without a tangent are zero.
flat_state_cotangent(Δsol::AbstractThunk, n, nu) = flat_state_cotangent(unthunk(Δsol), n, nu)
flat_state_cotangent(Δsol, n, nu) = flat_state_cotangent(Δsol.u, n, nu, Val(:states))
# Without any state tangent (`ZeroTangent`, `NoTangent` or `nothing`) all `n` saved states get zero.
flat_state_cotangent(::Union{AbstractZero, Nothing}, n, nu, ::Val{:states}) = zeros(n * nu)
flat_state_cotangent(Δu::AbstractThunk, n, nu, v::Val{:states}) = flat_state_cotangent(unthunk(Δu), n, nu, v)
flat_state_cotangent(Δu, n, nu, ::Val{:states}) = reduce(vcat, state_cotangent.(Δu, nu); init = zeros(0))
state_cotangent(::Union{AbstractZero, Nothing}, nu) = zeros(nu)
state_cotangent(Δ::AbstractThunk, nu) = state_cotangent(unthunk(Δ), nu)
state_cotangent(Δ::AbstractVector, nu) = Δ

end

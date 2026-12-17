module DAEShootingCase
using Corleone, LuxCore, ComponentArrays, SciMLBase, Random
using OrdinaryDiffEqBDF
export dae_case, analytic_dae_state, analytic_dae_objective, DAE_SWITCHES

# Linear index-1 DAE with a piecewise-constant rate p on four unit-quarter segments:
#   du₁ + p u₁ = 0,  u₁ + u₂ = 1,  so u₁(t) = exp(-∫p), u₂ = 1 - u₁.
function dae_residual!(res, du, u, p, t)
    res[1] = du[1] + p[1] * u[1]
    res[2] = u[1] + u[2] - 1
    return nothing
end

const DAE_SWITCHES = [0.25, 0.5, 0.75]

# The initial algebraic state is consistent; `NoInit` skips solver initialization,
# so the derivative handed to each later segment is the carried one.
function dae_problem(; kwargs...)
    return DAEProblem(
        dae_residual!, [-0.5, 0.5], [1.0, 0.0], (0.0, 1.0), [0.5];
        differential_vars = [true, false], initializealg = SciMLBase.NoInit(),
        abstol = 1.0e-10, reltol = 1.0e-10, kwargs...
    )
end

# The objective is the terminal differential state; `q` holds the four segment rates.
function dae_case(alg; kwargs...)
    layer = ShootingLayer(dae_problem(; kwargs...), alg, Tunable(1) => DAE_SWITCHES)
    ps, st = LuxCore.setup(MersenneTwister(1), layer)
    q, reconstruct = pack(Val(:ComponentArrays), ps)
    objective(q) = last(first(layer(nothing, reconstruct(q), st)).u)[1]
    return (; layer, ps, st, q, reconstruct, objective)
end

# Differential state at the end of each of the four segments, `t = 0.25k`.
analytic_dae_state(q) = exp.(-0.25 .* cumsum(q))
analytic_dae_objective(q) = last(analytic_dae_state(q))
end

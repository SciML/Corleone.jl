using Corleone, LuxCore, OrdinaryDiffEqTsit5, Random, Test, ComponentArrays
using SciMLSensitivity, ForwardDiff, Zygote

# Regression test: adjoint sensitivity methods evaluate their forward solution at every
# `saveat` point and ignore a `tspan` keyword. Each shooting segment must therefore get
# its own span and only its own saved points.
function controlled_lotka!(du, u, p, t)
    du[1] = u[1] - p[2] * u[1] * u[2] - p[1] * u[1]
    du[2] = -u[2] + p[3] * u[1] * u[2] - p[1] * u[2]
    return nothing
end

function adjoint_case(sensealg, saveat)
    kwargs = isnothing(saveat) ? (;) : (; saveat)
    prob = ODEProblem(
        controlled_lotka!, [0.5, 0.7], (0.0, 6.0), [0.0, 1.0, 1.0];
        abstol = 1.0e-10, reltol = 1.0e-10, sensealg, kwargs...
    )
    layer = ShootingLayer(
        prob, Tsit5(),
        Tunable(1; default = 0.1, lowerbound = 0.0, upperbound = 1.0) => collect(1.0:1.0:5.0),
        Tunable(2:3; default = [1.0, 1.0]) => nothing; controls = [1]
    )
    ps, st = LuxCore.setup(Xoshiro(0), layer)
    q, rebuild = pack(default_vectorizer(), ps)
    trajectory(q) = first(layer(nothing, rebuild(q), st))
    loss(q) = sum(abs2, reduce(hcat, trajectory(q).u))
    return q, trajectory, loss
end

@testset "Zygote with $(nameof(typeof(sensealg))), saveat = $(isnothing(saveat) ? "none" : "grid")" for
    sensealg in (InterpolatingAdjoint(), GaussAdjoint(), QuadratureAdjoint()),
        saveat in (nothing, collect(0.0:0.5:6.0))

    q, trajectory, loss = adjoint_case(sensealg, saveat)
    plain = trajectory(q)
    # The primal inside the Zygote pullback is the one the adjoint differentiates.
    inside = Ref{Any}()
    Zygote.gradient(q) do q
        tr = trajectory(q)
        Zygote.ignore() do
            inside[] = (copy(tr.t), [copy(u) for u in tr.u])
        end
        return sum(abs2, reduce(hcat, tr.u))
    end
    t, u = inside[]
    @test t == plain.t
    @test all(isapprox.(u, plain.u; atol = 1.0e-8))
    @test only(Zygote.gradient(loss, q)) ≈ ForwardDiff.gradient(loss, q) rtol = 1.0e-6
end

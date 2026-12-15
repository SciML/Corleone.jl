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

function adjoint_case(sensealg, saveat; layer_saveat = nothing, solver_kwargs = (;))
    kwargs = isnothing(saveat) ? (;) : (; saveat)
    prob = ODEProblem(
        controlled_lotka!, [0.5, 0.7], (0.0, 6.0), [0.0, 1.0, 1.0];
        abstol = 1.0e-10, reltol = 1.0e-10, sensealg, kwargs..., solver_kwargs...
    )
    layer = ShootingLayer(
        prob, Tsit5(),
        Tunable(1; default = 0.1, lowerbound = 0.0, upperbound = 1.0) => collect(1.0:1.0:5.0),
        Tunable(2:3; default = [1.0, 1.0]) => nothing; controls = [1]
    )
    ps, st = LuxCore.setup(Xoshiro(0), layer)
    # A layer-level `saveat` (as set by `experiment_state`) takes precedence over the problem's.
    isnothing(layer_saveat) || (st = merge(st, (; saveat = layer_saveat)))
    q, rebuild = pack(default_vectorizer(), ps)
    trajectory(q) = first(layer(nothing, rebuild(q), st))
    loss(q) = sum(abs2, reduce(hcat, trajectory(q).u))
    return q, trajectory, loss
end

function check_adjoint(sensealg, saveat; expected_times = nothing, kwargs...)
    q, trajectory, loss = adjoint_case(sensealg, saveat; kwargs...)
    plain = trajectory(q)
    # The saved grid must not depend on solver options or on whether an adjoint is active:
    # constraints and observations index into it.
    isnothing(expected_times) || @test plain.t == expected_times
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
    return plain
end

const SENSEALGS = (InterpolatingAdjoint(), GaussAdjoint(), QuadratureAdjoint())
const SEGMENT_GRID = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

@testset "Zygote with $(nameof(typeof(sensealg))), saveat = $(isnothing(saveat) ? "none" : "grid")" for
    sensealg in SENSEALGS,
        saveat in (nothing, collect(0.0:0.5:6.0))

    check_adjoint(sensealg, saveat; expected_times = isnothing(saveat) ? SEGMENT_GRID : saveat)
end

@testset "Scalar problem saveat with $(nameof(typeof(sensealg)))" for sensealg in SENSEALGS
    # A scalar `saveat` is relative to the start of each segment; the nodes are multiples of it.
    check_adjoint(sensealg, 0.5; expected_times = collect(0.0:0.5:6.0))
end

@testset "Layer-level saveat with $(nameof(typeof(sensealg)))" for sensealg in SENSEALGS
    # Off-node sample times are merged between the segment endpoints, which stay saved.
    samples = [0.25, 1.75, 3.5, 5.75]
    expected = sort(vcat(SEGMENT_GRID, samples))
    check_adjoint(sensealg, nothing; layer_saveat = samples, expected_times = expected)
end

@testset "Problem-level step options do not change the grid with $(nameof(typeof(sensealg)))" for
    sensealg in SENSEALGS,
        solver_kwargs in ((; save_everystep = true), (; dense = true), (; save_everystep = true, dense = true))

    # The segment problem drops these options; otherwise each segment would save every
    # solver step and the trajectory indices would depend on the parameters.
    check_adjoint(sensealg, nothing; solver_kwargs, expected_times = SEGMENT_GRID)
    check_adjoint(sensealg, collect(0.0:0.5:6.0); solver_kwargs, expected_times = collect(0.0:0.5:6.0))
end

@testset "Trajectory indices are parameter independent under $(nameof(typeof(sensealg)))" for sensealg in SENSEALGS
    q, trajectory, _ = adjoint_case(sensealg, nothing; solver_kwargs = (; save_everystep = true))
    @test trajectory(q).t == trajectory(q .* 1.3).t == SEGMENT_GRID
end

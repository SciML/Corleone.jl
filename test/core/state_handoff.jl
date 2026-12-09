using Corleone, ComponentArrays, LuxCore, OrdinaryDiffEqTsit5, ForwardDiff, ReverseDiff, SciMLBase
using StaticArrays, Random, Test
using OrdinaryDiffEqBDF, OrdinaryDiffEqNonlinearSolve
using DiffEqBase: SensitivityADPassThrough

const DT = 0.01
const N_INTERVALS = 101

@testset "State handoff across many control intervals" begin
    for u0 in ([1.0, 2.0], SizedVector{2}([1.0, 2.0]), MVector(1.0, 2.0))
        rhs(u, p, t) = typeof(u)([p[1] * u[1], -p[1] * u[2]])
        prob = ODEProblem(rhs, u0, (0.0, N_INTERVALS * DT), [0.2]; abstol = 1.0e-11, reltol = 1.0e-11)
        layer = ShootingLayer(prob, Tsit5(), Tunable(1) => collect(1:(N_INTERVALS - 1)) .* DT)
        ps, st = LuxCore.setup(MersenneTwister(10), layer)
        trajectory, _ = layer(nothing, ps, st)
        @test length(trajectory.t) == N_INTERVALS + 1
        @test isempty(trajectory.reset_indices)
        @test all(isempty, trajectory.residuals)
        @test all(u -> u isa typeof(u0), trajectory.u)
        @test last(trajectory.u) ≈ [exp(0.2 * N_INTERVALS * DT), 2exp(-0.2 * N_INTERVALS * DT)] rtol = 1.0e-9
    end
end

@testset "Tracked state handoff through an in-place solve" begin
    function rhs!(du, u, p, t)
        du[1] = p[1] * u[1]
        return nothing
    end
    prob = ODEProblem(
        ODEFunction{true, SciMLBase.FullSpecialize}(rhs!), [1.0], (0.0, N_INTERVALS * DT), [0.2];
        sensealg = SensitivityADPassThrough(), abstol = 1.0e-11, reltol = 1.0e-11
    )
    layer = ShootingLayer(prob, Tsit5(), Tunable(1) => collect(1:(N_INTERVALS - 1)) .* DT)
    ps, st = LuxCore.setup(MersenneTwister(10), layer)
    q, reconstruct = pack(Val(:ComponentArrays), ps)
    objective(q) = last(first(layer(nothing, reconstruct(q), st)).u)[1]
    for values in (q, q .+ 0.01)
        expected = exp(DT * sum(values))
        @test objective(values) ≈ expected rtol = 1.0e-9
        for gradient in (ForwardDiff.gradient, ReverseDiff.gradient)
            @test gradient(objective, values) ≈ fill(DT * expected, N_INTERVALS) rtol = 1.0e-8
        end
    end
end

@testset "Failed segments preserve the shared save grid" begin
    problem = ODEProblem((u, p, t) -> p, [1.0], (0.0, 1.0), [0.05]; maxiters = 0, verbose = false)
    layer = ShootingLayer(problem, Tsit5(), Tunable(1) => [0.5])
    ps, st = LuxCore.setup(MersenneTwister(1), layer)
    saveat = collect(0.0:0.25:1.0)
    trajectory, _ = layer(nothing, ps, merge(st, (; saveat)))
    @test trajectory.t == saveat
    @test trajectory.u == fill([1.0], length(saveat))
end

@testset "DAE state handoff without saved derivative history" begin
    function dae_residual!(res, du, u, p, t)
        res[1] = du[1] + p[1] * u[1]
        res[2] = u[1] + u[2] - 1
        return nothing
    end
    problem = DAEProblem(
        dae_residual!, [-1.0, 1.0], [1.0, 0.0], (0.0, 1.0), [1.0];
        differential_vars = [true, false], initializealg = BrownFullBasicInit(),
        abstol = 1.0e-10, reltol = 1.0e-10
    )
    layer = ShootingLayer(
        problem, DFBDF(), Constant(1; default = 1.0) => [0.25, 0.5, 0.75]; controls = [1]
    )
    ps, st = LuxCore.setup(MersenneTwister(1), layer)
    trajectory, _ = layer(nothing, ps, st)
    @test trajectory.t == collect(0.0:0.25:1.0)
    @test last(trajectory.u) ≈ [exp(-1), 1 - exp(-1)] rtol = 1.0e-7
    @test all(isapprox(sum(u), 1.0; atol = 1.0e-9) for u in trajectory.u)
    # The integrator's final derivative is carried across control switches (see
    # solve_dae_segment), so a DAEProblem whose solution saves no derivative
    # history still hands off consistently — no per-segment re-initialization is
    # needed when the carried du0 is consistent at the switch.
    for initializealg in (nothing, SciMLBase.CheckInit(), SciMLBase.NoInit())
        kwargs = isnothing(initializealg) ? (;) : (; initializealg)
        stale = DAEProblem(dae_residual!, [-1.0, 1.0], [1.0, 0.0], (0.0, 1.0), [1.0]; differential_vars = [true, false], kwargs...)
        stale_layer = ShootingLayer(stale, DFBDF(), Constant(1; default = 1.0) => [0.5]; controls = [1])
        trajectory, _ = stale_layer(nothing, LuxCore.setup(MersenneTwister(1), stale_layer)...)
        @test last(trajectory.u) ≈ [exp(-1), 1 - exp(-1)] rtol = 1.0e-7
        @test all(isapprox(sum(u), 1.0; atol = 1.0e-9) for u in trajectory.u)
    end
end

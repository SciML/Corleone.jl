using Corleone, ComponentArrays, LuxCore, OrdinaryDiffEqTsit5, ForwardDiff, ReverseDiff, SciMLBase
using StaticArrays, Random, Test
include("../shared/dae_shooting_case.jl")
using .DAEShootingCase
using OrdinaryDiffEqBDF, OrdinaryDiffEqNonlinearSolve
using ADTypes: AutoFiniteDiff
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
    @test trajectory.u[1] == [1.0]
    @test all(u -> all(isnan, u), trajectory.u[2:end])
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
        stale = DAEProblem(
            dae_residual!, [-1.0, 1.0], [1.0, 0.0], (0.0, 1.0), [1.0];
            differential_vars = [true, false], abstol = 1.0e-10, reltol = 1.0e-10, kwargs...
        )
        stale_layer = ShootingLayer(stale, DFBDF(), Constant(1; default = 1.0) => [0.5]; controls = [1])
        trajectory, _ = stale_layer(nothing, LuxCore.setup(MersenneTwister(1), stale_layer)...)
        @test last(trajectory.u) ≈ [exp(-1), 1 - exp(-1)] rtol = 1.0e-7
        @test all(isapprox(sum(u), 1.0; atol = 1.0e-9) for u in trajectory.u)
    end
end

@testset "DAE shooting across control switches" begin
    c = dae_case(DFBDF())
    q = [0.5, 1.0, 1.5, 2.0]
    trajectory, _ = c.layer(nothing, c.reconstruct(q), c.st)
    # Four segments with three switches: every saved state follows the analytic
    # solution, which a stale derivative or state at a switch would break.
    @test trajectory.t == collect(0.0:0.25:1.0)
    @test first.(trajectory.u) ≈ [1.0; analytic_dae_state(q)] rtol = 1.0e-7
    @test all(isapprox(sum(u), 1.0; atol = 1.0e-9) for u in trajectory.u)
    @test c.objective(q) ≈ analytic_dae_objective(q) rtol = 1.0e-7

    # The derivative carried out of a segment is the endpoint derivative of the
    # solve (here ∂ₜu₁ = -p u₁, ∂ₜu₂ = p u₁), accurate to the solver tolerance.
    segment = remake(c.layer.problem; p = [2.0], tspan = (0.0, 0.5), u0 = [1.0, 0.0], du0 = [-2.0, 2.0])
    sol, integ = Corleone.solve_dae_segment(nothing, segment, DFBDF(), segment.u0, segment.du0, segment.p, segment.tspan, (;))
    @test sol.u[end] ≈ [exp(-1), 1 - exp(-1)] rtol = 1.0e-7
    @test integ.du ≈ 2exp(-1) .* [-1.0, 1.0] rtol = 1.0e-7
    # The handed-off derivative is a snapshot: restarting the integrator must not change it
    # (the reverse pass reads each segment's du0 after every segment has run).
    handed = Corleone.handoff_du0(segment, sol, integ)
    @test handed !== integ.du
    handed_before = copy(handed)
    Corleone.solve_dae_segment(integ, segment, DFBDF(), sol.u[end], handed, [1.0], (0.5, 1.0), (;))
    @test handed == handed_before
    @test integ.du != handed_before
    # Restarting that integrator for the next segment keeps the earlier solution intact
    # and matches a fresh solve.
    saved = copy(sol.u[end])
    next, _ = Corleone.solve_dae_segment(integ, segment, DFBDF(), sol.u[end], integ.du, [1.0], (0.5, 1.0), (;))
    @test sol.u[end] == saved
    @test sol.t == [0.0, 0.5]
    @test next.t == [0.5, 1.0]
    @test next.u[end] ≈ [exp(-1.5), 1 - exp(-1.5)] rtol = 1.0e-7

    # A segment whose scalar types differ from the integrator's (here AD duals after a
    # Float64 segment) cannot reuse its typed caches and gets a new integrator.
    fresh_integ = Ref{Any}(integ)
    dsol = ForwardDiff.derivative(1.0) do rate
        typed, fresh_integ[] = Corleone.solve_dae_segment(integ, segment, DFBDF(), [0.5, 0.5] .+ 0 * rate, integ.du, [rate], (0.5, 1.0), (;))
        return typed.u[end][1]
    end
    @test fresh_integ[] !== integ
    # u₁(1) = 0.5 exp(-rate / 2), so the derivative with respect to the rate is -0.25 exp(-1 / 2).
    @test dsol ≈ -0.25 * exp(-0.5) rtol = 1.0e-6
end

@testset "DAE shooting forward-mode gradient" begin
    # Default internal Newton Jacobian AD (nested duals) and the finite-difference
    # Jacobian must both reproduce the analytic gradient -0.25 exp(-0.25 Σq).
    for alg in (DFBDF(), DFBDF(; autodiff = AutoFiniteDiff()))
        c = dae_case(alg)
        for q in ([0.5, 1.0, 1.5, 2.0], [0.2, 0.2, 0.2, 0.2])
            expected = fill(-0.25 * analytic_dae_objective(q), 4)
            @test ForwardDiff.gradient(c.objective, q) ≈ expected rtol = 1.0e-6
        end
    end
end

@testset "DAE handoff with changing controls and initializations" begin
    function residual!(res, du, u, p, t)
        res[1] = du[1] + p[1] * u[1]
        res[2] = u[1] + u[2] - 1
        return nothing
    end
    q = [0.5, 1.0, 1.5, 2.0]
    expected = [1.0; exp.(-0.25 .* cumsum(q))]
    # du0 is consistent with the first rate only; every switch changes the residual.
    for initializealg in (nothing, SciMLBase.CheckInit(), SciMLBase.NoInit(), BrownFullBasicInit())
        kwargs = isnothing(initializealg) ? (;) : (; initializealg)
        problem = DAEProblem(
            residual!, [-0.5, 0.5], [1.0, 0.0], (0.0, 1.0), [0.5];
            differential_vars = [true, false], abstol = 1.0e-10, reltol = 1.0e-10, kwargs...
        )
        layer = ShootingLayer(problem, DFBDF(), Tunable(1) => [0.25, 0.5, 0.75])
        ps, st = LuxCore.setup(MersenneTwister(1), layer)
        q0, reconstruct = pack(Val(:ComponentArrays), ps)
        trajectory, _ = layer(nothing, reconstruct(q), st)
        @test first.(trajectory.u) ≈ expected rtol = 1.0e-7
        @test all(isapprox(sum(u), 1.0; atol = 1.0e-9) for u in trajectory.u)
    end
end

@testset "DAE start assignments" begin
    function residual!(res, du, u, p, t)
        res[1] = du[1] + p[1] * u[1]
        res[2] = u[1] + u[2] - 1
        return nothing
    end
    problem = DAEProblem(
        residual!, [-1.0, 1.0], [1.0, 0.0], (0.0, 1.0), [1.0];
        differential_vars = [true, false], initializealg = SciMLBase.NoInit(),
        abstol = 1.0e-10, reltol = 1.0e-10
    )
    # Assignments at the start time apply to the first segment, as for ODEs.
    schedule = [0.0 => (:u₁ => 2.0, :u₂ => -1.0, :p₁ => 0.5)]
    layer = ShootingLayer(problem, DFBDF(); assignments = Corleone.Assignments(problem, schedule))
    trajectory, _ = layer(nothing, LuxCore.setup(MersenneTwister(1), layer)...)
    @test first(trajectory.u) == [2.0, -1.0]
    @test last(trajectory.u) ≈ [2exp(-0.5), 1 - 2exp(-0.5)] rtol = 1.0e-7
end

@testset "DAE segments promote their time span to saveat" begin
    function residual!(res, du, u, p, t)
        res[1] = du[1] + p[1] * u[1]
        res[2] = u[1] + u[2] - 1
        return nothing
    end
    problem = DAEProblem(
        residual!, [-1.0, 1.0], [1.0, 0.0], (0.0f0, 1.0f0), [1.0];
        differential_vars = [true, false], initializealg = SciMLBase.NoInit(),
        abstol = 1.0e-10, reltol = 1.0e-10
    )
    layer = ShootingLayer(problem, DFBDF(), Constant(1; default = 1.0) => [0.25f0, 0.5f0, 0.75f0]; controls = [1])
    ps, st = LuxCore.setup(MersenneTwister(1), layer)
    saveat = collect(0.0:0.125:1.0)
    trajectory, _ = layer(nothing, ps, merge(st, (; saveat)))
    @test eltype(trajectory.t) === Float64
    @test unique(trajectory.t) == saveat
    @test last(trajectory.u) ≈ [exp(-1), 1 - exp(-1)] rtol = 1.0e-7
    # Every later segment restarts the first segment's integrator.
    segment = remake(problem; tspan = (0.0, 0.25))
    _, integ = Corleone.solve_dae_segment(nothing, segment, DFBDF(), segment.u0, segment.du0, segment.p, (0.0, 0.25), (; saveat))
    @test Corleone.supports_restart(integ)
    @test Corleone.restartable(integ, segment.u0, segment.p, (0.25, 0.5))
end

@testset "Restarted DAE segments use their own step limits" begin
    function residual!(res, du, u, p, t)
        res[1] = du[1] + p[1] * u[1]
        res[2] = u[1] + u[2] - 1
        return nothing
    end
    problem(; kwargs...) = DAEProblem(
        residual!, [-1.0, 1.0], [1.0, 0.0], (0.0, 12.0), [1.0];
        differential_vars = [true, false], initializealg = SciMLBase.NoInit(),
        abstol = 1.0e-8, reltol = 1.0e-8, kwargs...
    )
    # A short first segment must not cap the steps of the long one that restarts its integrator.
    function restarted_and_fresh(prob)
        first_segment = remake(prob; tspan = (0.0, 0.001))
        sol1, integ = Corleone.solve_dae_segment(nothing, first_segment, DFBDF(), prob.u0, prob.du0, prob.p, (0.0, 0.001), (;))
        u0, du0 = copy(sol1.u[end]), copy(integ.du)
        restarted, integ = Corleone.solve_dae_segment(integ, prob, DFBDF(), u0, du0, prob.p, (0.001, 12.0), (;))
        fresh = solve(remake(prob; u0, du0, tspan = (0.001, 12.0)), DFBDF(); save_everystep = false)
        return restarted, fresh, integ
    end
    restarted, fresh, integ = restarted_and_fresh(problem())
    @test restarted.stats.naccept ≤ 2 * fresh.stats.naccept
    @test last(restarted.u) ≈ last(fresh.u) rtol = 1.0e-6
    @test integ.opts.dtmax ≈ 12.0 - 0.001
    # A user `dtmax` still applies to every segment.
    restarted, _, integ = restarted_and_fresh(problem(; dtmax = 0.05))
    @test integ.opts.dtmax == 0.05
    @test restarted.stats.naccept ≥ (12.0 - 0.001) / 0.05
end

@testset "Out-of-place DAE with immutable states" begin
    resid(du, u, p, t) = SVector(du[1] + p[1] * u[1], u[1] + u[2] - 1)
    problem = DAEProblem(
        resid, SVector(-1.0, 1.0), SVector(1.0, 0.0), (0.0, 1.0), [1.0];
        differential_vars = [true, false], initializealg = BrownFullBasicInit(),
        abstol = 1.0e-10, reltol = 1.0e-10
    )
    layer = ShootingLayer(problem, DFBDF(), Constant(1; default = 1.0) => [0.5]; controls = [1])
    ps, st = LuxCore.setup(MersenneTwister(1), layer)
    trajectory, _ = layer(nothing, ps, st)
    @test last(trajectory.u) ≈ [exp(-1), 1 - exp(-1)] rtol = 1.0e-7
    integ = SciMLBase.init(problem, DFBDF())
    @test !Corleone.restartable(integ, problem.u0, problem.p, (0.0, 1.0))
end

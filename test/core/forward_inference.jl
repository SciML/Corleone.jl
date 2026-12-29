using Test, Corleone, LuxCore, Random, ComponentArrays, ForwardDiff, OrdinaryDiffEqTsit5, SciMLBase, SciMLStructures

# Forward-pass inference of the public entry points. An abstract return type spreads into
# user losses, so these must stay concrete for plain and AD scalar types.

lotka!(du, u, p, t) = (
    du[1] = u[1] - p[2] * u[1] * u[2] - 0.4 * p[1] * u[1];
    du[2] = -u[2] + p[3] * u[1] * u[2] - 0.2 * p[1] * u[2];
    du[3] = (u[1] - 1.0)^2 + (u[2] - 1.0)^2;
    nothing
)

function lotka_stage(span)
    problem = ODEProblem(lotka!, [0.5, 0.7, 0.0], span, [0.0, 1.0, 1.0])
    controls = Tunable(1; default = zeros(4), lowerbound = 0.0, upperbound = 1.0) => collect(span[1] .+ (0.25:0.25:0.75))
    return ShootingLayer(problem, Tsit5(), controls; fixed_parameters = [2, 3])
end

@testset "Segment solves are inferred with ForwardDiff scalars" begin
    problem = ODEProblem(lotka!, [0.5, 0.7, 0.0], (0.0, 4.0), [0.0, 1.0, 1.0]; abstol = 1.0e-12, reltol = 1.0e-12)
    resets = map(1:3) do i
        Tunable(i; kind = Val(:variable), default = problem.u0[i]) => [1.0, 2.0, 3.0]
    end
    controls = Tunable(1; default = zeros(8), lowerbound = 0.0, upperbound = 1.0) => collect(0.5:0.5:3.5)
    layer = ShootingLayer(problem, Tsit5(), controls, resets...; fixed_parameters = [2, 3])
    ps, st = LuxCore.setup(Xoshiro(1), layer)
    q, reconstruct = pack(default_vectorizer(), ps)
    function loss(q)
        trajectory, _ = layer(nothing, reconstruct(q), st)
        return last(trajectory.u)[3] + sum(abs2, shooting_constraints(trajectory))
    end
    dual = reconstruct(ForwardDiff.Dual.(q, 1.0))
    trajectory, _ = @inferred layer(nothing, dual, st)
    @test eltype(first(trajectory.u)) <: ForwardDiff.Dual
    @test isconcretetype(typeof(trajectory))
    # The gradient agrees with a central difference along a fixed direction.
    direction = cos.(1:length(q))
    h = 1.0e-6
    @test sum(ForwardDiff.gradient(loss, q) .* direction) ≈ (loss(q .+ h .* direction) - loss(q .- h .* direction)) / 2h  rtol = 1.0e-5
end

@testset "Multistage problems are inferred and reject unknown keywords" begin
    stages = Stages(lotka_stage((0.0, 1.0)), StageTransition((trajectory, _) -> last(trajectory.u)), lotka_stage((1.0, 2.0)))
    ps, st = LuxCore.setup(Xoshiro(1), stages)
    path = (:u₁, 1) => (t = [0.5], bounds = (0.0, 2.0))
    problem = CorleoneDynamicOptProblem(stages, (:u₃, 2), path; ps, st)
    for parameters in (ps, ComponentArray(ps))
        @inferred stages(nothing, parameters, st)
        @test @inferred(optimization_objective(problem, parameters, st)) isa Float64
        @test @inferred(optimization_constraints(problem, parameters, st)) isa Vector{Float64}
    end
    @test first(stages(nothing, ps, st)) isa Trajectory
    @test Corleone._multistage_keys(stages) === (:stage_1, :stage_2, :stage_3)

    # Constraint bounds belong to the constraint pairs; `lcons` and typos are not silently dropped.
    @test_throws MethodError CorleoneDynamicOptProblem(Stages(lotka_stage((0.0, 1.0))), :u₁; lcons = [0.0], ucons = [1.0])
    @test_throws MethodError CorleoneDynamicOptProblem(stages, :u₁; not_a_keyword = 1)
end

@testset "Residuals of saved observations are inferred" begin
    problem = ODEProblem((u, p, t) -> [-p[1] * u[1]], [1.0], (0.0, 5.0), [0.4])
    layer = ShootingLayer(problem, Tsit5(), Tunable(1; default = 0.4) => nothing)
    times = collect(0.5:0.5:5.0)
    experiment = Experiment(:u₁ => (times, exp.(-0.4 .* times), 0.1))
    ps, st = LuxCore.setup(Xoshiro(1), layer)
    trajectory, _ = layer(experiment, ps, experiment_state(layer, experiment, st))
    indices = Corleone.observation_sample_indices(trajectory, only(experiment.observations))
    @test indices isa Vector{Int}
    @test trajectory.t[indices] == times
    r = @inferred residual(experiment, trajectory)
    @test r isa Vector{Float64}
    @test maximum(abs, r) < 1.0e-3
    missing_time = Experiment(:u₁ => ([0.25], [1.0], 0.1))
    @test_throws ArgumentError Corleone.observation_sample_indices(trajectory, only(missing_time.observations))
end

@testset "Problems without parameters keep the parameter vector typed" begin
    for T in (Float64, Float32)
        problem = ODEProblem((u, p, t) -> -u, T[1.0], (zero(T), one(T)), T[])
        layer = ShootingLayer(problem, Tsit5(), Tunable(1; kind = Val(:variable), default = one(T)) => T[0.5])
        ps, st = LuxCore.setup(Xoshiro(1), layer)
        p, _ = layer.parameter(zero(T), ps.parameter, st.parameter)
        @test p isa Vector{T}
        @test isempty(p)
        trajectory, _ = @inferred layer(nothing, ps, st)
        # The reset at t = 0.5 restarts from its default value 1, leaving 0.5 time units of decay.
        @test last(trajectory.u)[1] ≈ exp(-0.5)  rtol = 1.0e-4
    end
end

@testset "Typed empty parameter values" begin
    # `ArrayRepack` (any `Vector`-like `p`) keeps the element type; other repack types,
    # such as those of custom SciMLStructures parameter objects, give the generic `Any[]`.
    for T in (Float64, Float32)
        empty = Corleone.empty_parameter_values(SciMLStructures.canonicalize(SciMLStructures.Tunable(), T[1, 2])[2])
        @test empty isa Vector{T} && isempty(empty)
    end
    custom = Corleone.empty_parameter_values(:not_an_array_repack)
    @test custom isa Vector{Any} && isempty(custom)
end

@testset "Segment problems carry states, derivatives, and parameters" begin
    # The segment helper puts u0 and p, and du0 when a derivative handoff exists, into the
    # problem instead of passing them as `solve` keywords. `internal_solve` reaches the du0
    # method only for a `DAEProblem`, which the shooting layer solves through its own method,
    # so it is exercised here directly.
    dae!(res, du, u, p, t) = (res[1] = du[1] + p[1] * u[1]; res[2] = u[1] + u[2] - 1; nothing)
    problem = DAEProblem(dae!, [-1.0, 0.0], [1.0, 0.0], (0.0, 1.0), [1.0]; differential_vars = [true, false])
    u0, p, span = [0.5, 0.5], [2.0], (0.25, 0.75)

    plain = Corleone.segment_inputs(problem, nothing, u0, p, span)
    @test plain.u0 == u0 && plain.p == p && plain.tspan == span
    @test plain.du0 == problem.du0                      # no handoff: the problem's own du0

    du0 = [-1.0, 0.0]
    handed = Corleone.segment_inputs(problem, du0, u0, p, span)
    @test handed.u0 == u0 && handed.p == p && handed.tspan == span
    @test handed.du0 == du0 && problem.du0 == [-1.0, 0.0] && problem.u0 == [1.0, 0.0]   # the problem itself is unchanged

    # Step options are dropped from the segment problem.
    options = DAEProblem(dae!, [-1.0, 0.0], [1.0, 0.0], (0.0, 1.0), [1.0]; save_everystep = true, dense = true, abstol = 1.0e-9)
    segment = Corleone.segment_inputs(options, du0, u0, p, span)
    @test !haskey(segment.kwargs, :save_everystep) && !haskey(segment.kwargs, :dense) && segment.kwargs[:abstol] == 1.0e-9
end

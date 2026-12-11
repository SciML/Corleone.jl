using Test, Corleone, LuxCore, OrdinaryDiffEqTsit5, StableRNGs, ComponentArrays
using SymbolicIndexingInterface: SymbolCache
using Distributions: Normal, logpdf
using Corleone.PEtabFormat: PEtabProblem, assemble, measurement_experiments, read_conditions, read_experiments,
    read_measurements, read_observables, read_parameters

# dA/dt = feed * cell - k * A * cell, as an SBML import of degradation and production.
cache = ControlSymbolCache(SymbolCache([:A], [:k, :feed, :cell], :t))
ode = ODEProblem(ODEFunction((u, p, t) -> [p[3] * (p[2] - p[1] * u[1])]; sys = cache), [10.0], (0.0, 1.0), [0.5, 0.0, 1.0])

# Closed-form states for k = 0.5: the low experiment starts at 5, the switch
# experiment is fed from t = 1 (steady state 2), and the reset experiment restarts at 5.
states = (
    control = t -> 10exp(-t / 2),
    low = t -> 5exp(-t / 2),
    switch = t -> t < 1 ? 10exp(-t / 2) : 2 + (10exp(-1 / 2) - 2) * exp(-(t - 1) / 2),
    reset = t -> t < 1.5 ? 10exp(-t / 2) : 5exp(-(t - 1.5) / 2),
)
times = [0.5, 1.0, 2.0]
measured = map(state -> [2state(t) + 0.05 * (-1)^i for (i, t) in enumerate(times)], states)

tables(;
    conditions = (conditionId = ["low_start", "fed"], targetId = ["A", "feed"], targetValue = ["5", "2 * 0.5"]),
    experiments = (
        experimentId = ["control", "low", "switch", "switch", "reset", "reset"],
        time = ["0", "0", "0", "1", "0", "1.5"],
        conditionId = ["", "low_start", "", "fed", "", "low_start"],
    ),
    parameters = (
        parameterId = ["k", "scale", "sd"], lowerBound = ["0.01", "0.1", ""], upperBound = ["10", "10", ""],
        nominalValue = ["0.5", "2", "0.1"], estimate = ["true", "true", "false"],
        priorDistribution = ["normal", "", ""], priorParameters = ["0.5;0.2", "", ""],
    )
) = PEtabProblem(;
    parameters = read_parameters(parameters),
    observables = read_observables((observableId = ["obs_A"], observableFormula = ["scale * A"], noiseFormula = ["sd"])),
    measurements = read_measurements(
        (
            observableId = fill("obs_A", 12), experimentId = repeat(string.(collect(keys(states))); inner = 3),
            time = repeat(string.(times), 4), measurement = string.(reduce(vcat, collect(measured))),
        )
    ),
    conditions = read_conditions(conditions),
    experiments = read_experiments(experiments),
)

@testset "Assemble a PEtab problem" begin
    problem = tables()
    assembled = assemble(problem, ode)
    @test assembled.problem.tspan == (0.0, 2.0)
    @test keys(assembled.observation_parameters) == (:scale, :sd)
    @test Corleone.is_tunable(assembled.observation_parameters.scale)
    @test !Corleone.is_tunable(assembled.observation_parameters.sd)
    shooting = ShootingLayer(assembled.problem, Tsit5())
    ps, st = LuxCore.setup(StableRNG(1), assembled.experiments)
    # Only k is estimated in the model; conditions assign A and feed.
    @test only(ComponentArray(ps)) == 0.5
    trajectories, _ = shooting(assembled.experiments, ps, st)
    layer = EvaluationLayer(shooting, :(0.0); assembled.observation_parameters...)
    evaluation_ps, evaluation_st = LuxCore.setup(StableRNG(1), layer)
    data = assembled.measurements
    @test keys(data) == keys(states)
    for (id, trajectory) in zip(keys(states), trajectories)
        expected = -sum(logpdf(Normal(2states[id](t), 0.1), y) for (t, y) in zip(times, measured[id]))
        nll = negative_log_likelihood(layer, data[id], trajectory, evaluation_ps.evaluation; evaluation_state = evaluation_st.evaluation)
        @test nll ≈ expected rtol = 1.0e-5
    end
end

@testset "Parametric conditions and initial values" begin
    # The same experiments, with the feed and the initial state computed from
    # estimated parameters, one of which is not a model parameter.
    parameters = (
        parameterId = ["k", "scale", "sd", "a0"], lowerBound = ["0.01", "0.1", "", "1"], upperBound = ["10", "10", "", "20"],
        nominalValue = ["0.5", "2", "0.1", "10"], estimate = ["true", "true", "false", "true"],
        priorDistribution = ["normal", "", "", "normal"], priorParameters = ["0.5;0.2", "", "", "10;1"],
    )
    conditions = (conditionId = ["low_start", "fed"], targetId = ["A", "feed"], targetValue = ["a0 / 2", "2 * k"])
    problem = tables(; parameters, conditions)
    assembled = assemble(problem, ode; initial_values = Dict(:A => :a0))
    @test :a0 in Corleone.PEtabFormat.model_names(assembled.problem).parameters
    @test keys(assembled.observation_parameters) == (:scale, :sd)
    shooting = ShootingLayer(assembled.problem, Tsit5())
    ps, st = LuxCore.setup(StableRNG(1), assembled.experiments)
    @test sort(collect(ComponentArray(ps))) == [0.5, 10.0]
    trajectories, _ = shooting(assembled.experiments, ps, st)
    for (id, trajectory) in zip(keys(states), trajectories)
        @test [only(trajectory.u[findlast(==(t), trajectory.t)]) for t in times] ≈ states[id].(times) rtol = 1.0e-5
    end
end

@testset "Pre-equilibration" begin
    # The control experiment equilibrates fed and starts at the steady state A = 2,
    # where the persisting feed keeps it. The steady-state check needs tight
    # solver tolerances.
    experiments = (
        experimentId = ["control", "control", "low", "switch", "switch", "reset", "reset"],
        time = ["-inf", "0", "0", "0", "1", "0", "1.5"],
        conditionId = ["fed", "", "low_start", "", "fed", "", "low_start"],
    )
    tight = remake(ode; kwargs = (; abstol = 1.0e-10, reltol = 1.0e-10))
    assembled = assemble(tables(; experiments), tight)
    @test assembled.problem.tspan == (0.0, 2.0)
    shooting = ShootingLayer(assembled.problem, Tsit5())
    ps, st = LuxCore.setup(StableRNG(1), assembled.experiments)
    trajectories, _ = shooting(assembled.experiments, ps, st)
    expected = merge(states, (; control = t -> 2.0))
    for (id, trajectory) in zip(keys(states), trajectories)
        @test [only(trajectory.u[findlast(==(t), trajectory.t)]) for t in times] ≈ expected[id].(times) rtol = 1.0e-5
    end
end

@testset "Unsupported PEtab problems" begin
    late = (experimentId = ["control", "low", "switch", "reset"], time = ["1", "0", "0", "0"], conditionId = ["", "", "", ""])
    for problem in (
            tables(; experiments = late),
            # Parameter changes hold over a period and cannot read states.
            tables(; conditions = (conditionId = ["low_start", "fed"], targetId = ["A", "feed"], targetValue = ["5", "A"])),
            # Targets must be model states or parameters.
            tables(; conditions = (conditionId = ["low_start", "fed"], targetId = ["A", "unknown"], targetValue = ["5", "1"])),
            # Condition targets must not be in the parameter table.
            tables(; conditions = (conditionId = ["low_start", "fed"], targetId = ["A", "k"], targetValue = ["5", "1"])),
        )
        @test_throws ArgumentError assemble(problem, ode)
    end
end

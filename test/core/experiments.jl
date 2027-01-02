using Test, Corleone, LuxCore, OrdinaryDiffEqTsit5, StableRNGs

# Exercise the observation API using only core Corleone, without CorleoneInverse.
problem = ODEProblem((u, p, t) -> [p[1]], [1.0], (0.0, 2.0), [2.0])
layer = ShootingLayer(problem, Tsit5())
ps, st = LuxCore.setup(StableRNG(1), layer)

@testset "Observation grids, selectors, and weighted residuals" begin
    experiment = Experiment(
        :u₁ => ([0.0, 1.0], [1.5, 3.5], 0.5),
        ((u, p, t) -> u[1] + p[1]) => ([0.5, 2.0], [4.0, 8.0], [1.0, 2.0])
    )
    @test experiment.t == [0.0, 0.5, 1.0, 2.0]
    @test n_observations(experiment) == 4
    state = experiment_state(layer, experiment, st)
    @test state.timestops === st.timestops
    @test state.saveat == experiment.t
    traj, _ = layer(experiment, ps, state)
    @test traj.t == experiment.t
    @test residual(experiment, traj) ≈ [1.0, 1.0, 0.0, 0.5]
    @test residual(first(experiment.observations), traj) ≈ [1.0, 1.0]
    @test residual((experiment, experiment), (traj, traj)) ≈ repeat(residual(experiment, traj), 2)
    @test residual((a = experiment,), (a = traj,)) == residual(experiment, traj)
    @test n_observations((experiment, experiment)) == 8
    @test n_observations((a = experiment,)) == 4
end

@testset "Observation times and configured solver samples coexist" begin
    prob = ODEProblem(problem.f, problem.u0, (0.0f0, 2.0f0), problem.p; saveat = [0.25, 0.5])
    shooting = ShootingLayer(prob, Tsit5())
    ps, st = LuxCore.setup(StableRNG(1), shooting)
    data = Experiment(1 => ([0.1, 0.5, 1.5], [1.2, 2.0, 4.0]))
    state = experiment_state(shooting, data, st)
    traj, _ = shooting(data, ps, state)
    @test state.timestops == [0.0, 2.0]
    @test traj.t == [0.0, 0.1, 0.25, 0.5, 1.5, 2.0]
    @test residual(data, traj) ≈ zeros(3) atol = 1.0e-12
    additional = Experiment(1 => ([0.75], [2.5]))
    @test experiment_state(shooting, additional, state).saveat == [0.1, 0.25, 0.5, 0.75, 1.5]

    stepped = remake(problem; saveat = 0.5)
    shooting = ShootingLayer(stepped, Tsit5(), Constant(1; default = [2.0, 2.0]) => [0.75]; controls = [1])
    ps, st = LuxCore.setup(StableRNG(1), shooting)
    state = experiment_state(shooting, data, st)
    @test state.timestops == [0.0, 0.75, 2.0]
    @test state.saveat == [0.1, 0.5, 1.25, 1.5, 1.75]
    traj, _ = shooting(data, ps, state)
    @test traj.t == [0.0, 0.1, 0.5, 0.75, 1.25, 1.5, 1.75, 2.0]
    @test residual(data, traj) ≈ zeros(3) atol = 1.0e-12
end

@testset "Experiment initial states and unweighted observations" begin
    experiment = Experiment(1 => ([0.0, 2.0], [3.0, 7.0]); u0 = [3.0])
    traj, _ = layer(experiment, ps, experiment_state(layer, experiment, st))
    @test first(traj.u) == [3.0]
    @test residual(experiment, traj) ≈ zeros(2) atol = 1.0e-12
    @test problem.u0 == [1.0]
end

@testset "Observation and experiment validation" begin
    @test Observation(1 => ([0.0], [1.0], 0.5)).σ == 0.5
    @test_throws ArgumentError Observation(1 => ())
    @test_throws ArgumentError Observation(1 => ([0.0],))
    @test_throws ArgumentError Observation(1 => ([0.0], [1.0], 0.5, :extra))
    @test_throws ArgumentError Observation(1 => ([0.0], [1.0], -0.5))
    @test_throws ArgumentError Observation(1 => ([0.0], [1.0], NaN))
    @test_throws ArgumentError Observation(1 => ([0.0], [1.0], [0.0]))
    @test_throws ArgumentError Experiment()
    @test_throws DimensionMismatch Observation(1 => ([0.0, 1.0], [1.0]))
    @test_throws ArgumentError Observation(1 => ([1.0, 0.0], [1.0, 2.0]))
    @test_throws ArgumentError Observation(1 => ([0.0, 0.0], [1.0, 2.0]))
    @test_throws ArgumentError Observation(1 => ([0.0], [1.0], 0.0))
    @test_throws DimensionMismatch Observation(1 => ([0.0], [1.0], [0.1, 0.2]))
    @test_throws ArgumentError experiment_state(layer, Experiment(1 => ([3.0], [1.0])), st)
    @test_throws DimensionMismatch experiment_state(layer, Experiment(1 => ([0.0], [1.0]); u0 = [1.0, 2.0]), st)
end

@testset "Residuals infer integer sample indices" begin
    experiment = Experiment(:u₁ => ([0.0, 1.0], [1.5, 3.5], 0.5))
    traj, _ = layer(experiment, ps, experiment_state(layer, experiment, st))
    observation = first(experiment.observations)
    indices = Corleone.observation_sample_indices(traj, observation)
    @test indices isa Vector{Int}
    @test (@inferred residual(observation, traj)) ≈ [1.0, 1.0]
    @test (@inferred residual(experiment, traj)) ≈ [1.0, 1.0]
    row = Observation(1 => ([0.25 0.75], [0.0 0.0]))
    row_experiment = Experiment(1 => ([0.25, 0.75], [0.0, 0.0]))
    row_traj, _ = layer(row_experiment, ps, experiment_state(layer, row_experiment, st))
    row_residual = residual(row, row_traj)
    # u' = 2, u(0) = 1, so u(0.25) = 1.5 and u(0.75) = 2.5.
    @test size(row_residual) == (1, 2)
    @test row_residual ≈ [-1.5 -2.5]
    missing = Observation(1 => ([0.3], [0.0]))
    @test_throws ArgumentError residual(missing, traj)

    times = range(0.0, 2.0; length = 2048)
    dense = Experiment(1 => (times, zeros(length(times))))
    dense_traj, _ = layer(dense, ps, experiment_state(layer, dense, st))
    dense_observation = only(dense.observations)
    @test length(Corleone.observation_sample_indices(dense_traj, dense_observation)) == length(times)
    allocated = @allocated Corleone.observation_sample_indices(dense_traj, dense_observation)
    @test allocated < 2 * length(times) * sizeof(Int)
end

@testset "Expression selectors match symbol residuals" begin
    times = [0.0, 0.5, 1.0, 1.5, 2.0]
    # u' = 2, u(0) = 1, so u(t) = 1 + 2t and p₁ * u₁ = 2u(t).
    states = [1.0, 2.0, 3.0, 4.0, 5.0]
    expression_values = [2.0, 4.0, 6.0, 8.0, 10.0]
    symbol_observation = Observation(:u₁ => (times, states))
    expression_observation = Observation(:(p₁ * u₁) => (times, expression_values))
    experiment = Experiment(:u₁ => (times, states))
    traj, _ = layer(experiment, ps, experiment_state(layer, experiment, st))
    @test expression_observation.selector isa Expr
    @test residual(symbol_observation, traj) ≈ zeros(5) atol = 1.0e-12
    @test residual(expression_observation, traj) ≈ zeros(5) atol = 1.0e-12
    @test (@inferred residual(symbol_observation, traj)) ≈ zeros(5) atol = 1.0e-12
end

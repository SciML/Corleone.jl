using Corleone, ComponentArrays, LuxCore, OrdinaryDiffEqTsit5, Random, Test
using Corleone: AbstractAnnotation, FixedLayer, PassThrough, SparseMatrixCSC, VectorParameter,
    block_indices, collect_expression_times!, compile_trajectory_expression,
    compose_evaluation, constraint_buffer, dependency_column_ids, dependency_pattern,
    evaluate_trajectory_objective, evaluation_parameters, experiment_components,
    experiment_trajectories, expression_sample_grid, expression_signals,
    expression_symbol_indices, get_saveat, get_timestops, internal_values, is_tunable,
    natural_values, observation_negative_log_likelihood, observation_residual,
    observation_sample_indices, optimization_dependency_rows, optimization_grid,
    optimization_matching, optimization_matching!, optimization_prediction,
    optimization_schedule, optimization_state, optimization_times, optimization_trajectory,
    parameter_collections, prepare_constraint_bounds, prepare_dynamic_opt_problem,
    prepare_noise, scalar_objective, shooting_dependency_context,
    trajectory_constraint_dependencies

@testset "Public API declarations" begin
    @static if VERSION >= v"1.11"
        for name in (
                :evaluation_parameters, :compose_evaluation, :compile_observation_expression,
                :experiment_components, :experiment_trajectories,
                :optimization_dependency_rows, :dependency_column_ids,
                :shooting_dependency_context, :trajectory_constraint_dependencies,
                :expression_signals, :dependency_pattern,
                :optimization_grid, :optimization_schedule, :optimization_state,
                :optimization_prediction, :optimization_times, :optimization_trajectory,
                :optimization_matching, :optimization_matching!,
                :constraint_buffer, :evaluate_trajectory_objective,
                :prepare_constraint_bounds, :prepare_dynamic_opt_problem, :scalar_objective,
                :collect_expression_times!, :compile_trajectory_expression,
                :expression_sample_grid, :expression_symbol_indices,
                :get_saveat, :internal_values, :natural_values,
                :observation_residual, :observation_sample_indices,
                :observation_negative_log_likelihood, :prepare_noise,
                :parameter_collections, :get_timestops, :is_tunable, :block_indices,
                :AbstractAnnotation, :FixedLayer, :PassThrough, :VectorParameter,
            )
            @test Base.ispublic(Corleone, name)
        end
    end
end

@testset "Evaluation and dependency public hooks" begin
    prob = ODEProblem((u, p, t) -> [p[1]], [0.0], (0.0, 2.0), [0.5])
    shooting = ShootingLayer(
        prob, Tsit5(),
        Tunable(1; kind = Val(:parameter), default = 0.5, lowerbound = 0.0, upperbound = 2.0) => [0.0, 1.0],
        Tunable(1; kind = Val(:variable), default = 1.0) => [1.0]
    )
    eval_layer = EvaluationLayer(
        shooting, :(u₁(2.0) + w);
        w = Tunable(default = 3.0, lowerbound = -1.0, upperbound = 5.0, prior = CorleoneNormal(3.0, 1.0)),
        offset = Constant(default = 0.25)
    )
    ps, st = LuxCore.setup(MersenneTwister(1), eval_layer)

    # evaluation_parameters returns natural values in declaration order (and () otherwise).
    @test evaluation_parameters(shooting, ps.shooting, st.shooting) == ()
    @test evaluation_parameters(nothing, ps, st) == ()
    @test evaluation_parameters(eval_layer, ps, st) == (3.0, 0.25)

    # compose_evaluation for bounds, integrality, parameter_collections, and log_prior.
    inner_lo = get_lower_bound(shooting, ps.shooting, st.shooting)
    inner_hi = get_upper_bound(shooting, ps.shooting, st.shooting)
    inner_int = get_integrality(shooting, ps.shooting, st.shooting)
    @test compose_evaluation(get_lower_bound, nothing, ps, inner_lo) === inner_lo
    composed_lo = compose_evaluation(get_lower_bound, eval_layer, ps, inner_lo)
    composed_hi = compose_evaluation(get_upper_bound, eval_layer, ps, inner_hi)
    composed_int = compose_evaluation(get_integrality, eval_layer, ps, inner_int)
    @test composed_lo.shooting == inner_lo
    @test composed_lo.evaluation == (w = -1.0,)
    @test composed_hi.evaluation == (w = 5.0,)
    @test composed_int.evaluation == (w = false,)
    inner_cols = parameter_collections(shooting, ps.shooting, st.shooting)
    composed_cols = compose_evaluation(parameter_collections, eval_layer, ps, inner_cols)
    @test length(composed_cols) == length(inner_cols) + 1
    @test last(composed_cols)[2].ps == [3.0]
    inner_lp = log_prior(shooting, ps.shooting, st.shooting)
    composed_lp = compose_evaluation(log_prior, eval_layer, ps, inner_lp)
    @test composed_lp ≈ inner_lp - 0.5 * log(2π) atol = 1.0e-12

    # Expression/grid/optimization hooks.
    indices = expression_symbol_indices(eval_layer)
    @test indices[:u₁] == (:states, 1)
    @test indices[:p₁] == (:parameters, 1)
    @test indices[:w] == (:evaluation, 1)
    timepoints = Dict{Symbol, Vector{Real}}()
    collect_expression_times!(timepoints, :(u₁(0.5) + u₁(1.5) + p₁ + w), indices)
    @test sort!(timepoints[:u₁]) == [0.5, 1.5]
    @test isempty(timepoints[:p₁])
    @test !haskey(timepoints, :w)
    grid = expression_sample_grid(prob.tspan, st.shooting.timestops, values(timepoints))
    @test grid == [0.0, 0.5, 1.0, 1.5, 2.0]
    @test_throws DomainError expression_sample_grid(prob.tspan, st.shooting.timestops, ([3.0],))

    opt_grid = optimization_grid(eval_layer, st, timepoints)
    @test opt_grid == grid
    @test optimization_schedule(eval_layer, st) == st.shooting.timestops
    @test optimization_state(eval_layer, st, opt_grid).shooting.timestops == opt_grid
    traj = optimization_prediction(eval_layer, ps, st, opt_grid)
    saved_times = [0.0, 0.5, 1.0, 1.0, 1.5, 2.0]
    @test optimization_times(traj) == saved_times
    @test optimization_times((a = traj, b = traj)) == (a = saved_times, b = saved_times)
    buf = constraint_buffer(traj, 3)
    @test length(buf) == 3
    @test eltype(buf) == Float64

    compiled = compile_trajectory_expression(:(u₁(1.5) + w), indices, saved_times, Corleone, default_evaluator())
    @test (:states, 1, 1.5) in expression_signals(compiled)
    @test (:evaluation, 1, nothing) in expression_signals(compiled)
    @test expression_signals(sum) === nothing
    # At t = 1.5, reset u₁(1.0) = 1.0 with rate p₁ = 0.5 gives 1.25; + w(3.0) = 4.25.
    @test compiled(traj, (3.0, 0.25)) ≈ 4.25 atol = 1.0e-6

    # prepare_constraint_bounds, scalar_objective, evaluate_trajectory_objective, prepare_dynamic_opt_problem.
    bounds = prepare_constraint_bounds([0.0], [10.0], 1)
    @test bounds == (([0.0], [10.0]),)
    @test_throws DimensionMismatch prepare_constraint_bounds([0.0], [10.0], 2)
    @test scalar_objective(2.5) == 2.5
    @test_throws ArgumentError scalar_objective(true)
    @test_throws ArgumentError scalar_objective("nope")
    @test evaluate_trajectory_objective(t -> last(t.u)[1], traj, ps, st) == last(traj.u)[1]
    @test evaluate_trajectory_objective((t, s) -> length(s.shooting.timestops), traj, ps, st) == length(st.shooting.timestops)

    prepared = prepare_dynamic_opt_problem(
        eval_layer, :(u₁(2.0) + w), (:(u₁(1.5)),), bounds, ps, st,
        timepoints, opt_grid, traj, indices, Corleone, default_evaluator()
    )
    @test optimization_trajectory(prepared, ps, st).t == saved_times
    @test optimization_objective(prepared) ≈ (1.5 + 3.0) + 0.5 * log(2π) atol = 1.0e-6

    # Dependency hooks: dependency_column_ids, shooting_dependency_context,
    # trajectory_constraint_dependencies, optimization_dependency_rows, dependency_pattern.
    initial, reconstruct = pack(default_vectorizer(), ps)
    ncolumns = length(initial)
    ids = dependency_column_ids(prepared, reconstruct, ncolumns, st)
    @test ids.evaluation.w isa Integer
    rows = optimization_dependency_rows(prepared, initial, reconstruct, st; hessian = true)
    @test length(rows.user) == 1
    @test length(rows.matching) == prepared.nshooting
    @test !isempty(rows.objective)
    jac = dependency_pattern(vcat(rows.user, rows.matching), length(prepared.lcons), ncolumns)
    @test jac isa SparseMatrixCSC{Bool, Int}
    @test size(jac) == (length(prepared.lcons), ncolumns)

    deps, resolve = shooting_dependency_context(
        shooting, ids.shooting, optimization_state(shooting, st.shooting, opt_grid), opt_grid, Any[compiled];
        evaluation = eval_layer, packed_ids = ids
    )
    @test length(deps.matching) == prepared.nshooting
    eval_cols = resolve(((:evaluation, 1, nothing),), nothing)
    @test eval_cols == BitSet((ids.evaluation.w,))
    comp_rows = trajectory_constraint_dependencies(compiled, 1, resolve, ncolumns, length(opt_grid))
    @test length(comp_rows) == 1
    @test ids.evaluation.w in comp_rows[1]
    opaque_rows = trajectory_constraint_dependencies(sum, 2, resolve, ncolumns, length(opt_grid))
    @test opaque_rows == [BitSet(1:ncolumns), BitSet(1:ncolumns)]
    @test_throws ArgumentError dependency_column_ids(prepared, reconstruct, ncolumns, merge(st, (; shooting = merge(st.shooting, (; timestops = [0.0, 2.0])))))
end

@testset "Experiment, observation, transform, and annotation public hooks" begin
    prob = ODEProblem((u, p, t) -> [p[1] * u[1]], [1.0], (0.0, 2.0), [0.5])
    shooting = ShootingLayer(
        prob, Tsit5(),
        Tunable(1; kind = Val(:parameter), default = 0.5) => nothing
    )
    exp_layer = Experiments(
        shooting,
        (
            a = (observations = Experiment((Observation(:u₁, [0.0, 1.0], [1.0, exp(0.5)], 0.1),), [1.0], [0.0, 1.0]),),
            b = (observations = Experiment((Observation(:u₁, [0.0, 2.0], [2.0, 2.0 * exp(1.0)], 0.2),), [2.0], [0.0, 2.0]),),
        )
    )
    shooting = ShootingLayer(prob, Tsit5())
    ps, st = LuxCore.setup(MersenneTwister(1), exp_layer)

    # experiment_components returns runnable per-experiment view.
    comp_a = experiment_components(exp_layer, shooting, :a, ps, st)
    @test comp_a.shooting isa ShootingLayer
    traj_a_single, _ = shooting(nothing, comp_a.parameters, comp_a.state)

    # experiment_trajectories returns concrete Tuple of trajectories in declaration order.
    trajs, next_st = experiment_trajectories(shooting, exp_layer, ps, st)
    @test trajs isa Tuple
    @test length(trajs) == 2
    @test trajs[1].u ≈ traj_a_single.u atol = 1.0e-8
    @test trajs[2].u[1] == [2.0]

    # get_saveat, observation_sample_indices, observation_residual, observation_negative_log_likelihood, prepare_noise.
    saveat = get_saveat(exp_layer, st)
    @test saveat == [0.0, 1.0, 2.0]
    obs_a = only(exp_layer.experiments.a.observations.observations)
    idx_a = observation_sample_indices(trajs[1], obs_a)
    @test idx_a == [1, 2]
    @test prepare_noise(obs_a.σ, exp_layer.configurations.a.sys, trajs[1].t, nothing, Corleone, default_evaluator()) === obs_a.σ
    @test observation_residual(obs_a, trajs[1], idx_a) ≈ [0.0, 0.0] atol = 1.0e-5
    expected_nll = length(obs_a.t) * (log(0.1) + 0.5 * log(2π))
    @test observation_negative_log_likelihood(obs_a, trajs[1], idx_a) ≈ expected_nll atol = 1.0e-5
    @test_throws ArgumentError observation_negative_log_likelihood(
        Observation(:u₁, [0.0], [1.0], nothing), trajs[1], [1], (), :u₁, nothing
    )

    # Transforms, annotations, scheduling, and layer types.
    bt = BoundedTransform(0.0, 2.0)
    vals = [0.5, 1.5]
    @test natural_values(bt, vals) === vals
    @test internal_values(bt, vals) === vals
    @test is_tunable(Tunable(1; kind = Val(:parameter)))
    @test !is_tunable(Constant(1; kind = Val(:parameter)))
    @test Tunable(1; kind = Val(:parameter)) isa AbstractAnnotation

    block_prob = ODEProblem((u, p, t) -> u, [1.0], (0.0, 1.0), [0.1, 0.2, 0.3])
    block_layer = ShootingLayer(
        block_prob, Tsit5(),
        ParameterBlock(:w, Tunable([1, 3]; kind = Val(:parameter), default = [0.1, 0.3])) => nothing,
        Constant(1; kind = Val(:variable)) => nothing
    )
    @test block_indices(block_layer.sys, ParameterBlock(:w, Tunable([1, 3]; kind = Val(:parameter)))) == [1, 3]
    @test block_layer.parameter.parameters.w isa VectorParameter
    @test block_layer.initialcondition.initialconditions.u₁ isa FixedLayer
    @test PassThrough(:u₁) isa PassThrough
    bps, bst = LuxCore.setup(MersenneTwister(1), block_layer)
    @test get_timestops(block_layer, nothing, bst) == [0.0, 1.0]
end

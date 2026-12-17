using SciMLTesting
using CorleoneInverse
# Load the likelihood-profiling extension so QA checks its method definitions
# whether or not an earlier test group already loaded LikelihoodProfiler.
using LikelihoodProfiler: LikelihoodProfiler
using Test

# Corleone is re-exported as the user-facing facade; its own API is documented there.
const CORLEONE_REEXPORTS = (
    :Corleone, :ControlParameter, :SingleShootingLayer, :MultipleShootingLayer,
    :ShootingLayer, :Trajectory, :InitialConditions, :Parameter,
    :Annotations, :Tunable, :Constant, :ControlSymbolCache,
    :control_symbols, :control_indices, :quadrature_symbols, :quadrature_indices, :default_bounds,
    :get_bounds, :get_lower_bound, :get_upper_bound, :get_number_of_shooting_constraints,
    :shooting_constraints, :shooting_constraints!, :add_parameter_segments!, :adapt_timegrid!, :get_integrality,
    :CorleoneDynamicOptProblem, :EvaluationLayer, :optimization_objective, :optimization_constraints,
    :optimization_constraints!, :pack, :default_vectorizer, :default_evaluator, :compile_evaluator,
    :constraint_jacobian_sparsity, :lagrangian_hessian_sparsity,
    :forward_initialization, :linear_initialization, :random_initialization,
    :constant_initialization, :custom_initialization, :hybrid_initialization,
    :trajectoryplot, :trajectoryplot!, :log_prior,
    :experiments_from_table, :trajectories_table, :experiments_from_dataframe, :trajectories_dataframe,
    :BoundedTransform, :Experiments, :append_experiment, :Observation, :Experiment, :experiment_state, :residual, :n_observations,
    :CorleoneNormal, :CorleoneLaplace, :negative_log_likelihood, :ParameterBlock,
    :StageLinkage, :StageTransition, :Stages, :get_number_of_linkage_constraints, :linkage_residual,
)
run_qa(
    CorleoneInverse;
    # This sublibrary intentionally adds SciML problem constructors for its parent
    # package's shooting layers; these adapters are part of the shared API.
    aqua_kwargs = (; piracies = (; treat_as_own = [ShootingLayer, CorleoneDynamicOptProblem])),
    ei_kwargs = (;
        # Established AD and symbolic indexing APIs that are not declared public.
        # `profile_backend` is CorleoneInverse's own hook for the LikelihoodProfiler extension.
        all_qualified_accesses_are_public = (; ignore = (:jacobian, :hessian, :profile_backend)),
        # Corleone's dynamic optimization and observation preparation hooks.
        all_explicit_imports_are_public = (;
            ignore = (
                :collect_expression_times!, :compile_trajectory_expression, :evaluate_trajectory_objective,
                :experiment_fields, :expression_sample_grid, :expression_symbol_indices,
                :get_saveat, :internal_values, :natural_values, :observation_residual, :optimization_matching, :optimization_matching!,
                :optimization_prediction, :optimization_schedule, :optimization_times, :optimization_trajectory,
                :parameter_collections, :prepare_constraint_bounds, :prepare_dynamic_opt_problem,
                :observation_sample_indices, :scalar_objective, :state_index,
                :noise_scale_map, :observation_negative_log_likelihood, :prepare_noise,
            ),
        ),
    ),
    api_docs_kwargs = (; docs_src = joinpath(@__DIR__, "..", "..", "docs", "src")),
    reexports_allow = CORLEONE_REEXPORTS,
)

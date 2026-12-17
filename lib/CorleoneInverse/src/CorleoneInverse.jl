module CorleoneInverse

using Reexport: @reexport
@reexport using Corleone
import Corleone: CorleoneDynamicOptProblem, append_experiment, evaluate_trajectory_objective,
    get_number_of_shooting_constraints, n_observations, optimization_matching,
    optimization_matching!, optimization_prediction, optimization_schedule, residual, log_prior, parameter_collections,
    optimization_dependency_rows
using Corleone: Corleone, BoundedTransform, CorleoneNormal, ShootingLayer, Experiment, Experiments, EvaluationLayer,
    control_indices, default_evaluator, default_vectorizer, get_bounds, internal_values, natural_values, optimization_constraints,
    pack, shooting_constraints,
    collect_expression_times!, compile_trajectory_expression,
    experiment_fields, expression_sample_grid,
    expression_symbol_indices, get_saveat, observation_residual, optimization_times,
    optimization_trajectory, prepare_constraint_bounds, prepare_dynamic_opt_problem,
    observation_sample_indices, scalar_objective, state_index,
    least_squares_noise, negative_log_likelihood, noise_scale_map, observation_negative_log_likelihood, prepare_noise
# Public integration hooks for layers that wrap shooting layers.
using Corleone: compile_observation_expression, compose_evaluation, dependency_column_ids, dependency_pattern,
    evaluation_parameters, experiment_components, experiment_trajectories, expression_signals, shooting_dependency_context,
    trajectory_constraint_dependencies
using ADTypes: AbstractADType, AutoForwardDiff
using ComponentArrays: ComponentArray
using ConcreteStructs: @concrete
using DocStringExtensions: FIELDS, SIGNATURES, TYPEDEF
using Distributions: Chisq, FDist, Normal, TDist, mean, quantile, std
using ForwardDiff: ForwardDiff
using LinearAlgebra: I, Symmetric, diag, nullspace
using LuxCore: LuxCore
using NonlinearSolve: LevenbergMarquardt
using OptimizationOptimisers: Adam
using OrdinaryDiffEqTsit5: Tsit5
using PrecompileTools: @setup_workload, @compile_workload
using Random: Random
using SciMLBase: SciMLBase
using SymbolicIndexingInterface: symbolic_container

include("experiment_problem.jl")
include("experiment_sparsity.jl")
export residual_jacobian_sparsity
include("problem.jl")
include("statistics.jl")
include("beale_joint_confidence.jl")
export ParameterEstimate, mean_squared_residual, beale_joint_confidence, plot_beale_pairs
include("profile_likelihood.jl")
export ProfileLikelihoodResult, profile_likelihood

include("precompile.jl")

end

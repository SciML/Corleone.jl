module Corleone

using DocStringExtensions: DocStringExtensions, FIELDS, SIGNATURES, TYPEDEF
import PrecompileTools: @compile_workload, @setup_workload

import LinearAlgebra
using SparseArrays: SparseArrays, SparseMatrixCSC, sparse
using Random: Random, MersenneTwister
using ConcreteStructs: ConcreteStructs, @concrete
using DensityInterface: DensityInterface, DensityKind, HasDensity, logdensityof

using SciMLBase: SciMLBase, EnsembleDistributed, EnsembleSerial, EnsembleThreads,
    ODEProblem, remake, solve
using SciMLPublic: @public
using SciMLStructures: SciMLStructures
using SymbolicIndexingInterface: SymbolicIndexingInterface, NotSymbolic,
    ParameterTimeseriesCollection, ParameterTimeseriesIndex, ProblemState, SymbolCache,
    Timeseries, current_time, get_all_timeseries_indexes, getsym,
    independent_variable_symbols, parameter_index, parameter_symbols, parameter_values,
    state_values, symbolic_type, variable_index, variable_symbols
import RecursiveArrayTools
using RuntimeGeneratedFunctions: RuntimeGeneratedFunctions

using OhMyThreads: OhMyThreads, tmap
using Distributed: Distributed, pmap

using ChainRulesCore: ChainRulesCore, @non_differentiable, AbstractZero, HasReverseMode,
    NoTangent, ProjectTo, RuleConfig, ZeroTangent, rrule_via_ad, unthunk

using LuxCore: LuxCore

"""
    trajectoryplot(trajectory; figure = (;), kwargs...)

Create a Makie figure displaying trajectory states, controls, and quadratures.
Load Makie to activate this method. `figure` configures the figure; remaining
keywords are passed to [`trajectoryplot!`](@ref).
"""
function trajectoryplot end
"""
    trajectoryplot!(container, trajectory; skips = [], show_legend = true, kwargs...)

Add trajectory axes and optional legends to a Makie figure or layout position.
`skips` excludes selected symbols. State, control, and quadrature axes share the
time axis. Load Makie to activate this method; remaining keywords configure lines.
"""
function trajectoryplot! end

export trajectoryplot, trajectoryplot!

"""
    experiments_from_table(table; observables = nothing, initial_states = nothing, parser = PEtabFormat.PEtabMath(), time = :t)

Import PEtab 2-style measurement rows from any [Tables.jl](https://tables.juliadata.org/stable/)
table into a named tuple of [`Experiment`](@ref)s, keyed by `experimentId` in
first-appearance order. Requires Tables, which DataFrames and CSV load as well.
Columns are `observableId`, `experimentId`, `time`, and `measurement`.
`observables` maps IDs (string or symbol keys) to state selectors, callbacks,
expressions, or formula text; by default IDs become state symbols. Formula text is
read with `parser`, PEtab math by default (see [`PEtabFormat`](@ref Corleone.PEtabFormat)),
where `time` names the independent variable. Parsed formulas may only use model
names and allowed functions, so table text cannot run arbitrary code.
`initial_states` maps experiment IDs to `u0` vectors. Repeated measurements are retained as independent residuals.
An optional `noiseParameters` column accepts positive numeric standard deviations
or numeric strings; blank entries are unweighted. Full PEtab problem import,
parameterized noise/observable overrides, preequilibration, and infinite times
are unsupported and rejected. The input table is not modified.
"""
function experiments_from_table end

"""
    trajectories_table(trajectory; experiment_id = "experiment1", observables = nothing)
    trajectories_table(trajectories; experiment_ids = nothing, observables = nothing)

Export saved trajectories as a PEtab 2-style table with `observableId`,
`experimentId`, `time`, and `simulation` columns, returned as a named tuple of
column vectors. Requires Tables. The result is itself a Tables.jl table, so
`DataFrame(result)` or `CSV.write(path, result)` consume it directly.
`observables` maps output IDs to state symbols, indices, or scalar callable objects
`(u, p, t) -> value`; the default exports every state. Collections may be vectors,
tuples, or named tuples. Named tuple keys supply experiment IDs; otherwise IDs
are `experiment1`, `experiment2`, … unless `experiment_ids` is supplied.
Extra columns `sampleIndex` (one-based saved sample index) and `resetSide`
(`"incoming"`, `"outgoing"`, or `"none"`) preserve both sides of resets.
"""
function trajectories_table end

"""
    experiments_from_dataframe(table; observables = nothing, initial_states = nothing)

!!! warning "Deprecated"
    Use [`experiments_from_table`](@ref), which accepts DataFrames and any other
    Tables.jl table. `experiments_from_dataframe` will be removed in Corleone 3.0.
"""
function experiments_from_dataframe end

"""
    trajectories_dataframe(trajectory; experiment_id = "experiment1", observables = nothing)
    trajectories_dataframe(trajectories; experiment_ids = nothing, observables = nothing)

!!! warning "Deprecated"
    Use `DataFrame(trajectories_table(trajectories; kwargs...))` with
    [`trajectories_table`](@ref). `trajectories_dataframe`, `DataFrame(trajectory)`,
    and `Experiment(df)` will be removed in Corleone 3.0.
"""
function trajectories_dataframe end

export experiments_from_table, trajectories_table, experiments_from_dataframe, trajectories_dataframe

# Extensions
is_extension_loaded(::Val) = false

include("bounds.jl")
include("utilities/Utilities.jl")

include("layers/Layers.jl")
export ShootingLayer

include("utilities/parameter_collections.jl")

include("utilities/noise.jl")
include("utilities/experiment.jl")
include("layers/experiments.jl")
export Experiments, append_experiment
export Observation, Experiment, experiment_state, residual, n_observations
export CorleoneNormal, CorleoneLaplace, negative_log_likelihood

export get_bounds, get_lower_bound, get_upper_bound, get_integrality, get_number_of_shooting_constraints
export shooting_constraints, shooting_constraints!, add_parameter_segments!, adapt_timegrid!
export Stages

include("optimization_expressions.jl")
export default_evaluator, compile_evaluator
include("layers/evaluation.jl")
export EvaluationLayer
include("petab/PEtabFormat.jl")
@public PEtabFormat
include("dynprob.jl")
export CorleoneDynamicOptProblem, optimization_objective, optimization_constraints, optimization_constraints!
include("optimization_bridge.jl")
export pack, default_vectorizer, constraint_jacobian_sparsity, lagrangian_hessian_sparsity
# Supported hooks for sublibraries that wrap shooting layers; see the API reference.
@public evaluation_parameters, compose_evaluation, compile_observation_expression, experiment_components, experiment_trajectories
@public optimization_dependency_rows, dependency_column_ids, shooting_dependency_context
@public trajectory_constraint_dependencies, expression_signals, dependency_pattern
@public optimization_schedule, optimization_matching, optimization_matching!
@public optimization_grid, optimization_state, optimization_prediction, optimization_times, optimization_trajectory
@public constraint_buffer, evaluate_trajectory_objective, prepare_constraint_bounds, prepare_dynamic_opt_problem, scalar_objective
@public collect_expression_times!, compile_trajectory_expression, expression_sample_grid, expression_symbol_indices
@public get_saveat, internal_values, natural_values, observation_residual, observation_sample_indices
@public observation_negative_log_likelihood, prepare_noise, parameter_collections
@public get_timestops, AbstractAnnotation, FixedLayer, PassThrough, VectorParameter, is_tunable, block_indices
@public experiment_entries
@public least_squares_noise, closed_formula, Assignments, ParameterFunction, parameter_dependencies

include("deprecation/controls.jl")
include("deprecation/single_shooting.jl")
include("deprecation/multiple_shooting.jl")
export ControlParameter, SingleShootingLayer, MultipleShootingLayer

include("multistage.jl")
export StageTransition, StageLinkage, linkage_residual, get_number_of_linkage_constraints

include("precompile.jl")

end

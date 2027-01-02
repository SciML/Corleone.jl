# [API reference](@id core_api)

For workflows, use the [Manual](shooting.md). This page includes docstrings for
exported APIs and supporting layer types. Methods added by package extensions, such
as building problems from [ModelingToolkit](https://docs.sciml.ai/ModelingToolkit/stable/) systems, are documented in
[Extensions](@ref extensions_api).

## Shooting layers

```@docs
ShootingLayer
ShootingLayer(::Corleone.SciMLBase.AbstractSciMLProblem, ::Corleone.SciMLBase.AbstractSciMLAlgorithm, ::Vararg{Any})
InitialConditions
InitialConditions(::Corleone.SciMLBase.AbstractSciMLProblem, ::Vararg{Any})
Parameter
Parameter(::Corleone.SciMLBase.AbstractSciMLProblem, ::Vararg{Any})
Corleone.Assignments
Corleone.Assignments(::Any, ::Any)
Corleone.ParameterFunction
Corleone.parameter_dependencies
Tunable
Constant
ParameterBlock
Annotations
```

Annotations accept a `transform` (load [TransformVariables](https://www.tamaspapp.eu/TransformVariables.jl/stable/)) and a univariate `prior`
implementing [DensityInterface](https://github.com/JuliaMath/DensityInterface.jl), such as [`CorleoneNormal`](@ref) or a
[Distributions](https://juliastats.org/Distributions.jl/stable/) distribution. Transformed values are stored in internal coordinates in the
[Lux](https://lux.csail.mit.edu/stable/) parameters; layer outputs and defaults stay natural. Without an explicit
transform, `BoundedTransform` stores the bounds and uses identity coordinates.
Explicit TransformVariables transforms replace it and use unbounded optimizer
coordinates; bound keywords do not add constraints to those transforms.

```@docs
BoundedTransform
log_prior
Corleone.parameter_collections
```

See [Initializing shooting variables](initialization.md) for scalar, vector, and
count/timepoint callback defaults and helpers for existing parameter buffers.

```@docs
forward_initialization
linear_initialization
random_initialization
constant_initialization
custom_initialization
hybrid_initialization
```

## Multi-stage transitions and linkages

Chain multiple shooting stages with `Stages` and connect consecutive stages with
`StageTransition` (substitution) or `StageLinkage` (a free interface state coupled by
a residual constraint). Each layer is stored under the key `stage_i` following the
layer order. See the [multi-stage guide](@ref multistage_guide) and the
[two-stage reactor tutorial](@ref two_stage_reactor).

```@docs
StageTransition
StageLinkage
StageLinkage(::AbstractVector)
StageLinkage(::AbstractMatrix, ::AbstractMatrix, ::AbstractVector)
linkage_residual
get_number_of_linkage_constraints
Corleone.linkage_constraint_bounds
Stages
```

## Trajectories

```@docs
Trajectory
trajectories_table
trajectories_dataframe
Trajectory(::Any, ::Any, ::Any, ::AbstractVector, ::Any)
trajectoryplot
trajectoryplot!
```

## Experiments

Observations and experiments belong to Corleone and can be used independently of
CorleoneInverse. Prepare the observation grid with `experiment_state`, predict with
`layer(experiment, ps, st)`, and compare predictions with `residual` or
`negative_log_likelihood`.

```@docs
Observation
Experiment
experiments_from_table
experiments_from_dataframe
experiment_state
Experiments
append_experiment
residual
n_observations
```

### Noise models

A plain noise scale is the standard deviation of additive normal noise. A noise
map `:(ŷ -> d)` or `(ŷ, u, p, t) -> d` returns the density `d` of each measurement,
which may depend on the trajectory, parameters, or observation parameters. Densities
implement [DensityInterface](https://github.com/JuliaMath/DensityInterface.jl), as
the two below and Distributions.jl distributions do.

```@docs
CorleoneNormal
CorleoneNormal(::Any, ::Any)
CorleoneLaplace
CorleoneLaplace(::Any, ::Any)
negative_log_likelihood
Corleone.least_squares_noise
```

### PEtab format

`Corleone.PEtabFormat` parses [PEtab](https://petab.readthedocs.io/en/latest/) v2 identifiers, lists, and math expressions
without additional dependencies. Observable and noise formulas become observation
expressions and noise maps. Formula text goes through a parser: PEtab math, a safe
subset of Julia, or any callable. Parsed formulas are closed: they may only read
model names, so text from files cannot reach globals or run arbitrary code.

```@docs
Corleone.PEtabFormat
Corleone.PEtabFormat.FormulaParser
Corleone.PEtabFormat.PEtabMath
Corleone.PEtabFormat.JuliaMath
Corleone.PEtabFormat.parse_formula
Corleone.closed_formula
Corleone.PEtabFormat.parse_expression
Corleone.PEtabFormat.observable_formula
Corleone.PEtabFormat.noise_model
Corleone.PEtabFormat.is_petab_id
Corleone.PEtabFormat.petab_id
Corleone.PEtabFormat.parse_list
Corleone.PEtabFormat.parse_parameter_value
Corleone.PEtabFormat.substitute
```

#### PEtab tables and problems

The readers take a named tuple of columns, or any Tables.jl table once Tables is
loaded. `read_problem` reads a problem file and its tables, and requires [CSV](https://csv.juliadata.org/stable/) and
YAML.

```@docs
Corleone.PEtabFormat.read_problem
Corleone.PEtabFormat.PEtabProblem
Corleone.PEtabFormat.PEtabModelFile
Corleone.PEtabFormat.read_observables
Corleone.PEtabFormat.PEtabObservable
Corleone.PEtabFormat.observation
Corleone.PEtabFormat.read_measurements
Corleone.PEtabFormat.PEtabMeasurement
Corleone.PEtabFormat.measurement_experiments
Corleone.PEtabFormat.read_conditions
Corleone.PEtabFormat.PEtabCondition
Corleone.PEtabFormat.read_experiments
Corleone.PEtabFormat.PEtabExperiment
Corleone.PEtabFormat.PEtabPeriod
Corleone.PEtabFormat.read_parameters
Corleone.PEtabFormat.PEtabParameter
Corleone.PEtabFormat.PEtabPrior
Corleone.PEtabFormat.parameter_priors
Corleone.PEtabFormat.prior_density
Corleone.PEtabFormat.distribution_prior
Corleone.PEtabFormat.read_mapping
```

#### PEtab models

`import_model` imports SBML models with SBMLImporter and ModelingToolkit, with
their initial assignments as formulas, and `assemble` turns a problem and its
model into [`Experiments`](@ref) with [`Corleone.Assignments`](@ref) for
conditions, initial values, pre-equilibration to steady state, and SBML time
events, and the annotations of the observation parameters. State-triggered SBML
events, events with delays or priorities, parameter changes that read states,
priors truncated to the parameter bounds, and observables of assignment-rule
variables are not supported yet.

```@docs
Corleone.PEtabFormat.import_model
Corleone.PEtabFormat.load_model
Corleone.PEtabFormat.assemble
Corleone.PEtabFormat.model_identifier
Corleone.PEtabFormat.model_names
Corleone.PEtabFormat.petab_ode
```

#### PEtab SciML networks

Neural networks in the [PEtab SciML](https://petab-sciml.readthedocs.io/) YAML
format become Lux layers with Lux and NNlib, and array files read with HDF5.
[`read_problem`](@ref Corleone.PEtabFormat.read_problem) reads the SciML extension of
a problem, and [`assemble`](@ref Corleone.PEtabFormat.assemble) turns its networks into
parameter blocks and network calls.

```@docs
Corleone.PEtabFormat.network_model
Corleone.PEtabFormat.load_network
Corleone.PEtabFormat.network_parameters
Corleone.PEtabFormat.read_arrays
Corleone.PEtabFormat.PEtabSciML
Corleone.PEtabFormat.PEtabNetworkModel
Corleone.PEtabFormat.PEtabArrayValue
Corleone.PEtabFormat.read_hybridization
Corleone.PEtabFormat.NetworkCall
```

## Symbolic bookkeeping

```@docs
ControlSymbolCache
ControlSymbolCache(::Any)
control_symbols
control_indices
quadrature_symbols
quadrature_indices
default_bounds
Corleone.get_bounds
Corleone.is_integer_variable
```

## Internal layers and scheduling

```@docs
Corleone.PassThrough
Corleone.InitialCondition
Corleone.InitialCondition(::AbstractVector{<:Real}, ::Any)
Corleone.PiecewiseConstant
Corleone.PiecewiseConstant(::AbstractVector{<:Number}, ::Any)
Corleone.ParameterCollection
Corleone.VectorParameter
Corleone.FixedLayer
Corleone.LookUp
Corleone.lookup!
Corleone.get_timestops
Corleone.update_active_ics!
Corleone.terminal_state
Corleone.AbstractAnnotation
Corleone.DynamicVariable
Corleone.update_annotation
```

## Deprecated constructor functions

See [migration guidance](legacy_constructors.md) for legacy constructor translations.

```@docs
ControlParameter
SingleShootingLayer
MultipleShootingLayer
```

## Optimization-facing contracts

```@docs
get_lower_bound
get_upper_bound
get_integrality
get_number_of_shooting_constraints
add_parameter_segments!
adapt_timegrid!
shooting_constraints
shooting_constraints!
```

## Prepared optimization facade

```@docs
CorleoneDynamicOptProblem
EvaluationLayer
optimization_objective
optimization_constraints
optimization_constraints!
constraint_jacobian_sparsity
lagrangian_hessian_sparsity
Corleone.elementwise_series_expression
pack
default_vectorizer
default_evaluator
compile_evaluator
Corleone.SciMLBase.OptimizationFunction(::CorleoneDynamicOptProblem, ::Corleone.SciMLBase.ADTypes.AbstractADType)
Corleone.SciMLBase.OptimizationProblem(::CorleoneDynamicOptProblem, ::Corleone.SciMLBase.ADTypes.AbstractADType)
Corleone.SciMLBase.OptimizationProblem(::ShootingLayer, ::Corleone.SciMLBase.ADTypes.AbstractADType)
```

## Sublibrary integration hooks

These public, unexported functions let packages such as CorleoneInverse and
CorleoneOED wrap shooting layers in their own prediction layers. They compose
evaluation parameters, select experiments, compile trajectory and observation
expressions, prepare problem structures, and build structural derivative
patterns without relying on internal functions. See
[Adding a custom layer type](@ref custom_layer_hooks) for the hooks a wrapping
layer implements to join [`CorleoneDynamicOptProblem`](@ref). Their forward
evaluation must return a trajectory, or a `Tuple`/`NamedTuple` of trajectories.

```@docs
Corleone.evaluation_parameters
Corleone.compose_evaluation
Corleone.compile_observation_expression
Corleone.experiment_components
Corleone.experiment_trajectories
Corleone.optimization_dependency_rows
Corleone.dependency_column_ids
Corleone.shooting_dependency_context
Corleone.trajectory_constraint_dependencies
Corleone.expression_signals
Corleone.dependency_pattern
Corleone.optimization_grid
Corleone.optimization_schedule
Corleone.optimization_state
Corleone.optimization_prediction
Corleone.optimization_times
Corleone.optimization_trajectory
Corleone.optimization_matching
Corleone.optimization_matching!
Corleone.constraint_buffer
Corleone.evaluate_trajectory_objective
Corleone.prepare_constraint_bounds
Corleone.prepare_dynamic_opt_problem
Corleone.scalar_objective
Corleone.collect_expression_times!
Corleone.compile_trajectory_expression
Corleone.expression_sample_grid
Corleone.expression_symbol_indices
Corleone.get_saveat
Corleone.internal_values
Corleone.natural_values
Corleone.observation_residual
Corleone.observation_sample_indices
Corleone.observation_negative_log_likelihood
Corleone.prepare_noise
Corleone.is_tunable
Corleone.block_indices
Corleone.experiment_entries
```

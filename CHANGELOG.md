# Corleone 2.x (Unreleased)

- Declare the dynamic-optimization layer extension hooks (`optimization_grid`,
  `optimization_state`, `optimization_prediction`, `optimization_times`,
  `optimization_trajectory`, `constraint_buffer`), problem-preparation and
  callback hooks (`evaluate_trajectory_objective`, `prepare_constraint_bounds`,
  `prepare_dynamic_opt_problem`, `scalar_objective`), expression/grid/observation
  helpers (`collect_expression_times!`, `compile_trajectory_expression`,
  `expression_sample_grid`, `expression_symbol_indices`, `get_saveat`,
  `observation_residual`, `observation_sample_indices`,
  `observation_negative_log_likelihood`, `prepare_noise`), transform/annotation
  helpers (`internal_values`, `natural_values`, `parameter_collections`,
  `is_tunable`, `block_indices`), and scheduling/layer APIs (`get_timestops`,
  `AbstractAnnotation`, `FixedLayer`, `PassThrough`, `VectorParameter`) public.

# Corleone 2.8 release

## Corleone 2.8.0

- Add the `experiment_entries` hook for reading a shooting layer's annotations
  in index order or in the order stored by the layer.

# CorleoneMCP 0.1 release

## CorleoneMCP 0.1.0 (initial release)

- Add CorleoneMCP, a Model Context Protocol server for AI assistants. Its tools
  validate and simulate ODE models given as JSON equations, solve optimal control
  problems, estimate parameters from data with confidence intervals, and design
  experiments with CorleoneOED. Start it with
  `julia --project=lib/CorleoneMCP -e 'using CorleoneMCP; CorleoneMCP.serve()'`.

# Corleone 2.4 release

CorleoneInverse 0.1.2 requires Corleone 2.4.

## Corleone 2.4.0

- Add noise models for observations: `CorleoneNormal` and `CorleoneLaplace`
  densities, optionally on the log scale, and noise maps `(ŷ, u, p, t) -> density`
  or `:(ŷ -> density)` returning any DensityInterface density, including
  Distributions.jl distributions.
- Add `negative_log_likelihood` for experiments, observations, and evaluation layers.
- Add `ParameterBlock`, which stores a block of parameters, such as the weights
  of a neural network, as one vector of Lux parameters with a shared transform,
  bounds, and prior. Blocks are constant in time and shared by all experiments.
- Priors accept any univariate DensityInterface density, including `CorleoneNormal`.
  Distributions.jl priors require Distributions 0.25.30 or later.
- Add a Tables extension: `experiments_from_table` imports PEtab 2-style
  measurements from any Tables.jl table, such as a DataFrame or `CSV.File`, and
  `trajectories_table` exports simulations as a column table.
- Deprecate `experiments_from_dataframe`, `trajectories_dataframe`,
  `Experiment(df)`, and `DataFrame(trajectory)`; they will be removed in
  Corleone 3.0. Use `experiments_from_table` and
  `DataFrame(trajectories_table(...))` instead.
- A failed shooting solve now pads its missing saved states with NaN instead of
  repeating the last state, so objectives of failed trials are nonfinite.
- Add `Corleone.PEtabFormat`, which parses PEtab v2 identifiers, lists, and math
  expressions, and turns observable and noise formulas into observation
  expressions and noise maps. Formula parsers are `PEtabMath`, `JuliaMath` (an
  allow-listed subset of Julia), or any callable.
- `experiments_from_table` reads formula text in `observables` with a `parser`,
  PEtab math by default. Parsed formulas, marked by `closed_formula`, may only use
  model names and qualified functions, so table text cannot run arbitrary code.
- Add PEtab v2 table readers in `Corleone.PEtabFormat` for observables,
  measurements, conditions, experiments, parameters with priors, and mappings,
  and `measurement_experiments` to group measurements into `Experiment`s. With CSV
  and YAML loaded, `read_problem` reads a problem file and its tables.
- Add `Corleone.PEtabFormat.load_model`, which imports SBML models with
  SBMLImporter and ModelingToolkit, and `assemble`, which turns a PEtab problem
  into `Experiments` with estimated parameters, priors, and assignments from its
  conditions and initial values.
- Add `Corleone.Assignments`: state and parameter values computed from formulas of
  states, parameters, and time while solving, passed as `assignments` to
  `ShootingLayer` or to an experiment. Observations at a state assignment read the
  assigned state. Assignments at time `-Inf` pre-equilibrate: the layer integrates
  to steady state under them before its start.
- PEtab problems support parametric conditions, SBML initial assignments,
  pre-equilibration, and SBML events triggered by time, and reproduce the
  log-likelihoods of 31 of the 34 SBML cases of the PEtab v2 test suite.
- Add PEtab SciML network import in `Corleone.PEtabFormat`: `network_model` and
  `load_network` build Lux layers from YAML networks, `network_parameters` loads
  PyTorch-format parameters, and `read_arrays` reads HDF5 array files. Imported
  networks reproduce 53 of the 54 network cases of the PEtab SciML test suite.
- Assemble PEtab SciML problems with networks in the right-hand side, in observable
  formulas, or setting parameters and initial values before simulation. Network
  parameters are parameter blocks with per-network, per-layer, or per-array
  estimation, bounds, and priors. All 39 hybrid problems of the PEtab SciML test
  suite reproduce their log-likelihoods, log-posteriors, and gradients.
- Add `Corleone.ParameterFunction`: callables in assignment formulas and observation
  and noise expressions that read the parameter vector, such as neural networks.

## CorleoneInverse 0.1.2

- Add `reducer = negative_log_likelihood` to fit noise maps and estimated noise
  parameters by maximum likelihood.
- Least-squares problems, `ParameterEstimate`, and `beale_joint_confidence` reject
  noise maps.
- `CorleoneNormal` priors add residual rows in least-squares problems.
- Fix `ParameterEstimate` for models with parameter blocks.
- Prepared observations select the assigned state at state-assignment times, like
  direct residuals.

# Corleone 2.2 release

CorleoneOED 2.1.1 and CorleoneInverse 0.1.1 require Corleone 2.2.

## Corleone 2.2.0

- Add a DataFrames extension: `experiments_from_dataframe` imports PEtab 2-style
  measurement tables as named `Experiment`s, and `trajectories_dataframe` exports
  saved trajectories as simulation tables, keeping both sides of state resets.

## CorleoneOED 2.1.1

- Require Corleone 2.2. No CorleoneOED API changes.

## CorleoneInverse 0.1.1

- Add `profile_likelihood` and `ProfileLikelihoodResult` for likelihood profiles
  of fitted models, with LikelihoodProfiler.jl as backend through a package
  extension.
- Add `beale_joint_confidence` for Beale joint confidence regions, plotted with
  `plot_beale_pairs` when Makie is loaded.
- `ParameterEstimate` stores the internal optimum and the packed control indices.
  The seven-argument constructor is unchanged; code that relies on its exact
  fields or type parameters needs updating.

# Corleone 2.1 release

CorleoneInverse 0.1.0 is the first release of the parameter-estimation
sublibrary. CorleoneOED 2.1.0 and CorleoneInverse 0.1.0 require Corleone 2.1.

## Corleone 2.1.0

- Add experiments and observations to the core package: `Experiment`,
  `Experiments`, `Observation`, and residual evaluation against measurements.
- Add parameter transforms and priors on annotations (`BoundedTransform`,
  `log_prior`), with Distributions and TransformVariables extensions. Log priors
  are differentiable with Zygote.
- Add multi-stage problems with `Stages`, `StageTransition`, and `StageLinkage`.
- Add `EvaluationLayer` for objective and constraint expressions with their own
  trainable parameters, and experiment-aware sparse Jacobians and Hessians.
- Add integer parameters and controls (`get_integrality`, passed to
  `OptimizationProblem` as `int`) and `adapt_timegrid!` for resampling controls
  onto new grids.
- Make path-constraint sparsity per sample and expression compilation
  reproducible, so rebuilding an identical problem reuses compiled code.
- A bare signal name used as a constraint, such as `:u₂`, is now a path
  constraint on every saved point. Use `:(u₂(t_f))` for a terminal constraint.

## CorleoneOED 2.1.0

- Build parameter definitions with Corleone 2.1 transforms and priors, and
  require Corleone 2.1.

## CorleoneInverse 0.1.0 (initial release)

- Fit model parameters to measurements with least-squares and MAP problems built
  from Corleone shooting layers, through NonlinearSolve or Optimization.
- Share parameters across experiments with experiment-local controls and initial
  values, and use multiple shooting with continuity constraints.
- Report estimates with `ParameterEstimate`, including covariances and
  confidence intervals, and `residual_jacobian_sparsity` for sparse fits.

# Rewrite release

Corleone and CorleoneOED contain breaking public API changes relative to their
preceding releases. OptimalControlBenchmarks and CorleoneGame are prepared for
their initial releases. Test, documentation, and sibling-package environments
target the new release series together.

## Corleone 2.0.0

- Replace the former shooting types with annotation-based `ShootingLayer`
  construction. Deprecated constructor functions return the new layer type.
- Return `(trajectory, state)` from layer evaluation, with matching residuals
  stored in the trajectory and a new Lux parameter/state layout.
- Rework optimization construction around `CorleoneDynamicOptProblem`, with
  keyword-selected vectorization and evaluation extensions.
- Add shared-grid annotations, threaded/distributed shooting, and structural
  sparse Jacobian and exact Hessian support.

## CorleoneOED 2.0.0

- Adapt experimental-design layers, measurements, and multi-experiment handling
  to the Corleone 2 parameter, state, and trajectory interfaces.
- Replace the separate Optimization extension with the shared Corleone
  optimization bridge.

## OptimalControlBenchmarks 0.1.0 (initial release)

- Provide a collection of optimal-control benchmark problems with a shared
  registry, grid handling, and Corleone 2 solver integration.
- Include examples and documentation integrated into the Corleone manual.

## CorleoneGame 0.1.0 (initial release)

- Provide open-loop N-player games using Corleone 2, with player-specific control
  and parameter ownership, single and multiple shooting, warm starts, and audits.
- Default both shooting modes to Ipopt, with UnoSolver also available.

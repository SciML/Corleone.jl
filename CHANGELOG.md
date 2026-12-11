# CorleoneMCP 0.1 release

## CorleoneMCP 0.1.0 (initial release)

- Add CorleoneMCP, a Model Context Protocol server for AI assistants. Its tools
  validate and simulate ODE models given as JSON equations, solve optimal control
  problems, estimate parameters from data with confidence intervals, and design
  experiments with CorleoneOED. Start it with
  `julia --project=lib/CorleoneMCP -e 'using CorleoneMCP; CorleoneMCP.serve()'`.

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

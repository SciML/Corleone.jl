# [Parameter estimation](@id inverse_index)

CorleoneInverse fits the tunable values of a Corleone `ShootingLayer` to
measurements. You describe the data as an [`Experiment`](@ref), declare which
parameters and initial states to estimate with the usual `Tunable` and `Constant`
annotations, and solve with [NonlinearSolve.jl](https://docs.sciml.ai/NonlinearSolve/stable/) or [Optimization.jl](https://docs.sciml.ai/Optimization/stable/). A fit can then
report covariances and confidence intervals.

## A first fit

We estimate the decay rate of ``\dot u = -p u`` from ten noise-free samples of
``e^{-1.3 t}``, starting from the guess ``p = 0.5``:

```@example first_fit
using CorleoneInverse, OrdinaryDiffEqTsit5, NonlinearSolve

ode = ODEProblem((u, p, t) -> -p[1] .* u, [1.0], (0.0, 2.0), [0.5])
shooting = ShootingLayer(ode, Tsit5(), Tunable(1) => nothing)
t = collect(0.2:0.2:2.0)
experiment = Experiment(1 => (t, exp.(-1.3 .* t), 0.01))
model = CorleoneDynamicOptProblem(shooting, experiment)
fit = solve(NonlinearLeastSquaresProblem(model), LevenbergMarquardt())
ParameterEstimate(model, fit.u)
```

`Experiment(1 => (t, y, σ))` says that state 1 was measured at times `t` with values
`y` and noise standard deviation `σ`. [`CorleoneDynamicOptProblem`](@ref) sets up
`ps` and `st` itself; pass both explicitly to reuse an existing [Lux](https://lux.csail.mit.edu/stable/) setup.

## Residuals and objectives

For every observed value the model forms the noise-scaled residual

```math
r = \frac{y - h(u(t), p, t)}{\sigma},
```

where ``h`` is the observed quantity. Give a noise scale for every observation or
for none; without scales, residuals are unweighted.

Two solver problems are available:

| Solver problem | Use it for |
| --- | --- |
| `NonlinearLeastSquaresProblem(model)` | Plain least squares with annotation bounds and untransformed Normal or `CorleoneNormal` priors. |
| `OptimizationProblem(model, ad)` | General priors, user constraints, and multiple-shooting equalities. |

The scalar objective used by `OptimizationProblem` is the mean squared residual
minus `log_prior`. Pass `reducer = x -> sum(x) / 2` to the model constructor for
the Gaussian half-sum, which is the scaling the [statistics](#Uncertainty-estimates)
assume when priors are present. The reducer receives the squared, noise-scaled
residuals; priors and constraints are added separately.

Pass `reducer = negative_log_likelihood` to minimize the full negative
log-likelihood of the noise models instead. It includes the normalization terms,
such as ``\log \sigma`` for normal noise, so it can estimate noise scales and fit
noise maps such as `:(ŷ -> CorleoneLaplace(ŷ, b))` or any [Distributions.jl](https://juliastats.org/Distributions.jl/stable/) density. Residual reducers, `NonlinearLeastSquaresProblem`,
`ParameterEstimate`, and `beale_joint_confidence` reject noise that has no residual
form; [`profile_likelihood`](@ref) works with either objective. See
[noise models](@ref inverse_noise_models).

## Uncertainty estimates

[`ParameterEstimate`](@ref)`(model, sol.u)` evaluates the observation Jacobian ``J``
at the fit and returns the covariance

```math
\left(J^\top J / s^2 + H\right)^{-1},
```

where ``H`` is the Hessian of the negative log prior. Equality constraints,
including multiple-shooting continuity, are respected by restricting the
covariance to their null space.

- With known noise scales, ``s^2 = 1`` and intervals use normal quantiles.
- Without them, ``s^2`` is the residual variance and intervals use Student-t
  quantiles.
- Results are reported in natural coordinates: the covariance through the delta
  method, and confidence intervals by mapping their endpoints from internal
  coordinates.

[`beale_joint_confidence`](@ref) supplements these marginal intervals with
sampled joint confidence regions. It evaluates candidate parameter combinations
against an F-distribution-based residual threshold; pairwise samples can be
visualized with [`plot_beale_pairs`](@ref) when a [Makie](https://docs.makie.org/stable/) backend such as [CairoMakie](https://docs.makie.org/stable/)
is loaded.

!!! note "Assumptions"
    The estimate is a local, linearized approximation. It assumes an interior
    optimum, away from active inequalities and parameter bounds. With priors, it
    also assumes known noise scales and a fit of half the weighted residual sum
    of squares minus the log prior: use least squares with Normal or `CorleoneNormal` priors, or
    `reducer = x -> sum(x) / 2` with `OptimizationProblem`.

## Profile likelihoods

[`profile_likelihood`](@ref) profiles a fitted model from its original
optimization problem and `ParameterEstimate`, using the method of a loaded
profiling backend. Loading [LikelihoodProfiler.jl](https://insysbio.github.io/LikelihoodProfiler.jl/stable/) enables its methods:

```julia
using Optimization, OptimizationOptimJL, LikelihoodProfiler

# Known observation noise scales; a Gaussian negative log-likelihood.
model = CorleoneDynamicOptProblem(shooting, experiment; reducer = x -> sum(x) / 2)
problem = OptimizationProblem(model, AutoForwardDiff())
fit = solve(problem, LBFGS())
estimate = ParameterEstimate(model, fit.u)
result = profile_likelihood(problem, estimate, OptimizationProfiler(optimizer = LBFGS());
    profile_lower = -5.0, profile_upper = 5.0)
result.endpoints
```

LikelihoodProfiler's `OptimizationProfiler`, `IntegrationProfiler`,
`CICOProfiler` (which also requires loading CICOBase), and
`QuadraticApproxProfiler` are supported; the stepwise
`OptimizationProfiler` locates the threshold crossings directly, while the others
approximate them. The objective must be the negative log-likelihood; the
threshold is then derived from the confidence level. Controls are excluded from the profile targets by
default and remain free nuisance parameters. Bounds, endpoints, and curves are in
internal optimizer coordinates.

General constraints, including multiple-shooting equalities, are rejected because
LikelihoodProfiler's profilers can violate them or fail during reoptimization.
Its stepwise profiler requires a backend with an Optimization.jl
`OptimizationCache`, such as [OptimizationOptimJL](https://docs.sciml.ai/Optimization/stable/optimization_packages/optim/), rather than [OptimizationMOI](https://docs.sciml.ai/Optimization/stable/optimization_packages/mathoptinterface/).

## Where to go next

- [Observations and parameters](@ref inverse_observations) covers measurement
  expressions, transforms, priors, and trainable observation parameters.
- [Multiple experiments](@ref inverse_experiments) covers shared and local values,
  warm starts, constraints across experiments, and sparse derivatives.
- The [API reference](@ref inverse_api) lists all functions.

## Worked examples

- [Lotka–Volterra estimation](@ref inverse_lotka_plain): positive parameters and
  uncertainty estimates.
- [Published PEtab measurements](@ref inverse_petab_boehm): importing [PEtab](https://petab.readthedocs.io/en/latest/)
  tables as [DataFrames](https://dataframes.juliadata.org/stable/) and fitting published signaling data.
- [Profile likelihoods](@ref inverse_likelihood_profile): transformed parameters,
  fitted controls, and profile confidence intervals.
- [Joint Lotka–Volterra experiments](@ref inverse_lotka_multiexperiment): shared
  parameters across experiments.
- [Controls from experimental design](@ref inverse_lotka_oed_control): estimation
  with fixed, OED-designed inputs.
- [Multiple shooting](@ref inverse_multiple_shooting): continuity constraints in a fit.
- [SIR estimation across two regions](@ref inverse_sir_multicity): local initial
  states and shared rates.
- [Robertson DAE](@ref inverse_rober_dae): a stiff differential-algebraic model.
- [Neural reaction term](@ref inverse_ude_growth): a Lux network with a sparsity prior.
- [EGF signaling](@ref inverse_egf_signaling): a published signaling model across
  six doses, including an identifiability check.

Most examples are adapted from Christoph Plate
([@chplate](https://github.com/chplate))'s
[PR #168](https://github.com/SciML/Corleone.jl/pull/168).

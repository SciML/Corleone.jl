# [API reference](@id oed_api)

The entries below document OED-owned APIs and OED-specific methods of shared
functions. Re-exported Corleone and [Symbolics](https://docs.sciml.ai/Symbolics/stable/) APIs retain their own documentation.
See the [design guide](@ref oed_designs) for links to the shared Corleone manual.
The shared optimization helpers include `constraint_jacobian_sparsity` and
`lagrangian_hessian_sparsity` for supported shooting problems.

## Re-exported Symbolics names

CorleoneOED re-exports Symbolics, so `using CorleoneOED` also provides its public
names. Their documentation is in the
[Symbolics manual](https://docs.sciml.ai/Symbolics/stable/). Two groups are
easy to miss:

- The vector calculus operators `Grad`, `Divergence`, `Curl`, `Laplacian`, and
  `NormalDerivative`, exported by Symbolics 7.49 and later.
- `Unknown`, `scalarize`, `shape`, and `unwrap`, which Symbolics re-exports from
  SymbolicUtils.

## Measurements and layers

```@docs
AbstractMeasurement
ContinuousMeasurement
DiscreteMeasurement
OEDLayer
MultiExperimentLayer
```

## Static models

For models without dynamics, `y = f(x, p)` with array-valued design inputs `x`:

```@docs
StaticProblem
StaticOEDLayer
StaticTrajectory
```

## Information and sampling

```@docs
fisher_information
sensitivities
observed_equations
sampling_sums
sampling_sums!
continuous_sampling_sums
discrete_sampling_sums
local_information_gain
global_information_gain
update_fim
```

## Optimization facade

```@docs
Corleone.CorleoneDynamicOptProblem(::CorleoneOED.DesignLayer)
CorleoneOED.SciMLBase.OptimizationProblem(::CorleoneOED.DesignLayer, ::AbstractCriterion)
```

## Criteria

```@docs
AbstractCriterion
ACriterion
DCriterion
ECriterion
FisherACriterion
FisherDCriterion
FisherECriterion
LogDetCriterion
```

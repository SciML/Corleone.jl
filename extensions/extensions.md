```@meta
EditURL = "https://github.com/SciML/Corleone.jl/blob/main/docs/manual/extensions/main.jl"
```


# [Extensions](@id extensions_api)

Corleone and its sublibraries add methods when optional packages are loaded,
through package extensions. This page collects their docstrings; it is rendered
with the extensions loaded, so the documentation build itself does not need
their packages. The [API reference](@ref core_api) documents the core methods.

To document a new extension here, load its trigger packages below.


## Corleone

### [`PEtabNetwork`](@id ext_corleoneluxextension_petabnetwork)

*Defined in `CorleoneLuxExtension`, loaded with `Lux` and `NNlib`.*

A Lux layer built from a PEtab SciML network: named layers and a compiled forward function `(layers, inputs, ps, st) -> (output, st)`.


### [`Annotations`](@id ext_corleonemodelingtoolkitextension_annotations)

*Defined in `CorleoneModelingToolkitExtension`, loaded with `ModelingToolkit`.*

```julia
Annotations(sys; u0, p, controls, lift_states)

```

Parse ModelingToolkit state and parameter metadata into `(; variables, parameters)` collections of Corleone annotations. Each annotation has an explicit scalar index, symbol, kind, numerical default, bounds and integrality. Array components become scalar annotations in column-major order. Tunability follows MTK metadata. `u0` and `p`, when supplied, override symbolic defaults in numerical index order, preserving problem initial values.

`controls` selects parameters that must be tunable regardless of their metadata. `lift_states = true` makes all state annotations tunable for full-state shooting resets. Parameter indices must be flat; use `mtkcompile(...; split = false)`.


### [`CorleoneDynamicOptProblem`](@id ext_corleonemodelingtoolkitextension_corleonedynamicoptproblem)

*Defined in `CorleoneModelingToolkitExtension`, loaded with `ModelingToolkit`.*

```julia
CorleoneDynamicOptProblem(
    sys,
    inits,
    controls;
    algorithm,
    shooting,
    tspan,
    ensemblealg,
    sensealg,
    problem_kwargs,
    rng,
    kwargs...
)

```

Build a dynamic optimization problem from an uncompiled ModelingToolkit `System`. System `costs` are summed. Definite time integrals introduce quadrature states; timed state/control reads use the shared trajectory expression evaluator. Lowered constraints retain parsed signal dependencies for structural sparse Jacobians. Equations become zero equalities and inequalities become residuals bounded above by zero. State and parameter bounds come from MTK metadata. States marked `tunable = true` receive a free initial value at `tspan[1]`.

Pass controls as `input => timegrid`. A leading `tspan[1]` is accepted for compatibility with interval-start grids; remaining entries are interior switches. `shooting` selects full-state resets strictly inside the time span. With no explicit `tspan`, infer it from integral endpoints, timed reads, and supplied grids. The system is compiled with `split = false` to use flat numerical parameters. Array parameters are expanded into indexed scalar symbols during setup, preserving their defaults, bounds and tunability. Scalar buffers and shared lookups are unchanged. No MTK initialization system is built; initial values must be supplied or have numerical defaults.

`problem_kwargs` are forwarded to `ODEProblem`; remaining keywords configure the numerical `CorleoneDynamicOptProblem` facade (for example `evaluator`).


## CorleoneInverse

### [`plot_beale_pairs`](@id ext_corleoneinversemakieext_plot_beale_pairs)

*Defined in `CorleoneInverseMakieExt`, loaded with `Makie`.*

```julia
plot_beale_pairs(result; pairs=nothing, show_sampling_box=true, columns=2)
```

Plot accepted Beale confidence-region samples pairwise. `pairs` may contain parameter names or indices; by default all pairs are plotted. The sampling limits are shown as dashed red lines, and the estimate as a black star. Requires a Makie backend, such as `CairoMakie`, to be loaded.




```@meta
EditURL = "https://github.com/SciML/Corleone.jl/blob/main/lib/CorleoneInverse/examples/egf_signaling/main.jl"
```


# [EGF signaling across stimulation doses](@id inverse_egf_signaling)

[![Source code](https://img.shields.io/badge/download-julia-brightgreen.svg)](inverse_egf_signaling.jl) ![compat](https://img.shields.io/badge/julia-1.10.0-blue.svg)

Fujita et al. (2010) stimulated PC12 cells with step doses of epidermal growth
factor (EGF) and measured phosphorylated EGFR, Akt, and S6 over one hour
([Sci. Signal. 3, ra56](https://doi.org/10.1126/scisignal.2000810)). This example
fits their mass-action model to the six step doses. All doses share the rate
constants, the total EGFR amount, and one unknown gain per measured quantity.

The measurements, noise levels, and published parameter values come from the
`Fujita_SciSignal2010` problem of the
[PEtab benchmark collection](https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab)
(BSD 3-Clause License). The measurements are rounded to four significant digits.

!!! info "What you will learn"
    How to fit a realistic signaling model with experiment-specific `Constant`
    inputs, shared observation gains, and log-scale parameters, and how to check
    which parameters the data can actually identify.

````julia
using Corleone: SciMLBase
using CorleoneInverse, ComponentArrays, CairoMakie, ForwardDiff, LinearAlgebra
using Optimization, OptimizationLBFGSB, OrdinaryDiffEqRosenbrock
using SymbolicIndexingInterface: SymbolCache
using TransformVariables: asℝ₊, TVScale
````

## Reaction network
EGF binds EGFR (k₁, k₂), and the complex phosphorylates the receptor (k₁₂).
Phosphorylated EGFR binds Akt (k₃, k₄) and phosphorylates it (k₅). Phosphorylated
Akt binds S6 (k₇, k₈) and phosphorylates it (k₉). Dephosphorylation and
degradation are first order (k₆, k₁₀, k₁₁). EGFR is produced and degraded at
the turnover rate. The last parameter is the EGF dose, held constant during a step.

````julia
function egf_signaling!(du, u, p, t)
    EGFR, pEGFR, pEGFR_Akt, Akt, pAkt, S6, pAkt_S6, pS6, EGF_EGFR = u
    k₁, k₂, k₃, k₄, k₅, k₆, k₇, k₈, k₉, k₁₀, k₁₁, k₁₂, turnover, EGF = p
    binding = k₁ * EGF * EGFR - k₂ * EGF_EGFR
    akt_binding = k₃ * pEGFR * Akt - k₄ * pEGFR_Akt
    s6_binding = k₇ * pAkt * S6 - k₈ * pAkt_S6
    du[1] = -binding + turnover * (68190 - EGFR)
    du[2] = -akt_binding + k₅ * pEGFR_Akt - k₆ * pEGFR + k₁₂ * EGF_EGFR
    du[3] = akt_binding - k₅ * pEGFR_Akt
    du[4] = -akt_binding + k₁₀ * pAkt
    du[5] = k₅ * pEGFR_Akt - s6_binding + k₉ * pAkt_S6 - k₁₀ * pAkt
    du[6] = -s6_binding + k₁₁ * pS6
    du[7] = s6_binding - k₉ * pAkt_S6
    du[8] = k₉ * pAkt_S6 - k₁₁ * pS6
    du[9] = binding - k₁₂ * EGF_EGFR
    return nothing
end
states = [:EGFR, :pEGFR, :pEGFR_Akt, :Akt, :pAkt, :S6, :pAkt_S6, :pS6, :EGF_EGFR]
parameters = [:k₁, :k₂, :k₃, :k₄, :k₅, :k₆, :k₇, :k₈, :k₉, :k₁₀, :k₁₁, :k₁₂, :turnover, :EGF]
published_rates = [
    3.691e-3, 2.301e-3, 9.365e-4, 6.097e4, 0.4332, 3.016e-2, 3.273e-6,
    3.985e-4, 5.463e-6, 1.18e-2, 9.448e-4, 2.851e-2, 1.48e-3,
]
published_totals = (EGFR = 3.754e7, Akt = 2.693e-2, S6 = 188.1)
published_gains = (pAkt = 41.38, pEGFR = 5.648e-8, pS6 = 7.852e4)
u0 = zeros(9)
u0[[1, 4, 6]] .= values(published_totals)
problem = ODEProblem(
    ODEFunction(egf_signaling!; sys = SymbolCache(states, parameters, :t)),
    u0, (0.0, 3600.0), [published_rates; 0.0]; abstol = 1.0e-9, reltol = 1.0e-9
);
````

## Measurements
Rows are the sampling times in seconds and columns the EGF doses in ng/mL.
Each quantity has its own noise level per sample.

````julia
times = [0.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1800.0, 3600.0]
doses = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
y_pAkt = [
    0.0 0.0 0.0 0.0 0.0 0.0
    0.03123 0.06221 0.3899 0.7119 0.8715 0.9973
    0.09344 0.4071 0.8231 0.8963 0.9612 0.8819
    0.2369 0.319 0.4971 0.4972 0.3735 0.2737
    0.1497 0.2059 0.2549 0.2397 0.1555 0.1118
    0.0931 0.1471 0.1938 0.1833 0.1192 0.07373
    0.06576 0.1254 0.1294 0.08957 0.06231 0.05344
    0.04577 0.06783 0.06124 0.03705 0.03678 0.03828
]
σ_pAkt = [
    0.01 0.01 0.01 0.01 0.01 0.01
    0.01 0.01 0.1 0.05 0.1 0.05
    0.01 0.03 0.07 0.05 0.025 0.02
    0.01 0.01 0.03 0.02 0.02 0.02
    0.01 0.02 0.03 0.03 0.02 0.02
    0.01 0.02 0.03 0.02 0.02 0.02
    0.01 0.02 0.02 0.02 0.02 0.02
    0.01 0.01 0.01 0.02 0.01 0.01
]
y_pEGFR = [
    0.0 0.0 0.0 0.0 0.0 0.0
    0.004955 0.0249 0.1282 0.4878 0.9095 0.9567
    0.004034 0.02299 0.1318 0.2897 0.3891 0.2689
    0.006367 0.0289 0.1212 0.2407 0.3012 0.3409
    0.01086 0.02794 0.09165 0.1385 0.1032 0.1002
    0.007135 0.03546 0.1165 0.1103 0.1062 0.0978
    0.00371 0.02123 0.05 0.04764 0.0395 0.02537
    0.006769 0.02063 0.01793 0.01783 0.0114 0.008196
]
σ_pEGFR = [
    0.01 0.01 0.01 0.01 0.01 0.01
    0.01 0.01 0.05 0.15 0.3 0.1
    0.01 0.01 0.025 0.12 0.15 0.1
    0.01 0.01 0.065 0.15 0.15 0.2
    0.01 0.01 0.025 0.065 0.05 0.05
    0.01 0.01 0.02 0.03 0.02 0.02
    0.01 0.01 0.01 0.02 0.02 0.01
    0.01 0.01 0.01 0.01 0.01 0.01
]
y_pS6 = [
    0.0 0.0 0.0 0.0 0.0 0.0
    0.001856 0.001965 0.002084 0.005719 0.007329 0.008614
    0.003342 0.002197 0.004796 0.01313 0.01442 0.01306
    0.01263 0.02012 0.04749 0.06241 0.07973 0.07993
    0.07891 0.2216 0.392 0.4115 0.4562 0.4287
    0.2552 0.5233 0.6814 0.7143 0.6529 0.6051
    0.4474 0.8585 1.0 0.9278 0.7519 0.6209
    0.2955 0.6598 0.7511 0.5506 0.3745 0.3208
]
σ_pS6 = [
    0.01 0.01 0.01 0.01 0.01 0.01
    0.01 0.01 0.01 0.01 0.01 0.01
    0.01 0.01 0.01 0.01 0.01 0.01
    0.01 0.01 0.01 0.01 0.01 0.01
    0.02 0.02 0.01 0.01 0.01 0.02
    0.02 0.03 0.025 0.035 0.02 0.03
    0.035 0.1 0.07 0.08 0.04 0.035
    0.035 0.025 0.075 0.08 0.08 0.07
]
````

````
8×6 Matrix{Float64}:
 0.01   0.01   0.01   0.01   0.01  0.01
 0.01   0.01   0.01   0.01   0.01  0.01
 0.01   0.01   0.01   0.01   0.01  0.01
 0.01   0.01   0.01   0.01   0.01  0.01
 0.02   0.02   0.01   0.01   0.01  0.02
 0.02   0.03   0.025  0.035  0.02  0.03
 0.035  0.1    0.07   0.08   0.04  0.035
 0.035  0.025  0.075  0.08   0.08  0.07
````

## Identifiable parameters
The measurements constrain several parameters only in combination. The total
Akt and S6 amounts trade off against the pAkt and pS6 gains, reaction 2 is in
rapid equilibrium so only k₃ / k₄ matters, and pS6 stays far below the S6 pool,
so k₉ only enters through its product with the pS6 gain. Keep the totals of
Akt and S6 and the rates k₄ and k₉ at their published values. Fit the other
eleven rates and the EGFR total on a log₁₀ scale.

````julia
log10_scale = asℝ₊ ∘ TVScale(log(10.0))
fitted = setdiff(1:13, [4, 9])
rates = Tunable(fitted; default = published_rates[fitted], transform = log10_scale) => nothing
fixed_rates = Constant([4, 9]) => nothing
egfr_total = Tunable(
    [1]; kind = Val(:variable), default = [published_totals.EGFR], transform = log10_scale
) => [0.0]
````

````
DynamicVariable{true}([1], nothing, Val{:variable}(), [3.754e7], nothing, asℝ₊ ∘ TVScale(2.302585092994046), nothing) => [0.0]
````

!!! tip "Fixing non-identifiable parameters"
    Keeping parameters `Constant` is the simplest way to remove directions the
    data cannot resolve. Switching them back to `Tunable` is a one-word change.

Each dose is an experiment with its own EGF level, a `Constant` annotation of
the last parameter. The three observation expressions read the current states
and a gain shared by all doses.

````julia
function dose_experiment(j)
    observations = (
        :(gain_pAkt * (pAkt + pAkt_S6)) => (times, y_pAkt[:, j], σ_pAkt[:, j]),
        :(gain_pEGFR * (pEGFR + pEGFR_Akt)) => (times, y_pEGFR[:, j], σ_pEGFR[:, j]),
        :(gain_pS6 * pS6) => (times, y_pS6[:, j], σ_pS6[:, j]),
    )
    return (; annotations = (Constant(14; default = doses[j]) => nothing,), observations)
end
names = (:egf_0_1, :egf_0_3, :egf_1, :egf_3, :egf_10, :egf_30)
experiments = Experiments(
    problem, rates, fixed_rates, egfr_total; controls = [14],
    experiments = NamedTuple{names}(map(dose_experiment, eachindex(doses)))
);
````

The gains are not ODE parameters. They enter only the observations, so they are
declared as named `observation_parameters` of the model.

````julia
gains = map(gain -> Tunable(; default = gain, transform = log10_scale), published_gains)
shooting = ShootingLayer(problem, Rodas5P())
model = CorleoneDynamicOptProblem(
    shooting, experiments; reducer = sum,
    observation_parameters = (
        gain_pAkt = gains.pAkt, gain_pEGFR = gains.pEGFR, gain_pS6 = gains.pS6,
    )
)
````

````
CorleoneDynamicOptProblem with layer ExperimentPrediction. Parameters: 15
Objective: MeasurementObjective
Constraints: 0 (0 outputs)
Shooting equalities: 0
````

The objective is the sum of squared weighted residuals. Add the Gaussian
normalization to compare with the negative log-likelihood reported for the benchmark.

````julia
q, reconstruct = pack(default_vectorizer(), model.ps)
σ = vcat(vec(σ_pAkt), vec(σ_pEGFR), vec(σ_pS6))
function negative_log_likelihood(x)
    return optimization_objective(model, reconstruct(x)) / 2 + sum(log, σ) +
        length(σ) * log(2π) / 2
end
negative_log_likelihood(q)
````

````
-53.053611254901085
````

The singular values of the weighted residual Jacobian measure how strongly the
data constrain each direction in log₁₀ coordinates. With the four parameters
above also fitted, the smallest singular values drop below 10⁻³.

````julia
singular_values = svdvals(ForwardDiff.jacobian(x -> residual(model, reconstruct(x)), q))
round.(singular_values; sigdigits = 3)
````

````
15-element Vector{Float64}:
 474.0
 260.0
 119.0
  86.6
  61.7
  44.0
  36.2
  28.9
  25.4
  11.4
   7.03
   2.22
   0.808
   0.43
   0.15
````

Gains only scale their own quantity. The residual Jacobian pattern therefore
has one column per gain with entries only in that quantity's 48 rows.

````julia
ids = reconstruct(collect(1:length(q)))
gain_columns = [ids.evaluation.gain_pAkt, ids.evaluation.gain_pEGFR, ids.evaluation.gain_pS6]
pattern = residual_jacobian_sparsity(model)
gain_entries = vec(sum(pattern[:, gain_columns]; dims = 1))
gain_entries
````

````
3-element Vector{Int64}:
 48
 48
 48
````

## Fit
Start every coordinate 0.3 decades away from its published value, alternating
the direction, and fit with bounded quasi-Newton steps.

````julia
start = q .+ [isodd(i) ? 0.3 : -0.3 for i in eachindex(q)]
optimization = SciMLBase.remake(OptimizationProblem(model, AutoForwardDiff()); u0 = start)
fit = solve(optimization, LBFGSB(); maxiters = 1000)
(;
    retcode = fit.retcode,
    nll_start = negative_log_likelihood(start),
    nll_published = negative_log_likelihood(q),
    nll_fit = negative_log_likelihood(fit.u),
)
````

````
(retcode = SciMLBase.ReturnCode.Success, nll_start = 261020.0470470771, nll_published = -53.053611254901085, nll_fit = -53.272702132316084)
````

The fit slightly improves on the published likelihood.

````julia
estimate = ParameterEstimate(model, fit.u)
````

````
ParameterEstimate (RSS = 760.7, dof = 129)
  index  value  std. error  95.0% interval
  1  1.0048e10  8.35e12  [0.0, Inf]
  2  0.0036318  0.00154  [0.0015804, 0.0083459]
  3  0.0016876  0.0203  [1.022e-13, 2.7867e7]
  4  3.7015e-6  0.00308  [0.0, Inf]
  5  0.41261  1.14  [0.0018098, 94.068]
  6  0.030456  0.163  [8.7203e-7, 1063.7]
  7  3.3401e-6  4.39e-7  [2.5814e-6, 4.3217e-6]
  8  0.00038317  8.05e-5  [0.00025386, 0.00057834]
  9  0.011657  0.00343  [0.0065519, 0.02074]
  10  0.0009481  0.000121  [0.00073813, 0.0012178]
  11  0.028719  0.146  [1.3561e-6, 608.22]
  12  0.0015312  0.000187  [0.0012045, 0.0019464]
  13  41.319  4.06  [34.074, 50.105]
  14  2.1221e-10  1.76e-7  [0.0, Inf]
  15  76840.0  11800.0  [56876.0, 103810.0]
````

!!! note "Wide confidence intervals are informative"
    Several coordinates, such as the EGFR total and the pEGFR gain, have
    confidence intervals spanning orders of magnitude. Their fitted values can
    differ from the published ones without changing the predictions.

## Fitted responses
The fitted trajectories hold the parameter values each dose used. Re-solve with
them on a fine grid to draw smooth responses next to the data.

````julia
fitted_ps = reconstruct(fit.u)
trajectories, _ = shooting(experiments, fitted_ps.shooting, model.st)
fine = [0.0:0.5:10.0; 15.0:5.0:3600.0]
responses = map(trajectories) do trajectory
    p = [only(trajectory[name]) for name in parameters]
    solve(remake(problem; u0 = first(trajectory.u), p), Rodas5P(); saveat = fine)
end
fitted_gains = estimate.x[gain_columns]
signals = (
    ("pAkt", s -> fitted_gains[1] .* (s[:pAkt] .+ s[:pAkt_S6]), y_pAkt, σ_pAkt),
    ("pEGFR", s -> fitted_gains[2] .* (s[:pEGFR] .+ s[:pEGFR_Akt]), y_pEGFR, σ_pEGFR),
    ("pS6", s -> fitted_gains[3] .* s[:pS6], y_pS6, σ_pS6),
)
figure = Figure(; size = (900, 360))
for (column, (label, observe, y, noise)) in enumerate(signals)
    axis = CairoMakie.Axis(
        figure[1, column]; xlabel = "Time (s)", ylabel = label, title = label,
        xscale = Makie.pseudolog10, xticks = [0, 10, 100, 1000]
    )
    for (j, response) in enumerate(responses)
        color = Makie.wong_colors()[j]
        lines!(axis, response.t, observe(response); color, label = "$(doses[j]) ng/mL")
        errorbars!(axis, times, y[:, j], noise[:, j]; color, whiskerwidth = 4)
        scatter!(axis, times, y[:, j]; color, markersize = 6)
    end
end
Legend(figure[2, 1:3], content(figure[1, 1]); orientation = :horizontal, framevisible = false)
figure
````

![Trajectory plot for EGF signaling across stimulation doses](inverse_egf_signaling-figure-1.png)

## Appendix
```@raw html
<details><summary>This example was built using these direct dependencies,</summary>
```

````julia
        using Pkg
        Pkg.status()
````

````
Status `~/_work/Corleone.jl/Corleone.jl/docs/examples/Project.toml`
⌅ [336ed68f] CSV v0.10.17
  [13f3f980] CairoMakie v0.15.17
  [b0b7db55] ComponentArrays v0.15.60
  [2751e0db] Corleone v2.8.1 `../..`
  [f6133253] CorleoneInverse v0.1.6 `../../lib/CorleoneInverse`
  [6590a4b1] CorleoneOED v2.4.0 `../../lib/CorleoneOED`
  [a93c6f00] DataFrames v1.8.3
  [311a05b2] DemoCards v0.5.5
  [31c24e10] Distributions v0.25.137
  [f6369f11] ForwardDiff v1.5.1
⌃ [b6b21f68] Ipopt v1.17.0
  [93acb638] LikelihoodProfiler v1.6.2
  [98b081ad] Literate v2.21.1
  [b2108857] Lux v1.33.0
  [bb33d45b] LuxCore v1.5.5
  [961ee093] ModelingToolkit v11.50.3
  [8913a72c] NonlinearSolve v4.34.2
  [7f7a1694] Optimization v5.9.4
  [22f7324a] OptimizationLBFGSB v1.6.3
  [fd9f6733] OptimizationMOI v1.6.5
  [36348300] OptimizationOptimJL v0.4.28
  [6ad6398a] OrdinaryDiffEqBDF v2.8.5
  [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.2
  [43230ef6] OrdinaryDiffEqRosenbrock v2.9.8
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
  [0bca4576] SciMLBase v3.67.4
  [860ef19b] StableRNGs v1.1.0
  [2efcf032] SymbolicIndexingInterface v0.3.63
  [84d833dd] TransformVariables v0.8.30
  [ddb6d928] YAML v0.4.18
  [2a0f44e3] Base64 v1.11.0
  [ade2ca70] Dates v1.11.0
  [b77e0a4c] InteractiveUtils v1.11.0
  [37e2e46d] LinearAlgebra v1.13.0
  [44cfe95a] Pkg v1.13.0
  [9a3f8284] Random v1.11.0
  [ea8e919c] SHA v1.0.0
  [fa267f1f] TOML v1.0.3
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated`

````

```@raw html
</details>
```
```@raw html
<details><summary>and using this machine and Julia version.</summary>
```

````julia
        using InteractiveUtils
        InteractiveUtils.versioninfo()
````

````
Julia Version 1.13.6
Commit e9123f2d814 (2026-12-28 16:20 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 128 × AMD EPYC 9354 32-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver4)
  GC: Built with stock GC
Threads: 1 default, 1 interactive, 1 GC (on 4 virtual cores)
Environment:
  JULIA_CPU_TARGET = x86-64-v3
  JULIA_CPU_THREADS = 4
  JULIA_NUM_PRECOMPILE_TASKS = 4
  JULIA_PKG_SERVER = http://pkg-cache.pkg-cache.svc.cluster.local

````

```@raw html
</details>
```
```@raw html
<details><summary>A more complete overview of all dependencies and their versions is also provided.</summary>
```

````julia
        using Pkg
        Pkg.status(; mode = PKGMODE_MANIFEST)
````

````
Status `~/_work/Corleone.jl/Corleone.jl/docs/examples/Manifest.toml`
  [47edcb42] ADTypes v1.25.2
  [14f7f29c] AMD v0.5.4
  [a4c015fc] ANSIColoredPrinters v0.0.1
  [621f4979] AbstractFFTs v1.5.0
  [6e696c72] AbstractPlutoDingetjes v1.4.1
  [1520ce14] AbstractTrees v0.4.5
  [7d9f7c33] Accessors v0.1.46
  [79e6a3ab] Adapt v4.8.1
  [4f381ef7] AdaptiveArrayPools v0.3.12
  [35492f91] AdaptivePredicates v1.2.0
  [66dad0bd] AliasTables v1.1.3
  [27a7e980] Animations v0.4.2
  [dce04be8] ArgCheck v2.5.0
  [ec485272] ArnoldiMethod v0.4.0
  [4fba245c] ArrayInterface v7.31.0
  [4c555306] ArrayLayouts v1.16.2
  [a9b6321e] Atomix v1.7.0
  [67c07d97] Automa v1.2.0
  [13072b0f] AxisAlgorithms v1.1.0
  [39de3d68] AxisArrays v0.4.8
  [ab4f0b2a] BFloat16s v0.6.6
  [aae01518] BandedMatrices v1.15.0
  [198e06fe] BangBang v0.4.9
  [18cc8868] BaseDirs v1.4.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.2.0
  [caf10ac8] BipartiteGraphs v0.1.17
  [d1d4a3ce] BitFlags v0.1.12
  [8e7c35d0] BlockArrays v1.11.0
  [70df07ce] BracketingNonlinearSolve v1.17.1
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
  [96374032] CRlibm v1.2.0
⌅ [336ed68f] CSV v0.10.17
  [159f3aea] Cairo v1.1.1
  [13f3f980] CairoMakie v0.15.17
  [d360d2e6] ChainRulesCore v1.27.1
  [ae650224] ChunkSplitters v3.2.0
  [523fee87] CodecBzip2 v0.8.5
  [944b1d66] CodecZlib v0.7.9
  [6b39b394] CodecZstd v0.8.7
  [a2cac450] ColorBrewer v0.4.2
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.6
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.5
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.15
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.3.0
  [34da2185] Compat v4.18.1
  [9db33cc3] CompilerCaching v0.6.1
  [b0b7db55] ComponentArrays v0.15.60
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
  [95dc2771] ComputePipeline v0.1.9
  [2569d6c7] ConcreteStructs v0.2.13
  [f0e56b4a] ConcurrentUtilities v2.8.0
  [88cd18e8] ConsoleProgressMonitor v0.1.2
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [b7a15901] CoreMath v0.1.0
  [2751e0db] Corleone v2.8.1 `../..`
  [f6133253] CorleoneInverse v0.1.6 `../../lib/CorleoneInverse`
  [6590a4b1] CorleoneOED v2.4.0 `../../lib/CorleoneOED`
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [927a84f5] DelaunayTriangulation v1.7.0
  [8bb1440f] DelimitedFiles v1.9.1
  [311a05b2] DemoCards v0.5.5
⌅ [b429d917] DensityInterface v0.4.0
  [2b5f629d] DiffEqBase v7.23.8
  [459566f4] DiffEqCallbacks v4.20.7
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.1
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [8d63f2c5] DispatchDoctor v0.4.32
  [31c24e10] Distributions v0.25.137
⌅ [ffbed154] DocStringExtensions v0.9.5
  [e30172f5] Documenter v1.20.0
  [5b8099bc] DomainSets v0.8.3
  [7c1d4256] DynamicPolynomials v0.7.1
  [4e289a0a] EnumX v1.0.7
  [f151be2c] EnzymeCore v0.8.31
  [429591f6] ExactPredicates v2.3.0
  [460bff9d] ExceptionUnwrapping v0.1.12
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [b86e33f2] FFTA v0.3.3
  [7034ab61] FastBroadcast v2.0.1
  [9aa1b823] FastClosures v0.3.2
  [9ea80cae] FastInterpolations v0.4.20
  [a4df4552] FastPower v1.5.3
  [5789e2e9] FileIO v1.20.0
  [8fc22ac5] FilePaths v0.9.0
  [48062228] FilePathsBase v0.9.25
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.5
  [6a86dc24] FiniteDiff v2.33.1
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.1
  [b38be410] FreeType v4.1.1
  [663a7486] FreeTypeAbstraction v0.10.8
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.2
  [d9f16b24] Functors v0.5.5
  [46192b85] GPUArraysCore v0.2.2
  [61eb1bfa] GPUCompiler v2.33.3
  [096a3bc2] GPUToolbox v3.12.0
  [a0844989] Gamma v1.2.2
  [5c1252a2] GeometryBasics v0.5.13
  [d7ba0133] Git v1.6.0
  [a2bd30eb] Graphics v1.1.3
  [86223c79] Graphs v1.15.0
  [3955a311] GridLayoutBase v0.11.3
⌅ [cd3eb016] HTTP v1.11.1
  [076d061b] HashArrayMappedTries v0.2.0
  [5880b2e8] HelpPlots v1.1.1
  [34004b35] HypergeometricFunctions v0.3.31
  [b5f81e59] IOCapture v1.0.0
  [615f187c] IfElse v0.1.1
  [2803e5a7] ImageAxes v0.6.12
  [c817782e] ImageBase v0.1.7
  [a09fc81d] ImageCore v0.10.5
  [82e4d734] ImageIO v0.6.10
  [bc367c6b] ImageMetadata v0.9.10
  [3263718b] ImplicitDiscreteSolve v2.3.1
  [9b13fd28] IndirectArrays v1.0.0
  [d25df0c9] Inflate v0.1.5
  [22cec73e] InitialValues v0.3.1
⌅ [842dd82b] InlineStrings v1.4.6
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
  [d1acc4aa] IntervalArithmetic v1.0.16
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
⌃ [b6b21f68] Ipopt v1.17.0
  [92d709cd] IrrationalConstants v0.2.7
  [f1662d9f] Isoband v0.1.1
  [c8e1da08] IterTools v1.11.0
  [82899510] IteratorInterfaceExtensions v1.0.0
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [b835a17e] JpegTurbo v0.1.6
  [3913dba9] JuliaIR v0.4.1
  [ccbc3e58] JumpProcesses v10.3.0
  [63c18a36] KernelAbstractions v0.10.11
  [5ab0869b] KernelDensity v0.6.13
  [4ee993da] KernelInterface v0.5.0
  [ba0b0d4f] Krylov v0.10.14
  [5be7bae1] LBFGSB v0.4.1
  [2faa5264] LHLFactorization v2.6.2
  [929cbde3] LLVM v10.15.0
  [11f193de] LMDB v3.0.2
  [b964fa9f] LaTeXStrings v1.4.1
  [0e77f7df] LazilyInitializedFields v1.3.0
  [21706172] LazyJLLWrappers v1.2.8
  [8cdb02fc] LazyModules v0.3.1
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
  [93acb638] LikelihoodProfiler v1.6.2
  [87fe0de2] LineSearch v0.1.26
  [d3d80556] LineSearches v7.8.2
  [7ed4a6bd] LinearSolve v5.26.20
  [98b081ad] Literate v2.21.1
  [2ab3a3ac] LogExpFunctions v1.0.6
  [e6f89c97] LoggingExtras v1.3.0
  [b2108857] Lux v1.33.0
  [bb33d45b] LuxCore v1.5.5
  [82251201] LuxLib v1.16.0
  [7e8f7934] MLDataDevices v1.18.2
  [1914dd2f] MacroTools v0.5.17
  [ee78f7c6] Makie v0.24.17
  [dbb5928d] MappedArrays v0.4.3
  [d0879d2d] MarkdownAST v0.1.3
  [a3da1e36] MatchMaker v1.3.6
⌃ [b8f27783] MathOptInterface v1.55.0
  [0a4f8689] MathTeXEngine v0.6.9
  [bb5d69b7] MaybeInplace v0.1.11
  [739be429] MbedTLS v1.2.0
  [e1d29d7a] Missings v1.2.1
  [961ee093] ModelingToolkit v11.50.3
  [7771a370] ModelingToolkitBase v1.86.12
  [6bb917b9] ModelingToolkitTearing v1.20.11
  [e94cdb99] MosaicViews v0.3.4
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.10
  [102ac46a] MultivariatePolynomials v0.6.7
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [d41bc354] NLSolversBase v8.0.1
  [872c559c] NNlib v0.9.62
  [77ba4419] NaNMath v1.2.0
  [f09324ee] Netpbm v1.1.1
  [8913a72c] NonlinearSolve v4.34.2
  [be0214bd] NonlinearSolveBase v2.61.0
  [5959db7a] NonlinearSolveFirstOrder v2.11.5
  [9a2c21bd] NonlinearSolveQuasiNewton v1.17.3
  [26075421] NonlinearSolveSpectralMethods v1.9.1
  [510215fc] Observables v0.5.7
  [6fe1bfb0] OffsetArrays v1.18.0
  [67456a42] OhMyThreads v0.8.10
  [52e1d378] OpenEXR v0.3.3
  [4d8831e6] OpenSSL v1.12.0
  [429524aa] Optim v2.3.2
  [3bd65402] Optimisers v0.4.14
  [7f7a1694] Optimization v5.9.4
  [bca83a33] OptimizationBase v5.12.1
  [22f7324a] OptimizationLBFGSB v1.6.3
  [fd9f6733] OptimizationMOI v1.6.5
  [36348300] OptimizationOptimJL v0.4.28
  [42dfb2eb] OptimizationOptimisers v0.3.30
  [bac558e1] OrderedCollections v2.0.3
  [6ad6398a] OrdinaryDiffEqBDF v2.8.5
  [bbf590c4] OrdinaryDiffEqCore v4.23.5
  [4302a76b] OrdinaryDiffEqDifferentiation v3.16.5
  [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.13.2
  [43230ef6] OrdinaryDiffEqRosenbrock v2.9.8
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.3
  [2d112036] OrdinaryDiffEqSDIRK v2.11.4
  [b1df2697] OrdinaryDiffEqTsit5 v2.2.1
  [90014a1f] PDMats v0.11.41
  [f57f5aa1] PNGFiles v0.4.5
  [19eb6ba3] Packing v0.5.1
  [5432bcbf] PaddedViews v0.5.12
⌅ [69de0a69] Parsers v2.8.11
  [eebad327] PkgVersion v0.3.4
⌅ [995b91a9] PlotUtils v1.5.2
  [e409e4f3] PoissonRandom v0.4.17
  [647866c9] PolygonOps v0.1.2
  [2dfb63ee] PooledArrays v1.4.3
  [85a6dd25] PositiveFactorizations v0.2.4
  [d236fae5] PreallocationTools v1.8.2
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [33c8b6b6] ProgressLogging v0.1.6
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.8.1
  [4b34888f] QOI v1.0.3
  [1fd47b50] QuadGK v2.11.4
  [74087812] Random123 v1.7.1
  [e6cf234a] RandomNumbers v1.6.0
  [b3c3ace0] RangeArrays v0.3.2
  [c84ed2f1] Ratios v0.4.5
  [a3311ec8] ReactantCore v0.1.29
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [731186ca] RecursiveArrayTools v4.8.3
  [189a3867] Reexport v1.2.2
  [2792f1a3] RegistryInstances v0.1.0
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [9fe22ead] RespecializeParams v1.3.1
  [79098fc4] Rmath v0.9.0
  [f2b01f46] Roots v3.0.19
  [5eaf0fd0] RoundingEmulator v0.2.2
  [7e49a35a] RuntimeGeneratedFunctions v0.5.29
  [9dfe8606] SCCNonlinearSolve v1.17.4
  [fdea26ae] SIMD v3.10.1
  [71d1d633] SPIRVIntrinsics v1.7.0
  [0bca4576] SciMLBase v3.67.4
  [19f34311] SciMLJacobianOperators v0.1.21
  [a6db7da4] SciMLLogging v2.1.2
  [c0aeaf25] SciMLOperators v1.32.4
  [431bcebd] SciMLPublic v1.3.2
  [53ae85a6] SciMLStructures v1.10.7
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [65257c39] ShaderAbstractions v0.5.2
  [73760f76] SignedDistanceFields v0.4.1
  [777ac1f9] SimpleBufferStream v1.2.0
  [67d14529] SimpleImageMetadata v0.1.0
  [727e6d20] SimpleNonlinearSolve v2.15.6
  [699a6c99] SimpleTraits v0.9.6
  [ce78b400] SimpleUnPack v1.1.0
  [45858cf5] Sixel v0.1.7
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.2.2
  [9f842d2f] SparseConnectivityTracer v1.2.6
  [0a514795] SparseMatrixColorings v0.4.32
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.3.1
  [860ef19b] StableRNGs v1.1.0
  [91464d47] StableTasks v0.1.7
  [cae243ae] StackViews v0.1.2
  [0c0c59c1] StarAlgebras v0.4.7
  [64909d44] StateSelection v1.11.2
  [aedffcd0] Static v1.4.12
  [0d7ed370] StaticArrayInterface v1.10.0
  [90137ffa] StaticArrays v1.9.28
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.5
  [fd094767] Suppressor v0.2.8
  [2efcf032] SymbolicIndexingInterface v0.3.63
  [19f23fe9] SymbolicLimits v1.3.8
  [d1185830] SymbolicUtils v4.61.7
  [0c5d862f] Symbolics v7.56.18
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.2
  [5d786b92] TerminalLoggers v0.1.8
  [100744f9] ThreadTeams v2.0.1
  [731e570b] TiffImages v0.11.10
  [a759f4b9] TimerOutputs v1.2.3
  [e689c965] Tracy v0.1.6
  [3bb67fe8] TranscodingStreams v0.11.3
  [84d833dd] TransformVariables v0.8.30
  [981d1d27] TriplotBase v0.1.0
  [781d530d] TruncatedStacktraces v1.4.0
  [5c2747f8] URIs v1.8.1
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [1986cc42] Unitful v1.30.1
  [013be700] UnsafeAtomics v0.4.0
  [d30d5f5c] WeakCacheSets v0.1.1
⌅ [ea10d353] WeakRefStrings v1.4.3
  [e3aaa7dc] WebP v0.1.3
  [d49dbf32] WeightInitializers v1.3.8
  [efce3f68] WoodburyMatrices v1.1.0
  [76eceee3] WorkerUtilities v1.6.1
  [ddb6d928] YAML v0.4.18
  [ae81ac8f] ASL_jll v0.1.5+0
  [6e34b625] Bzip2_jll v1.0.11
  [4e9b3aee] CRlibm_jll v1.0.3+0
  [83423d85] Cairo_jll v1.18.8+1
  [a38c48d9] CoreMath_jll v0.1.0+0
⌅ [5ae413db] EarCut_jll v2.2.4+0
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
  [a3f928ae] Fontconfig_jll v2.19.0+0
⌅ [d7e528f0] FreeType2_jll v2.14.3+1
  [559328eb] FriBidi_jll v1.0.19+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [59f7168a] Giflib_jll v6.1.3+0
  [020c3dae] Git_LFS_jll v3.8.1+0
  [f8c6e375] Git_jll v2.56.0+0
  [7746bdde] Glib_jll v2.90.3+0
  [3b182d85] Graphite2_jll v1.3.16+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [e33a78d0] Hwloc_jll v2.16.0+0
  [905a6f67] Imath_jll v3.2.2+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
⌅ [9cc047cb] Ipopt_jll v300.1400.2000+1
  [aacddb02] JpegTurbo_jll v3.2.2
  [c1c5ebd0] LAME_jll v4.1.0
  [88015f11] LERC_jll v4.3.1
  [dad2f222] LLVMExtra_jll v0.0.62+0
  [a5c41ef1] LLVMGPU_jll v1.6.3+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [6206cf0b] LMDB_jll v1.0.4+0
  [81d17ec3] L_BFGS_B_jll v3.0.1+0
  [ad6e5548] LibTracyClient_jll v0.13.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.2+0
  [94ce4f54] Libiconv_jll v1.18.2
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [d00139f3] METIS_jll v5.1.4+1
  [856f044c] MKL_jll v2025.2.0+0
  [d7ed1dd3] MUMPS_seq_jll v500.900.200+1
  [c8ffd9c3] MbedTLS_jll v2.28.1010+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [656ef2d0] OpenBLAS32_jll v0.3.34+2
  [6cdc7f73] OpenBLASConsistentFPCSR_jll v0.3.34+0
  [18a262bb] OpenEXR_jll v3.5.5+0
⌅ [95196869] OpenJPH_jll v0.32.0+0
  [9bd350c2] OpenSSH_jll v10.7.1+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
  [36c8627f] Pango_jll v1.58.3+0
  [30392449] Pixman_jll v0.46.4+0
  [f50d1b31] Rmath_jll v0.5.2+0
  [63e82ce6] SLEEF_jll v3.9.0+2
  [4376b9bf] SPIRV_LLVM_Backend_jll v23.1.4+8
⌅ [6ac6d60f] SPIRV_Tools_jll v2025.4.0+0
  [319450e9] SPRAL_jll v2025.9.18+1
  [02c8fc9c] XML2_jll v2.15.7
  [ffd25f8a] XZ_jll v5.8.5+0
  [4f6342f7] Xorg_libX11_jll v1.8.14+1
  [0c0b7dd1] Xorg_libXau_jll v1.0.13+0
  [a3789734] Xorg_libXdmcp_jll v1.1.6+0
  [1082639a] Xorg_libXext_jll v1.3.8+0
  [d091e8ba] Xorg_libXfixes_jll v6.0.2+0
  [ea2f1a96] Xorg_libXrender_jll v0.9.13+0
  [a65dc6b1] Xorg_libpciaccess_jll v0.19.1+0
  [c7cfdc94] Xorg_libxcb_jll v1.17.1+0
  [c5fb5394] Xorg_xtrans_jll v1.6.0+0
  [9a68df92] isoband_jll v0.2.4+0
  [a4ae2306] libaom_jll v3.15.3+0
  [0ac62f75] libass_jll v0.17.5+0
  [46979653] libdeflate_jll v1.27.0+0
  [8e53e030] libdrm_jll v2.4.134+0
  [f638f0a6] libfdk_aac_jll v3.0.0+0
  [b53b4c65] libpng_jll v1.6.59+1
  [075b6546] libsixel_jll v1.80.702+0
  [9a156e7d] libva_jll v2.24.1+0
  [f27f6e37] libvorbis_jll v1.3.8+0
  [c5f90fcd] libwebp_jll v1.6.1+0
  [3205ef68] mpg123_jll v1.34.0
  [1317d2d5] oneTBB_jll v2023.1.0+0
  [54f56a70] pocl_standalone_jll v7.2.3+10
  [8b5cbfcf] tree_sitter_gcn_jll v0.1.0+0
  [44208993] tree_sitter_llvm_jll v1.1.0+0
  [71e3f6e6] tree_sitter_ptx_jll v0.1.0+0
  [f0e86581] tree_sitter_spirv_jll v0.1.0+0
  [1270edf5] x264_jll v10165.0.0+0
  [dfaa095f] x265_jll v4.2.0+0
  [0dad84c5] ArgTools v1.1.2
  [56f22d72] Artifacts v1.11.0
  [2a0f44e3] Base64 v1.11.0
  [8bf52ea8] CRC32c v1.11.0
  [ade2ca70] Dates v1.11.0
  [8ba89e20] Distributed v1.11.0
  [f43a241f] Downloads v1.7.1
  [7b1f6079] FileWatching v1.11.0
  [9fa8497b] Future v1.11.0
  [b77e0a4c] InteractiveUtils v1.11.0
  [ac6e5ff7] JuliaSyntaxHighlighting v1.12.0
  [4af54fe1] LazyArtifacts v1.11.0
  [b27032c2] LibCURL v1.0.0
  [76f85450] LibGit2 v1.11.0
  [8f399da3] Libdl v1.11.0
  [37e2e46d] LinearAlgebra v1.13.0
  [56ddb016] Logging v1.11.0
  [d6f4376e] Markdown v1.11.0
  [a63ad114] Mmap v1.11.0
  [ca575930] NetworkOptions v1.3.0
  [44cfe95a] Pkg v1.13.0
  [de0858da] Printf v1.11.0
  [3fa0cd96] REPL v1.11.0
  [9a3f8284] Random v1.11.0
  [ea8e919c] SHA v1.0.0
  [9e88b42a] Serialization v1.11.0
  [1a1011a3] SharedArrays v1.11.0
  [6462fe0b] Sockets v1.11.0
  [2f01184e] SparseArrays v1.13.0
  [f489334b] StyledStrings v1.11.0
  [4607b0f0] SuiteSparse
  [fa267f1f] TOML v1.0.3
  [a4e569a6] Tar v1.10.0
  [8dfed614] Test v1.11.0
  [cf7118a7] UUIDs v1.11.0
  [4ec0a83e] Unicode v1.11.0
  [e66e0078] CompilerSupportLibraries_jll v1.5.5+2
  [deac9b47] LibCURL_jll v8.24.0+0
  [e37daf67] LibGit2_jll v1.9.8+0
  [29816b5a] LibSSH2_jll v1.11.104+0
  [14a3606d] MozillaCACerts_jll v2026.12.3
  [4536629a] OpenBLAS_jll v0.3.30+1
  [05823500] OpenLibm_jll v0.8.7+0
  [458c3c95] OpenSSL_jll v3.5.1001+0
  [efcefdf7] PCRE2_jll v10.50.0
  [bea87d4a] SuiteSparse_jll v7.10.1+0
  [83775a58] Zlib_jll v1.4.0+0
  [3161d3a3] Zstd_jll v1.6.0+1
  [8e850b90] libblastrampoline_jll v5.15.0+0
  [8e850ede] nghttp2_jll v1.72.0+0
  [3f19e933] p7zip_jll v17.8.5+0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated -m`

````

```@raw html
</details>
```


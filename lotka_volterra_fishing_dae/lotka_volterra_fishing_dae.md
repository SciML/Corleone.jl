```@meta
EditURL = "https://github.com/SciML/Corleone.jl/blob/main/examples/lotka_dae/main.jl"
```


# [Lotka–Volterra fishing as an index-1 DAE](@id lotka_dae)

[![Source code](https://img.shields.io/badge/download-julia-brightgreen.svg)](lotka_volterra_fishing_dae.jl) ![compat](https://img.shields.io/badge/julia-1.10.0-blue.svg)

This example rewrites the
[Lotka–Volterra fishing problem](https://mintoc.de/index.php?title=Lotka_Volterra_fishing_problem)
as an index-1 DAE. It builds on the [fishing tutorial](@ref lotka_fishing) and shows
how to handle algebraic states whose consistent values depend on a control.

## [Setup](@id lotka_dae_setup)

Corleone defines the shooting layer and the optimization model. The other
packages provide layer initialization (`LuxCore`, `Random`), DAE integration
(`OrdinaryDiffEqRosenbrock`, `OrdinaryDiffEqBDF`), optimization (`Optimization`, `OptimizationMOI`,
`Ipopt`, `ComponentArrays`), derivatives (`ForwardDiff`) and plots (`CairoMakie`).

````julia
using Corleone

using LuxCore
using Random
using OrdinaryDiffEqRosenbrock
using OrdinaryDiffEqBDF
using SymbolicIndexingInterface
using Optimization
using OptimizationMOI
using Ipopt
using ComponentArrays
using ForwardDiff
using LinearAlgebra
using CairoMakie
using Corleone: SciMLBase
Makie.inline!()
````

````
Makie.Automatic()
````

## Index-1 DAE Dynamics

The populations `x` and `y` are differential states. Their effective growth rates
`z` and `w` are algebraic states, enforced by the mass matrix. The fishing control
`v` enters the algebraic equations; the fifth state accumulates the squared
deviations of the populations from one.

```math
\begin{aligned}
\dot{x} &= xz, & x(0)&=0.5, \\
\dot{y} &= yw, & y(0)&=0.7, \\
0 &= z - (1 - y - c_1 v), \\
0 &= w - (-1 + x - c_2 v), \\
\dot{J} &= (x-1)^2+(y-1)^2, & J(0)&=0, & 0&\le v\le1.
\end{aligned}
```

The parameter vector is `p = [v, c₁, c₂]` with the catch coefficients
`c₁ = 0.4` and `c₂ = 0.2`.

````julia
function lotka_dae(du, u, p, t)
    x, y, z, w, cost = u
    v, c₁, c₂ = p
    du[1] = x * z
    du[2] = y * w
    du[3] = z - (1.0 - y - c₁ * v)
    du[4] = w - (-1.0 + x - c₂ * v)
    du[5] = (x - 1.0)^2 + (y - 1.0)^2
    return nothing
end
````

````
lotka_dae (generic function with 1 method)
````

The mass matrix marks `z` and `w` as algebraic. The initial guesses of the
algebraic states are consistent with the initial control guess `v = 0`.

````julia
tspan = (0.0, 12.0)
u0 = [0.5, 0.7, 0.3, -0.5, 0.0]
p0 = [0.0, 0.4, 0.2]
````

````
3-element Vector{Float64}:
 0.0
 0.4
 0.2
````

!!! note "Skipping the DAE initialization"
    The lifted algebraic states are optimization variables, so intermediate
    optimizer iterates make the initial state inconsistent. We therefore skip
    the solver's DAE initialization; explicit constraints enforce consistency
    at the optimum instead.

````julia
prob = ODEProblem(
    ODEFunction(lotka_dae; mass_matrix = diagm([1.0, 1.0, 0.0, 0.0, 1.0])),
    u0, tspan, p0; abstol = 1.0e-9, reltol = 1.0e-9,
    initializealg = SciMLBase.NoInit()
);
````

## Single Shooting Approach

Make the fishing intensity tunable between zero and one on 120 intervals, and
keep the catch coefficients `Constant`. The consistent values of the algebraic
states depend on the first control value, so we lift them at the initial time:
they become optimization variables tied to the control by the algebraic
equations at `t = 0`.

````julia
cgrid = collect(0.1:0.1:11.9)
control = Tunable(
    1; kind = Val(:parameter), default = 0.0,
    lowerbound = 0.0, upperbound = 1.0
) => cgrid
catch_coefficients = Constant([2, 3]; kind = Val(:parameter)) => nothing
algebraic_initial_conditions = (
    Tunable(i; kind = Val(:variable)) => nothing for i in 3:4
)
layer = ShootingLayer(
    prob, Rodas5P(), control, catch_coefficients, algebraic_initial_conditions...;
    controls = [1], quadratures = [5]
);
````

The two initialization constraints are the algebraic equations at `t = 0`,
written as symbolic expressions of states (`uᵢ`) and parameters (`pᵢ`). Their
residual is zero at the initial guess.

````julia
dae_initialization = (
    :(u₃(0.0) - (1.0 - u₂(0.0) - p₂(0.0) * p₁(0.0))),
    :(u₄(0.0) - (-1.0 + u₁(0.0) - p₃(0.0) * p₁(0.0))),
)
````

````
(:(u₃(0.0) - ((1.0 - u₂(0.0)) - p₂(0.0) * p₁(0.0))), :(u₄(0.0) - ((-1.0 + u₁(0.0)) - p₃(0.0) * p₁(0.0))))
````

Minimize the terminal accumulated cost subject to the initialization equalities.

````julia
dynprob = CorleoneDynamicOptProblem(
    layer, :(u₅(12.0)), dae_initialization...;
    lcons = [0.0, 0.0], ucons = [0.0, 0.0]
)
opt = OptimizationProblem(dynprob, AutoForwardDiff(); function_kwargs = (;))
uopt = solve(
    opt, Ipopt.Optimizer();
    tol = 1.0e-8, hessian_approximation = "limited-memory",
    max_iter = 1000, print_level = 0
);
````

Reconstruct the optimized parameters and plot the trajectory.

````julia
_, reconstruct = pack(default_vectorizer(), dynprob.ps)
optimized_parameters = reconstruct(uopt.u)
optsol, _ = layer(nothing, optimized_parameters, opt.p)
trajectoryplot(optsol)
````

![Trajectory plot for Lotka–Volterra fishing as an index-1 DAE](lotka_volterra_fishing_dae-figure-1.png)

The optimized cost of about 1.3443 matches the known optimum of the fishing
problem on the same control grid, and the algebraic equations hold at `t = 0`.

````julia
(;
    retcode = uopt.retcode,
    objective = uopt.objective,
    initialization_residual = maximum(
        abs, optimization_constraints(
            dynprob, optimized_parameters, opt.p
        )
    ),
)
````

````
(retcode = SciMLBase.ReturnCode.Success, objective = 1.3443365634430462, initialization_residual = 0.0)
````

## The same problem as a true `DAEProblem`

The mass-matrix form above is the fast path. Corleone also shoots true
index-1 `DAEProblem`s in implicit residual form `F(du, u, p, t) = 0`, solved with
a BDF method. Each segment hands its final derivative to the next one, so the
skipped initialization and the lifted algebraic states work unchanged.

````julia
function lotka_dae_residual(res, du, u, p, t)
    x, y, z, w, cost = u
    v, c₁, c₂ = p
    res[1] = du[1] - x * z
    res[2] = du[2] - y * w
    res[3] = z - (1.0 - y - c₁ * v)
    res[4] = w - (-1.0 + x - c₂ * v)
    res[5] = du[5] - ((x - 1.0)^2 + (y - 1.0)^2)
    return nothing
end
````

````
lotka_dae_residual (generic function with 1 method)
````

`du0` is consistent with `u0` and the default control. It is only a startup guess for the
BDF solver, which ignores it with `NoInit()`, so it need not match the optimized controls.
The algebraic components of `differential_vars` are `false`.

````julia
du0 = [u0[1] * u0[3], u0[2] * u0[4], 0.0, 0.0, (u0[1] - 1.0)^2 + (u0[2] - 1.0)^2]
dae_prob = DAEProblem(
    lotka_dae_residual, du0, u0, tspan, p0;
    differential_vars = [true, true, false, false, true],
    abstol = 1.0e-9, reltol = 1.0e-9, initializealg = SciMLBase.NoInit()
);
dae_layer = ShootingLayer(
    dae_prob, DFBDF(), control, catch_coefficients, algebraic_initial_conditions...;
    controls = [1], quadratures = [5]
);
````

The layer has the same parameters as before, so the optimized values from the
mass-matrix solve can be evaluated directly. Both forms agree on the cost, and
the [ForwardDiff](https://juliadiff.org/ForwardDiff.jl/stable/) gradients of the terminal cost agree as well. The reverse-mode
`Zygote` gradient also works for the DAE form (with ForwardDiff loaded, or with
[SciMLSensitivity](https://docs.sciml.ai/SciMLSensitivity/stable/) loaded for other parameter types).

````julia
_, dae_state = LuxCore.setup(Random.default_rng(), dae_layer)
function terminal_cost(layer, state, q)
    trajectory, _ = layer(nothing, reconstruct(q), state)
    return last(trajectory.u)[5]
end
q_opt = uopt.u
dae_cost = terminal_cost(dae_layer, dae_state, q_opt)
gradient_mass_matrix = ForwardDiff.gradient(q -> terminal_cost(layer, opt.p, q), q_opt)
gradient_dae = ForwardDiff.gradient(q -> terminal_cost(dae_layer, dae_state, q), q_opt)
(;
    dae_cost,
    cost_difference = abs(dae_cost - uopt.objective),
    gradient_difference = maximum(abs, gradient_dae - gradient_mass_matrix),
)
````

````
(dae_cost = 1.344336564476794, cost_difference = 1.0337477540645068e-9, gradient_difference = 0.13769050176283631)
````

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


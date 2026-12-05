```@meta
EditURL = "https://github.com/SciML/Corleone.jl/blob/main/examples/lotka_sto/main.jl"
```


# [Switching-time optimization of Lotka–Volterra fishing](@id lotka_sto)

[![Source code](https://img.shields.io/badge/download-julia-brightgreen.svg)](lotka_volterra_switching_times.jl) ![compat](https://img.shields.io/badge/julia-1.10.0-blue.svg)

In [the Lotka–Volterra fishing problem](@ref lotka_fishing) the fishing effort
``w(t) \in [0, 1]`` is a **continuous** control, discretized into piecewise-constant
values. Here we solve the *same* problem as a **switching-time optimization**: the
control only takes the extreme values ``w \in \{0, 1\}`` (no fishing, or maximal
effort), and the decision variables are the **durations** of the intervals on
which each value is active.

This is a natural fit for the multistage machinery: every interval ``i`` is an
independent [`ShootingLayer`](@ref) with a fixed fishing value, all stages live
on the normalized time ``\tau \in [0, 1]``, and a single tunable duration ``T_i``
per stage scales its right-hand side. A [`StageTransition`](@ref) carries the
physical state from one stage to the next, and a **parameter constraint** makes
the durations sum to the fixed horizon ``t_f``:

```math
\min_{T_1, \dots, T_N} \; \int_0^{t_f} (x_1 - 1)^2 + (x_2 - 1)^2 \,\mathrm{d}t
\quad\text{s.t.}\quad \sum_i T_i = t_f, \; T_i \ge 0 .
```

## Setup

````julia
using Corleone
using LuxCore
using Random
using OrdinaryDiffEqTsit5
using Optimization
using OptimizationMOI
using Ipopt
using ComponentArrays
using CairoMakie
````

## Model

One right-hand side serves all stages. Its parameter vector is
`p = [T, w, c₁, c₂]`: the stage duration, the fixed fishing value of the stage,
and the catch coefficients `c₁ = 0.4` and `c₂ = 0.2`. The third state
accumulates the running cost ``(x_1 - 1)^2 + (x_2 - 1)^2``.

````julia
function lotka_fishing!(du, u, p, t)
    T, w, c₁, c₂ = p
    x1, x2 = u[1], u[2]
    du[1] = T * (x1 - x1 * x2 - c₁ * w * x1)
    du[2] = T * (-x2 + x1 * x2 - c₂ * w * x2)
    du[3] = T * ((x1 - 1.0)^2 + (x2 - 1.0)^2)
    return nothing
end
````

````
lotka_fishing! (generic function with 1 method)
````

The horizon is ``t_f = 12``, the initial state is ``(0.5, 0.7)``, and the cost
starts at zero.

````julia
tf = 12.0
u0 = [0.5, 0.7, 0.0]
catch_coefficients = [0.4, 0.2]
````

````
2-element Vector{Float64}:
 0.4
 0.2
````

## The Bang-Bang Structure

The relaxed problem (``w \in [0, 1]``) has the optimal value ``1.34434`` and
switches ``0 \to 1 \to 0`` with a long interior singular arc. A bang-bang control
can only approximate that arc by **chattering**, so a few alternating stages are
needed. ``N = 9`` alternating stages already reproduce the optimal value to
within ``1.5\times 10^{-3}``.

````julia
N = 9
pattern = [isodd(i) ? 0.0 : 1.0 for i in 1:N]
````

````
9-element Vector{Float64}:
 0.0
 1.0
 0.0
 1.0
 0.0
 1.0
 0.0
 1.0
 0.0
````

Each stage is a separate shooting layer on ``\tau \in [0, 1]``. Its duration is
the only tunable parameter; the fishing value and the catch coefficients are
`Constant`.

!!! warning "Keep the ODE tolerances tight"
    The objective sums integrals over many short and long stages. Loose
    tolerances inject noise into the outer optimization and can stall Ipopt
    near the solution.

````julia
function make_stage(w, T0)
    prob = ODEProblem(
        lotka_fishing!, u0, (0.0, 1.0), [T0, w, catch_coefficients...];
        abstol = 1.0e-12, reltol = 1.0e-10
    )
    return ShootingLayer(
        prob, Tsit5(),
        Tunable(1; kind = Val(:parameter), lowerbound = 0.0, upperbound = tf) => nothing,
        Constant([2, 3, 4]; kind = Val(:parameter)) => nothing,
    )
end
````

````
make_stage (generic function with 1 method)
````

The transition carries the two physical states forward and **resets the
accumulated cost** to zero, so each stage integrates its own cost and the total
objective is the sum of the per-stage terminal costs.

````julia
carry_state = StageTransition(
    (traj, _) -> [last(traj.u)[1], last(traj.u)[2], 0.0]
)
````

````
Corleone.StageTransition{Main.var"##2858".var"#5#6", Vector{Float64}, Tuple{Vector{Float64}, Vector{Float64}}}(Main.var"##2858".var"#5#6"(), Float64[], (Float64[], Float64[]))
````

## Composing the Stages

Thread the stages and transitions into a `Stages` container, starting from
equal splits of the horizon.

````julia
stage_layers = [make_stage(pattern[i], tf / N) for i in 1:N]

layers = Any[]
for i in 1:N
    push!(layers, stage_layers[i])
    i < N && push!(layers, carry_state)
end

stages = Stages(layers...)
````

````
Stages(ShootingLayer{}(nothing, SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Vector{Float64}, SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}, Base.Pairs{Symbol, Float64, Nothing, @NamedTuple{abstol::Float64, reltol::Float64}}, SciMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}(Main.var"##2858".lotka_fishing!, LinearAlgebra.UniformScaling{Bool}(true), nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFAULT_OBSERVED, nothing, nothing, nothing, nothing), [0.5, 0.7, 0.0], (0.0, 1.0), [1.3333333333333333, 0.0, 0.4, 0.2], Base.Pairs(:abstol => 1.0e-12, :reltol => 1.0e-10), SciMLBase.StandardODEProblem()), OrdinaryDiffEqTsit5.Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}(OrdinaryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastBroadcast.Serial()), SciMLBase.EnsembleSerial(), InitialConditions{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([0.5, 0.7, 0.0]), (u₁ = PassThrough{}(:u₁), u₂ = PassThrough{}(:u₂), u₃ = PassThrough{}(:u₃)), ([1], [2], [3])), Parameter{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([1.3333333333333333, 0.0, 0.4, 0.2]), (p₁ = PiecewiseConstant{}(:p₁, LookUp{}(nothing, nothing), (p₁ = ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(0.0, 12.0)), Core.Box(1.3333333333333333)), 1, BoundedTransform{}(0.0, 12.0), nothing), p₂ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.0)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₃ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.4)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₄ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.2)), 1, BoundedTransform{}(-Inf, Inf), nothing)))),), ([1, 2, 3, 4],)), ControlSymbolCache{}(SymbolicIndexingInterface.SymbolCache{Dict{Symbol, Int64}, Dict{Symbol, Int64}, Nothing, Symbol, Dict{Symbol, Float64}}(Dict(:u₃ => 3, :u₁ => 1, :u₂ => 2), Dict(:p₃ => 3, :p₄ => 4, :p₂ => 2, :p₁ => 1), nothing, :t, Dict(:p₂ => 0.0, :p₄ => 0.2, :u₃ => 0.0, :p₃ => 0.4, :u₁ => 0.5, :u₂ => 0.7, :p₁ => 1.3333333333333333)), Symbol[], Symbol[], Dict{Any, Any}(:p₁ => (0.0, 12.0)), Any[])), Corleone.StageTransition{Main.var"##2858".var"#5#6", Vector{Float64}, Tuple{Vector{Float64}, Vector{Float64}}}(Main.var"##2858".var"#5#6"(), Float64[], (Float64[], Float64[])), ShootingLayer{}(nothing, SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Vector{Float64}, SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}, Base.Pairs{Symbol, Float64, Nothing, @NamedTuple{abstol::Float64, reltol::Float64}}, SciMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}(Main.var"##2858".lotka_fishing!, LinearAlgebra.UniformScaling{Bool}(true), nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFAULT_OBSERVED, nothing, nothing, nothing, nothing), [0.5, 0.7, 0.0], (0.0, 1.0), [1.3333333333333333, 1.0, 0.4, 0.2], Base.Pairs(:abstol => 1.0e-12, :reltol => 1.0e-10), SciMLBase.StandardODEProblem()), OrdinaryDiffEqTsit5.Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}(OrdinaryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastBroadcast.Serial()), SciMLBase.EnsembleSerial(), InitialConditions{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([0.5, 0.7, 0.0]), (u₁ = PassThrough{}(:u₁), u₂ = PassThrough{}(:u₂), u₃ = PassThrough{}(:u₃)), ([1], [2], [3])), Parameter{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([1.3333333333333333, 1.0, 0.4, 0.2]), (p₁ = PiecewiseConstant{}(:p₁, LookUp{}(nothing, nothing), (p₁ = ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(0.0, 12.0)), Core.Box(1.3333333333333333)), 1, BoundedTransform{}(0.0, 12.0), nothing), p₂ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(1.0)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₃ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.4)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₄ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.2)), 1, BoundedTransform{}(-Inf, Inf), nothing)))),), ([1, 2, 3, 4],)), ControlSymbolCache{}(SymbolicIndexingInterface.SymbolCache{Dict{Symbol, Int64}, Dict{Symbol, Int64}, Nothing, Symbol, Dict{Symbol, Float64}}(Dict(:u₃ => 3, :u₁ => 1, :u₂ => 2), Dict(:p₃ => 3, :p₄ => 4, :p₂ => 2, :p₁ => 1), nothing, :t, Dict(:p₂ => 1.0, :p₄ => 0.2, :u₃ => 0.0, :p₃ => 0.4, :u₁ => 0.5, :u₂ => 0.7, :p₁ => 1.3333333333333333)), Symbol[], Symbol[], Dict{Any, Any}(:p₁ => (0.0, 12.0)), Any[])), Corleone.StageTransition{Main.var"##2858".var"#5#6", Vector{Float64}, Tuple{Vector{Float64}, Vector{Float64}}}(Main.var"##2858".var"#5#6"(), Float64[], (Float64[], Float64[])), ShootingLayer{}(nothing, SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Vector{Float64}, SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}, Base.Pairs{Symbol, Float64, Nothing, @NamedTuple{abstol::Float64, reltol::Float64}}, SciMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}(Main.var"##2858".lotka_fishing!, LinearAlgebra.UniformScaling{Bool}(true), nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFAULT_OBSERVED, nothing, nothing, nothing, nothing), [0.5, 0.7, 0.0], (0.0, 1.0), [1.3333333333333333, 0.0, 0.4, 0.2], Base.Pairs(:abstol => 1.0e-12, :reltol => 1.0e-10), SciMLBase.StandardODEProblem()), OrdinaryDiffEqTsit5.Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}(OrdinaryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastBroadcast.Serial()), SciMLBase.EnsembleSerial(), InitialConditions{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([0.5, 0.7, 0.0]), (u₁ = PassThrough{}(:u₁), u₂ = PassThrough{}(:u₂), u₃ = PassThrough{}(:u₃)), ([1], [2], [3])), Parameter{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([1.3333333333333333, 0.0, 0.4, 0.2]), (p₁ = PiecewiseConstant{}(:p₁, LookUp{}(nothing, nothing), (p₁ = ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(0.0, 12.0)), Core.Box(1.3333333333333333)), 1, BoundedTransform{}(0.0, 12.0), nothing), p₂ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.0)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₃ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.4)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₄ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.2)), 1, BoundedTransform{}(-Inf, Inf), nothing)))),), ([1, 2, 3, 4],)), ControlSymbolCache{}(SymbolicIndexingInterface.SymbolCache{Dict{Symbol, Int64}, Dict{Symbol, Int64}, Nothing, Symbol, Dict{Symbol, Float64}}(Dict(:u₃ => 3, :u₁ => 1, :u₂ => 2), Dict(:p₃ => 3, :p₄ => 4, :p₂ => 2, :p₁ => 1), nothing, :t, Dict(:p₂ => 0.0, :p₄ => 0.2, :u₃ => 0.0, :p₃ => 0.4, :u₁ => 0.5, :u₂ => 0.7, :p₁ => 1.3333333333333333)), Symbol[], Symbol[], Dict{Any, Any}(:p₁ => (0.0, 12.0)), Any[])), Corleone.StageTransition{Main.var"##2858".var"#5#6", Vector{Float64}, Tuple{Vector{Float64}, Vector{Float64}}}(Main.var"##2858".var"#5#6"(), Float64[], (Float64[], Float64[])), ShootingLayer{}(nothing, SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Vector{Float64}, SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}, Base.Pairs{Symbol, Float64, Nothing, @NamedTuple{abstol::Float64, reltol::Float64}}, SciMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}(Main.var"##2858".lotka_fishing!, LinearAlgebra.UniformScaling{Bool}(true), nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFAULT_OBSERVED, nothing, nothing, nothing, nothing), [0.5, 0.7, 0.0], (0.0, 1.0), [1.3333333333333333, 1.0, 0.4, 0.2], Base.Pairs(:abstol => 1.0e-12, :reltol => 1.0e-10), SciMLBase.StandardODEProblem()), OrdinaryDiffEqTsit5.Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}(OrdinaryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastBroadcast.Serial()), SciMLBase.EnsembleSerial(), InitialConditions{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([0.5, 0.7, 0.0]), (u₁ = PassThrough{}(:u₁), u₂ = PassThrough{}(:u₂), u₃ = PassThrough{}(:u₃)), ([1], [2], [3])), Parameter{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([1.3333333333333333, 1.0, 0.4, 0.2]), (p₁ = PiecewiseConstant{}(:p₁, LookUp{}(nothing, nothing), (p₁ = ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(0.0, 12.0)), Core.Box(1.3333333333333333)), 1, BoundedTransform{}(0.0, 12.0), nothing), p₂ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(1.0)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₃ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.4)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₄ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.2)), 1, BoundedTransform{}(-Inf, Inf), nothing)))),), ([1, 2, 3, 4],)), ControlSymbolCache{}(SymbolicIndexingInterface.SymbolCache{Dict{Symbol, Int64}, Dict{Symbol, Int64}, Nothing, Symbol, Dict{Symbol, Float64}}(Dict(:u₃ => 3, :u₁ => 1, :u₂ => 2), Dict(:p₃ => 3, :p₄ => 4, :p₂ => 2, :p₁ => 1), nothing, :t, Dict(:p₂ => 1.0, :p₄ => 0.2, :u₃ => 0.0, :p₃ => 0.4, :u₁ => 0.5, :u₂ => 0.7, :p₁ => 1.3333333333333333)), Symbol[], Symbol[], Dict{Any, Any}(:p₁ => (0.0, 12.0)), Any[])), Corleone.StageTransition{Main.var"##2858".var"#5#6", Vector{Float64}, Tuple{Vector{Float64}, Vector{Float64}}}(Main.var"##2858".var"#5#6"(), Float64[], (Float64[], Float64[])), ShootingLayer{}(nothing, SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Vector{Float64}, SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}, Base.Pairs{Symbol, Float64, Nothing, @NamedTuple{abstol::Float64, reltol::Float64}}, SciMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}(Main.var"##2858".lotka_fishing!, LinearAlgebra.UniformScaling{Bool}(true), nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFAULT_OBSERVED, nothing, nothing, nothing, nothing), [0.5, 0.7, 0.0], (0.0, 1.0), [1.3333333333333333, 0.0, 0.4, 0.2], Base.Pairs(:abstol => 1.0e-12, :reltol => 1.0e-10), SciMLBase.StandardODEProblem()), OrdinaryDiffEqTsit5.Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}(OrdinaryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastBroadcast.Serial()), SciMLBase.EnsembleSerial(), InitialConditions{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([0.5, 0.7, 0.0]), (u₁ = PassThrough{}(:u₁), u₂ = PassThrough{}(:u₂), u₃ = PassThrough{}(:u₃)), ([1], [2], [3])), Parameter{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([1.3333333333333333, 0.0, 0.4, 0.2]), (p₁ = PiecewiseConstant{}(:p₁, LookUp{}(nothing, nothing), (p₁ = ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(0.0, 12.0)), Core.Box(1.3333333333333333)), 1, BoundedTransform{}(0.0, 12.0), nothing), p₂ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.0)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₃ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.4)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₄ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.2)), 1, BoundedTransform{}(-Inf, Inf), nothing)))),), ([1, 2, 3, 4],)), ControlSymbolCache{}(SymbolicIndexingInterface.SymbolCache{Dict{Symbol, Int64}, Dict{Symbol, Int64}, Nothing, Symbol, Dict{Symbol, Float64}}(Dict(:u₃ => 3, :u₁ => 1, :u₂ => 2), Dict(:p₃ => 3, :p₄ => 4, :p₂ => 2, :p₁ => 1), nothing, :t, Dict(:p₂ => 0.0, :p₄ => 0.2, :u₃ => 0.0, :p₃ => 0.4, :u₁ => 0.5, :u₂ => 0.7, :p₁ => 1.3333333333333333)), Symbol[], Symbol[], Dict{Any, Any}(:p₁ => (0.0, 12.0)), Any[])), Corleone.StageTransition{Main.var"##2858".var"#5#6", Vector{Float64}, Tuple{Vector{Float64}, Vector{Float64}}}(Main.var"##2858".var"#5#6"(), Float64[], (Float64[], Float64[])), ShootingLayer{}(nothing, SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Vector{Float64}, SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}, Base.Pairs{Symbol, Float64, Nothing, @NamedTuple{abstol::Float64, reltol::Float64}}, SciMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}(Main.var"##2858".lotka_fishing!, LinearAlgebra.UniformScaling{Bool}(true), nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFAULT_OBSERVED, nothing, nothing, nothing, nothing), [0.5, 0.7, 0.0], (0.0, 1.0), [1.3333333333333333, 1.0, 0.4, 0.2], Base.Pairs(:abstol => 1.0e-12, :reltol => 1.0e-10), SciMLBase.StandardODEProblem()), OrdinaryDiffEqTsit5.Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}(OrdinaryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastBroadcast.Serial()), SciMLBase.EnsembleSerial(), InitialConditions{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([0.5, 0.7, 0.0]), (u₁ = PassThrough{}(:u₁), u₂ = PassThrough{}(:u₂), u₃ = PassThrough{}(:u₃)), ([1], [2], [3])), Parameter{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([1.3333333333333333, 1.0, 0.4, 0.2]), (p₁ = PiecewiseConstant{}(:p₁, LookUp{}(nothing, nothing), (p₁ = ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(0.0, 12.0)), Core.Box(1.3333333333333333)), 1, BoundedTransform{}(0.0, 12.0), nothing), p₂ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(1.0)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₃ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.4)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₄ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.2)), 1, BoundedTransform{}(-Inf, Inf), nothing)))),), ([1, 2, 3, 4],)), ControlSymbolCache{}(SymbolicIndexingInterface.SymbolCache{Dict{Symbol, Int64}, Dict{Symbol, Int64}, Nothing, Symbol, Dict{Symbol, Float64}}(Dict(:u₃ => 3, :u₁ => 1, :u₂ => 2), Dict(:p₃ => 3, :p₄ => 4, :p₂ => 2, :p₁ => 1), nothing, :t, Dict(:p₂ => 1.0, :p₄ => 0.2, :u₃ => 0.0, :p₃ => 0.4, :u₁ => 0.5, :u₂ => 0.7, :p₁ => 1.3333333333333333)), Symbol[], Symbol[], Dict{Any, Any}(:p₁ => (0.0, 12.0)), Any[])), Corleone.StageTransition{Main.var"##2858".var"#5#6", Vector{Float64}, Tuple{Vector{Float64}, Vector{Float64}}}(Main.var"##2858".var"#5#6"(), Float64[], (Float64[], Float64[])), ShootingLayer{}(nothing, SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Vector{Float64}, SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}, Base.Pairs{Symbol, Float64, Nothing, @NamedTuple{abstol::Float64, reltol::Float64}}, SciMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}(Main.var"##2858".lotka_fishing!, LinearAlgebra.UniformScaling{Bool}(true), nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFAULT_OBSERVED, nothing, nothing, nothing, nothing), [0.5, 0.7, 0.0], (0.0, 1.0), [1.3333333333333333, 0.0, 0.4, 0.2], Base.Pairs(:abstol => 1.0e-12, :reltol => 1.0e-10), SciMLBase.StandardODEProblem()), OrdinaryDiffEqTsit5.Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}(OrdinaryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastBroadcast.Serial()), SciMLBase.EnsembleSerial(), InitialConditions{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([0.5, 0.7, 0.0]), (u₁ = PassThrough{}(:u₁), u₂ = PassThrough{}(:u₂), u₃ = PassThrough{}(:u₃)), ([1], [2], [3])), Parameter{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([1.3333333333333333, 0.0, 0.4, 0.2]), (p₁ = PiecewiseConstant{}(:p₁, LookUp{}(nothing, nothing), (p₁ = ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(0.0, 12.0)), Core.Box(1.3333333333333333)), 1, BoundedTransform{}(0.0, 12.0), nothing), p₂ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.0)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₃ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.4)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₄ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.2)), 1, BoundedTransform{}(-Inf, Inf), nothing)))),), ([1, 2, 3, 4],)), ControlSymbolCache{}(SymbolicIndexingInterface.SymbolCache{Dict{Symbol, Int64}, Dict{Symbol, Int64}, Nothing, Symbol, Dict{Symbol, Float64}}(Dict(:u₃ => 3, :u₁ => 1, :u₂ => 2), Dict(:p₃ => 3, :p₄ => 4, :p₂ => 2, :p₁ => 1), nothing, :t, Dict(:p₂ => 0.0, :p₄ => 0.2, :u₃ => 0.0, :p₃ => 0.4, :u₁ => 0.5, :u₂ => 0.7, :p₁ => 1.3333333333333333)), Symbol[], Symbol[], Dict{Any, Any}(:p₁ => (0.0, 12.0)), Any[])), Corleone.StageTransition{Main.var"##2858".var"#5#6", Vector{Float64}, Tuple{Vector{Float64}, Vector{Float64}}}(Main.var"##2858".var"#5#6"(), Float64[], (Float64[], Float64[])), ShootingLayer{}(nothing, SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Vector{Float64}, SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}, Base.Pairs{Symbol, Float64, Nothing, @NamedTuple{abstol::Float64, reltol::Float64}}, SciMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}(Main.var"##2858".lotka_fishing!, LinearAlgebra.UniformScaling{Bool}(true), nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFAULT_OBSERVED, nothing, nothing, nothing, nothing), [0.5, 0.7, 0.0], (0.0, 1.0), [1.3333333333333333, 1.0, 0.4, 0.2], Base.Pairs(:abstol => 1.0e-12, :reltol => 1.0e-10), SciMLBase.StandardODEProblem()), OrdinaryDiffEqTsit5.Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}(OrdinaryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastBroadcast.Serial()), SciMLBase.EnsembleSerial(), InitialConditions{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([0.5, 0.7, 0.0]), (u₁ = PassThrough{}(:u₁), u₂ = PassThrough{}(:u₂), u₃ = PassThrough{}(:u₃)), ([1], [2], [3])), Parameter{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([1.3333333333333333, 1.0, 0.4, 0.2]), (p₁ = PiecewiseConstant{}(:p₁, LookUp{}(nothing, nothing), (p₁ = ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(0.0, 12.0)), Core.Box(1.3333333333333333)), 1, BoundedTransform{}(0.0, 12.0), nothing), p₂ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(1.0)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₃ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.4)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₄ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.2)), 1, BoundedTransform{}(-Inf, Inf), nothing)))),), ([1, 2, 3, 4],)), ControlSymbolCache{}(SymbolicIndexingInterface.SymbolCache{Dict{Symbol, Int64}, Dict{Symbol, Int64}, Nothing, Symbol, Dict{Symbol, Float64}}(Dict(:u₃ => 3, :u₁ => 1, :u₂ => 2), Dict(:p₃ => 3, :p₄ => 4, :p₂ => 2, :p₁ => 1), nothing, :t, Dict(:p₂ => 1.0, :p₄ => 0.2, :u₃ => 0.0, :p₃ => 0.4, :u₁ => 0.5, :u₂ => 0.7, :p₁ => 1.3333333333333333)), Symbol[], Symbol[], Dict{Any, Any}(:p₁ => (0.0, 12.0)), Any[])), Corleone.StageTransition{Main.var"##2858".var"#5#6", Vector{Float64}, Tuple{Vector{Float64}, Vector{Float64}}}(Main.var"##2858".var"#5#6"(), Float64[], (Float64[], Float64[])), ShootingLayer{}(nothing, SciMLBase.ODEProblem{Vector{Float64}, Tuple{Float64, Float64}, true, Vector{Float64}, SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}, Base.Pairs{Symbol, Float64, Nothing, @NamedTuple{abstol::Float64, reltol::Float64}}, SciMLBase.StandardODEProblem}(SciMLBase.ODEFunction{true, SciMLBase.AutoSpecialize, typeof(Main.var"##2858".lotka_fishing!), LinearAlgebra.UniformScaling{Bool}, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, typeof(SciMLBase.DEFAULT_OBSERVED), Nothing, Nothing, Nothing, Nothing}(Main.var"##2858".lotka_fishing!, LinearAlgebra.UniformScaling{Bool}(true), nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, SciMLBase.DEFAULT_OBSERVED, nothing, nothing, nothing, nothing), [0.5, 0.7, 0.0], (0.0, 1.0), [1.3333333333333333, 0.0, 0.4, 0.2], Base.Pairs(:abstol => 1.0e-12, :reltol => 1.0e-10), SciMLBase.StandardODEProblem()), OrdinaryDiffEqTsit5.Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}(OrdinaryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastBroadcast.Serial()), SciMLBase.EnsembleSerial(), InitialConditions{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([0.5, 0.7, 0.0]), (u₁ = PassThrough{}(:u₁), u₂ = PassThrough{}(:u₂), u₃ = PassThrough{}(:u₃)), ([1], [2], [3])), Parameter{}(nothing, SciMLStructures.ArrayRepack{Vector{Float64}}([1.3333333333333333, 0.0, 0.4, 0.2]), (p₁ = PiecewiseConstant{}(:p₁, LookUp{}(nothing, nothing), (p₁ = ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(0.0, 12.0)), Core.Box(1.3333333333333333)), 1, BoundedTransform{}(0.0, 12.0), nothing), p₂ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.0)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₃ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.4)), 1, BoundedTransform{}(-Inf, Inf), nothing)), p₄ = FixedLayer{}(ParameterCollection{}(Corleone.var"#195#196"{Vector{Float64}}([0.0], Core.Box(BoundedTransform{}(-Inf, Inf)), Core.Box(0.2)), 1, BoundedTransform{}(-Inf, Inf), nothing)))),), ([1, 2, 3, 4],)), ControlSymbolCache{}(SymbolicIndexingInterface.SymbolCache{Dict{Symbol, Int64}, Dict{Symbol, Int64}, Nothing, Symbol, Dict{Symbol, Float64}}(Dict(:u₃ => 3, :u₁ => 1, :u₂ => 2), Dict(:p₃ => 3, :p₄ => 4, :p₂ => 2, :p₁ => 1), nothing, :t, Dict(:p₂ => 0.0, :p₄ => 0.2, :u₃ => 0.0, :p₃ => 0.4, :u₁ => 0.5, :u₂ => 0.7, :p₁ => 1.3333333333333333)), Symbol[], Symbol[], Dict{Any, Any}(:p₁ => (0.0, 12.0)), Any[])))
````

## The Optimization Problem

The objective sums the terminal cost of **every** stage with the per-stage loss
syntax `(:u₃, k)`. The parameter constraint enforces ``\sum_i T_i = t_f``; the
shooting layers are the odd entries `stage_1`, `stage_3`, … of the container.

````julia
stage_names = [Symbol("stage_$(2i - 1)") for i in 1:N]
function stage_duration(ps, name)
    group = getproperty(ps, name).parameter.parameters.p₁
    return group.parameter.p₁.ps[1]
end
````

````
stage_duration (generic function with 1 method)
````

!!! note "Parameters on a shared grid are grouped"
    The duration and the constants all use the grid `nothing`, so Corleone stores
    them in one group that shares a single time lookup. The group is named after
    its first member (`p₁`), and the duration is entry `p₁` inside it. Constant
    members hold no tunable values; they live in the Lux state.

````julia
duration_constraint = (
    ps -> [sum(stage_duration(ps, name) for name in stage_names)]
) => (lb = [tf], ub = [tf])

loss = Tuple((:u₃, k) for k in 1:N)

optprob = OptimizationProblem(
    stages, AutoForwardDiff(), Val(:ComponentArrays);
    loss = loss, parameter_constraints = duration_constraint
)

uopt = solve(
    optprob, Ipopt.Optimizer();
    hessian_approximation = "limited-memory",
    max_iter = 500, tol = 1.0e-6, print_level = 0
)
````

````
retcode: Success
u: 9-element Vector{Float64}:
  2.4465796001523237
  1.7189733084360208
  0.4545904872167377
  0.2926189302315078
  0.9763009719308786
  0.15391211953220377
  3.5053984329094767
 -7.79282472235066e-9
  2.451626157383677
````

## Results

The optimal value ``1.34632`` is close to the relaxed optimum ``1.34434``. The
durations reveal the structure of the solution: a first fishing phase, a second
shorter one, and a long final phase without fishing.

````julia
ps, st = LuxCore.setup(Random.default_rng(), stages)
ps_opt = uopt + zero(ComponentArray(ps))
durations = [stage_duration(ps_opt, name) for name in stage_names]
(;
    objective = uopt.objective,
    relaxed_optimum = 1.34434,
    durations = round.(durations; digits = 4),
    total_duration = sum(durations),
)
````

````
(objective = 1.346317746134793, relaxed_optimum = 1.34434, durations = [2.4466, 1.719, 0.4546, 0.2926, 0.9763, 0.1539, 3.5054, -0.0, 2.4516], total_duration = 12.000000000000002)
````

### Simulating and Plotting

The shooting layers only save a handful of points, which is too coarse to plot.
Instead, we re-integrate the dynamics densely with the **optimized durations**.
In physical time the duration factor cancels, so each stage runs with ``T = 1``
on ``[t_0, t_0 + T_i]``, starting from the previous stage's final state.

````julia
function simulate(durations, pattern; saveat = 0.005)
    t_all = Float64[]
    x_all = Vector{Float64}[]
    w_all = Float64[]
    t0 = 0.0
    state = copy(u0)
    for i in eachindex(pattern)
        Ti = durations[i]
        prob = ODEProblem(
            lotka_fishing!, state, (t0, t0 + Ti), [1.0, pattern[i], catch_coefficients...]
        )
        sol = solve(prob, Tsit5(); saveat = saveat, abstol = 1.0e-11, reltol = 1.0e-11)
        for (t, u) in zip(sol.t, sol.u)
            push!(t_all, t)
            push!(x_all, u)
            push!(w_all, pattern[i])
        end
        state = sol.u[end]
        t0 += Ti
    end
    return t_all, x_all, w_all
end

t_phys, x_traj, fishing = simulate(durations, pattern)
x1 = [u[1] for u in x_traj]
x2 = [u[2] for u in x_traj]
cost = [u[3] for u in x_traj]

function plot_sto(t, x1, x2, cost, fishing, durations)
    switches = cumsum(durations[1:(end - 1)])
    f = Figure(size = (1000, 750))
    ax1 = CairoMakie.Axis(f[1, 1], title = "States", xlabel = "t", ylabel = "x")
    lines!(ax1, t, x1; linewidth = 2, label = "prey x₁")
    lines!(ax1, t, x2; linewidth = 2, label = "predator x₂")
    vlines!(ax1, switches; color = :black, linestyle = :dot, alpha = 0.4)
    axislegend(ax1; position = :rt)

    ax2 = CairoMakie.Axis(f[1, 2], title = "Control", xlabel = "t", ylabel = "w")
    stairs!(ax2, t, fishing; linewidth = 2, step = :post, label = "fishing w(t)")
    vlines!(ax2, switches; color = :black, linestyle = :dot, alpha = 0.4)
    axislegend(ax2; position = :rt)

    ax3 = CairoMakie.Axis(
        f[2, 1:2], title = "Accumulated cost", xlabel = "t", ylabel = "cost"
    )
    lines!(ax3, t, cost; linewidth = 2)
    return f
end

plot_sto(t_phys, x1, x2, cost, fishing, durations)
````

![Trajectory plot for Switching-time optimization of Lotka–Volterra fishing](lotka_volterra_switching_times-figure-1.png)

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
  [13f3f980] CairoMakie v0.15.17
  [b0b7db55] ComponentArrays v0.15.50
  [2751e0db] Corleone v2.1.0 `../..`
  [f6133253] CorleoneInverse v0.2.0 `../../lib/CorleoneInverse`
  [6590a4b1] CorleoneOED v2.1.0 `../../lib/CorleoneOED`
  [311a05b2] DemoCards v0.5.5
  [31c24e10] Distributions v0.25.136
  [f6369f11] ForwardDiff v1.5.0
  [b6b21f68] Ipopt v1.17.0
  [93acb638] LikelihoodProfiler v1.6.2
  [98b081ad] Literate v2.21.1
  [b2108857] Lux v1.33.0
  [bb33d45b] LuxCore v1.5.5
  [961ee093] ModelingToolkit v11.48.0
  [8913a72c] NonlinearSolve v4.32.0
  [7f7a1694] Optimization v5.9.1
  [22f7324a] OptimizationLBFGSB v1.5.3
  [fd9f6733] OptimizationMOI v1.6.2
  [36348300] OptimizationOptimJL v0.4.23
  [6ad6398a] OrdinaryDiffEqBDF v2.4.15
  [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.10.0
  [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
  [b1df2697] OrdinaryDiffEqTsit5 v2.1.5
  [0bca4576] SciMLBase v3.58.0
  [860ef19b] StableRNGs v1.1.0
  [2efcf032] SymbolicIndexingInterface v0.3.56
  [84d833dd] TransformVariables v0.8.28
  [ddb6d928] YAML v0.4.18
  [2a0f44e3] Base64 v1.11.0
  [ade2ca70] Dates v1.11.0
  [b77e0a4c] InteractiveUtils v1.11.0
  [37e2e46d] LinearAlgebra v1.13.0
  [44cfe95a] Pkg v1.13.0
  [9a3f8284] Random v1.11.0
  [ea8e919c] SHA v1.0.0
  [fa267f1f] TOML v1.0.3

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
Julia Version 1.13.4
Commit c1ac32ab733 (2026-11-13 17:30 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 192 × AMD EPYC 9455 48-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver5)
  GC: Built with stock GC
Threads: 1 default, 1 interactive, 1 GC (on 4 virtual cores)
Environment:
  JULIA_CPU_TARGET = x86-64-v3
  JULIA_CPU_THREADS = 4
  JULIA_NUM_PRECOMPILE_TASKS = 4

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
  [47edcb42] ADTypes v1.24.0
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
  [4c555306] ArrayLayouts v1.16.1
  [a9b6321e] Atomix v1.7.0
  [67c07d97] Automa v1.2.0
  [13072b0f] AxisAlgorithms v1.1.0
  [39de3d68] AxisArrays v0.4.8
  [ab4f0b2a] BFloat16s v0.6.5
  [aae01518] BandedMatrices v1.14.0
  [198e06fe] BangBang v0.4.9
  [18cc8868] BaseDirs v1.4.0
  [e2ed5e7c] Bijections v0.2.2
  [b2a6c25c] BinaryHeaps v1.1.0
  [caf10ac8] BipartiteGraphs v0.1.15
  [d1d4a3ce] BitFlags v0.1.12
  [8e7c35d0] BlockArrays v1.11.0
  [70df07ce] BracketingNonlinearSolve v1.13.0
⌅ [fa961155] CEnum v0.5.0
  [2a0fbf3d] CPUSummary v0.2.7
  [96374032] CRlibm v1.2.0
  [159f3aea] Cairo v1.1.1
  [13f3f980] CairoMakie v0.15.17
  [d360d2e6] ChainRulesCore v1.26.10
  [ae650224] ChunkSplitters v3.2.0
  [523fee87] CodecBzip2 v0.8.5
  [944b1d66] CodecZlib v0.7.9
  [6b39b394] CodecZstd v0.8.7
  [a2cac450] ColorBrewer v0.4.2
  [35d6a980] ColorSchemes v3.32.0
  [3da002f7] ColorTypes v0.12.5
  [c3611d14] ColorVectorSpace v0.11.3
  [5ae59095] Colors v0.13.4
⌅ [861a8166] Combinatorics v1.0.2
  [38540f10] CommonSolve v0.2.14
  [bbf7d656] CommonSubexpressions v0.3.1
  [f70d9fcc] CommonWorldInvalidations v1.2.2
  [34da2185] Compat v4.18.1
  [b0b7db55] ComponentArrays v0.15.50
  [b152e2b5] CompositeTypes v0.1.4
  [a33af91c] CompositionsBase v0.1.2
  [95dc2771] ComputePipeline v0.1.9
  [2569d6c7] ConcreteStructs v0.2.8
  [f0e56b4a] ConcurrentUtilities v2.8.0
  [88cd18e8] ConsoleProgressMonitor v0.1.2
  [187b0558] ConstructionBase v1.6.1
  [d38c429a] Contour v0.6.3
  [b7a15901] CoreMath v0.1.0
  [2751e0db] Corleone v2.1.0 `../..`
  [f6133253] CorleoneInverse v0.2.0 `../../lib/CorleoneInverse`
  [6590a4b1] CorleoneOED v2.1.0 `../../lib/CorleoneOED`
  [adafc99b] CpuId v0.3.3
  [a8cc5b0e] Crayons v4.2.0
  [9a962f9c] DataAPI v1.16.0
  [a93c6f00] DataFrames v1.8.3
  [864edb3b] DataStructures v0.19.7
  [e2d170a0] DataValueInterfaces v1.0.0
  [927a84f5] DelaunayTriangulation v1.7.0
  [8bb1440f] DelimitedFiles v1.9.1
  [311a05b2] DemoCards v0.5.5
  [2b5f629d] DiffEqBase v7.23.0
  [459566f4] DiffEqCallbacks v4.20.0
  [163ba53b] DiffResults v1.1.0
  [b552c78f] DiffRules v1.18.0
  [a0c0ee7d] DifferentiationInterface v0.7.22
  [8d63f2c5] DispatchDoctor v0.4.29
  [31c24e10] Distributions v0.25.136
⌅ [ffbed154] DocStringExtensions v0.9.5
  [e30172f5] Documenter v1.20.0
  [5b8099bc] DomainSets v0.8.3
⌅ [7c1d4256] DynamicPolynomials v0.6.8
  [4e289a0a] EnumX v1.0.7
  [f151be2c] EnzymeCore v0.8.28
  [429591f6] ExactPredicates v2.2.9
  [460bff9d] ExceptionUnwrapping v0.1.12
  [e2ba6199] ExprTools v0.1.11
  [21656369] ExpressionExplorer v1.1.6
  [55351af7] ExproniconLite v0.10.16
  [b86e33f2] FFTA v0.3.3
  [7034ab61] FastBroadcast v1.5.1
  [9aa1b823] FastClosures v0.3.2
  [9ea80cae] FastInterpolations v0.4.20
  [a4df4552] FastPower v1.5.2
  [5789e2e9] FileIO v1.20.0
  [8fc22ac5] FilePaths v0.9.0
  [48062228] FilePathsBase v0.9.24
  [1a297f60] FillArrays v1.19.0
  [64ca27bc] FindFirstFunctions v3.4.1
  [6a86dc24] FiniteDiff v2.33.0
⌅ [53c48c17] FixedPointNumbers v0.8.6
  [1fa38f19] Format v1.3.7
  [f6369f11] ForwardDiff v1.5.0
  [b38be410] FreeType v4.1.1
  [663a7486] FreeTypeAbstraction v0.10.8
  [a85aefff] FunctionMaps v0.1.2
  [069b7b12] FunctionWrappers v1.1.3
  [77dc65aa] FunctionWrappersWrappers v1.13.0
  [d9f16b24] Functors v0.5.5
  [46192b85] GPUArraysCore v0.2.2
  [a0844989] Gamma v1.2.1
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
  [3263718b] ImplicitDiscreteSolve v2.3.0
  [9b13fd28] IndirectArrays v1.0.0
  [d25df0c9] Inflate v0.1.5
  [22cec73e] InitialValues v0.3.1
  [842dd82b] InlineStrings v2.0.1
  [18e54dd8] IntegerMathUtils v0.1.4
  [a98d9a8b] Interpolations v0.16.3
  [d1acc4aa] IntervalArithmetic v1.0.14
  [8197267c] IntervalSets v0.7.15
  [3587e190] InverseFunctions v0.1.18
  [41ab1584] InvertedIndices v1.3.1
  [b6b21f68] Ipopt v1.17.0
  [92d709cd] IrrationalConstants v0.2.7
  [f1662d9f] Isoband v0.1.1
  [c8e1da08] IterTools v1.11.0
  [82899510] IteratorInterfaceExtensions v1.0.0
  [692b3bcd] JLLWrappers v1.8.0
⌅ [682c06a0] JSON v0.21.4
  [ae98c720] Jieko v0.2.1
  [b835a17e] JpegTurbo v0.1.6
  [ccbc3e58] JumpProcesses v10.2.0
⌃ [63c18a36] KernelAbstractions v0.9.48
  [5ab0869b] KernelDensity v0.6.13
  [ba0b0d4f] Krylov v0.10.12
  [5be7bae1] LBFGSB v0.4.1
  [2faa5264] LHLFactorization v2.2.3
  [929cbde3] LLVM v10.8.3
  [b964fa9f] LaTeXStrings v1.4.1
  [0e77f7df] LazilyInitializedFields v1.3.0
  [21706172] LazyJLLWrappers v1.2.7
  [8cdb02fc] LazyModules v0.3.1
  [1d6d02ad] LeftChildRightSiblingTrees v0.3.0
  [93acb638] LikelihoodProfiler v1.6.2
  [87fe0de2] LineSearch v0.1.20
  [d3d80556] LineSearches v7.8.2
  [7ed4a6bd] LinearSolve v5.19.0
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
⌃ [b8f27783] MathOptInterface v1.55.0
  [0a4f8689] MathTeXEngine v0.6.9
  [bb5d69b7] MaybeInplace v0.1.8
  [739be429] MbedTLS v1.2.0
  [e1d29d7a] Missings v1.2.1
  [961ee093] ModelingToolkit v11.48.0
  [7771a370] ModelingToolkitBase v1.82.0
  [6bb917b9] ModelingToolkitTearing v1.20.10
  [e94cdb99] MosaicViews v0.3.4
  [2e0e35c7] Moshi v0.3.13
  [46d2c3a1] MuladdMacro v0.2.7
⌅ [102ac46a] MultivariatePolynomials v0.5.20
  [ffc61752] Mustache v1.1.0
  [d8a4904e] MutableArithmetics v1.9.5
  [d41bc354] NLSolversBase v8.0.1
  [872c559c] NNlib v0.9.62
  [77ba4419] NaNMath v1.1.5
  [f09324ee] Netpbm v1.1.1
  [8913a72c] NonlinearSolve v4.32.0
  [be0214bd] NonlinearSolveBase v2.56.0
  [5959db7a] NonlinearSolveFirstOrder v2.10.0
  [9a2c21bd] NonlinearSolveQuasiNewton v1.16.0
  [26075421] NonlinearSolveSpectralMethods v1.8.4
  [510215fc] Observables v0.5.5
  [6fe1bfb0] OffsetArrays v1.18.0
  [67456a42] OhMyThreads v0.8.9
  [52e1d378] OpenEXR v0.3.3
  [4d8831e6] OpenSSL v1.12.0
  [429524aa] Optim v2.3.2
  [3bd65402] Optimisers v0.4.13
  [7f7a1694] Optimization v5.9.1
  [bca83a33] OptimizationBase v5.10.2
  [22f7324a] OptimizationLBFGSB v1.5.3
  [fd9f6733] OptimizationMOI v1.6.2
  [36348300] OptimizationOptimJL v0.4.23
  [42dfb2eb] OptimizationOptimisers v0.3.26
  [bac558e1] OrderedCollections v2.0.3
  [6ad6398a] OrdinaryDiffEqBDF v2.4.15
  [bbf590c4] OrdinaryDiffEqCore v4.20.0
  [4302a76b] OrdinaryDiffEqDifferentiation v3.13.0
  [127b3ac7] OrdinaryDiffEqNonlinearSolve v2.10.0
  [43230ef6] OrdinaryDiffEqRosenbrock v2.7.5
  [b4bd8bb3] OrdinaryDiffEqRosenbrockTableaus v2.4.2
  [2d112036] OrdinaryDiffEqSDIRK v2.9.9
  [b1df2697] OrdinaryDiffEqTsit5 v2.1.5
  [90014a1f] PDMats v0.11.41
  [f57f5aa1] PNGFiles v0.4.5
  [19eb6ba3] Packing v0.5.1
  [5432bcbf] PaddedViews v0.5.12
⌅ [69de0a69] Parsers v2.8.11
  [eebad327] PkgVersion v0.3.3
  [995b91a9] PlotUtils v1.5.1
  [e409e4f3] PoissonRandom v0.4.15
  [647866c9] PolygonOps v0.1.2
  [2dfb63ee] PooledArrays v1.4.3
  [85a6dd25] PositiveFactorizations v0.2.4
  [d236fae5] PreallocationTools v1.7.1
  [aea7be01] PrecompileTools v1.4.0
  [21216c6a] Preferences v1.6.1
  [08abe8d2] PrettyTables v3.5.1
  [27ebfcd6] Primes v0.5.7
  [33c8b6b6] ProgressLogging v0.1.6
  [92933f4c] ProgressMeter v1.13.0
  [43287f4e] PtrArrays v1.4.0
  [0c0d3e7f] PureKLU v1.6.0
  [4b34888f] QOI v1.0.3
  [1fd47b50] QuadGK v2.11.3
  [b3c3ace0] RangeArrays v0.3.2
  [c84ed2f1] Ratios v0.4.5
  [a3311ec8] ReactantCore v0.1.28
  [988b38a3] ReadOnlyArrays v0.2.0
  [795d4caa] ReadOnlyDicts v1.0.1
  [3cdcf5f2] RecipesBase v1.4.0
  [731186ca] RecursiveArrayTools v4.5.6
  [189a3867] Reexport v1.2.2
  [2792f1a3] RegistryInstances v0.1.0
  [05181044] RelocatableFolders v1.0.1
  [ae029012] Requires v1.3.1
  [9fe22ead] RespecializeParams v1.3.0
  [79098fc4] Rmath v0.9.0
  [f2b01f46] Roots v3.0.16
  [5eaf0fd0] RoundingEmulator v0.2.1
  [7e49a35a] RuntimeGeneratedFunctions v0.5.27
  [9dfe8606] SCCNonlinearSolve v1.16.0
  [fdea26ae] SIMD v3.8.2
  [0bca4576] SciMLBase v3.58.0
  [19f34311] SciMLJacobianOperators v0.1.20
  [a6db7da4] SciMLLogging v2.1.0
  [c0aeaf25] SciMLOperators v1.30.4
  [431bcebd] SciMLPublic v1.3.0
  [53ae85a6] SciMLStructures v1.10.6
  [7e506255] ScopedValues v1.6.2
  [6c6a2e73] Scratch v1.3.0
  [91c51154] SentinelArrays v1.4.11
  [efcf1570] Setfield v1.2.0
  [65257c39] ShaderAbstractions v0.5.1
  [73760f76] SignedDistanceFields v0.4.1
  [777ac1f9] SimpleBufferStream v1.2.0
  [67d14529] SimpleImageMetadata v0.1.0
  [727e6d20] SimpleNonlinearSolve v2.14.6
  [699a6c99] SimpleTraits v0.9.6
  [ce78b400] SimpleUnPack v1.1.0
  [45858cf5] Sixel v0.1.6
  [ed01d8cd] Sobol v1.5.0
  [a2af1166] SortingAlgorithms v1.2.3
  [a57abbd0] SparseColumnPivotedQR v2.1.8
  [9f842d2f] SparseConnectivityTracer v1.2.5
  [0a514795] SparseMatrixColorings v0.4.30
  [276daf66] SpecialFunctions v2.9.2
  [d9f839d0] SpecializedDeepcopy v0.2.2
  [860ef19b] StableRNGs v1.1.0
  [91464d47] StableTasks v0.1.7
  [cae243ae] StackViews v0.1.2
⌅ [0c0c59c1] StarAlgebras v0.3.1
  [64909d44] StateSelection v1.11.1
  [aedffcd0] Static v1.4.6
  [0d7ed370] StaticArrayInterface v1.10.0
  [90137ffa] StaticArrays v1.9.26
  [1e83bf80] StaticArraysCore v1.4.5
  [10745b16] Statistics v1.11.5
  [82ae8749] StatsAPI v1.8.0
  [2913bbd2] StatsBase v0.34.14
  [4c63d2b9] StatsFuns v2.3.1
  [69024149] StringEncodings v0.3.7
  [892a3eda] StringManipulation v0.6.1
  [09ab397b] StructArrays v0.7.4
  [fd094767] Suppressor v0.2.8
  [2efcf032] SymbolicIndexingInterface v0.3.56
  [19f23fe9] SymbolicLimits v1.2.2
  [d1185830] SymbolicUtils v4.56.4
  [0c5d862f] Symbolics v7.51.0
  [3783bdb8] TableTraits v1.0.1
  [bd369af6] Tables v1.14.0
  [ed4db957] TaskLocalValues v0.1.3
  [62fd8b95] TensorCore v0.1.1
  [8ea1fca8] TermInterface v2.0.1
  [5d786b92] TerminalLoggers v0.1.8
  [731e570b] TiffImages v0.11.10
  [a759f4b9] TimerOutputs v1.2.3
  [3bb67fe8] TranscodingStreams v0.11.3
  [84d833dd] TransformVariables v0.8.28
  [981d1d27] TriplotBase v0.1.0
  [781d530d] TruncatedStacktraces v1.4.0
  [5c2747f8] URIs v1.7.3
  [3a884ed6] UnPack v1.0.2
  [1cfade01] UnicodeFun v0.4.1
  [1986cc42] Unitful v1.29.0
  [013be700] UnsafeAtomics v0.4.0
  [d30d5f5c] WeakCacheSets v0.1.0
  [e3aaa7dc] WebP v0.1.3
  [d49dbf32] WeightInitializers v1.3.8
  [efce3f68] WoodburyMatrices v1.1.0
  [ddb6d928] YAML v0.4.18
  [ae81ac8f] ASL_jll v0.1.5+0
  [6e34b625] Bzip2_jll v1.0.10
  [4e9b3aee] CRlibm_jll v1.0.3+0
  [83423d85] Cairo_jll v1.18.8+1
  [a38c48d9] CoreMath_jll v0.1.0+0
⌅ [5ae413db] EarCut_jll v2.2.4+0
  [2e619515] Expat_jll v2.11.0+0
  [b22a6f82] FFMPEG_jll v9.1.0+0
  [a3f928ae] Fontconfig_jll v2.18.4+0
⌅ [d7e528f0] FreeType2_jll v2.14.3+1
  [559328eb] FriBidi_jll v1.0.19+0
⌅ [b0724c58] GettextRuntime_jll v0.22.4+0
  [59f7168a] Giflib_jll v6.1.3+0
  [020c3dae] Git_LFS_jll v3.8.1+0
  [f8c6e375] Git_jll v2.56.0+0
  [7746bdde] Glib_jll v2.90.2+0
  [3b182d85] Graphite2_jll v1.3.16+0
  [2e76f6c2] HarfBuzz_jll v100.15002.0+0
  [e33a78d0] Hwloc_jll v2.16.0+0
  [905a6f67] Imath_jll v3.2.2+0
  [1d5cc7b8] IntelOpenMP_jll v2025.2.0+0
  [9cc047cb] Ipopt_jll v300.1400.2000+1
  [aacddb02] JpegTurbo_jll v3.2.1+0
  [c1c5ebd0] LAME_jll v3.100.3+0
  [88015f11] LERC_jll v4.3.0+0
  [dad2f222] LLVMExtra_jll v0.0.61+0
  [1d63c593] LLVMOpenMP_jll v23.1.1+0
  [81d17ec3] L_BFGS_B_jll v3.0.1+0
⌅ [e9f186c6] Libffi_jll v3.4.7+0
  [7e76a0d4] Libglvnd_jll v1.7.1+1
  [94ce4f54] Libiconv_jll v1.18.1
  [4b2f31a3] Libmount_jll v2.42.4+0
  [89763e89] Libtiff_jll v4.7.3+0
  [38a345b3] Libuuid_jll v2.42.4+0
  [d00139f3] METIS_jll v5.1.4+0
  [856f044c] MKL_jll v2025.2.0+0
  [d7ed1dd3] MUMPS_seq_jll v500.900.100+0
  [c8ffd9c3] MbedTLS_jll v2.28.1010+0
  [e7412a2a] Ogg_jll v1.3.6+0
  [656ef2d0] OpenBLAS32_jll v0.3.34+2
  [6cdc7f73] OpenBLASConsistentFPCSR_jll v0.3.34+0
  [18a262bb] OpenEXR_jll v3.5.5+0
⌅ [95196869] OpenJPH_jll v0.32.0+0
  [9bd350c2] OpenSSH_jll v10.6.2+0
  [efe28fd5] OpenSpecFun_jll v0.5.6+0
  [91d4177d] Opus_jll v1.6.1+0
  [36c8627f] Pango_jll v1.58.2+0
  [30392449] Pixman_jll v0.46.4+0
  [f50d1b31] Rmath_jll v0.5.2+0
  [319450e9] SPRAL_jll v2025.9.18+1
  [02c8fc9c] XML2_jll v2.15.6
  [ffd25f8a] XZ_jll v5.8.5+0
  [4f6342f7] Xorg_libX11_jll v1.8.14+1
  [0c0b7dd1] Xorg_libXau_jll v1.0.13+0
  [a3789734] Xorg_libXdmcp_jll v1.1.6+0
  [1082639a] Xorg_libXext_jll v1.3.8+0
  [d091e8ba] Xorg_libXfixes_jll v6.0.2+0
  [ea2f1a96] Xorg_libXrender_jll v0.9.13+0
  [a65dc6b1] Xorg_libpciaccess_jll v0.19.0+0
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
  [1317d2d5] oneTBB_jll v2023.1.0+0
  [1270edf5] x264_jll v10165.0.0+0
  [dfaa095f] x265_jll v4.2.0+0
  [0dad84c5] ArgTools v1.1.2
  [56f22d72] Artifacts v1.11.0
  [2a0f44e3] Base64 v1.11.0
  [8bf52ea8] CRC32c v1.11.0
  [ade2ca70] Dates v1.11.0
  [8ba89e20] Distributed v1.11.0
  [f43a241f] Downloads v1.7.0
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
  [deac9b47] LibCURL_jll v8.22.0+0
  [e37daf67] LibGit2_jll v1.9.7+0
  [29816b5a] LibSSH2_jll v1.11.104+0
  [14a3606d] MozillaCACerts_jll v2026.11.5
  [4536629a] OpenBLAS_jll v0.3.30+1
  [05823500] OpenLibm_jll v0.8.7+0
  [458c3c95] OpenSSL_jll v3.5.8+0
  [efcefdf7] PCRE2_jll v10.47.0+0
  [bea87d4a] SuiteSparse_jll v7.10.1+0
  [83775a58] Zlib_jll v1.3.2+0
  [3161d3a3] Zstd_jll v1.5.7+1
  [8e850b90] libblastrampoline_jll v5.15.0+0
  [8e850ede] nghttp2_jll v1.70.0+0
  [3f19e933] p7zip_jll v17.8.5+0
Info Packages marked with ⌃ and ⌅ have new versions available. Those with ⌃ may be upgradable, but those with ⌅ are restricted by compatibility constraints from upgrading. To see why use `status --outdated -m`

````

```@raw html
</details>
```


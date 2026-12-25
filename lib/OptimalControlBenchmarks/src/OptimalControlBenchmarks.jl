module OptimalControlBenchmarks

using ComponentArrays: ComponentArrays
using Corleone: CorleoneDynamicOptProblem, default_vectorizer, pack
using DocStringExtensions: FIELDS, SIGNATURES, TYPEDEF
using ForwardDiff: ForwardDiff
using ModelingToolkit: @constants, @named, @parameters, @variables, System
using ModelingToolkitBase: D_nounits as D, inputs, t_nounits as t
using Optimization: AutoForwardDiff, OptimizationProblem, solve
using OptimizationMOI: OptimizationMOI
using OrdinaryDiffEqTsit5: Tsit5
using Symbolics: Symbolics, ≲, ≳

include("types.jl")
include("plot_solution.jl")
include("problem_registry.jl")
include("run_benchmarks.jl")
include("scale_grid.jl")
include("solver_corleone.jl")

export BenchmarkGrids, load_benchmarks, prepare_benchmark, solve_with_corleone, run_all

end

"""
    CorleoneMCP

A [Model Context Protocol](https://modelcontextprotocol.io) server for Corleone,
CorleoneOED and CorleoneInverse. It lets AI assistants simulate ODE models, solve
optimal control problems, estimate parameters from data and design experiments
for users who describe their models as equations rather than Julia code.

Start the server on stdio with [`serve`](@ref):

```sh
julia --project=path/to/CorleoneMCP -e 'using CorleoneMCP; CorleoneMCP.serve()'
```
"""
module CorleoneMCP

using ADTypes: AutoForwardDiff
using ComponentArrays: ComponentArrays
using Corleone: Constant, CorleoneDynamicOptProblem, ShootingLayer, Tunable, default_vectorizer,
    forward_initialization, optimization_constraints, pack, shooting_constraints
using CorleoneInverse: Experiment, ParameterEstimate
using CorleoneOED: ACriterion, DCriterion, DiscreteMeasurement, ECriterion, OEDLayer, fisher_information
using ForwardDiff: ForwardDiff
using Ipopt: Ipopt
using JSON: JSON
using LinearAlgebra: LAPACKException, SingularException, Symmetric, det, diag, eigvals
using LuxCore: LuxCore
using NonlinearSolve: LevenbergMarquardt, NonlinearLeastSquaresProblem
using Optimization: OptimizationProblem, solve
using OptimizationMOI: OptimizationMOI
using OrdinaryDiffEqRosenbrock: Rodas5P
using OrdinaryDiffEqTsit5: Tsit5
using PrecompileTools: @compile_workload, @setup_workload
using Random: Xoshiro
using RuntimeGeneratedFunctions: RuntimeGeneratedFunctions, RuntimeGeneratedFunction
using SciMLBase: ODEFunction, ODEProblem, remake, successful_retcode
using SymbolicIndexingInterface: SymbolCache, parameter_index, parameter_values_at_time

RuntimeGeneratedFunctions.init(@__MODULE__)

include("expressions.jl")
include("model.jl")
include("schedules.jl")
include("tools/simulate.jl")
include("tools/optimal_control.jl")
include("tools/estimate.jl")
include("tools/design.jl")
include("tools.jl")
include("guide.jl")
include("server.jl")
include("precompile.jl")

end

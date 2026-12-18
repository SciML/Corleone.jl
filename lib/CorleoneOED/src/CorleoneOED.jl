module CorleoneOED

using PrecompileTools: @compile_workload, @setup_workload
using ChainRulesCore: ChainRulesCore, AbstractZero, NoTangent, @non_differentiable
using Reexport: Reexport, @reexport
@reexport using Corleone
@reexport using Symbolics
using ADTypes: AutoForwardDiff
using Corleone: Corleone, BoundedTransform, Constant, ControlSymbolCache,
    CorleoneDynamicOptProblem, ShootingLayer, Trajectory, Tunable, add_parameter_segments!,
    control_symbols, default_bounds, default_vectorizer, get_bounds,
    get_number_of_shooting_constraints, pack, quadrature_symbols, shooting_constraints,
    shooting_constraints!
using Symbolics: Symbolics, Num, operation
using LuxCore: LuxCore
using Random: Random
using SymbolicIndexingInterface: SymbolicIndexingInterface, SymbolCache, is_parameter,
    is_variable, observed, parameter_index, parameter_symbols, symbolic_container,
    variable_index, variable_symbols
using SciMLStructures: SciMLStructures
using ForwardDiff: ForwardDiff
using SciMLBase: SciMLBase, DAEFunction, DAEProblem, EnsembleSerial, ODEFunction,
    ODEProblem, remake, solve
using DocStringExtensions: DocStringExtensions, FIELDS, SIGNATURES, TYPEDEF
using LinearAlgebra: LinearAlgebra, I, Symmetric, UniformScaling, det, dot, eigvals, mul!, pinv,
    svd, tr, triu

include("measurements.jl")
export AbstractMeasurement, DiscreteMeasurement, ContinuousMeasurement
include("augmentation.jl")
include("numeric_augmentation.jl")
include("oed.jl")
export OEDLayer
export fisher_information, observed_equations, sensitivities
export local_information_gain, global_information_gain
export sampling_sums, sampling_sums!, discrete_sampling_sums, continuous_sampling_sums
export update_fim
include("multiexperiments.jl")
export MultiExperimentLayer
include("static.jl")
export StaticProblem, StaticOEDLayer, StaticTrajectory
# Layers that map a design to a Fisher information matrix and plug into the criteria
# and the optimization facade.
const DesignLayer = Union{OEDLayer, MultiExperimentLayer, StaticOEDLayer}
include("criteria.jl")
include("optimization.jl")
export AbstractCriterion, ACriterion, DCriterion, ECriterion
export FisherACriterion, FisherECriterion, FisherDCriterion, LogDetCriterion

include("precompile.jl")

end

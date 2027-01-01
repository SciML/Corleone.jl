# Optimal experimental design for static (nondynamic) models y = h(x, p).
#
# There is no SciML problem type for an explicit input-output map: the closest
# ones (`NonlinearProblem`, `SteadyStateProblem`) are root-finding problems and
# would make the layer iterate on a trivial equation. `StaticProblem` is the
# carrier instead: it holds the model, the nominal input and parameters, and a
# symbolic container, so that `ControlSymbolCache`, bounds, and parameter
# selection by symbol work exactly as for the dynamic layers.

_subscript_symbol(prefix, i) = Symbol(prefix, join(Char(0x2080 + d) for d in reverse(digits(i))))

"""
$(TYPEDEF)

A static model `y = f(x, p)`: the carrier of a [`StaticOEDLayer`](@ref), playing the
role the `ODEProblem` plays for an [`OEDLayer`](@ref). `f` maps an input vector `x`
(the design variables of one experiment, e.g. a dose, a temperature, or a sampling
time) and the full parameter vector `p` to a scalar or a vector of predictions.
It must be out of place, differentiable by ForwardDiff with respect to `p`, and
return outputs of a fixed size.

`x0` is the nominal input; it fixes the input dimension. `xnames` and `pnames`
name the input components and parameters (default `x₁, x₂, …` and `p₁, p₂, …`).
`bounds` maps input symbols to `(lower, upper)` pairs and is stored in a
[`ControlSymbolCache`](@ref) like the bounds of the dynamic problems; inputs
without an entry are unbounded.

# Fields
$(FIELDS)
"""
struct StaticProblem{F, X, P, S} <: SciMLBase.AbstractSciMLProblem
    "The model `(x, p) -> y`."
    f::F
    "The nominal input vector."
    x0::X
    "The full parameter vector at its nominal values."
    p::P
    "The symbolic container (a `ControlSymbolCache`) with names and input bounds."
    sys::S
end

function StaticProblem(
        f, x0::AbstractVector{<:Real}, p::AbstractVector{<:Real};
        xnames = [_subscript_symbol(:x, i) for i in eachindex(x0)],
        pnames = [_subscript_symbol(:p, i) for i in eachindex(p)],
        bounds = Dict{Symbol, Tuple{Float64, Float64}}(),
    )
    length(xnames) == length(x0) && length(pnames) == length(p) ||
        throw(ArgumentError("Supply one name per input component and per parameter."))
    allunique(vcat(collect(Symbol, xnames), collect(Symbol, pnames))) ||
        throw(ArgumentError("Input and parameter names must be unique."))
    defaults = Dict(vcat(Symbol.(xnames) .=> x0, Symbol.(pnames) .=> p))
    cache = SymbolicIndexingInterface.SymbolCache(Symbol.(xnames), Symbol.(pnames); defaults)
    sys = ControlSymbolCache(cache; bounds = Dict{Symbol, Any}(Symbol(k) => v for (k, v) in bounds))
    return StaticProblem(f, float.(x0), float.(p), sys)
end

SymbolicIndexingInterface.symbolic_container(prob::StaticProblem) = prob.sys

# `AbstractSciMLProblem` falls back to `prob.u0` for the state values: the nominal
# input is the state of a static model.
SymbolicIndexingInterface.state_values(prob::StaticProblem) = prob.x0

# `remake` rebuilds a `StaticProblem` with a new model, nominal input or nominal parameters
# (e.g. between sequential design rounds). Names and input bounds are kept, and the
# lengths of `x0` and `p` must not change.
function SciMLBase.remake(prob::StaticProblem; f = prob.f, x0 = prob.x0, p = prob.p)
    length(x0) == length(prob.x0) && length(p) == length(prob.p) ||
        throw(ArgumentError("remake keeps the number of inputs and parameters."))
    return StaticProblem(
        f, x0, p;
        xnames = SymbolicIndexingInterface.variable_symbols(prob.sys),
        pnames = SymbolicIndexingInterface.parameter_symbols(prob.sys),
        bounds = prob.sys.bounds,
    )
end

function Base.show(io::IO, prob::StaticProblem)
    return print(io, "StaticProblem(", length(prob.x0), " inputs, ", length(prob.p), " parameters)")
end

"""
$(TYPEDEF)

Local optimal experimental design for a [`StaticProblem`](@ref): `npoints` candidate
experiments with input vectors `xᵢ` (array-valued; any dimension) and sampling
weights `wᵢ ∈ [0, max_replicates]`. The information matrix is the weighted sum
```math
F = F_{\\mathrm{init}} + \\sum_i w_i \\, J_i^\\top J_i,
\\qquad J_i = \\frac{\\partial f}{\\partial p_{\\mathrm{est}}}(x_i, p),
```
with all outputs of one experiment sharing its weight, as for the measurements of
an [`OEDLayer`](@ref). There is no solve: each `Jᵢ` is one forward-mode Jacobian of
the model, independent across points. The nominal parameters stay fixed; `params`
selects the estimated ones (indices or symbols; default all).

Parameters hold `design` (a `d × npoints` matrix of inputs, bounded by the
problem's input bounds) and `weights` (`npoints` entries in `[0, max_replicates]`).
`npoints` must be at least `n_s / n_y` (estimated parameters over outputs per
experiment), because each experiment adds information of rank at most `n_y`; the
constructor throws otherwise. An optimal design never needs more than
`n_s (n_s + 1) / 2` distinct points (Carathéodory), and usually needs far fewer
(`n_s` for many models); fewer candidates than that restrict the design to that
many support points. Surplus candidates receive weight zero.

Initial inputs are drawn uniformly inside finite bounds. Along components that are
unbounded or bounded on one side they are spread around the nominal input (clamped
into the bounds), because identical points give a singular information matrix. Evaluation returns `(trajectory, st)`; state holds the prior
`F_init`, which [`fisher_information`](@ref) adds once. With `max_replicates = 1` a
weight is a relaxed yes/no decision for its point; larger values allow replicates.

Use it like an `OEDLayer`: `OptimizationProblem(layer, DCriterion(); M = [budget])`
with the budget limiting the summed weights (one budget; the information is linear
in the weights), and `integer_weights = true` for exact designs.

# Fields
$(FIELDS)
"""
struct StaticOEDLayer{NS, P, S, L, T} <: LuxCore.AbstractLuxLayer
    "The static model carrier."
    problem::P
    "The symbolic container with input names and bounds."
    sys::S
    "Estimated parameter indices, in information-matrix order."
    params::Vector{Int}
    "Position of each parameter within `params`, or zero when it is not estimated."
    position::Vector{Int}
    "Number of candidate experiments."
    npoints::Int
    "Lower bound of each input component."
    lower::L
    "Upper bound of each input component."
    upper::L
    "Upper bound of each sampling weight."
    max_replicates::T
end

function StaticOEDLayer{NS}(
        problem::P, sys::S, params, position, npoints, lower::L, upper::L, max_replicates::T,
    ) where {NS, P, S, L, T}
    return StaticOEDLayer{NS, P, S, L, T}(problem, sys, params, position, npoints, lower, upper, max_replicates)
end

function StaticOEDLayer(
        problem::StaticProblem, npoints::Integer;
        params = eachindex(problem.p), max_replicates::Real = 1,
    )
    npoints > 0 || throw(ArgumentError("The number of experiments must be positive."))
    max_replicates > 0 || throw(ArgumentError("max_replicates must be positive."))
    sys = problem.sys
    selected = [key isa Integer ? Int(key) : SymbolicIndexingInterface.parameter_index(sys, key) for key in params]
    !isempty(selected) && allunique(selected) && all(i -> i isa Integer && i in eachindex(problem.p), selected) ||
        throw(ArgumentError("Select valid, unique parameter indices or symbols."))
    selected = Int.(selected)
    # Each experiment adds information of rank at most `n_y`: fewer than `n_s / n_y`
    # experiments make the information matrix singular for every design.
    n_outputs = length(observation_values(problem.f(problem.x0, problem.p)))
    npoints * n_outputs >= length(selected) || throw(
        ArgumentError(
            "$npoints experiment(s) with $n_outputs output(s) give information of rank at most " *
                "$(npoints * n_outputs), below the $(length(selected)) estimated parameters; " *
                "use at least $(cld(length(selected), n_outputs)) experiments."
        )
    )
    position = zeros(Int, length(problem.p))
    position[selected] .= eachindex(selected)
    names = SymbolicIndexingInterface.variable_symbols(sys)
    bounds = map(name -> get_bounds(sys, name), names)
    lower = float.(first.(bounds))
    upper = float.(last.(bounds))
    return StaticOEDLayer{length(selected)}(problem, sys, selected, position, Int(npoints), lower, upper, float(max_replicates))
end

SymbolicIndexingInterface.symbolic_container(layer::StaticOEDLayer) = layer.sys

function LuxCore.initialparameters(rng::Random.AbstractRNG, layer::StaticOEDLayer)
    x0 = layer.problem.x0
    design = [
        initial_input(rng, x0[k], layer.lower[k], layer.upper[k])
            for k in eachindex(x0), _ in 1:layer.npoints
    ]
    return (; design, weights = ones(eltype(design), layer.npoints))
end
# Starting value of one input component for one candidate. A box is sampled uniformly.
# Otherwise the candidates are spread around `x0`, clamped into the bounds, with a
# standard deviation of `max(|x0|, 1)`, and reflected at a finite bound: starting every
# candidate at `x0` would make them coincide, and the information matrix singular.
function initial_input(rng, x0k, lower, upper)
    isfinite(lower) && isfinite(upper) && return lower + (upper - lower) * rand(rng)
    center = clamp(float(x0k), lower, upper)
    value = center + max(abs(center), one(center)) * randn(rng)
    value < lower && (value = lower + (lower - value))
    value > upper && (value = upper - (value - upper))
    return value
end

function LuxCore.initialstates(::Random.AbstractRNG, layer::StaticOEDLayer)
    ns = length(layer.params)
    return (; F_init = zeros(eltype(layer.problem.p), ns, ns))
end
LuxCore.statelength(layer::StaticOEDLayer) = length(layer.params)^2

"""
$(TYPEDEF)

The result of evaluating a [`StaticOEDLayer`](@ref): one output Jacobian with respect
to the estimated parameters per experiment, the sampling weights, and the Lux
state carrying the prior information.

# Fields
$(FIELDS)
"""
struct StaticTrajectory{J, W, S}
    "Per-experiment `n_y × n_s` Jacobians of the model outputs."
    jacobians::J
    "The sampling weights."
    weights::W
    "The state at evaluation, holding `F_init`."
    st::S
end

# Full parameter vector with the estimated entries replaced by `θ`. Built without
# mutation so every AD backend differentiates through it.
function embed_parameters(layer::StaticOEDLayer, θ)
    p0 = layer.problem.p
    T = promote_type(eltype(p0), eltype(θ))
    return T[layer.position[k] == 0 ? convert(T, p0[k]) : θ[layer.position[k]] for k in eachindex(p0)]
end

# `ForwardDiff.jacobian` picks its chunk size from the runtime length of `θ`, which
# makes the result uninferrable; the layer's type fixes it instead.
estimation_chunk(::StaticOEDLayer{NS}) where {NS} = ForwardDiff.Chunk{min(NS, 12)}()

function observation_jacobian(layer::StaticOEDLayer, x, θ)
    model = estimated -> observation_values(layer.problem.f(x, embed_parameters(layer, estimated)))
    return ForwardDiff.jacobian(model, θ, ForwardDiff.JacobianConfig(model, θ, estimation_chunk(layer)))
end

# Zygote cannot track a closure's captured input through `ForwardDiff.jacobian` (it
# falls back to forward-over-forward and silently drops the input gradient), so the
# reverse rule is explicit: the cotangent of the Jacobian pulls back to the input
# as the gradient of `⟨ΔJ, J(x)⟩`, one more forward sweep over the input. The
# nominal estimated parameters `θ` are fixed data, not design variables.
function ChainRulesCore.rrule(::typeof(observation_jacobian), layer::StaticOEDLayer, x, θ)
    J = observation_jacobian(layer, x, θ)
    function observation_jacobian_pullback(ΔJ)
        ΔJ isa AbstractZero && return NoTangent(), NoTangent(), NoTangent(), NoTangent()
        cotangent = ChainRulesCore.unthunk(ΔJ)
        Δx = ForwardDiff.gradient(x) do input
            return sum(cotangent .* observation_jacobian(layer, input, θ))
        end
        return NoTangent(), NoTangent(), Δx, NoTangent()
    end
    return J, observation_jacobian_pullback
end

# Buffer for in-place user constraints `f!(res, traj)`: the element type follows the
# weights and the Jacobians, so it holds AD values as well.
function Corleone.constraint_buffer(traj::StaticTrajectory, n)
    T = promote_type(eltype(traj.weights), eltype(first(traj.jacobians)))
    return similar(traj.weights, T, n)
end

function (layer::StaticOEDLayer)(::Any, ps, st)
    θ = layer.problem.p[layer.params]
    design = ps.design
    jacobians = [observation_jacobian(layer, design[:, i], θ) for i in 1:layer.npoints]
    return StaticTrajectory(jacobians, ps.weights, st), st
end

"""
$(SIGNATURES)

Return the information matrix of a static design without another evaluation:
`F_init + Σᵢ wᵢ JᵢᵀJᵢ`. The prior is the trajectory's `st.F_init`, included once
unless `add_initial = false`. The four-argument form evaluates once and returns
`(F, next_st)`.
"""
function fisher_information(::StaticOEDLayer, traj::StaticTrajectory; add_initial = true)
    F = sum(w * (J' * J) for (w, J) in zip(traj.weights, traj.jacobians))
    return add_initial ? F + traj.st.F_init : F
end
function fisher_information(layer::StaticOEDLayer, x, ps, st; add_initial = true)
    traj, next_st = layer(x, ps, st)
    return fisher_information(layer, traj; add_initial), next_st
end

# One budget: the summed weights (the information is linear in each weight).
n_observed(::StaticOEDLayer) = 1
sampling_sums(::StaticOEDLayer, traj::StaticTrajectory) = [sum(traj.weights)]
sampling_sums(::StaticOEDLayer, x, ps, st) = [sum(ps.weights)]
function sampling_sums!(res, layer::StaticOEDLayer, args...)
    length(res) >= n_observed(layer) || throw(DimensionMismatch("Expected $(n_observed(layer)) sampling budgets."))
    copyto!(res, sampling_sums(layer, args...))
    return res
end

# Optimization-bridge hooks: a static design has no shooting structure.
Corleone.get_number_of_shooting_constraints(::StaticOEDLayer, ps, st) = 0
Corleone.optimization_matching(::StaticOEDLayer, ::StaticTrajectory) = Float64[]
Corleone.optimization_matching!(res, ::StaticOEDLayer, ::StaticTrajectory) = res
Corleone.optimization_times(::StaticTrajectory) = nothing

function Corleone.get_lower_bound(layer::StaticOEDLayer, ps, st = nothing)
    return (; design = repeat(layer.lower, 1, layer.npoints), weights = zeros(layer.npoints))
end
function Corleone.get_upper_bound(layer::StaticOEDLayer, ps, st = nothing)
    return (; design = repeat(layer.upper, 1, layer.npoints), weights = fill(layer.max_replicates, layer.npoints))
end

function sampling_integrality!(mask, ::StaticOEDLayer)
    mask.weights .= true
    return mask
end

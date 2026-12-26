# Split user bounds into one entry per constraint so that the sampling budgets can
# be appended. Follows Corleone's conventions, including a bare or wrapped bound
# for a single constraint.
function user_bound_entries(bounds, n)
    bounds isa Union{Real, Tuple, AbstractVector} || throw(ArgumentError("Constraint bounds must be real scalars or collections."))
    if n == 1
        bounds isa Real && return (bounds,)
        length(bounds) == 1 && first(bounds) isa Union{Tuple, AbstractVector} && return (first(bounds),)
        return (bounds,)
    end
    bounds isa Union{Tuple, AbstractVector} && length(bounds) == n ||
        throw(DimensionMismatch("Supply one top-level lcons/ucons entry per constraint ($n entries)."))
    return Tuple(bounds)
end

"""
$(SIGNATURES)

Prepare an OED objective with the root optimization facade. User constraints follow
Corleone's callback/expression and structured-bound conventions. Optional `M` adds
one upper budget per measurement, continuous then discrete, before the automatic
shooting equalities. Supply `ps` and `st` together to retain their current values.
For a single experiment the prepared model stores its augmented `ShootingLayer`;
for multiple experiments it stores the container. The objective
computes information from the same trajectory without an additional solve and
reads the current prior from the supplied state, not a prior captured at setup.

`M` must contain one nonnegative upper budget per measurement (not per observation
row). Multiple experiments concatenate experiment order; within each experiment,
continuous measurements precede discrete measurements. User constraint bounds
follow Corleone's scalar/vector/in-place callback and structured subtree rules.
Constraint order is user constraints, budgets, then automatic shooting equalities.
Multi-experiment timed expressions are unsupported; use named-trajectory callbacks.
Supply matching `lcons`/`ucons` for all user constraints.

Preparation predicts once to validate outputs and saved layout. Reprepare after
changing schedules, saved layout, or constraint output sizes. This constructor
needs neither Optimization.jl nor ComponentArrays.
"""
function Corleone.CorleoneDynamicOptProblem(
        oed::DesignLayer, criterion::AbstractCriterion = ACriterion(), constraints...;
        ps = nothing, st = nothing, rng = Random.default_rng(),
        M = nothing, lcons = nothing, ucons = nothing, kwargs...
    )
    isnothing(ps) == isnothing(st) || throw(ArgumentError("Supply ps and st together."))
    if isnothing(ps)
        ps, st = LuxCore.setup(rng, oed)
    end
    if !isnothing(M)
        length(M) == n_observed(oed) || throw(DimensionMismatch("Supply one sampling budget per measurement."))
        all(x -> x >= 0, M) || throw(ArgumentError("Sampling budgets must be nonnegative."))
        if !isempty(M)
            n = length(constraints)
            if n == 0
                isnothing(lcons) && isnothing(ucons) || throw(ArgumentError("Bounds were supplied without user constraints."))
                lcons, ucons = zeros(length(M)), collect(M)
            else
                (isnothing(lcons) || isnothing(ucons)) && throw(ArgumentError("Supply bounds for the user constraints."))
                lo = user_bound_entries(lcons, n)
                hi = user_bound_entries(ucons, n)
                lcons, ucons = (lo..., zeros(length(M))), (hi..., collect(M))
            end
            constraints = (constraints..., trajectory -> sampling_sums(oed, trajectory))
        end
    end
    return CorleoneDynamicOptProblem(
        optimization_layer(oed), design_objective(oed, criterion), constraints...;
        ps, st, lcons, ucons, kwargs...
    )
end

# What the optimization bridge runs, and how a criterion reads its prediction.
optimization_layer(oed::OEDLayer) = oed.shooting
optimization_layer(oed::Union{MultiExperimentLayer, StaticOEDLayer}) = oed
design_objective(oed::Union{OEDLayer, StaticOEDLayer}, criterion) =
    trajectory -> criterion(fisher_information(oed, trajectory))
design_objective(oed::MultiExperimentLayer, criterion) =
    (trajectories, state) -> criterion(experiment_information(oed, trajectories) + state.F_init)


"""
$(SIGNATURES)

Prepare an OED model and use Corleone's SciMLBase optimization bridge. Optional `M`
adds budgets in experiment order (continuous then discrete); shooting equalities
follow user constraints and budgets. `integer_weights=true` marks measurement
weights only and works with any vectorizer implementing `pack`. It requires an
integer-capable solver; continuous solvers do not enforce binary decisions merely
because a mask is present. Physical controls and shooting variables are excluded
from the mask. Supply `ps`/`st` together, or omit both to run setup once.

`AD=AutoForwardDiff()` selects the default outer differentiation backend.
`pack(vectorize, parameters)` must flatten parameters, variable bounds, and masks
in the same order and reconstruct named access from the current optimizer vector.
The default vectorizer requires Corleone's loaded ComponentArrays extension;
a custom `vectorize` implementation does not. SciMLBase constructs the problem
without importing Optimization.jl; a solver frontend is needed to solve it.
Extra keywords go to the shared optimization bridge. See
[optimization and vectorization](@ref oed_optimization).
"""
function SciMLBase.OptimizationProblem(
        layer::DesignLayer, criterion::AbstractCriterion;
        AD = AutoForwardDiff(), vectorize = default_vectorizer(),
        ps = nothing, st = nothing, rng = Random.default_rng(), M = nothing,
        integer_weights::Bool = false, constraints = (), lcons = nothing, ucons = nothing,
        kwargs...
    )
    model = CorleoneDynamicOptProblem(layer, criterion, constraints...; ps, st, rng, M, lcons, ucons)
    if integer_weights
        mask = sampling_integrality!(get_integrality(nothing, model.ps), layer)
        packed, _ = pack(vectorize, mask)
        return SciMLBase.OptimizationProblem(model, AD; vectorize, int = Bool.(packed), kwargs...)
    end
    return SciMLBase.OptimizationProblem(model, AD; vectorize, kwargs...)
end

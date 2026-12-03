module CorleoneInverseLikelihoodProfilerExtension

using CorleoneInverse: ParameterEstimate
using SciMLBase: OptimizationProblem
import LikelihoodProfiler: ProfileLikelihoodProblem, ParameterTarget

"""
    ProfileLikelihoodProblem(problem::OptimizationProblem, estimate::ParameterEstimate;
        idxs = nothing, include_controls = false, profile_lower = nothing,
        profile_upper = nothing, conf_level = estimate.level, kwargs...)

Profile a fitted CorleoneInverse model using its original optimization problem.
The estimate must have been constructed from the same model and packed layout.
Uses the retained internal optimum, including for transformed parameters.
By default, profile every tunable value except controls; controls remain free
nuisance parameters. Set `include_controls = true` to profile all values, or
pass `idxs` (an integer or a vector of packed integer indices, including
controls) to select parameters explicitly.
If control metadata is unavailable, supply `idxs` or `include_controls = true`.

`profile_lower` and `profile_upper` are scalars, applied to every selected
parameter, or vectors with one entry per selected parameter in the order of
`idxs`. When omitted, they are taken from the optimization bounds of the
selected parameters. Profile bounds and results use internal coordinates.
Supply finite profile bounds when the optimization bounds are infinite.
Profile bounds must lie within the selected parameters' optimization bounds.

`conf_level` defaults to the estimate's confidence level and is converted to
`Float64` for the dependency. Remaining keywords, such as `df` and `threshold`,
are forwarded to LikelihoodProfiler.
General constraints, including shooting equalities, are rejected because the
upstream profilers do not reliably preserve their feasibility. Box constraints
are supported. Integer constraints on either profiled or nuisance parameters
are rejected. The objective is used unchanged: construct it on the likelihood
scale required by LikelihoodProfiler and choose a matching `threshold` when needed.
"""
function ProfileLikelihoodProblem(
        problem::OptimizationProblem, estimate::ParameterEstimate;
        idxs = nothing, include_controls::Bool = false,
        profile_lower = nothing, profile_upper = nothing,
        conf_level = estimate.level, kwargs...
    )
    isnothing(estimate.internal_x) && throw(
        ArgumentError(
            "Profiling requires an estimate constructed from a model and fitted vector."
        )
    )
    n = length(estimate.internal_x)
    length(problem.u0) == n || throw(
        DimensionMismatch(
            "The optimization problem and estimate must have the same packed parameter layout."
        )
    )
    isnothing(problem.f.cons) || throw(
        ArgumentError(
            "LikelihoodProfiler integration does not support general constraints, including shooting equalities."
        )
    )
    isnothing(problem.int) || !any(problem.int) || throw(
        ArgumentError(
            "LikelihoodProfiler integration does not support integer constraints on profiled or nuisance parameters."
        )
    )
    selected = profile_indices(estimate, idxs, include_controls)
    all(in(1:n), selected) || throw(ArgumentError("Profile indices must lie within 1:$n."))
    # Align bounds with the selection here. Upstream reindexes any bound vector
    # of full packed length, which permutes selection-ordered bounds when every
    # parameter is selected in a different order.
    lower_bounds = isnothing(problem.lb) ? fill(-Inf, n) : problem.lb
    upper_bounds = isnothing(problem.ub) ? fill(Inf, n) : problem.ub
    lower = selection_bounds(profile_lower, lower_bounds, selected, "profile_lower")
    upper = selection_bounds(profile_upper, upper_bounds, selected, "profile_upper")
    for (index, lo, hi) in zip(selected, lower, upper)
        lower_bounds[index] <= lo <= hi <= upper_bounds[index] || throw(
            ArgumentError("Profile bounds for packed index $index must lie within its optimization bounds.")
        )
    end
    target = ParameterTarget(; idxs = selected, profile_lower = lower, profile_upper = upper)
    return ProfileLikelihoodProblem(
        problem, copy(estimate.internal_x), target; conf_level = Float64(conf_level), kwargs...
    )
end

function profile_indices(estimate, idxs, include_controls)
    idxs isa Integer && return [Int(idxs)]
    idxs isa AbstractVector{<:Integer} && return Int.(collect(idxs))
    isnothing(idxs) || throw(
        ArgumentError("`idxs` must be a packed integer index or a vector of packed integer indices.")
    )
    include_controls && return collect(eachindex(estimate.internal_x))
    isnothing(estimate.control_indices) && throw(
        ArgumentError(
            "Default control exclusion requires control metadata; pass idxs or include_controls = true."
        )
    )
    selected = setdiff(eachindex(estimate.internal_x), estimate.control_indices)
    isempty(selected) && throw(
        ArgumentError(
            "No non-control parameters to profile; pass idxs or include_controls = true."
        )
    )
    return selected
end

selection_bounds(::Nothing, bounds, selected, name) = bounds[selected]
selection_bounds(value::Real, bounds, selected, name) = fill(value, length(selected))
function selection_bounds(values::AbstractVector{<:Real}, bounds, selected, name)
    length(values) == length(selected) || throw(
        DimensionMismatch("`$name` must have one entry per selected parameter, in the order of `idxs`.")
    )
    return collect(values)
end

end

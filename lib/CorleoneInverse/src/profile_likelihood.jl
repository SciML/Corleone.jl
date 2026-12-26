"""
$(TYPEDEF)

Profile likelihoods of selected packed parameters in internal optimizer
coordinates, returned by [`profile_likelihood`](@ref).

# Fields
$(FIELDS)
"""
@concrete terse struct ProfileLikelihoodResult
    "The profiled packed indices, in the selected order."
    idxs
    "The `(left, right)` confidence interval endpoints of each profile, with `nothing` for an endpoint that was not reached."
    endpoints
    "The `(x, objective, parameters)` profile curve of each selected parameter."
    curves
    "The objective increase that defines the confidence interval."
    threshold
    "The confidence level."
    level
    "The solution returned by the profiling backend."
    solution
end

"""
$(SIGNATURES)

Profile the likelihood of a fitted model with the profiling `method` of a loaded
backend. Loading LikelihoodProfiler enables its `OptimizationProfiler`,
`IntegrationProfiler`, `CICOProfiler`, and `QuadraticApproxProfiler`; `CICOProfiler`
also requires loading CICOBase. `problem` is the
`OptimizationProblem` and `estimate` the [`ParameterEstimate`](@ref) of the same
fitted model and packed layout. Returns a [`ProfileLikelihoodResult`](@ref).

The objective must be the negative log-likelihood, such as a model constructed
with `reducer = negative_log_likelihood`, or with `reducer = x -> sum(x) / 2` and
known noise scales. Profiling starts at the
retained internal optimum, so bounds, endpoints, and curves are in internal
optimizer coordinates, also for transformed parameters. The objective and its
box bounds are used unchanged.

By default every tunable value except the controls is profiled, and controls
remain free nuisance parameters. Set `include_controls = true` to profile all
values, or pass `idxs` as a packed integer index or vector of packed indices,
which may include controls. Estimates without control metadata require `idxs`
or `include_controls = true`.

`profile_lower` and `profile_upper` are scalars for every selected parameter or
vectors with one entry per selected parameter, in the order of `idxs`. Omitted
bounds are taken from the optimization bounds of the selected parameters, so
supply finite bounds when those are infinite. Profile bounds must lie within the
optimization bounds.

The confidence interval is where the objective rises by `threshold` above its
optimum, by default half the `conf_level` quantile of the chi-squared
distribution with `df` degrees of freedom. The stepwise `OptimizationProfiler`
locates these crossings directly; other methods approximate them, so their
endpoints can differ. The remaining keywords, such as `maxiters`, are passed to
the backend's solver.

General constraints, including multiple-shooting equalities, and active integer
constraints on profiled or nuisance parameters are rejected.
"""
function profile_likelihood(
        problem::SciMLBase.OptimizationProblem, estimate::ParameterEstimate, method;
        idxs::Union{Nothing, Integer, AbstractVector{<:Integer}} = nothing, include_controls::Bool = false,
        profile_lower = nothing, profile_upper = nothing,
        conf_level::Real = estimate.level, df::Integer = 1,
        threshold::Union{Nothing, Real} = nothing, kwargs...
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
            "Likelihood profiling does not support general constraints, including shooting equalities."
        )
    )
    isnothing(problem.int) || !any(problem.int) || throw(
        ArgumentError(
            "Likelihood profiling does not support integer constraints on profiled or nuisance parameters."
        )
    )
    0 < conf_level < 1 || throw(ArgumentError("`conf_level` must lie in (0, 1)."))
    df > 0 || throw(ArgumentError("`df` must be positive."))
    threshold = float(something(threshold, quantile(Chisq(df), conf_level) / 2))
    threshold > 0 || throw(ArgumentError("`threshold` must be positive."))
    selected = profile_indices(estimate, idxs, include_controls)
    isempty(selected) && throw(ArgumentError("`idxs` must select at least one parameter."))
    allunique(selected) || throw(ArgumentError("`idxs` must not repeat a parameter."))
    lower_bounds = isnothing(problem.lb) ? fill(-Inf, n) : problem.lb
    upper_bounds = isnothing(problem.ub) ? fill(Inf, n) : problem.ub
    lower = selection_bounds(profile_lower, lower_bounds, selected, "profile_lower")
    upper = selection_bounds(profile_upper, upper_bounds, selected, "profile_upper")
    for (index, lo, hi) in zip(selected, lower, upper)
        isfinite(lo) || throw(
            ArgumentError("The lower profile bound for packed index $index must be finite; pass a finite profile_lower.")
        )
        isfinite(hi) || throw(
            ArgumentError("The upper profile bound for packed index $index must be finite; pass a finite profile_upper.")
        )
        lower_bounds[index] <= lo <= hi <= upper_bounds[index] || throw(
            ArgumentError("Profile bounds for packed index $index must lie within its optimization bounds.")
        )
    end
    endpoints, curves, solution = profile_backend(
        method, problem, copy(estimate.internal_x), selected, lower, upper, threshold; kwargs...
    )
    return ProfileLikelihoodResult(selected, endpoints, curves, threshold, conf_level, solution)
end

# Backends implement this for their method types and return the endpoints and
# curves in selection order together with their raw solution.
function profile_backend(method, problem, x, idxs, lower, upper, threshold; kwargs...)
    hint = if isnothing(Base.get_extension(@__MODULE__, :CorleoneInverseLikelihoodProfilerExtension))
        "Load LikelihoodProfiler and pass one of its methods, such as `OptimizationProfiler`."
    else
        "LikelihoodProfiler supports `OptimizationProfiler`, `IntegrationProfiler`, `CICOProfiler`, and `QuadraticApproxProfiler`."
    end
    throw(ArgumentError("No likelihood-profiling backend supports $(typeof(method)). $hint"))
end

function profile_indices(estimate, idxs, include_controls)
    isnothing(idxs) || !include_controls || throw(
        ArgumentError("Pass either `idxs` or `include_controls = true`, not both.")
    )
    if !isnothing(idxs)
        any(index -> index isa Bool, idxs) && throw(
            TypeError(:profile_likelihood, "idxs", Union{Signed, Unsigned}, true)
        )
        n = length(estimate.internal_x)
        all(in(1:n), idxs) || throw(ArgumentError("Profile indices must lie within 1:$n."))
        return idxs isa Integer ? [Int(idxs)] : Int.(collect(idxs))
    end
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

selection_bounds(::Nothing, bounds, selected, name) = collect(bounds[selected])
selection_bounds(value::Real, bounds, selected, name) = fill(value, length(selected))
function selection_bounds(values::AbstractVector{<:Real}, bounds, selected, name)
    length(values) == length(selected) || throw(
        DimensionMismatch("`$name` must have one entry per selected parameter, in the order of `idxs`.")
    )
    return collect(values)
end

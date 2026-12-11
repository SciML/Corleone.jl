# estimate_parameters: least-squares fits of parameters and initial states to data.

"""
    Unknown

A parameter or initial state to estimate.
"""
struct Unknown
    name::Symbol
    is_state::Bool
    index::Int
    initial::Float64
    lower::Float64
    upper::Float64
end

function parse_unknowns(model::ModelSpec, object)
    require_object(object, "estimate")
    isempty(object) && input_error("estimate must name at least one parameter or initial state.")
    return map(collect(object)) do (key, raw)
        what = "The estimated quantity \"$(key)\""
        sym = Symbol(key)
        is_state = sym in model.states
        is_state || sym in model.parameters ||
            input_error("$(what) is neither a parameter nor a state of the model.")
        index = name_index(is_state ? model.states : model.parameters, key, is_state ? "state" : "parameter", what)
        spec = isnothing(raw) ? Dict{String, Any}() : require_object(raw, what)
        lower, upper = read_bounds(spec, what)
        nominal = is_state ? model.initial[index] : model.values[index]
        guess = to_float(getfield_or(spec, "initial", default_guess(nominal, lower, upper)), "$(what) initial")
        lower <= guess <= upper || input_error("$(what): the initial guess $(guess) lies outside [$(lower), $(upper)].")
        Unknown(sym, is_state, index, guess, lower, upper)
    end
end

function unknown_annotation(model::ModelSpec, unknown::Unknown)
    if unknown.is_state
        return Tunable(
            unknown.name; kind = Val(:variable), default = unknown.initial,
            lowerbound = unknown.lower, upperbound = unknown.upper
        ) => [model.tspan[1]]
    end
    return Tunable(
        unknown.name; kind = Val(:parameter), default = unknown.initial,
        lowerbound = unknown.lower, upperbound = unknown.upper
    ) => nothing
end

"""
    ObservationSpec

One measured quantity of one experiment.
"""
struct ObservationSpec
    label::String
    selector::Any
    source::Any
    times::Vector{Float64}
    values::Vector{Float64}
    sigma::Union{Nothing, Vector{Float64}}
end

function parse_observation(model::ModelSpec, spec, what::AbstractString)
    spec = require_object(spec, what)
    source = require(spec, "observable", what)
    ex = parse_expression(source, "$(what) observable")
    check_dynamic(ex, scope(model), "$(what) observable")
    selector = ex isa Symbol && ex in model.states ? ex : expand_definitions(ex, scope(model))
    times = to_floats(require(spec, "times", what), "$(what) times")
    values = to_floats(require(spec, "values", what), "$(what) values")
    isempty(times) && input_error("$(what) has no data.")
    length(times) == length(values) || input_error("$(what): times and values must have the same length.")
    all(t -> model.tspan[1] <= t <= model.tspan[2], times) ||
        input_error("$(what): all times must lie inside the model's time span $(model.tspan).")
    issorted(times) || input_error("$(what): times must be sorted in increasing order.")
    sigma = nothing
    if haskey(spec, "sigma") && !isnothing(spec["sigma"])
        sigma = spec["sigma"] isa AbstractVector ? to_floats(spec["sigma"], "$(what) sigma") :
            fill(to_float(spec["sigma"], "$(what) sigma"), length(times))
        length(sigma) == length(times) || input_error("$(what): sigma must be one number or one value per data point.")
        all(>(0), sigma) || input_error("$(what): sigma must be positive.")
    end
    return ObservationSpec(string(source), selector, ex, times, values, sigma)
end

"""
    ExperimentSpec

The data of one experiment, with its initial conditions and parameter overrides.
"""
struct ExperimentSpec
    name::String
    model::ModelSpec
    observations::Vector{ObservationSpec}
end

function parse_experiments(model::ModelSpec, raw)
    raw isa AbstractVector && !isempty(raw) || input_error("experiments must be a non-empty array.")
    return map(enumerate(raw)) do (i, spec)
        what = "Experiment $(i)"
        spec = require_object(spec, what)
        name = string(getfield_or(spec, "name", "experiment_$(i)"))
        local_model = override_values(model, getfield_or(spec, "initial_conditions", nothing), "state")
        observations = getfield_or(spec, "observations", nothing)
        observations isa AbstractVector && !isempty(observations) || input_error("$(what) needs a non-empty observations array.")
        parsed = [parse_observation(local_model, o, "$(what), observation $(j)") for (j, o) in enumerate(observations)]
        ExperimentSpec(name, local_model, parsed)
    end
end

function corleone_experiment(experiment::ExperimentSpec)
    pairs = map(experiment.observations) do o
        o.selector => (isnothing(o.sigma) ? (o.times, o.values) : (o.times, o.values, o.sigma))
    end
    return Experiment(pairs...; u0 = copy(experiment.model.initial))
end

"""
    packed_labels(layer, ps, st, unknowns)

Match each entry of the packed optimization vector to an unknown by perturbing it
and checking which parameter or initial state changes.
"""
function packed_labels(layer, ps, st, unknowns::Vector{Unknown}, model::ModelSpec)
    v, reconstruct = pack(default_vectorizer(), ps)
    base = probe_values(layer, reconstruct(copy(v)), st, unknowns, model)
    return map(eachindex(v)) do i
        w = copy(v)
        w[i] += 0.1 * max(1.0, abs(w[i]))
        changed = findfirst(abs.(probe_values(layer, reconstruct(w), st, unknowns, model) .- base) .> 0)
        isnothing(changed) && error("Could not match optimization variable $(i) to an estimated quantity.")
        unknowns[changed]
    end
end

function probe_values(layer, ps, st, unknowns, model)
    trajectory, _ = layer(nothing, ps, merge(st, (; saveat = [model.tspan[1]])))
    return map(unknowns) do u
        u.is_state ? Float64(first(trajectory.u)[u.index]) : Float64(first(trajectory[u.name]))
    end
end

function run_estimate_parameters(request::AbstractDict)
    model = parse_model(require(request, "model", "The request"))
    model = override_values(model, getfield_or(request, "parameters", nothing), "parameter")
    unknowns = parse_unknowns(model, require(request, "estimate", "The request"))
    experiments = parse_experiments(model, require(request, "experiments", "The request"))
    weighted = [!isnothing(o.sigma) for e in experiments for o in e.observations]
    all(weighted) || !any(weighted) ||
        input_error("Give sigma for every observation or for none. Without sigma, the noise level is estimated from the residuals.")
    any(u -> u.is_state, unknowns) && length(experiments) > 1 &&
        input_error("Estimating initial states is supported for a single experiment only; give each experiment's initial_conditions instead.")
    level = to_float(getfield_or(request, "confidence_level", 0.95), "confidence_level")
    0 < level < 1 || input_error("confidence_level must lie between 0 and 1.")

    estimated = Set(u.name for u in unknowns if !u.is_state)
    annotations = [fixed_annotations(model, estimated); [unknown_annotation(model, u) for u in unknowns]]
    layer = ShootingLayer(ode_problem(model), solver(model), annotations...)
    ps, st = LuxCore.setup(Xoshiro(0), layer)
    data = Tuple(corleone_experiment(e) for e in experiments)
    dynamic = CorleoneDynamicOptProblem(layer, length(data) == 1 ? only(data) : data; ps, st)
    max_iterations = getfield_or(request, "max_iterations", 200)
    max_iterations isa Integer && max_iterations > 0 || input_error("max_iterations must be a positive integer.")
    fit = solve(NonlinearLeastSquaresProblem(dynamic), LevenbergMarquardt(); maxiters = max_iterations, abstol = 1.0e-10, reltol = 1.0e-10)
    estimate = parameter_statistics(dynamic, fit; α = 1 - level)
    labels = packed_labels(layer, ps, st, unknowns, model)

    sd = estimate.std_errors
    correlation = estimate.covariance ./ (sd * sd')
    names = [u.is_state ? "$(u.name)(t0)" : String(u.name) for u in labels]
    estimates = Dict(
        name => (;
            value = estimate.x[i],
            std_error = sd[i],
            relative_std_error = sd[i] / abs(estimate.x[i]),
            confidence_interval = collect(estimate.confidence_intervals[i]),
            at_bound = isapprox(estimate.x[i], labels[i].lower; rtol = 1.0e-6) || isapprox(estimate.x[i], labels[i].upper; rtol = 1.0e-6),
        ) for (i, name) in enumerate(names)
    )
    fitted = refit_model(model, labels, estimate.x)
    return (;
        status = string(fit.retcode),
        success = successful_retcode(fit),
        estimates,
        parameter_order = names,
        correlation,
        residual_sum_of_squares = estimate.rss,
        degrees_of_freedom = estimate.dof,
        confidence_level = level,
        noise_model = all(weighted) ? "given sigma (weighted least squares)" : "unknown noise, estimated from the residuals",
        warnings = estimation_warnings(names, estimate, correlation, labels),
        fit = [experiment_fit(fitted, e) for e in experiments],
    )
end

"""
    parameter_statistics(dynamic, fit; α)

Standard errors, covariance and confidence intervals of a least-squares fit. When the
parameters are not identifiable, the Gauss-Newton matrix is singular and its numerical
inverse can have a negative diagonal; the statistics are then reported as unbounded.
"""
function parameter_statistics(dynamic, fit; α)
    try
        return ParameterEstimate(dynamic, fit.u; α)
    catch err
        err isa Union{DomainError, SingularException, LAPACKException} || rethrow()
        n = length(fit.u)
        return (;
            x = fit.u, std_errors = fill(Inf, n), covariance = fill(NaN, n, n),
            confidence_intervals = fill((-Inf, Inf), n), rss = sum(abs2, fit.resid), dof = length(fit.resid) - n,
        )
    end
end

function refit_model(model::ModelSpec, labels::Vector{Unknown}, x)
    values = copy(model.values)
    for (u, value) in zip(labels, x)
        u.is_state || (values[u.index] = value)
    end
    return with_values(model; values), Dict(u.index => value for (u, value) in zip(labels, x) if u.is_state)
end

function experiment_fit((model, states)::Tuple, experiment::ExperimentSpec)
    initial = copy(experiment.model.initial)
    for (index, value) in states
        initial[index] = value
    end
    local_model = with_values(model; initial)
    times = sort!(unique!(reduce(vcat, (o.times for o in experiment.observations))))
    sampled = simulate_model(local_model, Schedule[], times)
    observations = map(experiment.observations) do o
        f = compile_function(local_model, o.source)
        predicted = [Float64(f(sampled[searchsortedfirst(times, t), :], local_model.values, t)) for t in o.times]
        residuals = o.values .- predicted
        (;
            observable = o.label, times = o.times, measured = o.values, predicted, residuals,
            rms_residual = sqrt(sum(abs2, residuals) / length(residuals)),
        )
    end
    return (; experiment = experiment.name, observations)
end

function estimation_warnings(names, estimate, correlation, labels)
    warnings = String[]
    singular = length(names) > 1 && !any(isfinite, estimate.std_errors)
    singular && push!(
        warnings,
        "The data do not determine all of $(join(names, ", ")) together: some combination of them has no effect on the fit, so no standard errors are available. Estimate fewer parameters, fix some to known values, or add measurements; design_experiment can suggest informative ones."
    )
    for (i, name) in enumerate(names)
        sd = estimate.std_errors[i]
        if !isfinite(sd)
            singular || push!(warnings, "$(name) is not identifiable from these data (infinite standard error).")
        elseif sd > abs(estimate.x[i])
            push!(warnings, "$(name) is poorly determined: its standard error exceeds its value.")
        end
        x = estimate.x[i]
        (isapprox(x, labels[i].lower; rtol = 1.0e-6) || isapprox(x, labels[i].upper; rtol = 1.0e-6)) &&
            push!(warnings, "$(name) ended at a bound; the confidence interval is not reliable. Widen the bounds or check the model.")
    end
    for i in eachindex(names), j in (i + 1):length(names)
        abs(correlation[i, j]) > 0.95 && push!(
            warnings,
            "$(names[i]) and $(names[j]) are strongly correlated ($(round(correlation[i, j]; digits = 3))); the data may only determine a combination of them. design_experiment can suggest more informative measurements."
        )
    end
    return warnings
end

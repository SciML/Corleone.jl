# design_experiment: choose measurement times (and optionally controls) that make
# the parameter estimates as precise as possible.

const CRITERIA = Dict(
    "D" => (DCriterion(), "D-optimal: maximizes det(F), shrinking the joint confidence region"),
    "A" => (ACriterion(), "A-optimal: minimizes trace(F⁻¹), the sum of the parameter variances"),
    "E" => (ECriterion(), "E-optimal: maximizes the smallest eigenvalue of F, improving the worst-determined direction"),
)

struct MeasurementSpec
    name::Symbol
    label::String
    source::Any
    times::Vector{Float64}
    sigma::Float64
    budget::Float64
end

function parse_measurements(model::ModelSpec, raw)
    raw isa AbstractVector && !isempty(raw) || input_error("measurements must be a non-empty array.")
    taken = Set{Symbol}([model.states; model.parameters; first.(model.definitions)])
    return map(enumerate(raw)) do (i, spec)
        what = "Measurement $(i)"
        spec = require_object(spec, what)
        source = require(spec, "observable", what)
        ex = parse_expression(source, "$(what) observable")
        check_dynamic(ex, scope(model), "$(what) observable")
        name = check_name(string(getfield_or(spec, "name", "measurement_$(i)")), "measurement")
        name in taken && input_error("$(what): the name \"$(name)\" is already used by the model or another measurement.")
        push!(taken, name)
        times = to_times(require(spec, "candidate_times", what), "$(what) candidate_times", model.tspan)
        isempty(times) && input_error("$(what) needs at least one candidate time.")
        sigma = to_float(getfield_or(spec, "sigma", 1.0), "$(what) sigma")
        sigma > 0 || input_error("$(what): sigma must be positive.")
        budget = to_float(getfield_or(spec, "max_samples", length(times)), "$(what) max_samples")
        budget > 0 || input_error("$(what): max_samples must be positive.")
        MeasurementSpec(name, string(source), ex, times, sigma, min(budget, length(times)))
    end
end

function oed_layer(model::ModelSpec, parameters::Vector{Int}, measurements, schedules)
    corleone_measurements = Tuple(
        DiscreteMeasurement(m.name, m.times, compile_function(model, :(($(m.source)) / $(m.sigma))))
            for m in measurements
    )
    annotations = [schedule_annotation(s; tunable = true) for s in schedules]
    return OEDLayer(
        ode_problem(model), solver(model), annotations...;
        params = parameters, measurements = corleone_measurements,
        controls = [s.index for s in schedules],
    )
end

"Measurement weights of a trajectory, by measurement and candidate time."
function sampling_weights(trajectory, measurements)
    return map(measurements) do m
        index = parameter_index(trajectory, m.name)
        # Interior-point solutions can sit marginally outside [0, 1].
        [clamp(Float64(parameter_values_at_time(trajectory, trajectory, t)[index]), 0.0, 1.0) for t in m.times]
    end
end

function information_summary(F, names)
    eigenvalues = eigvals(Symmetric(F))
    invertible = minimum(eigenvalues) > 1.0e-12 * max(maximum(eigenvalues), 1.0e-300)
    sd = invertible ? sqrt.(max.(diag(inv(Symmetric(F))), 0.0)) : fill(Inf, length(names))
    return (;
        fisher_information = F,
        predicted_std_errors = Dict(String(n) => s for (n, s) in zip(names, sd)),
        log10_det = invertible ? log10(det(Symmetric(F))) : -Inf,
        condition_number = invertible ? maximum(eigenvalues) / minimum(eigenvalues) : Inf,
    )
end

function run_design_experiment(request::AbstractDict)
    model = parse_model(require(request, "model", "The request"))
    model = override_values(model, getfield_or(request, "parameters", nothing), "parameter")
    raw_names = require(request, "estimate", "The request")
    raw_names isa AbstractVector && !isempty(raw_names) || input_error("estimate must be a non-empty array of parameter names.")
    names = Symbol.(raw_names)
    indices = [name_index(model.parameters, n, "parameter", "estimate") for n in raw_names]
    allunique(indices) || input_error("estimate lists a parameter twice.")
    schedules = parse_schedules(model, getfield_or(request, "controls", nothing); tunable = true)
    overlap = intersect(names, [s.name for s in schedules])
    isempty(overlap) || input_error("The parameters $(join(overlap, ", ")) cannot be both estimated and controlled.")
    measurements = parse_measurements(model, require(request, "measurements", "The request"))
    criterion_name = uppercase(string(getfield_or(request, "criterion", "D")))
    haskey(CRITERIA, criterion_name) || input_error("criterion must be \"D\", \"A\" or \"E\".")
    criterion, criterion_description = CRITERIA[criterion_name]

    oed = oed_layer(model, indices, measurements, schedules)
    ps, st = LuxCore.setup(Xoshiro(0), oed)
    _, reconstruct = pack(default_vectorizer(), ps)
    baseline, _ = fisher_information(oed, nothing, ps, st)
    budgets = [m.budget for m in measurements]
    optprob = OptimizationProblem(oed, criterion; ps, st, M = budgets)
    # Criteria such as 1/det(F) can be tiny or huge; scale the objective to order one
    # at the starting design so Ipopt's tolerances are meaningful.
    scale = abs(criterion(baseline))
    scale = isfinite(scale) && scale > 0 ? 1 / scale : 1.0
    result = solve(optprob, Ipopt.Optimizer(); ipopt_options(request)..., obj_scaling_factor = scale)
    ps_opt = reconstruct(result.u)
    trajectory, _ = oed(nothing, ps_opt, st)
    F = fisher_information(oed, trajectory)
    weights = sampling_weights(trajectory, measurements)
    controls = map(schedules) do s
        values = [clamp(Float64(parameter_values_at_time(trajectory, trajectory, t)[s.index]), s.lower, s.upper) for t in [model.tspan[1]; s.switch_times]]
        String(s.name) => schedule_result(Schedule(s.name, s.index, s.switch_times, values, s.lower, s.upper))
    end
    return (;
        status = string(result.retcode),
        success = successful_retcode(result),
        criterion = criterion_description,
        criterion_value = result.objective,
        estimated_parameters = String.(names),
        nominal_values = Dict(String(n) => model.values[i] for (n, i) in zip(names, indices)),
        measurements = [
            (;
                name = String(m.name), observable = m.label, sigma = m.sigma, max_samples = m.budget,
                candidate_times = m.times, weights = w,
                recommended_times = m.times[w .>= 0.5],
                samples_used = sum(w),
            ) for (m, w) in zip(measurements, weights)
        ],
        controls = Dict(controls),
        optimized_design = information_summary(F, names),
        baseline_design = information_summary(baseline, names),
        note = "The design is local: it is optimal for the nominal parameter values given in the model. Weights lie in [0, 1]; times with weight ≥ 0.5 are recommended. The baseline measures at every candidate time with the initial control guesses. Re-run the design with updated values after fitting new data.",
    )
end

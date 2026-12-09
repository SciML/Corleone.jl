# Piecewise-constant parameter schedules (controls) and shared layer helpers.

"""
    Schedule

A piecewise-constant parameter: `values[i]` holds on the `i`-th interval between
the sorted interior `switch_times`.
"""
struct Schedule
    name::Symbol
    index::Int
    switch_times::Vector{Float64}
    values::Vector{Float64}
    lower::Float64
    upper::Float64
end

value_at(schedule::Schedule, t::Real) = schedule.values[searchsortedlast(schedule.switch_times, t) + 1]

"""
    read_switch_times(model, spec, what; default_intervals)

Read interior switch times from `switch_times` or from a number of equal
`intervals`.
"""
function read_switch_times(model::ModelSpec, spec::AbstractDict, what::AbstractString; default_intervals::Integer)
    t0, tf = model.tspan
    if haskey(spec, "switch_times") && !isnothing(spec["switch_times"])
        haskey(spec, "intervals") && !isnothing(spec["intervals"]) &&
            input_error("$(what): give either switch_times or intervals, not both.")
        times = to_times(spec["switch_times"], "$(what) switch_times", model.tspan)
        all(t -> t0 < t < tf, times) || input_error("$(what): switch times must lie strictly inside the time span ($(t0), $(tf)).")
        return times
    end
    n = getfield_or(spec, "intervals", default_intervals)
    n isa Integer && 1 <= n <= 1000 || input_error("$(what): intervals must be an integer between 1 and 1000.")
    return collect(range(t0, tf; length = n + 1))[2:(end - 1)]
end

function interval_values(value, n::Integer, what::AbstractString)
    value isa AbstractVector || return fill(to_float(value, what), n)
    values = to_floats(value, what)
    length(values) == n || input_error("$(what) has $(length(values)) values, but the schedule has $(n) intervals.")
    return values
end

"""
    parse_schedules(model, object; tunable, default_intervals = 10)

Read a JSON object of controls. Fixed schedules (`tunable = false`) need `values`;
tunable ones accept `lower`, `upper` and an `initial` guess.
"""
function parse_schedules(model::ModelSpec, object; tunable::Bool, default_intervals::Integer = 10)
    isnothing(object) && return Schedule[]
    require_object(object, "controls")
    schedules = Schedule[]
    for (key, raw) in object
        what = "The control \"$(key)\""
        index = name_index(model.parameters, key, "parameter", what)
        spec = require_object(raw, what)
        times = read_switch_times(model, spec, what; default_intervals = tunable ? default_intervals : 1)
        n = length(times) + 1
        lower, upper = read_bounds(spec, what)
        if tunable
            guess = getfield_or(spec, "initial", default_guess(model.values[index], lower, upper))
            values = interval_values(guess, n, "$(what) initial")
        else
            values = interval_values(require(spec, "values", what), n, "$(what) values")
        end
        push!(schedules, Schedule(Symbol(key), index, times, clamp.(values, lower, upper), lower, upper))
    end
    return schedules
end

"""
    read_bounds(spec, what)

Optional `lower` and `upper` bounds; missing bounds are infinite.
"""
function read_bounds(spec::AbstractDict, what::AbstractString)
    lower = haskey(spec, "lower") && !isnothing(spec["lower"]) ? to_float(spec["lower"], "$(what) lower") : -Inf
    upper = haskey(spec, "upper") && !isnothing(spec["upper"]) ? to_float(spec["upper"], "$(what) upper") : Inf
    lower <= upper || input_error("$(what): lower must not exceed upper.")
    return lower, upper
end

"A starting value inside the bounds, preferring the model's nominal value."
function default_guess(nominal::Float64, lower::Float64, upper::Float64)
    lower <= nominal <= upper && return nominal
    isfinite(lower) && isfinite(upper) && return (lower + upper) / 2
    return clamp(nominal, lower, upper)
end

"""
    schedule_annotation(schedule; tunable)

The Corleone annotation for a schedule.
"""
function schedule_annotation(schedule::Schedule; tunable::Bool)
    grid = isempty(schedule.switch_times) ? nothing : schedule.switch_times
    if tunable
        return Tunable(
            schedule.name; kind = Val(:parameter), default = copy(schedule.values),
            lowerbound = schedule.lower, upperbound = schedule.upper
        ) => grid
    end
    return Constant(schedule.name; kind = Val(:parameter), default = copy(schedule.values)) => grid
end

"""
    fixed_annotations(model, excluded)

`Constant` annotations for every parameter not in `excluded`, so no parameter is
tuned unless a tool asks for it.
"""
function fixed_annotations(model::ModelSpec, excluded)
    return [Constant(name; kind = Val(:parameter)) => nothing for name in model.parameters if !(name in excluded)]
end

"""
    parameter_vector(model, schedules, t)

The parameter values at time `t`, with schedules applied.
"""
function parameter_vector(model::ModelSpec, schedules, t::Real)
    p = copy(model.values)
    for schedule in schedules
        p[schedule.index] = value_at(schedule, t)
    end
    return p
end

"""
    sample_trajectory(layer, ps, st, times, n_states)

Evaluate a shooting layer and return the sampled states as a matrix with one row
per time in `times`, plus the largest continuity violation between shooting
intervals.
"""
function sample_trajectory(layer, ps, st, times::Vector{Float64}, n_states::Integer)
    trajectory, _ = layer(nothing, ps, merge(st, (; saveat = times)))
    states = Matrix{Float64}(undef, length(times), n_states)
    for (row, time) in enumerate(times)
        index = findlast(t -> isapprox(t, time; atol = 1.0e-12, rtol = 1.0e-12), trajectory.t)
        isnothing(index) && input_error("The solver did not reach t = $(time). The model may be unstable or stiff; try \"solver\": \"stiff\".")
        states[row, :] .= view(trajectory.u[index], 1:n_states)
    end
    residuals = shooting_constraints(trajectory)
    violation = isempty(residuals) ? 0.0 : maximum(abs, residuals)
    return states, violation, trajectory
end

"""
    evaluate_outputs(model, outputs, times, states, schedules)

Evaluate named dynamic expressions on a sampled trajectory.
"""
function evaluate_outputs(model::ModelSpec, outputs, times, states, schedules)
    isnothing(outputs) && return Dict{String, Any}()
    require_object(outputs, "outputs")
    model_scope = scope(model)
    result = Dict{String, Any}()
    for (key, source) in outputs
        what = "The output \"$(key)\""
        ex = parse_expression(source, what)
        check_dynamic(ex, model_scope, what)
        f = compile_function(model, ex)
        result[String(key)] = [
            Float64(f(states[i, :], parameter_vector(model, schedules, times[i]), times[i]))
                for i in eachindex(times)
        ]
    end
    return result
end

"Group the columns of a state matrix by state name."
state_columns(model::ModelSpec, states) = Dict(String(name) => states[:, i] for (i, name) in enumerate(model.states))

schedule_result(schedule::Schedule) = (; switch_times = schedule.switch_times, values = schedule.values)

"""
    ipopt_options(request)

Ipopt settings from the optional `max_iterations`, `tolerance` and
`time_limit` (seconds) fields.
"""
function ipopt_options(request::AbstractDict)
    max_iter = getfield_or(request, "max_iterations", 1000)
    max_iter isa Integer && max_iter > 0 || input_error("max_iterations must be a positive integer.")
    tol = to_float(getfield_or(request, "tolerance", 1.0e-6), "tolerance")
    time_limit = to_float(getfield_or(request, "time_limit", 300.0), "time_limit")
    tol > 0 && time_limit > 0 || input_error("tolerance and time_limit must be positive.")
    return (;
        max_iter, tol, max_cpu_time = time_limit, print_level = 0, sb = "yes",
        hessian_approximation = "limited-memory",
    )
end

# optimal_control: choose piecewise-constant controls (and free initial states) to
# minimize or maximize an objective under constraints.

"""
    parse_constraints(model, request)

Point constraints `{expression, lower, upper}` and path constraints evaluated at
the given times (by default the start, every switch time and the end).
"""
function parse_constraints(model::ModelSpec, request::AbstractDict, schedules::Vector{Schedule})
    model_scope = scope(model)
    expressions = Any[]
    lower = Any[]
    upper = Any[]
    descriptions = Any[]
    for (i, spec) in enumerate(getfield_or(request, "constraints", Any[]))
        what = "Constraint $(i)"
        spec = require_object(spec, what)
        source = require(spec, "expression", what)
        lo, up = read_bounds(spec, what)
        isinf(lo) && isinf(up) && input_error("$(what) needs a lower or an upper bound.")
        push!(expressions, point_expression(source, model_scope, what))
        push!(lower, lo)
        push!(upper, up)
        push!(descriptions, (; constraint = string(source), lower = lo, upper = up))
    end
    default_times = sort!(unique!([model.tspan[1]; (s.switch_times for s in schedules)...; model.tspan[2]]))
    for (i, spec) in enumerate(getfield_or(request, "path_constraints", Any[]))
        what = "Path constraint $(i)"
        spec = require_object(spec, what)
        source = require(spec, "expression", what)
        lo, up = read_bounds(spec, what)
        isinf(lo) && isinf(up) && input_error("$(what) needs a lower or an upper bound.")
        ex = parse_expression(source, what)
        check_dynamic(ex, model_scope, what)
        times = haskey(spec, "times") && !isnothing(spec["times"]) ?
            to_times(spec["times"], "$(what) times", model.tspan) : default_times
        isempty(times) && input_error("$(what) needs at least one time.")
        push!(expressions, at_times(ex, times, model_scope, what))
        push!(lower, fill(lo, length(times)))
        push!(upper, fill(up, length(times)))
        push!(descriptions, (; constraint = string(source), lower = lo, upper = up, times))
    end
    return expressions, lower, upper, descriptions
end

"""
    parse_free_states(model, object)

Initial states the optimizer may choose, with bounds and an optional guess.
"""
function parse_free_states(model::ModelSpec, object)
    isnothing(object) && return Tuple{Int, Float64, Float64, Float64}[]
    require_object(object, "free_initial_states")
    return map(collect(object)) do (key, raw)
        what = "The free initial state \"$(key)\""
        index = name_index(model.states, key, "state", what)
        spec = require_object(raw, what)
        lower, upper = read_bounds(spec, what)
        guess = to_float(getfield_or(spec, "initial", default_guess(model.initial[index], lower, upper)), "$(what) initial")
        (index, clamp(guess, lower, upper), lower, upper)
    end
end

"""
    state_annotations(model, free_states, nodes)

Annotations for free initial states and multiple-shooting nodes. A free initial
state is tunable at `t0`; shooting nodes add tunable state values at the `nodes`
with continuity constraints.
"""
function state_annotations(model::ModelSpec, free_states, nodes::Vector{Float64})
    t0 = model.tspan[1]
    annotations = Pair[]
    for (index, name) in enumerate(model.states)
        free = findfirst(f -> f[1] == index, free_states)
        grid = isnothing(free) ? copy(nodes) : [t0; nodes]
        isempty(grid) && continue
        if isnothing(free)
            push!(annotations, Tunable(name; kind = Val(:variable), default = model.initial[index]) => grid)
        else
            _, guess, lower, upper = free_states[free]
            if isempty(nodes)
                push!(annotations, Tunable(name; kind = Val(:variable), default = guess, lowerbound = lower, upperbound = upper) => grid)
            else
                push!(annotations, Tunable(name; kind = Val(:variable), default = guess) => grid)
            end
        end
    end
    return annotations
end

function shooting_nodes(model::ModelSpec, request::AbstractDict)
    n = getfield_or(request, "shooting_intervals", 1)
    n isa Integer && 1 <= n <= 200 || input_error("shooting_intervals must be an integer between 1 and 200.")
    return collect(range(model.tspan...; length = n + 1))[2:(end - 1)]
end

function run_optimal_control(request::AbstractDict)
    model = parse_model(require(request, "model", "The request"))
    model = override_values(model, getfield_or(request, "parameters", nothing), "parameter")
    model = override_values(model, getfield_or(request, "initial_conditions", nothing), "state")
    schedules = parse_schedules(model, getfield_or(request, "controls", nothing); tunable = true)
    free_states = parse_free_states(model, getfield_or(request, "free_initial_states", nothing))
    isempty(schedules) && isempty(free_states) &&
        input_error("Give at least one control in \"controls\" or a free initial state; otherwise there is nothing to optimize.")
    model_scope = scope(model)

    sense = getfield_or(request, "sense", "minimize")
    sense in ("minimize", "maximize") || input_error("sense must be \"minimize\" or \"maximize\".")
    objective_source = getfield_or(request, "objective", nothing)
    running_source = getfield_or(request, "running_cost", nothing)
    isnothing(objective_source) && isnothing(running_source) &&
        input_error("Give an objective (for example \"x(tf)\"), a running_cost integrated over time, or both.")
    objective = isnothing(objective_source) ? 0.0 : point_expression(objective_source, model_scope, "The objective")
    running_cost = nothing
    if !isnothing(running_source)
        running_cost = parse_expression(running_source, "The running cost")
        check_dynamic(running_cost, model_scope, "The running cost")
        running_cost = expand_definitions(running_cost, model_scope)
        objective = :($(objective) + running_cost($(model.tspan[2])))
    end
    sign = sense == "maximize" ? -1.0 : 1.0
    loss = :($(sign) * $(objective))

    expressions, lower, upper, descriptions = parse_constraints(model, request, schedules)
    nodes = shooting_nodes(model, request)
    if !isempty(nodes)
        for (index, _, lo, up) in free_states
            push!(expressions, Expr(:call, model.states[index], model.tspan[1]))
            push!(lower, lo)
            push!(upper, up)
        end
    end
    excluded = Set(schedule.name for schedule in schedules)
    annotations = [
        fixed_annotations(model, excluded);
        [schedule_annotation(s; tunable = true) for s in schedules];
        state_annotations(model, free_states, nodes)
    ]
    problem = ode_problem(model; running_cost)
    layer = ShootingLayer(problem, solver(model), annotations...; controls = [s.index for s in schedules])
    rng = Xoshiro(0)
    ps, st = LuxCore.setup(rng, layer)
    isempty(nodes) || forward_initialization(rng, layer, ps, st)
    bounds = isempty(expressions) ? (;) : (; lcons = lower, ucons = upper)
    dynamic = CorleoneDynamicOptProblem(layer, loss, expressions...; ps, st, bounds...)
    optprob = OptimizationProblem(dynamic, AutoForwardDiff())
    result = solve(optprob, Ipopt.Optimizer(); ipopt_options(request)...)

    _, reconstruct = pack(default_vectorizer(), ps)
    ps_opt = reconstruct(result.u)
    times = output_times(model, request)
    sampling_times = sort!(unique!([model.tspan[1]; times; model.tspan[2]]))
    sampled, violation, trajectory = sample_trajectory(layer, ps_opt, st, sampling_times, length(problem.u0))
    states = sampled[searchsortedfirst.(Ref(sampling_times), times), :]
    optimal = map(schedules) do s
        index = parameter_index(trajectory, s.name)
        values = [
            clamp(Float64(parameter_values_at_time(trajectory, trajectory, t)[index]), s.lower, s.upper)
                for t in [model.tspan[1]; s.switch_times]
        ]
        Schedule(s.name, s.index, s.switch_times, values, s.lower, s.upper)
    end
    constraint_values = isempty(expressions) ? Float64[] : optimization_constraints(dynamic, ps_opt, st)
    report = with_values(model; initial = sampled[1, 1:length(model.states)])
    return (;
        status = string(result.retcode),
        success = successful_retcode(result),
        objective = sign * result.objective,
        running_cost = isnothing(running_cost) ? nothing : sampled[end, end],
        controls = Dict(String(s.name) => schedule_result(s) for s in optimal),
        initial_states = Dict(String(name) => sampled[1, i] for (i, name) in enumerate(model.states)),
        constraints = descriptions,
        max_constraint_violation = constraint_violation(constraint_values, lower, upper, violation),
        times,
        states = state_columns(report, states[:, 1:length(model.states)]),
        outputs = evaluate_outputs(report, getfield_or(request, "outputs", nothing), times, states, optimal),
    )
end

"""
    constraint_violation(values, lower, upper, continuity)

The largest violation of the user constraints and the shooting continuity.
"""
function constraint_violation(values, lower, upper, continuity)
    lo = reduce(vcat, lower; init = Float64[])
    up = reduce(vcat, upper; init = Float64[])
    n = min(length(values), length(lo))
    worst = continuity
    for i in 1:n
        worst = max(worst, lo[i] - values[i], values[i] - up[i])
    end
    return worst
end

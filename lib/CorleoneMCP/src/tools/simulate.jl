# validate_model and simulate.

"""
    prepare_simulation(request)

Parse a request with a model, optional parameter and initial-state overrides and
fixed control schedules.
"""
function prepare_simulation(request::AbstractDict)
    model = parse_model(require(request, "model", "The request"))
    model = override_values(model, getfield_or(request, "parameters", nothing), "parameter")
    model = override_values(model, getfield_or(request, "initial_conditions", nothing), "state")
    schedules = parse_schedules(model, getfield_or(request, "controls", nothing); tunable = false)
    return model, schedules
end

"""
    simulate_model(model, schedules, times)

Solve the model with fixed schedules and return the states sampled at `times`.
"""
function simulate_model(model::ModelSpec, schedules::Vector{Schedule}, times::Vector{Float64})
    problem = ode_problem(model)
    grid = sort!(unique!([model.tspan[1]; (s.switch_times for s in schedules)...; model.tspan[2]]))
    states = Matrix{Float64}(undef, length(times), length(model.states))
    initial = copy(model.initial)
    for (start, stop) in zip(grid[1:(end - 1)], grid[2:end])
        rows = findall(t -> start <= t <= stop, times)
        segment = remake(problem; u0 = initial, p = parameter_vector(model, schedules, start), tspan = (start, stop))
        solution = solve(segment, solver(model); saveat = times[rows], save_start = true, save_end = true)
        successful_retcode(solution) || input_error("The solver failed on [$(start), $(stop)] with retcode $(solution.retcode). The model may be unstable or stiff; try \"solver\": \"stiff\".")
        for row in rows
            index = findlast(==(times[row]), solution.t)
            isnothing(index) && input_error("The solver did not reach t = $(times[row]).")
            states[row, :] .= solution.u[index]
        end
        initial = solution.u[end]
    end
    return states
end

function run_simulate(request::AbstractDict)
    model, schedules = prepare_simulation(request)
    times = output_times(model, request)
    states = simulate_model(model, schedules, times)
    return (;
        times,
        states = state_columns(model, states),
        outputs = evaluate_outputs(model, getfield_or(request, "outputs", nothing), times, states, schedules),
        controls = Dict(String(s.name) => schedule_result(s) for s in schedules),
    )
end

function run_validate_model(request::AbstractDict)
    model = parse_model(require(request, "model", "The request"))
    t0 = model.tspan[1]
    rhs = compile_function(model, Expr(:vect, model.equations...))
    derivatives = rhs(model.initial, model.values, t0)
    definitions = compile_function(model, Expr(:vect, first.(model.definitions)...))
    states = simulate_model(model, Schedule[], [model.tspan...])
    return (;
        states = [(; name = s, initial = v) for (s, v) in zip(model.states, model.initial)],
        parameters = [(; name = p, value = v) for (p, v) in zip(model.parameters, model.values)],
        equations = Dict(String(s) => "d$(s)/dt = $(ex)" for (s, ex) in zip(model.states, model.equations)),
        definitions_at_t0 = Dict(String(name) => value for (name, value) in zip(first.(model.definitions), definitions(model.initial, model.values, t0))),
        derivatives_at_t0 = Dict(String(s) => d for (s, d) in zip(model.states, derivatives)),
        tspan = model.tspan,
        solver = model.stiff ? "stiff (Rodas5P)" : "nonstiff (Tsit5)",
        final_states = Dict(String(s) => v for (s, v) in zip(model.states, states[end, :])),
        message = "The model is valid and solves on the full time span.",
    )
end

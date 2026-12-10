# Assemble a PEtab problem into Corleone layers for a model given as an ODEProblem.

"""
    model_identifier(sym) -> Union{Symbol, Nothing}

The identifier by which PEtab tables name the model symbol `sym`, or `nothing` for
symbols PEtab cannot name. Plain symbols are their own identifiers; the
ModelingToolkit extension strips the arguments of symbolic variables, so `x(t)` is
named `x`, and skips generated symbols such as `Initial(x(t))`.
"""
model_identifier(sym::Symbol) = sym
model_identifier(sym) = throw(ArgumentError("PEtab cannot name model symbols of type $(typeof(sym)); load the package that defines them."))

"""
    model_names(problem) -> NamedTuple

The states and parameters of `problem` as vectors of PEtab identifiers in index
order. Generated parameters PEtab cannot name keep the names Corleone's
expressions use for them.
"""
function model_names(problem)
    function names(symbols, index)
        ids = Vector{Symbol}(undef, length(symbols))
        for sym in symbols
            id = model_identifier(sym)
            ids[index(problem, sym)] = isnothing(id) ? Corleone.expression_symbol_name(sym) : id
        end
        return ids
    end
    return (;
        states = names(SymbolicIndexingInterface.variable_symbols(problem), SymbolicIndexingInterface.variable_index),
        parameters = names(SymbolicIndexingInterface.parameter_symbols(problem), SymbolicIndexingInterface.parameter_index),
    )
end

"""
    petab_ode(ode, extra_parameters = (), extra_values = (); model_parameters = Dict())

`ode` with states and parameters named by their PEtab identifiers, and with the
parameters `extra_parameters` appended. The right-hand side ignores the appended
parameters, which assignments can read. `model_parameters` maps model parameters to
formulas of states, parameters, and time `t` that replace them in the right-hand side,
such as network outputs.
"""
function petab_ode(ode, extra_parameters = (), extra_values = (); model_parameters = Dict{Symbol, Any}())
    names = model_names(ode)
    n = length(ode.p)
    f = ode.f
    iip = SciMLBase.isinplace(ode)
    cache = SymbolicIndexingInterface.SymbolCache(names.states, vcat(names.parameters, collect(Symbol, extra_parameters)), :t)
    rhs = if !isempty(model_parameters)
        replaced = model_parameter_function(cache, model_parameters, n)
        iip ? ((du, u, p, t) -> f(du, u, replaced(u, p, t), t)) : ((u, p, t) -> f(u, replaced(u, p, t), t))
    elseif isempty(extra_parameters)
        iip ? ((du, u, p, t) -> f(du, u, p, t)) : ((u, p, t) -> f(u, p, t))
    else
        iip ? ((du, u, p, t) -> f(du, u, view(p, 1:n), t)) : ((u, p, t) -> f(u, p[1:n], t))
    end
    function_ = SciMLBase.ODEFunction{iip}(rhs; sys = Corleone.ControlSymbolCache(cache))
    p = vcat(collect(Float64, ode.p), collect(Float64, extra_values))
    return SciMLBase.ODEProblem{iip}(function_, collect(Float64, ode.u0), ode.tspan, p; ode.kwargs...)
end

# `(u, p, t) -> q`: the first `n` parameters with formulas in place of some. Calls
# shared by several formulas, such as one network with several outputs, run once.
function model_parameter_function(sys, formulas, n)
    time_symbols = [:t]
    bound, bindings = Dict{Any, Symbol}(), Expr[]
    function bind(formula)
        formula isa Expr && formula.head === :ref && length(formula.args) == 2 ||
            return Corleone.assignment_body(sys, formula, time_symbols; states = true)
        call, k = formula.args
        variable = get!(bound, call) do
            name = Symbol("##network", length(bound) + 1)
            push!(bindings, :($name = $(Corleone.assignment_body(sys, call, time_symbols; states = true))))
            name
        end
        return :($variable[$k])
    end
    replacements = Dict(SymbolicIndexingInterface.parameter_index(sys, name) => formula for (name, formula) in formulas)
    all(i -> i <= n, keys(replacements)) || throw(ArgumentError("Only model parameters can be replaced in the right-hand side."))
    entries = [haskey(replacements, i) ? bind(replacements[i]) : :(p[$i]) for i in 1:n]
    body = Expr(:block, bindings..., Corleone.assigned_vector(entries))
    return Corleone.compile_assignment(:((u, p, t) -> $body))
end

# The names a formula reads, without its function names.
formula_names(x) = Symbol[]
formula_names(sym::Symbol) = [sym]
function formula_names(expr::Expr)
    args = expr.head === :call ? expr.args[2:end] : expr.args
    return reduce(vcat, map(formula_names, args); init = Symbol[])
end

function annotation_options(parameter::PEtabParameter, priors)
    parameter.estimate && isfinite(parameter.nominal) && !(parameter.lower <= parameter.nominal <= parameter.upper) &&
        throw(ArgumentError("Estimated parameter $(parameter.id) has the nominal value $(parameter.nominal) outside its bounds [$(parameter.lower), $(parameter.upper)]."))
    options = Dict{Symbol, Any}()
    isfinite(parameter.nominal) && (options[:default] = parameter.nominal)
    if parameter.estimate
        options[:lowerbound] = parameter.lower
        options[:upperbound] = parameter.upper
        haskey(priors, parameter.id) && (options[:prior] = priors[parameter.id])
    end
    return (; options...)
end

"""
    assemble(problem::PEtabProblem; model = nothing)
    assemble(problem::PEtabProblem, ode; model = nothing, initial_values = Dict(), events = (), rng = Random.default_rng())

Translate a PEtab problem into Corleone objects. The first form imports the model
with [`import_model`](@ref). The second uses `ode`, an `ODEProblem` whose states
and parameters carry the model's identifiers, `initial_values`, formulas of
initial values such as SBML initial assignments, and `events`, time events as
from [`import_model`](@ref). Returns a named tuple with

- `problem`: `ode` with states and parameters named by PEtab identifiers, the time
  span of the experiments, and the PEtab parameters that conditions and initial
  values read appended to its parameters,
- `experiments`: an [`Experiments`](@ref) container with one entry per experiment,
- `observation_parameters`: annotations of the other parameters outside the model,
  such as noise and observable parameters, to pass as keywords to
  [`EvaluationLayer`](@ref Corleone.EvaluationLayer),
- `measurements`: the measurements of each experiment, as from
  [`measurement_experiments`](@ref).

Estimated parameters become shared `Tunable`s with bounds and priors; fixed and
untabulated parameters become `Constant`s. Conditions and initial values become
[`Assignments`](@ref Corleone.Assignments): parameter changes hold until changed again and may read
parameters, state changes apply at the start of their period. Initial values are
evaluated after the changes of the first period, and parameter-table values take
precedence over initial values of parameters. A first period at time `-inf`
pre-equilibrates: its changes apply, the model is integrated to steady state, and the
next period starts from there. Every experiment must start at the same time.

A problem with the PEtab SciML extension, as read by [`read_problem`](@ref), also
needs Lux and NNlib. The parameters of each network follow the model parameters as
[`Corleone.ParameterBlock`](@ref)s, one per parameter-table row: the most specific
row of a network, layer, or array sets the values, whether they are estimated, their
bounds, and a prior for each value. Network outputs become calls of a
[`NetworkCall`](@ref) in observable formulas. Networks evaluated during simulation
replace their target parameters in the right-hand side; their inputs are formulas of
states, parameters, and time, or arrays that conditions change. Pre-initialization
networks set parameters or initial values of states at the start, from parameters or
the arrays of the experiment's first condition. `rng` initializes network parameters
that no array file holds.

A time event fires when time reaches its threshold, a number or a parameter that is
neither estimated nor changed by conditions. A threshold at or before the start fires
at the start unless the trigger is initially true. Events assign states after the
condition changes of the same time, one event after another in model order, and are
not supported with pre-equilibration.
"""
function assemble(problem::PEtabProblem; model = nothing, kwargs...)
    imported = import_model(problem; model)
    events = hasproperty(imported, :events) ? imported.events : ()
    return assemble(problem, imported.problem; model, imported.initial_values, events, kwargs...)
end

function assemble(
        problem::PEtabProblem, ode; model = nothing, initial_values = Dict{Symbol, Any}(), events = (),
        rng = Random.default_rng()
    )
    names = model_names(ode)
    states, parameters = Set(names.states), Set(names.parameters)
    networks = isnothing(problem.sciml) ? Dict{Symbol, PEtabNetworkModel}() : problem.sciml.networks
    # Mapping table entries name model entities by other PEtab IDs.
    aliases = Dict{Symbol, Any}()
    for (id, entity) in problem.mapping
        isnothing(network_entity(entity, networks)) || continue
        target = Symbol(entity)
        target in states || target in parameters ||
            throw(ArgumentError("Mapping $id refers to $entity, which is not a model state or parameter."))
        aliases[id] = target
    end
    model_id(id) = get(aliases, id, id)
    rename(formula) = substitute(formula, aliases)
    hybrid = isnothing(problem.sciml) ? nothing : sciml_assembly(problem, names.parameters, length(ode.p); rename, rng)
    if !isnothing(hybrid)
        # Network outputs are calls of their networks; network parameters are not table parameters.
        merge!(aliases, hybrid.aliases)
        union!(parameters, hybrid.names)
    end
    network_rows = Set{Symbol}()
    for p in problem.parameters
        entity = network_entity(get(problem.mapping, p.id, ""), networks)
        isnothing(entity) || entity.kind !== :parameters || push!(network_rows, p.id)
    end

    conditions = Dict(c.id => c for c in problem.conditions)
    if !isnothing(hybrid)
        # Array inputs change with conditions, which may appear only in array files.
        for (id, changes) in hybrid.conditions
            previous = haskey(conditions, id) ? conditions[id].changes : Pair{Symbol, Any}[]
            conditions[id] = PEtabCondition(id, vcat(previous, changes))
        end
    end
    tables = (;
        experiments = Dict(e.id => e for e in problem.experiments),
        conditions,
        parameters = Dict(model_id(p.id) => p for p in problem.parameters if !(p.id in network_rows)),
    )
    data = measurement_experiments(problem.measurements, problem.observables; model, renames = aliases)
    periods(id) = haskey(tables.experiments, id) ? tables.experiments[id].periods : PEtabPeriod[]
    for id in keys(data), period in periods(id)
        for condition in period.conditions
            haskey(tables.conditions, condition) || throw(ArgumentError("Experiment $id uses the unknown condition $condition."))
        end
    end
    # Pre-equilibration (time -inf) precedes the start.
    simulated(id) = filter(period -> isfinite(period.time), periods(id))
    starts = unique(isempty(simulated(id)) ? first(ode.tspan) : first(simulated(id)).time for id in keys(data))
    length(starts) == 1 || throw(ArgumentError("All experiments must start at the same time, got $(join(starts, ", "))."))
    t0 = only(starts)

    targets = Set(model_id(target) for c in values(conditions) for (target, _) in c.changes)
    for target in targets
        target in states || target in parameters ||
            throw(ArgumentError("Conditions change $target, which is not a model state or parameter."))
        haskey(tables.parameters, target) &&
            throw(ArgumentError("Parameter $target is a condition target and must not be in the parameter table."))
    end
    # Parameter-table values take precedence over initial values of parameters.
    initials = Dict{Symbol, Any}(model_id(id) => rename(formula) for (id, formula) in initial_values if !haskey(tables.parameters, model_id(id)))
    # Pre-initialization networks override other initial values.
    isnothing(hybrid) || merge!(initials, hybrid.initial_values)
    for id in keys(initials)
        id in states || id in parameters || throw(ArgumentError("Initial value of $id, which is not a model state or parameter."))
    end
    # PEtab parameters outside the model that conditions or initial values read join the model.
    read = Set{Symbol}()
    for c in values(conditions), (_, value) in c.changes
        union!(read, formula_names(rename(value)))
    end
    foreach(formula -> union!(read, formula_names(formula)), values(initials))
    for event in events, (_, formula) in event.assignments
        union!(read, formula_names(rename(formula)))
    end
    extras = sort!([id for id in read if haskey(tables.parameters, id) && !(id in parameters)])
    appended = isnothing(hybrid) ? Symbol[] : hybrid.names
    extended = petab_ode(
        ode, vcat(appended, extras), vcat(isnothing(hybrid) ? Float64[] : hybrid.values, [tables.parameters[id].nominal for id in extras]);
        model_parameters = isnothing(hybrid) ? Dict{Symbol, Any}() : hybrid.model_parameters
    )

    priors = parameter_priors(problem.parameters)
    shared, observation_parameters = Any[], Pair{Symbol, Any}[]
    for parameter in problem.parameters
        parameter.id in network_rows && continue
        id = model_id(parameter.id)
        annotation = parameter.estimate ? Corleone.Tunable : Corleone.Constant
        options = annotation_options(parameter, priors)
        if id in parameters || id in extras
            push!(shared, annotation(id; kind = Val(:parameter), options...) => nothing)
        else
            push!(observation_parameters, parameter.id => annotation(; options...))
        end
    end
    # Other model parameters keep their model values.
    for id in names.parameters
        haskey(tables.parameters, id) || push!(shared, Corleone.Constant(id; kind = Val(:parameter)) => nothing)
    end
    if !isnothing(hybrid)
        append!(shared, hybrid.blocks)
        for id in hybrid.inputs
            haskey(tables.parameters, id) || push!(shared, Corleone.Constant(id; kind = Val(:parameter)) => nothing)
        end
    end

    final = maximum(
        vcat(
            [maximum(o.t) for experiment in values(data) for o in experiment.observations],
            [period.time for id in keys(data) for period in periods(id)],
        )
    )
    # Events after the last measurement or change cannot affect the likelihood.
    fired = filter(e -> first(e) <= final, fired_events(events, ode, tables.parameters, targets, states, t0, model_id, rename))
    specs = map(collect(keys(data))) do id
        schedule = experiment_assignments(id, periods(id), tables.conditions, experiment_initials(hybrid, initials, id, periods(id)), t0, states, model_id, rename)
        isempty(fired) || any(period -> period.time == -Inf, periods(id)) &&
            throw(ArgumentError("Experiment $id pre-equilibrates, which is not supported with events."))
        # Events follow the condition changes of the same time.
        append!(schedule, fired)
        id => (; observations = data[id], assignments = schedule)
    end
    # Changes at the last time need a following segment to apply, and measurements
    # only at the start still need a time span to solve on.
    changes_last = any(period -> period.time == final, (period for id in keys(data) for period in periods(id))) ||
        any(e -> first(e) == final, fired)
    timed = SciMLBase.remake(extended; tspan = (t0, final > t0 && !changes_last ? final : final + 1))
    experiments = Corleone.Experiments(timed, shared...; experiments = NamedTuple(specs))
    return (; problem = timed, experiments, observation_parameters = NamedTuple(observation_parameters), measurements = data)
end

# Initial values with the array inputs of pre-initialization networks that the
# experiment's first condition selects.
experiment_initials(::Nothing, initials, id, periods) = initials
function experiment_initials(hybrid, initials, id, periods)
    isempty(hybrid.arrays) && return initials
    first_conditions = isempty(periods) ? Symbol[] : first(periods).conditions
    values = Dict{Symbol, Any}()
    for (input, datasets) in hybrid.arrays
        selected = filter(c -> haskey(datasets, c), first_conditions)
        length(selected) == 1 ||
            throw(ArgumentError("Experiment $id needs one value of the array input $input from its first condition, got $(length(selected))."))
        values[input] = datasets[only(selected)]
    end
    return Dict(target => substitute(formula, values) for (target, formula) in initials)
end

# The firing times and state assignments of time events, in model order.
function fired_events(events, ode, parameters, targets, states, t0, model_id, rename)
    fired = Pair{Float64, Vector{Pair{Symbol, Any}}}[]
    for event in events
        threshold = event.trigger isa Real ? Float64(event.trigger) :
            event_threshold(event, model_id(event.trigger), ode, parameters, targets)
        # A trigger already true at the start fires there unless it is initially true.
        time = threshold > t0 ? threshold : event.initial_value ? nothing : t0
        isnothing(time) && continue
        changes = Pair{Symbol, Any}[model_id(target) => rename(formula) for (target, formula) in event.assignments]
        for (target, _) in changes
            target in states || throw(ArgumentError("Event $(event.id) assigns $target, which is not a model state."))
        end
        push!(fired, time => changes)
    end
    return fired
end

function event_threshold(event, id, ode, parameters, targets)
    id in targets && throw(ArgumentError("The trigger of event $(event.id) reads $id, which conditions change."))
    if haskey(parameters, id)
        parameters[id].estimate && throw(ArgumentError("The trigger of event $(event.id) reads the estimated parameter $id."))
        return Float64(parameters[id].nominal)
    end
    SymbolicIndexingInterface.is_parameter(ode, id) ||
        throw(ArgumentError("The trigger of event $(event.id) reads $id, which is not a parameter; only time events are supported."))
    return Float64(ode.p[SymbolicIndexingInterface.parameter_index(ode, id)])
end

# The assignment schedule of one experiment. Parameter formulas read the layer's
# parameter values, so earlier and simultaneous parameter changes are substituted
# into them; state formulas read the values after the parameter changes.
function experiment_assignments(id, periods, conditions, initials, t0, states, model_id, rename)
    schedule = Pair{Float64, Vector{Pair{Symbol, Any}}}[]
    current = Dict{Symbol, Any}()
    function changes_at(period)
        changes = Pair{Symbol, Any}[
            model_id(target) => rename(value)
                for condition in period.conditions for (target, value) in conditions[condition].changes
        ]
        for (target, _) in changes
            count(change -> first(change) === target, changes) == 1 ||
                throw(ArgumentError("Experiment $id changes $target twice at time $(period.time)."))
        end
        return changes
    end
    # The first period is the pre-equilibration (time -inf) or the one at the start.
    start = !isempty(periods) && first(periods).time == -Inf ? -Inf : t0
    first_changes = isempty(periods) || first(periods).time != start ? Pair{Symbol, Any}[] : changes_at(first(periods))
    # The first period's parameter changes, then initial values of parameters.
    merge!(current, Dict(target => value for (target, value) in first_changes if !(target in states)))
    initial_parameters = Dict(target => value for (target, value) in initials if !(target in states) && !haskey(current, target))
    for _ in 1:length(initial_parameters), (target, value) in initial_parameters
        # Initial values may read each other; substitute until none is left.
        initial_parameters[target] = substitute(value, merge(initial_parameters, current))
    end
    merge!(current, initial_parameters)
    isempty(current) || push!(schedule, start => collect(Pair{Symbol, Any}, current))
    # Initial values of states that the first period does not set, then its state changes.
    set = Set(target for (target, _) in first_changes if target in states)
    initial_states = Pair{Symbol, Any}[target => value for (target, value) in initials if target in states && !(target in set)]
    isempty(initial_states) || push!(schedule, start => initial_states)
    first_states = filter(change -> first(change) in states, first_changes)
    isempty(first_states) || push!(schedule, start => first_states)
    # An empty group still marks the pre-equilibration.
    start == -Inf && isempty(schedule) && push!(schedule, start => Pair{Symbol, Any}[])
    for period in periods
        period.time == start && continue
        changes = changes_at(period)
        updates = Dict(target => substitute(value, current) for (target, value) in changes if !(target in states))
        merge!(current, updates)
        isempty(updates) || push!(schedule, period.time => collect(Pair{Symbol, Any}, updates))
        state_changes = filter(change -> first(change) in states, changes)
        isempty(state_changes) || push!(schedule, period.time => state_changes)
    end
    return schedule
end

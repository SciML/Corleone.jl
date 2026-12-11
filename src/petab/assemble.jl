# Assemble a PEtab problem into Corleone layers for a model given as an ODEProblem.

"""
    model_identifier(sym) -> Symbol

The identifier by which PEtab tables name the model symbol `sym`, or `nothing` for
symbols PEtab cannot name. Plain symbols are their own identifiers; the
ModelingToolkit extension strips the arguments of symbolic variables, so `x(t)` is
named `x`, and skips generated symbols such as `Initial(x(t))`.
"""
model_identifier(sym::Symbol) = sym
model_identifier(sym) = throw(ArgumentError("PEtab cannot name model symbols of type $(typeof(sym)); load the package that defines them."))

"""
    model_names(problem) -> NamedTuple

The states and parameters of `problem` as dictionaries from their PEtab
identifiers to the names Corleone's expressions use for them.
"""
function model_names(problem)
    function names(symbols)
        dictionary = Dict{Symbol, Symbol}()
        for sym in symbols
            id = model_identifier(sym)
            isnothing(id) || (dictionary[id] = Corleone.expression_symbol_name(sym))
        end
        return dictionary
    end
    return (;
        states = names(SymbolicIndexingInterface.variable_symbols(problem)),
        parameters = names(SymbolicIndexingInterface.parameter_symbols(problem)),
    )
end

# Condition values must be constants: Corleone schedules fixed values, not
# expressions of other parameters.
contains_names(expr::Expr) = any(contains_names, expr.args)
contains_names(::Symbol) = true
contains_names(x) = false
function constant_value(value, condition, target)
    value isa Real && return Float64(value)
    contains_names(value) &&
        throw(ArgumentError("Condition $condition sets $target to an expression of model or parameter values; only constant target values are supported."))
    return Float64(Core.eval(@__MODULE__, value))
end

function annotation_options(parameter::PEtabParameter, priors)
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
    assemble(problem::PEtabProblem, ode; model = nothing)

Translate a PEtab problem for the model `ode`, an `ODEProblem` whose states and
parameters carry the model's identifiers, into Corleone objects. Returns a named
tuple with

- `problem`: `ode` with the time span of the experiments,
- `experiments`: an [`Experiments`](@ref) container with one entry per experiment,
- `observation_parameters`: annotations of the parameters outside the model, such
  as noise and observable parameters, to pass as keywords to [`EvaluationLayer`](@ref).

Estimated model parameters become shared `Tunable`s with bounds and priors; fixed
and untabulated model parameters become `Constant`s. Conditions set initial states,
reset states, and switch parameters at the start of each experiment period.
Condition values must be constants, every experiment must start at the same time,
and pre-equilibration is not supported yet. Initial states keep the values of
`ode`, so initial assignments do not follow the parameter table.
"""
function assemble(problem::PEtabProblem, ode; model = nothing)
    names = model_names(ode)
    # Mapping table entries name model entities by other PEtab IDs.
    model_id(id) = haskey(problem.mapping, id) ? Symbol(problem.mapping[id]) : id
    renames = Dict{Symbol, Any}()
    for dictionary in (names.states, names.parameters), (id, name) in dictionary
        renames[id] = name
    end
    for (id, entity) in problem.mapping
        target = Symbol(entity)
        haskey(renames, target) || throw(ArgumentError("Mapping $id refers to $entity, which is not a model state or parameter."))
        renames[id] = renames[target]
    end
    data = measurement_experiments(problem.measurements, problem.observables; model, renames)

    tables = (;
        experiments = Dict(e.id => e for e in problem.experiments),
        conditions = Dict(c.id => c for c in problem.conditions),
    )
    periods(id) = haskey(tables.experiments, id) ? tables.experiments[id].periods : PEtabPeriod[]
    for id in keys(data), period in periods(id)
        isinf(period.time) && throw(ArgumentError("Experiment $id pre-equilibrates (time -inf), which is not supported yet."))
        for condition in period.conditions
            haskey(tables.conditions, condition) || throw(ArgumentError("Experiment $id uses the unknown condition $condition."))
        end
    end
    starts = unique(isempty(periods(id)) ? first(ode.tspan) : first(periods(id)).time for id in keys(data))
    length(starts) == 1 || throw(ArgumentError("All experiments must start at the same time, got $(join(starts, ", "))."))
    t0 = only(starts)

    targets = Set(model_id(target) for c in problem.conditions for target in first.(c.changes))
    # Parameters that conditions change are experiment-local controls.
    controls = sort!([id for id in targets if haskey(names.parameters, id)])
    priors = parameter_priors(problem.parameters)
    shared, observation_parameters = Any[], Pair{Symbol, Any}[]
    tabulated = Set{Symbol}()
    for parameter in problem.parameters
        id = model_id(parameter.id)
        annotation = parameter.estimate ? Corleone.Tunable : Corleone.Constant
        options = annotation_options(parameter, priors)
        if haskey(names.parameters, id)
            id in targets && throw(ArgumentError("Parameter $(parameter.id) is a condition target and must not be in the parameter table."))
            push!(shared, annotation(id; kind = Val(:parameter), options...) => nothing)
            push!(tabulated, id)
        else
            push!(observation_parameters, parameter.id => annotation(; options...))
        end
    end
    # Other model parameters outside the parameter table keep their model values.
    for id in keys(names.parameters)
        id in tabulated || id in controls || push!(shared, Corleone.Constant(id; kind = Val(:parameter)) => nothing)
    end
    # Generated parameters PEtab cannot name, such as `Initial(x(t))`, stay fixed too.
    for sym in SymbolicIndexingInterface.parameter_symbols(ode)
        isnothing(model_identifier(sym)) && push!(shared, Corleone.Constant(sym; kind = Val(:parameter)) => nothing)
    end

    specs = map(collect(keys(data))) do id
        changes = Dict{Symbol, Vector{Tuple{Float64, Float64}}}()
        for period in periods(id), condition in period.conditions, (target, value) in tables.conditions[condition].changes
            schedule = get!(changes, model_id(target), Tuple{Float64, Float64}[])
            any(change -> first(change) == period.time, schedule) &&
                throw(ArgumentError("Experiment $id changes $target twice at time $(period.time)."))
            push!(schedule, (period.time, constant_value(value, condition, target)))
        end
        u0 = nothing
        annotations = Any[]
        for (target, schedule) in changes
            initial = [v for (t, v) in schedule if t == t0]
            later = [(t, v) for (t, v) in schedule if t > t0]
            if haskey(names.states, target)
                if !isempty(initial)
                    u0 = isnothing(u0) ? collect(ode.u0) : u0
                    u0[SymbolicIndexingInterface.variable_index(ode, target)] = only(initial)
                end
                isempty(later) ||
                    push!(annotations, Corleone.Constant(target; kind = Val(:variable), default = last.(later)) => first.(later))
            elseif !haskey(names.parameters, target)
                throw(ArgumentError("Experiment $id changes $target, which is not a model state or parameter."))
            end
        end
        # Every experiment annotates every control: unchanged ones keep the model value.
        for control in controls
            schedule = get(changes, control, Tuple{Float64, Float64}[])
            initial = [v for (t, v) in schedule if t == t0]
            later = [(t, v) for (t, v) in schedule if t > t0]
            start = isempty(initial) ? SymbolicIndexingInterface.getp(ode, control)(ode) : only(initial)
            push!(
                annotations, isempty(later) ?
                    Corleone.Constant(control; kind = Val(:parameter), default = start) => nothing :
                    Corleone.Constant(control; kind = Val(:parameter), default = [start; last.(later)]) => first.(later)
            )
        end
        spec = (; observations = data[id], annotations = Tuple(annotations))
        id => (isnothing(u0) ? spec : merge(spec, (; u0)))
    end
    final = maximum(
        vcat(
            [maximum(o.t) for experiment in values(data) for o in experiment.observations],
            [period.time for id in keys(data) for period in periods(id)],
        )
    )
    timed = SciMLBase.remake(ode; tspan = (t0, max(final, t0)))
    # Control selections are the model's own parameter symbols.
    symbols = SymbolicIndexingInterface.parameter_symbols(ode)
    selected = [symbols[findfirst(sym -> model_identifier(sym) === id, symbols)] for id in controls]
    experiments = Corleone.Experiments(
        timed, shared...; experiments = NamedTuple(specs), controls = isempty(selected) ? nothing : selected
    )
    return (; problem = timed, experiments, observation_parameters = NamedTuple(observation_parameters))
end

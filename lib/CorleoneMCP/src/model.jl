# Model specifications: JSON objects describing an ODE model by names and equations.

"""
    ModelSpec

A validated ODE model. States and parameters keep the order given by the client.
"""
struct ModelSpec
    states::Vector{Symbol}
    initial::Vector{Float64}
    parameters::Vector{Symbol}
    values::Vector{Float64}
    definitions::Vector{Pair{Symbol, Any}}
    equations::Vector{Any}
    tspan::Tuple{Float64, Float64}
    stiff::Bool
    abstol::Float64
    reltol::Float64
end

scope(model::ModelSpec) = ExpressionScope(model.states, model.parameters, model.definitions, model.tspan)

"""
    getfield_or(dict, key, default)

Read an optional request field.
"""
getfield_or(dict::AbstractDict, key::AbstractString, default) = haskey(dict, key) && !isnothing(dict[key]) ? dict[key] : default

function require(dict::AbstractDict, key::AbstractString, what::AbstractString)
    haskey(dict, key) && !isnothing(dict[key]) || input_error("$(what) is missing the required field \"$(key)\".")
    return dict[key]
end

function require_object(value, what::AbstractString)
    value isa AbstractDict || input_error("$(what) must be a JSON object.")
    return value
end

function to_float(value, what::AbstractString)
    value isa Real && !(value isa Bool) && isfinite(value) || input_error("$(what) must be a finite number, got $(repr(value)).")
    return Float64(value)
end

function to_floats(value, what::AbstractString)
    value isa AbstractVector || input_error("$(what) must be an array of numbers.")
    return Float64[to_float(v, "$(what)[$(i)]") for (i, v) in enumerate(value)]
end

function to_times(value, what::AbstractString, tspan)
    times = to_floats(value, what)
    issorted(times) || input_error("$(what) must be sorted in increasing order.")
    allunique(times) || input_error("$(what) must not contain duplicate times.")
    for time in times
        tspan[1] <= time <= tspan[2] || input_error("$(what): the time $(time) is outside the time span [$(tspan[1]), $(tspan[2])].")
    end
    return times
end

"""
    named_values(object, kind)

Read a JSON object mapping names to numbers, keeping the client's order.
"""
function named_values(object, kind::AbstractString)
    require_object(object, "The $(kind)s")
    names = Symbol[]
    values = Float64[]
    for (key, value) in object
        push!(names, check_name(String(key), kind))
        push!(values, to_float(value, "The value of $(kind) \"$(key)\""))
    end
    return names, values
end

"""
    parse_model(spec)

Validate a model object and return a [`ModelSpec`](@ref).
"""
function parse_model(spec)
    spec = require_object(spec, "The model")
    states, initial = named_values(require(spec, "states", "The model"), "state")
    isempty(states) && input_error("The model needs at least one state.")
    parameters, values = named_values(getfield_or(spec, "parameters", Dict{String, Any}()), "parameter")
    duplicates = intersect(states, parameters)
    isempty(duplicates) || input_error("The names $(join(duplicates, ", ")) are used for both a state and a parameter.")

    tspan_value = to_floats(require(spec, "tspan", "The model"), "The model's tspan")
    length(tspan_value) == 2 && tspan_value[1] < tspan_value[2] ||
        input_error("The model's tspan must be [t0, tf] with t0 < tf.")
    tspan = (tspan_value[1], tspan_value[2])

    definitions = Pair{Symbol, Any}[]
    base_scope = ExpressionScope(states, parameters, definitions, tspan)
    for (key, source) in require_object(getfield_or(spec, "definitions", Dict{String, Any}()), "The model's definitions")
        name = check_name(String(key), "definition")
        (name in states || name in parameters) && input_error("The definition \"$(name)\" reuses a state or parameter name.")
        ex = parse_expression(source, "The definition of \"$(name)\"")
        check_dynamic(ex, base_scope, "The definition of \"$(name)\"")
        push!(definitions, name => ex)
    end

    equation_objects = require_object(require(spec, "equations", "The model"), "The model's equations")
    for key in keys(equation_objects)
        Symbol(key) in states || input_error("There is an equation for \"$(key)\", which is not a state.")
    end
    model_scope = ExpressionScope(states, parameters, definitions, tspan)
    equations = map(states) do state
        haskey(equation_objects, String(state)) || input_error("The state \"$(state)\" has no equation. Give d$(state)/dt in \"equations\".")
        ex = parse_expression(equation_objects[String(state)], "The equation for \"$(state)\"")
        check_dynamic(ex, model_scope, "The equation for \"$(state)\"")
        ex
    end

    solver = getfield_or(spec, "solver", "nonstiff")
    solver in ("nonstiff", "stiff") || input_error("The model's solver must be \"nonstiff\" or \"stiff\", got $(repr(solver)).")
    abstol = to_float(getfield_or(spec, "abstol", 1.0e-8), "The model's abstol")
    reltol = to_float(getfield_or(spec, "reltol", 1.0e-6), "The model's reltol")
    abstol > 0 && reltol > 0 || input_error("The model's tolerances must be positive.")
    return ModelSpec(states, initial, parameters, values, definitions, equations, tspan, solver == "stiff", abstol, reltol)
end

"""
    with_values(model; initial, values)

Return a copy of `model` with updated initial states or parameter values.
"""
function with_values(model::ModelSpec; initial = model.initial, values = model.values)
    return ModelSpec(
        model.states, initial, model.parameters, values, model.definitions, model.equations,
        model.tspan, model.stiff, model.abstol, model.reltol
    )
end

"""
    override_values(model, overrides, kind)

Apply a JSON object of `name => value` overrides to the initial states
(`kind = "state"`) or parameters (`kind = "parameter"`).
"""
function override_values(model::ModelSpec, overrides, kind::AbstractString)
    isnothing(overrides) && return model
    names, new_values = named_values(overrides, kind)
    targets = kind == "state" ? model.states : model.parameters
    values = copy(kind == "state" ? model.initial : model.values)
    for (name, value) in zip(names, new_values)
        index = findfirst(==(name), targets)
        isnothing(index) && input_error("\"$(name)\" is not a $(kind) of the model.")
        values[index] = value
    end
    return kind == "state" ? with_values(model; initial = values) : with_values(model; values)
end

const STATE_ARGUMENT = Symbol("##u")
const PARAMETER_ARGUMENT = Symbol("##p")

"""
    unpack_block(model)

Assignments that bind state, parameter and definition names inside a generated
function `(##u, ##p, t) -> ...`.
"""
function unpack_block(model::ModelSpec)
    lines = Any[]
    for (i, state) in enumerate(model.states)
        push!(lines, :($(state) = $(STATE_ARGUMENT)[$(i)]))
    end
    for (i, parameter) in enumerate(model.parameters)
        push!(lines, :($(parameter) = $(PARAMETER_ARGUMENT)[$(i)]))
    end
    push!(lines, :(t0 = $(model.tspan[1])), :(tf = $(model.tspan[2])))
    for (name, value) in CONSTANTS
        push!(lines, :($(name) = $(value)))
    end
    for (name, ex) in model.definitions
        push!(lines, :($(name) = $(ex)))
    end
    return lines
end

"""
    compile_function(model, body)

Compile `(u, p, t) -> body` with all model names bound, using
RuntimeGeneratedFunctions so no global code is evaluated.
"""
function compile_function(model::ModelSpec, body)
    ex = Expr(
        :function, Expr(:tuple, STATE_ARGUMENT, PARAMETER_ARGUMENT, :t),
        Expr(:block, unpack_block(model)..., body)
    )
    return RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, ex)
end

"""
    ode_problem(model; running_cost = nothing)

Build an `ODEProblem` with named states and parameters. A running cost adds the
quadrature state `running_cost` with derivative equal to the given expression.
"""
function ode_problem(model::ModelSpec; running_cost = nothing)
    rhs = Any[model.equations...]
    states = copy(model.states)
    initial = copy(model.initial)
    if !isnothing(running_cost)
        push!(rhs, running_cost)
        push!(states, :running_cost)
        push!(initial, 0.0)
    end
    f = DynamicFunction(compile_function(model, Expr(:vect, rhs...)))
    sys = SymbolCache(states, model.parameters, :t)
    function_ = ODEFunction{false}(f; sys)
    return ODEProblem(function_, initial, model.tspan, copy(model.values); abstol = model.abstol, reltol = model.reltol)
end

"""
    DynamicFunction(f)

Hide the type of a generated right-hand side from the ODE solver, so solver code
compiles once instead of once per model. The return type is asserted for
inference.
"""
struct DynamicFunction
    f::Any
end

function (d::DynamicFunction)(u::AbstractVector{T}, p::AbstractVector{S}, t::R) where {T, S, R}
    V = isempty(p) ? promote_type(T, R) : promote_type(T, S, R)
    return convert(Vector{V}, d.f(u, p, t))::Vector{V}
end

solver(model::ModelSpec) = model.stiff ? Rodas5P() : Tsit5()

"""
    name_index(names, name, kind, what)

The position of `name` in `names`, with a helpful error message.
"""
function name_index(names::Vector{Symbol}, name, kind::AbstractString, what::AbstractString)
    sym = Symbol(name)
    index = findfirst(==(sym), names)
    isnothing(index) && input_error("$(what): \"$(name)\" is not a $(kind) of the model. Known $(kind)s: $(join(names, ", ")).")
    return index
end

"""
    output_times(model, request)

The times at which a tool reports the trajectory: `output_times` if given, otherwise
`n_points` evenly spaced times (default 101).
"""
function output_times(model::ModelSpec, request::AbstractDict)
    if haskey(request, "output_times") && !isnothing(request["output_times"])
        return to_times(request["output_times"], "output_times", model.tspan)
    end
    n = getfield_or(request, "n_points", 101)
    n isa Integer && 2 <= n <= 10_001 || input_error("n_points must be an integer between 2 and 10001.")
    return collect(range(model.tspan..., length = n))
end

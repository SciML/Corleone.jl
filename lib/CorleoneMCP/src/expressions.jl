# Parsing and validation of user-supplied expressions.
#
# Every string a client sends is parsed with `Meta.parse` and checked against an
# allowlist before anything is compiled, so a request can only describe arithmetic
# over the model's own names. No user string is ever evaluated as Julia code.

"Functions that may appear in model equations, objectives and observables."
const ALLOWED_FUNCTIONS = Set{Symbol}(
    [
        :+, :-, :*, :/, :^, :exp, :log, :log10, :log2, :sqrt, :cbrt, :abs, :abs2,
        :sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :sign,
        :min, :max, :ifelse, :<, :>, :<=, :>=,
    ]
)

"Named numerical constants."
const CONSTANTS = Dict{Symbol, Float64}(:pi => Float64(π), :π => Float64(π))

"Names that the server reserves for time, constants and generated states."
const RESERVED_NAMES = Set{Symbol}([:t, :t0, :tf, :running_cost, keys(CONSTANTS)...])

"Julia keywords, which `Base.isidentifier` accepts but cannot be bound as names."
const JULIA_KEYWORDS = Set{Symbol}(
    [
        :abstract, :baremodule, :begin, :break, :catch, :const, :continue, :do, :else, :elseif,
        :end, :export, Symbol("false"), :finally, :for, :function, :global, :if, :import, :in, :isa, :let,
        :local, :macro, :module, :mutable, :outer, :primitive, :public, :quote, :return, :struct,
        Symbol("true"), :try, :type, :using, :where, :while,
    ]
)

"Upper bound on the number of nodes in one expression."
const MAX_EXPRESSION_NODES = 10_000

"""
    ExpressionError(message)

A user-facing error raised for invalid model input. The server reports its
message back to the client so the request can be corrected.
"""
struct ExpressionError <: Exception
    message::String
end

Base.showerror(io::IO, err::ExpressionError) = print(io, err.message)

input_error(message::AbstractString) = throw(ExpressionError(String(message)))

"""
    check_name(name, kind)

Check that `name` is a plain identifier that is not reserved and return it as a
`Symbol`.
"""
function check_name(name, kind::AbstractString)
    name isa AbstractString || input_error("The $(kind) name $(repr(name)) must be a string.")
    Base.isidentifier(name) && !(Symbol(name) in JULIA_KEYWORDS) || input_error(
        "The $(kind) name \"$(name)\" is not a valid identifier. Use letters, digits and underscores, starting with a letter."
    )
    startswith(name, "_") && input_error("The $(kind) name \"$(name)\" must not start with an underscore.")
    sym = Symbol(name)
    (sym in RESERVED_NAMES || sym in ALLOWED_FUNCTIONS) && input_error(
        "The $(kind) name \"$(name)\" is reserved. Reserved names: $(join(sort!(string.(collect(RESERVED_NAMES))), ", ")) and the function names $(join(sort!(string.(collect(ALLOWED_FUNCTIONS))), ", "))."
    )
    return sym
end

"""
    parse_expression(source, what)

Parse `source` into an expression tree. Numbers are accepted as-is, and strings are
parsed as a single Julia expression. `what` names the field in error messages.
"""
function parse_expression(source, what::AbstractString)
    source isa Real && !(source isa Bool) && return Float64(source)
    source isa AbstractString || input_error("$(what) must be a string or a number, got $(repr(source)).")
    isempty(strip(source)) && input_error("$(what) is empty.")
    ex = try
        Meta.parse(source; raise = true)
    catch err
        input_error("$(what) could not be parsed: \"$(source)\" ($(sprint(showerror, err))).")
    end
    ex isa Expr && ex.head in (:incomplete, :error, :toplevel) &&
        input_error("$(what) must be one complete expression: \"$(source)\".")
    count_nodes(ex) > MAX_EXPRESSION_NODES && input_error("$(what) is too large.")
    return ex
end

count_nodes(ex::Expr) = 1 + sum(count_nodes, ex.args; init = 0)
count_nodes(_) = 1

"""
    ExpressionScope

The names an expression may refer to. Dynamic expressions (equations, running costs,
observables and path constraints) use bare names for the current value. Point
expressions (objectives and point constraints) read values with `name(time)`.
"""
struct ExpressionScope
    states::Vector{Symbol}
    parameters::Vector{Symbol}
    definitions::Vector{Pair{Symbol, Any}}
    tspan::Tuple{Float64, Float64}
end

defined_names(scope::ExpressionScope) = Set{Symbol}([scope.states; scope.parameters; first.(scope.definitions)])

function definition(scope::ExpressionScope, sym::Symbol)
    for (name, ex) in scope.definitions
        name === sym && return ex
    end
    return nothing
end

"""
    check_dynamic(ex, scope, what; allow_time = true, local_names = ())

Validate an expression over the current state, parameters, definitions and time
`t`. `local_names` are additional names, such as earlier definitions.
"""
function check_dynamic(ex, scope::ExpressionScope, what::AbstractString; allow_time::Bool = true, local_names = ())
    names = defined_names(scope)
    return walk_check(ex, what) do sym
        sym in names && return nothing
        sym in local_names && return nothing
        haskey(CONSTANTS, sym) && return nothing
        sym === :t && allow_time && return nothing
        sym in (:t0, :tf) && return nothing
        sym === :t && input_error("$(what) must not depend on the time t.")
        input_error(unknown_name_message(sym, scope, what))
    end
end

function unknown_name_message(sym::Symbol, scope::ExpressionScope, what::AbstractString)
    known = join(string.(sort!(collect(defined_names(scope)))), ", ")
    return "$(what) uses the unknown name \"$(sym)\". Known names: $(known), the time t, t0, tf and pi."
end

"""
    walk_check(on_symbol, ex, what)

Walk an expression tree, reject everything except numbers, symbols, calls of
allowed functions and vector literals, and call `on_symbol` on each free symbol.
"""
function walk_check(on_symbol, ex, what::AbstractString)
    if ex isa Symbol
        on_symbol(ex)
    elseif ex isa Real && !(ex isa Bool)
        isfinite(ex) || input_error("$(what) contains the non-finite number $(ex).")
    elseif ex isa Expr && ex.head === :call
        f = first(ex.args)
        f isa Symbol && f in ALLOWED_FUNCTIONS || input_error(
            "$(what) calls \"$(f)\", which is not an allowed function. Allowed: $(join(sort!(string.(collect(ALLOWED_FUNCTIONS))), ", "))."
        )
        foreach(arg -> walk_check(on_symbol, arg, what), ex.args[2:end])
    elseif ex isa Expr && ex.head in (:&&, :||, :comparison)
        input_error("$(what) uses \"$(ex.head)\". Use ifelse(condition, a, b) with a single comparison instead.")
    else
        input_error("$(what) contains unsupported syntax: \"$(ex)\".")
    end
    return nothing
end

"""
    substitute(ex, replacements)

Replace symbols in `ex` according to the `replacements` dictionary.
"""
substitute(ex::Symbol, replacements::AbstractDict) = get(replacements, ex, ex)
substitute(ex::Expr, replacements::AbstractDict) = Expr(ex.head, map(arg -> substitute(arg, replacements), ex.args)...)
substitute(ex, ::AbstractDict) = ex

"""
    expand_definitions(ex, scope)

Inline definitions, time constants and named constants so the result only refers
to states, parameters and `t`.
"""
function expand_definitions(ex, scope::ExpressionScope)
    replacements = Dict{Symbol, Any}(:t0 => scope.tspan[1], :tf => scope.tspan[2])
    for (name, value) in CONSTANTS
        replacements[name] = value
    end
    # Definitions may use earlier ones, so expand in order.
    for (name, value) in scope.definitions
        replacements[name] = substitute(value, replacements)
    end
    return substitute(ex, replacements)
end

"""
    at_time(ex, time, scope)

Turn a dynamic expression into a point expression evaluated at `time`: every state
and parameter `x` becomes `x(time)` and `t` becomes `time`.
"""
function at_time(ex, time::Float64, scope::ExpressionScope)
    replacements = Dict{Symbol, Any}(:t => time)
    for sym in [scope.states; scope.parameters]
        replacements[sym] = Expr(:call, sym, time)
    end
    return substitute(expand_definitions(ex, scope), replacements)
end

"""
    point_expression(source, scope, what)

Parse an objective or point constraint. Values are read with `name(time)`, where
`time` is a number or an expression of `t0`, `tf` and numbers inside the time span.
Definitions can be read at a time too, as in `rate(5.0)`.
"""
function point_expression(source, scope::ExpressionScope, what::AbstractString)
    ex = parse_expression(source, what)
    return to_point(ex, scope, what)
end

function to_point(ex::Symbol, scope::ExpressionScope, what::AbstractString)
    haskey(CONSTANTS, ex) && return CONSTANTS[ex]
    ex === :t0 && return scope.tspan[1]
    ex === :tf && return scope.tspan[2]
    ex in defined_names(scope) && input_error(
        "$(what) uses \"$(ex)\" without a time. Write $(ex)(tf) for its final value or $(ex)(2.5) for its value at t = 2.5."
    )
    ex === :t && input_error("$(what) cannot use the time t directly; read values at fixed times instead, as in x(tf).")
    return input_error(unknown_name_message(ex, scope, what))
end

function to_point(ex::Real, ::ExpressionScope, what::AbstractString)
    (ex isa Bool || !isfinite(ex)) && input_error("$(what) contains the invalid number $(ex).")
    # Keep machine integers, so that x^2 stays an integer power as in dynamic expressions.
    return ex isa Integer && typemin(Int) <= ex <= typemax(Int) ? Int(ex) : Float64(ex)
end

function to_point(ex::Expr, scope::ExpressionScope, what::AbstractString)
    ex.head === :call || walk_check(_ -> nothing, ex, what)
    f = first(ex.args)
    if f isa Symbol && f in defined_names(scope)
        length(ex.args) == 2 || input_error("$(what): $(f)(time) takes exactly one time argument.")
        time = time_value(ex.args[2], scope, what)
        f in scope.states || f in scope.parameters || return at_time(f, time, scope)
        return Expr(:call, f, time)
    end
    walk_check(_ -> nothing, Expr(:call, f), what)
    return Expr(:call, f, map(arg -> to_point(arg, scope, what), ex.args[2:end])...)
end

to_point(ex, ::ExpressionScope, what::AbstractString) = input_error("$(what) contains unsupported syntax: \"$(ex)\".")

function time_value(ex, scope::ExpressionScope, what::AbstractString)
    walk_check(ex, what) do sym
        sym in (:t0, :tf) || haskey(CONSTANTS, sym) ||
            input_error("$(what): a time argument may only use numbers, t0 and tf, got \"$(sym)\".")
    end
    value = evaluate_constant(expand_definitions(ex, scope), what)
    t0, tf = scope.tspan
    t0 <= value <= tf || input_error("$(what): the time $(value) is outside the time span [$(t0), $(tf)].")
    return value
end

"""
    evaluate_constant(ex, what)

Evaluate a validated expression that contains only numbers and allowed functions.
"""
evaluate_constant(ex::Real, ::AbstractString) = Float64(ex)
function evaluate_constant(ex::Expr, what::AbstractString)
    f = getfield(Base, first(ex.args))
    value = f(map(arg -> evaluate_constant(arg, what), ex.args[2:end])...)
    value isa Real && isfinite(value) || input_error("$(what) does not evaluate to a finite number.")
    return Float64(value)
end
evaluate_constant(ex, what::AbstractString) = input_error("$(what) contains \"$(ex)\" where a number is expected.")

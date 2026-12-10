"""
    Corleone.PEtabFormat

Dependency-free parsers for the [PEtab v2](https://petab.readthedocs.io/en/latest/v2/documentation_data_format.html)
format: identifiers, semicolon-separated lists, math expressions, and observable
and noise formulas. Formulas become Julia expressions that Corleone compiles as
observation expressions and noise maps.

The module is not exported; use qualified names such as
`Corleone.PEtabFormat.parse_expression`.
"""
module PEtabFormat

import ..Corleone
import LuxCore
import Random
import SciMLBase
import SymbolicIndexingInterface
using SciMLPublic: @public

@public FormulaParser, PEtabMath, JuliaMath, parse_formula, parse_expression
@public observable_formula, noise_model, is_petab_id, petab_id, parse_list, parse_parameter_value, substitute
@public PEtabObservable, PEtabMeasurement, PEtabCondition, PEtabPeriod, PEtabExperiment, PEtabPrior, PEtabParameter
@public PEtabModelFile, PEtabProblem, read_observables, read_measurements, read_conditions, read_experiments
@public read_parameters, read_mapping, read_problem, observation, parameter_priors, prior_density, distribution_prior
@public measurement_experiments, import_model, load_model, assemble, model_identifier, model_names, petab_ode
@public network_model, load_network, network_parameters, read_arrays
@public PEtabNetworkModel, PEtabArrayValue, PEtabSciML, read_hybridization, NetworkCall

const RESERVED = ("true", "false", "inf", "time", "nan")
const NUMBER = r"^(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?$"

const UNARY_FUNCTIONS = Dict(
    "exp" => :exp, "sqrt" => :sqrt, "abs" => :abs, "sign" => :sign,
    "ln" => :log, "log2" => :log2, "log10" => :log10,
    "sin" => :sin, "cos" => :cos, "tan" => :tan, "cot" => :cot, "sec" => :sec, "csc" => :csc,
    "arcsin" => :asin, "arccos" => :acos, "arctan" => :atan,
    "arccot" => :acot, "arcsec" => :asec, "arccsc" => :acsc,
    "sinh" => :sinh, "cosh" => :cosh, "tanh" => :tanh, "coth" => :coth, "sech" => :sech, "csch" => :csch,
    "arcsinh" => :asinh, "arccosh" => :acosh, "arctanh" => :atanh,
    "arccoth" => :acoth, "arcsech" => :asech, "arccsch" => :acsch,
)
const BINARY_FUNCTIONS = Dict("pow" => :^, "min" => :min, "max" => :max)
# `log` takes one or two arguments and `piecewise` an odd number of at least three.
const FUNCTIONS = union(keys(UNARY_FUNCTIONS), keys(BINARY_FUNCTIONS), ("log", "piecewise"))

reserved(name) = lowercase(name) in RESERVED || lowercase(name) in FUNCTIONS

"""
    is_petab_id(x) -> Bool

Whether `x` is a valid PEtab identifier: ASCII letters, digits, and underscores,
not starting with a digit, and not a reserved keyword such as `time` or a PEtab
math function name. Keywords are reserved regardless of case.
"""
function is_petab_id(x)
    x isa Union{AbstractString, Symbol} || return false
    name = string(x)
    return occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", name) && !reserved(name)
end

"""
    petab_id(x) -> Symbol

Return the PEtab identifier `x` as a `Symbol`, or throw an `ArgumentError` when it
is not valid; see [`is_petab_id`](@ref).
"""
function petab_id(x)
    is_petab_id(x) || throw(ArgumentError("`$x` is not a valid PEtab ID: use ASCII letters, digits, and underscores, start with a letter or underscore, and avoid reserved keywords."))
    return Symbol(x)
end

blank(x) = ismissing(x) || isnothing(x) || (x isa AbstractString && isempty(strip(x)))

"""
    parse_list(cell) -> Vector{String}

Split a PEtab list cell at semicolons. Blank cells (`missing`, `nothing`, or empty
strings) are empty lists; empty items are rejected. A number is a one-item list.
"""
function parse_list(cell)
    blank(cell) && return String[]
    cell isa Real && return [string(cell)]
    items = strip.(split(string(cell), ';'))
    any(isempty, items) && throw(ArgumentError("PEtab list `$cell` contains an empty item."))
    return String.(items)
end

"""
    parse_parameter_value(x) -> Union{Float64, Symbol}

Parse one value of a measurement's `observableParameters` or `noiseParameters`: a
number, `inf`, `-inf`, or a parameter ID.
"""
function parse_parameter_value(x)
    x isa Real && !(x isa Bool) && return Float64(x)
    text = strip(string(x))
    text == "inf" && return Inf
    text == "-inf" && return -Inf
    occursin(NUMBER, text) && return parse(Float64, text)
    return petab_id(text)
end
parse_parameter_values(cell) = map(parse_parameter_value, parse_list(cell))

## Tokenizer

struct Token
    kind::Symbol # :number, :identifier, :operator, or :end
    text::String
    position::Int
end

const OPERATORS = ("&&", "||", "<=", ">=", "==", "!=", "<", ">", "+", "-", "*", "/", "^", "!", "(", ")", ",")

function syntax_error(formula, position, message)
    throw(ArgumentError("Invalid PEtab math expression `$formula` at character $position: $message"))
end

function tokenize(formula::AbstractString)
    tokens = Token[]
    text = String(formula)
    i = firstindex(text)
    while i <= lastindex(text)
        c = text[i]
        if isspace(c)
            i = nextind(text, i)
        elseif isdigit(c) || (c == '.' && i < lastindex(text) && isdigit(text[nextind(text, i)]))
            m = match(r"^(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?", SubString(text, i))
            stop = i + ncodeunits(m.match)
            if stop <= lastindex(text) && (isletter(text[stop]) || text[stop] in "_.0123456789")
                syntax_error(formula, stop, "malformed number; operators must be explicit, as in `2 * x`.")
            end
            push!(tokens, Token(:number, m.match, i))
            i = stop
        elseif isascii(c) && (isletter(c) || c == '_')
            m = match(r"^[A-Za-z_][A-Za-z0-9_]*", SubString(text, i))
            push!(tokens, Token(:identifier, m.match, i))
            i += ncodeunits(m.match)
        else
            operator = findfirst(op -> startswith(SubString(text, i), op), OPERATORS)
            isnothing(operator) && syntax_error(formula, i, "unexpected character `$c`.")
            push!(tokens, Token(:operator, OPERATORS[operator], i))
            i += ncodeunits(OPERATORS[operator])
        end
    end
    push!(tokens, Token(:end, "", ncodeunits(text) + 1))
    return tokens
end

## Typed expression nodes

# PEtab expressions are float- or bool-valued. Track the kind so conversions are
# explicit: true → 1.0, false → 0.0, and nonzero floats are true.
struct Node
    expr::Any
    kind::Symbol # :float or :bool
end

base(name) = GlobalRef(Base, name)

function as_float(node::Node)
    node.kind === :float && return node.expr
    node.expr isa Bool && return Float64(node.expr)
    return Expr(:call, base(:float), node.expr)
end

function as_bool(node::Node)
    node.kind === :bool && return node.expr
    node.expr isa Real && return !iszero(node.expr)
    return Expr(:call, base(:!), Expr(:call, base(:iszero), node.expr))
end

float_call(f, args...) = Node(Expr(:call, base(f), map(as_float, args)...), :float)

## Parser

mutable struct Parser
    formula::String
    tokens::Vector{Token}
    index::Int
    time::Symbol
end

current(p::Parser) = p.tokens[p.index]
function advance!(p::Parser)
    token = current(p)
    p.index += 1
    return token
end
isoperator(token, ops...) = token.kind === :operator && token.text in ops

function expect!(p::Parser, op)
    token = advance!(p)
    isoperator(token, op) || syntax_error(p.formula, token.position, "expected `$op`.")
    return token
end

# Binding powers for left-associative binary operators, loosest first. `&&` and
# `||` share one level, as do all comparisons.
const BINARY = Dict(
    "&&" => 1, "||" => 1,
    "<" => 2, "<=" => 2, ">" => 2, ">=" => 2, "==" => 2, "!=" => 2,
    "+" => 3, "-" => 3, "*" => 4, "/" => 4,
)

function parse_binary(p::Parser, min_power)
    left = parse_unary(p)
    while true
        token = current(p)
        token.kind === :operator && haskey(BINARY, token.text) || return left
        power = BINARY[token.text]
        power < min_power && return left
        advance!(p)
        left = binary_node(token.text, left, parse_binary(p, power + 1))
    end
    return
end

function binary_node(op, a::Node, b::Node)
    op == "&&" && return Node(Expr(:&&, as_bool(a), as_bool(b)), :bool)
    op == "||" && return Node(Expr(:||, as_bool(a), as_bool(b)), :bool)
    if op in ("==", "!=") && a.kind === b.kind === :bool
        return Node(Expr(:call, base(Symbol(op)), a.expr, b.expr), :bool)
    end
    op in ("<", "<=", ">", ">=", "==", "!=") &&
        return Node(Expr(:call, base(Symbol(op)), as_float(a), as_float(b)), :bool)
    return float_call(Symbol(op), a, b)
end

# Unary operators bind looser than `^`: `-2^2` is `-(2^2)`. An exponent may itself
# start with a sign, as in `2^-1`.
function parse_unary(p::Parser)
    token = current(p)
    if isoperator(token, "-", "+", "!")
        advance!(p)
        operand = parse_unary(p)
        token.text == "!" && return Node(Expr(:call, base(:!), as_bool(operand)), :bool)
        token.text == "+" && return Node(as_float(operand), :float)
        x = as_float(operand)
        return Node(x isa Real ? -x : Expr(:call, base(:-), x), :float)
    end
    return parse_power(p)
end

function parse_power(p::Parser)
    left = parse_primary(p)
    isoperator(current(p), "^") || return left
    advance!(p)
    return float_call(:^, left, parse_unary(p))
end

function parse_primary(p::Parser)
    token = advance!(p)
    token.kind === :number && return Node(parse(Float64, token.text), :float)
    if isoperator(token, "(")
        inner = parse_binary(p, 1)
        expect!(p, ")")
        return inner
    end
    token.kind === :identifier || syntax_error(p.formula, token.position, token.kind === :end ? "unexpected end." : "unexpected `$(token.text)`.")
    name = token.text
    isoperator(current(p), "(") && return parse_call(p, token)
    name == "true" && return Node(true, :bool)
    name == "false" && return Node(false, :bool)
    name == "inf" && return Node(Inf, :float)
    name == "time" && return Node(p.time, :float)
    lowercase(name) == "nan" && syntax_error(p.formula, token.position, "NaN is not supported.")
    reserved(name) && syntax_error(p.formula, token.position, "`$name` is a reserved keyword.")
    return Node(Symbol(name), :float)
end

function parse_call(p::Parser, token)
    name = token.text
    name in FUNCTIONS || syntax_error(p.formula, token.position, "unknown function `$name`.")
    expect!(p, "(")
    args = Node[]
    if !isoperator(current(p), ")")
        push!(args, parse_binary(p, 1))
        while isoperator(current(p), ",")
            advance!(p)
            push!(args, parse_binary(p, 1))
        end
    end
    expect!(p, ")")
    arity(n) = length(args) == n || syntax_error(p.formula, token.position, "`$name` takes $n argument$(n == 1 ? "" : "s"), got $(length(args)).")
    if haskey(UNARY_FUNCTIONS, name)
        arity(1)
        return float_call(UNARY_FUNCTIONS[name], only(args))
    elseif haskey(BINARY_FUNCTIONS, name)
        arity(2)
        return float_call(BINARY_FUNCTIONS[name], args...)
    elseif name == "log"
        length(args) in (1, 2) || syntax_error(p.formula, token.position, "`log` takes one or two arguments, got $(length(args)).")
        # PEtab `log(x, b)` is the base-`b` logarithm; Julia's order is `log(b, x)`.
        return length(args) == 1 ? float_call(:log, only(args)) : float_call(:log, args[2], args[1])
    end
    return piecewise(p, token, args)
end

# piecewise(v₁, c₁, v₂, c₂, …, otherwise) returns the value of the first true
# condition. Only the selected branch is evaluated.
function piecewise(p::Parser, token, args)
    length(args) >= 3 && isodd(length(args)) ||
        syntax_error(p.formula, token.position, "`piecewise` takes value-condition pairs and an otherwise value, got $(length(args)) arguments.")
    values = args[1:2:end]
    kind = all(v -> v.kind === :bool, values) ? :bool : :float
    cast = kind === :bool ? as_bool : as_float
    expr = cast(last(values))
    for i in (length(args) - 2):-2:1
        expr = Expr(:if, as_bool(args[i + 1]), cast(args[i]), expr)
    end
    return Node(expr, kind)
end

"""
    parse_expression(formula; time = :t)

Parse a PEtab v2 math expression into a float-valued Julia expression. Numbers
become `Float64` and identifiers become `Symbol`s. PEtab's `time` becomes the
keyword argument `time`, the name of the model's independent variable (`:t` by default). Functions are
qualified with `Base`; PEtab `log(x, b)` becomes `log(b, x)`, `ln` becomes `log`,
`arcsin` and friends become `asin` and friends, and `piecewise` becomes nested
conditionals that evaluate only the selected branch. Booleans convert to `0.0`
and `1.0` where a number is required, and numbers convert to booleans by
comparison with zero.

A real `formula` is returned as `Float64`. Invalid syntax, unknown functions,
reserved keywords, and `nan` throw an `ArgumentError` naming the position.
"""
parse_expression(formula::Real; time::Symbol = :t) = Float64(formula)
function parse_expression(formula::AbstractString; time::Symbol = :t)
    p = Parser(formula, tokenize(formula), 1, time)
    current(p).kind === :end && syntax_error(formula, 1, "the expression is empty.")
    node = parse_binary(p, 1)
    token = current(p)
    token.kind === :end || syntax_error(formula, token.position, "unexpected `$(token.text)`.")
    return as_float(node)
end

"""
    substitute(expr, replacements)

Replace the symbols of `expr` that are keys of `replacements` by their values.
"""
substitute(expr::Expr, replacements) = Expr(expr.head, map(x -> substitute(x, replacements), expr.args)...)
substitute(sym::Symbol, replacements) = get(replacements, sym, sym)
substitute(x, replacements) = x

## Formula parsers

"""
    FormulaParser

Supertype of the parsers that turn formula text, such as table cells, into Julia
expressions; see [`parse_formula`](@ref). [`PEtabMath`](@ref) reads PEtab math and
[`JuliaMath`](@ref) a safe subset of Julia. Any callable `text -> expression` is
accepted wherever a parser is, too.
"""
abstract type FormulaParser end

"""
    PEtabMath()

Parse PEtab v2 math expressions with [`parse_expression`](@ref). The grammar admits
only numbers, names, PEtab operators, and PEtab functions.
"""
struct PEtabMath <: FormulaParser end

const JULIA_FUNCTIONS = (
    :+, :-, :*, :/, :^, :!, :<, :<=, :>, :>=, :(==), :!=, :≤, :≥, :≠,
    :abs, :sign, :min, :max, :clamp, :floor, :ceil, :mod, :rem, :ifelse,
    :exp, :exp2, :exp10, :expm1, :log, :log2, :log10, :log1p, :sqrt, :cbrt, :hypot,
    values(UNARY_FUNCTIONS)...,
)
const JULIA_CONSTANTS = Dict(:Inf => Inf, :NaN => NaN, :pi => Float64(pi), :π => Float64(π), :ℯ => Float64(ℯ))
const COMPARISONS = (:<, :<=, :>, :>=, :(==), :!=, :≤, :≥, :≠)

"""
    JuliaMath(; functions = PEtabFormat.JULIA_FUNCTIONS)

Parse Julia syntax, restricted to an allow-list: numbers, booleans, names,
`Inf`, `NaN`, `pi`, `ℯ`, `&&`, `||`, chained comparisons, `c ? a : b`, and calls to
the `Base` functions named in `functions` (arithmetic, comparisons, and
elementary functions by default). Everything else is rejected, including field
access, macros, interpolation, assignments, strings, keyword arguments, and calls
to other functions, so formula text cannot run arbitrary code.
"""
struct JuliaMath <: FormulaParser
    functions::Set{Symbol}
end
function JuliaMath(; functions = JULIA_FUNCTIONS)
    for f in functions
        f isa Symbol && isdefined(Base, f) || throw(ArgumentError("JuliaMath functions must name functions of Base, got `$f`."))
    end
    return JuliaMath(Set{Symbol}(functions))
end

"""
    parse_formula(parser, text; time = :t)

Parse formula `text` with `parser` into a Julia expression whose functions are
qualified, such as `GlobalRef(Base, :log)`. Implement this method for a new
[`FormulaParser`](@ref); any other callable `parser` is called as `parser(text)`.
Callers wrap the result in [`Corleone.closed_formula`](@ref), so compiling it rejects
names that are not model signals and unqualified functions.
"""
parse_formula(::PEtabMath, text::AbstractString; time::Symbol = :t) = parse_expression(text; time)
parse_formula(parser, text::AbstractString; time::Symbol = :t) = parser(text)

function parse_formula(parser::JuliaMath, text::AbstractString; time::Symbol = :t)
    expr = Meta.parse(text; raise = false)
    isnothing(expr) && throw(ArgumentError("The Julia formula is empty."))
    if expr isa Expr && expr.head in (:error, :incomplete)
        throw(ArgumentError("Invalid Julia formula `$text`: $(join(string.(expr.args), " "))"))
    end
    return julia_node(parser, expr, text)
end

function julia_error(text, message)
    throw(ArgumentError("Julia formula `$text` is not allowed: $message"))
end

julia_node(parser, x::Real, text) = x
function julia_node(parser, sym::Symbol, text)
    haskey(JULIA_CONSTANTS, sym) && return JULIA_CONSTANTS[sym]
    sym in parser.functions && julia_error(text, "function `$sym` is used as a value.")
    Base.isidentifier(sym) || julia_error(text, "`$sym` is not a plain name.")
    return sym
end
function julia_node(parser, expr::Expr, text)
    node(x) = julia_node(parser, x, text)
    if expr.head === :call
        f = first(expr.args)
        f isa Symbol && f in parser.functions || julia_error(text, "calls to `$f` are not allowed.")
        args = expr.args[2:end]
        any(arg -> arg isa Expr && arg.head in (:parameters, :kw, :...), args) &&
            julia_error(text, "keyword and splatted arguments are not allowed.")
        return Expr(:call, base(f), map(node, args)...)
    elseif expr.head === :comparison
        # a < b < c becomes (a < b) && (b < c).
        operands, operators = expr.args[1:2:end], expr.args[2:2:end]
        all(op -> op in COMPARISONS && op in parser.functions, operators) ||
            julia_error(text, "only comparison operators may be chained.")
        terms = map(i -> Expr(:call, base(operators[i]), node(operands[i]), node(operands[i + 1])), eachindex(operators))
        return foldl((a, b) -> Expr(:&&, a, b), terms)
    elseif expr.head in (:&&, :||) || (expr.head === :if && length(expr.args) == 3)
        return Expr(expr.head, map(node, expr.args)...)
    end
    return julia_error(text, "`$(expr.head)` syntax is not allowed.")
end
julia_node(parser, x, text) = julia_error(text, "`$(repr(x))` is not a number or a name.")

# Parse a formula cell and mark it as closed, so compiling rejects unknown names.
function formula_expression(parser, formula, replacements = Dict{Symbol, Any}(); time::Symbol = :t)
    formula isa Real && return Float64(formula)
    expr = substitute(parse_formula(parser, String(formula); time), replacements)
    return closed(expr)
end
closed(x::Real) = x
closed(expr) = Expr(:call, Corleone.CLOSED_FORMULA, expr)

function placeholder_values(placeholders, values, what)
    names = map(petab_id, placeholders isa AbstractString || ismissing(placeholders) || isnothing(placeholders) ? parse_list(placeholders) : placeholders)
    parsed = values isa AbstractString || values isa Real || ismissing(values) || isnothing(values) ?
        parse_parameter_values(values) : map(parse_parameter_value, values)
    length(names) == length(parsed) ||
        throw(ArgumentError("Expected $(length(names)) $what for placeholders $(join(names, ", ")), got $(length(parsed))."))
    return Dict{Symbol, Any}(zip(names, parsed))
end

"""
    observable_formula(formula, placeholders = (), values = (); parser = PEtabMath(), time = :t)

Parse an `observableFormula` with `parser` and replace its `observablePlaceholders`
by the `observableParameters` of a measurement, given as PEtab list cells or
collections of IDs and values. Values are numbers, `inf`, or parameter IDs. The
result is a closed observation expression; see [`Corleone.closed_formula`](@ref).
"""
function observable_formula(formula, placeholders = (), values = (); parser = PEtabMath(), time::Symbol = :t)
    return formula_expression(parser, formula, placeholder_values(placeholders, values, "observableParameters"); time)
end

const DISTRIBUTIONS = Dict(
    "normal" => (Corleone.CorleoneNormal, false),
    "log-normal" => (Corleone.CorleoneNormal, true),
    "laplace" => (Corleone.CorleoneLaplace, false),
    "log-laplace" => (Corleone.CorleoneLaplace, true),
)

"""
    noise_model(formula, distribution, observable_id, placeholders = (), values = (); parser = PEtabMath(), time = :t)

Translate a `noiseFormula` and `noiseDistribution` into a Corleone observation noise.
`distribution` is `normal` (the default for blank cells), `log-normal`, `laplace`,
or `log-laplace`; `formula` is the standard deviation or scale, on the log scale for
the log distributions. Placeholders are replaced as in [`observable_formula`](@ref).

A constant standard deviation of normal noise is returned as a `Float64`, so the
observation stays compatible with least squares. Otherwise the result is a noise
map `observable_id -> CorleoneNormal(observable_id, σ, log)` (or `CorleoneLaplace`)
with a closed body, in which the observable ID refers to the prediction.
"""
function noise_model(formula, distribution, observable_id, placeholders = (), values = (); parser = PEtabMath(), time::Symbol = :t)
    name = petab_id(observable_id)
    kind = blank(distribution) ? "normal" : String(strip(string(distribution)))
    check_distribution(kind)
    replacements = placeholder_values(placeholders, values, "noiseParameters")
    σ = formula isa Real ? Float64(formula) : substitute(parse_formula(parser, String(formula); time), replacements)
    return noise_expression(σ, kind, name)
end

function check_distribution(kind)
    haskey(DISTRIBUTIONS, kind) ||
        throw(ArgumentError("Unsupported noiseDistribution `$kind`; use normal, log-normal, laplace, or log-laplace."))
    return kind
end

# Translate a parsed noise scale into a fixed standard deviation or a noise map.
function noise_expression(σ, kind, name)
    density, log = DISTRIBUTIONS[kind]
    σ isa Real && density === Corleone.CorleoneNormal && !log && return Float64(σ)
    return Expr(:->, name, closed(Expr(:call, GlobalRef(Corleone, nameof(density)), name, σ, log)))
end

include("sciml.jl")
include("tables.jl")
include("assemble.jl")
include("hybrid.jl")

end

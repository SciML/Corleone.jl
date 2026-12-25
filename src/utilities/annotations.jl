import SymbolicIndexingInterface: is_parameter, is_variable

"""
$(TYPEDEF)

Metadata for a state or parameter definition, including its selector, default,
bounds, kind, and integrality. Concrete annotations are resolved against a symbolic
index provider before numerical layers are constructed.
"""
abstract type AbstractAnnotation end

"""
    Annotations(sys; kwargs...)

Read state and parameter metadata from a symbolic system. The ModelingToolkit
extension returns `(; variables, parameters)`, containing [`Tunable`](@ref) or
[`Constant`](@ref) annotations with explicit indices, defaults, bounds and kinds.
Load ModelingToolkit to use this constructor.
"""
function Annotations end

for f in (:index, :sym, :default, :kind, :integer, :transform, :prior)
    # Construct names dynamically (e.g., get_index, set_index!)
    getter = Symbol(:get_, f)
    checker = Symbol(:has_, f)
    setter = Symbol(:set_, f)

    @eval begin
        $(getter)(x::AbstractAnnotation) = getfield(x, $(QuoteNode(f)))
        $(setter)(x::AbstractAnnotation, val) = remake(x; $(f) = val)
    end
    if f != :kind
        @eval $(checker)(x::AbstractAnnotation) = !isnothing($(getter)(x))
    else
        @eval $(checker)(x::AbstractAnnotation) = $(getter)(x) != Val{:unknown}()
    end
end

set_parameter(x::AbstractAnnotation) = remake(x, kind = Val{:parameter}())
is_parameter(x::AbstractAnnotation) = has_kind(x) && get_kind(x) == Val{:parameter}()
set_variable(x::AbstractAnnotation) = remake(x, kind = Val{:variable}())
is_variable(x::AbstractAnnotation) = has_kind(x) && get_kind(x) == Val{:variable}()

is_integer_variable(x::AbstractAnnotation) = something(get_integer(x), false)
relax_integer_variable(x::AbstractAnnotation) = set_integer(x, false)

get_bounds(x::AbstractAnnotation) = annotation_bounds(get_transform(x))
get_lowerbound(x::AbstractAnnotation) = first(get_bounds(x))
get_upperbound(x::AbstractAnnotation) = last(get_bounds(x))
has_lowerbound(x::AbstractAnnotation) = !isnothing(get_lowerbound(x))
has_upperbound(x::AbstractAnnotation) = !isnothing(get_upperbound(x))
set_lowerbound(x::AbstractAnnotation, value) = remake(x; lowerbound = value)
set_upperbound(x::AbstractAnnotation, value) = remake(x; upperbound = value)
has_bounds(x::AbstractAnnotation) = has_lowerbound(x) &&  has_upperbound(x)

function is_fully_specified(x::AbstractAnnotation)
    return is_minimum_specified(x) && has_index(x) && has_sym(x) && has_default(x) &&
        has_bounds(x) && has_integer(x)
end

function is_minimum_specified(x::AbstractAnnotation)
    return (has_index(x) || has_sym(x)) &&
        (is_parameter(x) || is_variable(x))
end

"""
$(SIGNATURES)

Return the dictionary of default `(lower, upper)` bounds keyed by symbols.
The fallback returns an empty dictionary; [`ControlSymbolCache`](@ref) returns
its stored bounds dictionary by reference.
"""
default_bounds(::Any) = Dict()
is_integer_variable(::Any) = false

"""
$(SIGNATURES)

Resolve an annotation against symbolic index provider `indep`. Fill missing
index, symbol, default, bounds, and integrality metadata. Reject unknown selectors,
inconsistent symbol/index pairs, reversed bounds, and defaults outside bounds.
A missing default takes the current value in `problem`; without a problem, it
falls back to the symbolic default of `indep`, then zero.
"""
function update_annotation(x::AbstractAnnotation, indep, @nospecialize(problem = nothing))
    is_minimum_specified(x) || throw(
        ArgumentError(
            "Provide an index or symbol and a parameter or variable kind for $x."
        )
    )
    indexof = is_parameter(x) ? SymbolicIndexingInterface.parameter_index :
        SymbolicIndexingInterface.variable_index
    symbols = is_parameter(x) ? SymbolicIndexingInterface.parameter_symbols(indep) :
        SymbolicIndexingInterface.variable_symbols(indep)
    if has_index(x)
        index = get_index(x)
        # Symbol enumeration need not be in index order (e.g. parameter dictionaries).
        position = findfirst(sym -> isequal(indexof(indep, sym), index), symbols)
        isnothing(position) && throw(ArgumentError("Unknown annotation index: $index"))
        sym = symbols[position]
        if has_sym(x) && !isequal(indexof(indep, get_sym(x)), index)
            throw(ArgumentError("Annotation symbol and index refer to different entries."))
        end
    else
        sym = get_sym(x)
        index = indexof(indep, sym)
        isnothing(index) && throw(ArgumentError("Unknown annotation symbol: $sym"))
    end
    default = has_default(x) ? get_default(x) : fallback_default(problem, x, indep, sym, index)
    transform = resolve_transform(get_transform(x), get(default_bounds(indep), sym, (-Inf, Inf)))
    validate_transform(transform)
    lowerbound, upperbound = get_bounds(transform)
    lowerbound <= upperbound || throw(ArgumentError("Lower bound exceeds upper bound."))
    validate_annotation_default(default, transform)
    # Keep unbounded integer annotations representable; bounds need not have the
    # same type as the default. Explicit false must also override model metadata.
    integer = has_integer(x) ? get_integer(x) : is_integer_variable(sym)
    validate_prior(get_prior(x))
    return remake(x; index, sym, default, transform, integer)
end

# The problem holds the values a simulation would use; symbolic defaults may predate them.
# `problem` is not specialized on: each user problem has its own type (its function is
# a closure), and specializing this construction-time chain recompiled it for every one.
fallback_default(::Nothing, x, indep, sym, index) = get(SymbolicIndexingInterface.default_values(indep), sym, 0.0)
function fallback_default(@nospecialize(problem), x, indep, sym, index)
    index isa Integer || return fallback_default(nothing, x, indep, sym, index)
    source = is_parameter(x) ? problem.p : problem.u0
    values, _, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), source)
    return values[index]
end

# Priors are univariate densities implementing DensityInterface; the Distributions
# extension rejects multivariate distributions.
validate_prior(::Nothing) = nothing
function validate_prior(prior)
    DensityKind(prior) === HasDensity() || throw(
        ArgumentError(
            "Unsupported prior $(typeof(prior)); priors must be univariate densities implementing DensityInterface, " *
                "such as CorleoneNormal or a Distributions.jl distribution."
        )
    )
    return nothing
end

# Callbacks are checked after evaluation, without drawing from their RNG twice.
# Each natural value must lie in the transform's domain, so its internal value is finite.
validate_annotation_default(default, transform) = default
function validate_annotation_default(default::Number, transform)
    in_domain(transform, default) || throw(ArgumentError("Default value is outside the annotation bounds or transform domain."))
    return default
end
function validate_annotation_default(default::AbstractVector, transform)
    all(value -> value isa Number && in_domain(transform, value), default) ||
        throw(ArgumentError("Default values must be numbers within the annotation bounds or transform domain."))
    return default
end

"""
$(SIGNATURES)

Initialize `n` scalar values from a scalar, vector, or callback. Count callbacks
`(rng, n::Int)` take precedence, preserving untyped callbacks. Otherwise a callback
accepting `(rng, times::AbstractVector)` receives the supplied initialization times.
Validate the result's shape and the domain of `transform` once, without reevaluating
the callback.
Supplied vectors and callback results are retained by reference.
"""
function initialize_annotation_values(default, rng, n::Int, times, transform)
    values = if default isa Number
        fill(default, n)
    elseif default isa AbstractVector
        default
    elseif applicable(default, rng, n)
        default(rng, n)
    elseif times isa AbstractVector && applicable(default, rng, times)
        default(rng, times)
    else
        throw(ArgumentError("Default must be a scalar, a vector, or an initializer accepting (rng, n::Int) or (rng, times::AbstractVector). Time-based initializers require initialization times."))
    end
    values isa AbstractVector || throw(ArgumentError("An initializer must return an AbstractVector."))
    length(values) == n || throw(DimensionMismatch("Expected $n initial values, got $(length(values))."))
    return validate_annotation_default(values, transform)
end

"""
$(TYPEDEF)

A state or parameter annotation. The type parameter `T` selects tunable (`true`)
or fixed (`false`) values. Missing metadata is represented by `nothing`, except
for the unknown kind `Val(:unknown)`. Use [`Tunable`](@ref) or [`Constant`](@ref)
to construct annotations.

# Fields
$(FIELDS)
"""
@concrete terse struct DynamicVariable{T} <: AbstractAnnotation
    "The original state or parameter index, or `nothing` before resolution."
    index
    "The state or parameter symbol, or `nothing` before resolution."
    sym
    "The annotation kind: `Val(:variable)`, `Val(:parameter)`, or `Val(:unknown)`."
    kind
    "A scalar, vector, count/timepoint initializer, or `nothing` to inherit the symbolic default."
    default
    "Whether the value is integer-valued, or `nothing` to inherit symbol metadata."
    integer
    "A BoundedTransform identity or an explicit scalar transform from internal to natural values."
    transform
    "A univariate prior distribution on natural values, or `nothing`."
    prior
end

"""
$(SIGNATURES)

Return `true` if the annotation is tunable and `false` if it is fixed.
"""
is_tunable(::DynamicVariable{T}) where {T} = T

# Preserve the tunability type parameter while allowing field types to change.
function SciMLBase.remake(
        x::DynamicVariable{T};
        index = x.index, sym = x.sym, kind = x.kind, default = x.default,
        lowerbound = missing, upperbound = missing, integer = x.integer,
        transform = x.transform, prior = x.prior,
    ) where {T}
    transform = annotation_transform(transform, nothing, nothing)
    transform = replace_transform_bounds(transform, lowerbound, upperbound)
    return DynamicVariable{T}(index, sym, kind, default, integer, transform, prior)
end

function Base.show(io::IO, ::MIME"text/plain", f::DynamicVariable{T}) where {T}
    name = f.sym isa AbstractVector ? string(f.sym) :
        has_sym(f) ? string(SymbolicIndexingInterface.getname(f.sym)) : ""
    output = isempty(name) ? "" : name * "="
    if has_default(f)
        output *= string(get_default(f))
    end
    output *= T ? " (free" : " (fixed"
    if is_parameter(f)
        output *= " parameter)"
    elseif is_variable(f)
        output *= " variable)"
    else
        output *= ")"
    end
    return print(io, output)
end

# `Tunable` stores values in Lux parameters and `Constant` in Lux state; their
# constructors differ only in the `DynamicVariable` flag. The docstrings below
# attach to the generated keyword constructors.
for (name, tunable) in ((:Tunable, true), (:Constant, false))
    @eval begin
        function $name(;
                index = nothing, sym = nothing, kind::Val = Val{:unknown}(), default = nothing,
                lowerbound = nothing, upperbound = nothing, integer::Union{Nothing, Bool} = nothing,
                transform = nothing, prior = nothing
            )
            isnothing(index) && isnothing(sym) && isnothing(default) &&
                throw(ArgumentError("Provide an index, a symbol, or a default for a named evaluation parameter."))
            return DynamicVariable{$tunable}(index, sym, kind, default, integer, annotation_transform(transform, lowerbound, upperbound), prior)
        end

        function $name(index_or_sym; kwargs...)
            return if SymbolicIndexingInterface.symbolic_type(index_or_sym) == SymbolicIndexingInterface.NotSymbolic()
                $name(; index = index_or_sym, kwargs...)
            else
                $name(; sym = index_or_sym, kwargs...)
            end
        end

        function $name(selectors::AbstractVector; kwargs...)
            return all(x -> x isa Integer, selectors) ?
                $name(; index = selectors, kwargs...) : $name(; sym = selectors, kwargs...)
        end

        $name(x::Pair; kwargs...) = $name(first(x); default = last(x), kwargs...)
    end
end

"""
$(SIGNATURES)

Construct an annotation whose values are stored in Lux parameters. Supply an
index or symbol, a vector of indices or symbols, a positional `selector => default` pair, or the `index`/`sym`
keywords. Optional keywords are `kind`, `default`, `lowerbound`, `upperbound`,
`integer`, `transform`, and `prior`. Missing metadata is resolved from the symbolic
container. For an [`EvaluationLayer`](@ref) keyword, supply a scalar `default`
and let the keyword provide the name.

`transform` is an increasing scalar transform from internal to natural values (load
TransformVariables, e.g. `asℝ₊`). Lux parameters then store internal values, while
defaults and layer outputs remain natural. With no explicit transform, a
[`BoundedTransform`](@ref) stores the bounds and uses identity coordinates. Explicit
transforms replace this object and supply their own optimizer bounds;
TransformVariables transforms use `(-Inf, Inf)`. `prior` is a univariate
distribution on natural values (load Distributions); see [`log_prior`](@ref).

Use `kind = Val(:variable)` for initial-condition resets and `Val(:parameter)`
for parameter definitions. Pair the annotation with its time grid to define a layer.

`default` accepts a scalar, a vector, or a callback `(rng, n::Int) -> values` or
`(rng, times::AbstractVector) -> values`. Untyped callbacks retain the count-based
interpretation; the count signature wins if both are applicable. State defaults
have one value per reset time, in supplied grid order. Parameter defaults have one
value per interval; time-based callbacks receive `[tspan[1]; switching_times]`.
A parameter without switching times has one value at `tspan[1]`.

For vector selectors, supply one default per selector: a vector of scalars gives
constant guesses, and a vector of vectors gives per-variable time series. Omitted
defaults inherit metadata separately. Bounds, transforms, and priors may be shared or
per-selector vectors. Grouped annotations expand into scalar definitions before layer construction.

Scalar and vector bounds are checked when resolving annotations. Callback output
length and bounds are checked during Lux setup. Vectors and callback results are
retained by reference; use a callback that allocates when independent setup arrays
are needed.
"""
Tunable(; kwargs...)

"""
$(SIGNATURES)

Construct a fixed-value annotation with the same selectors and metadata keywords
as [`Tunable`](@ref). Values are stored in Lux state through [`FixedLayer`](@ref),
and active fixed initial conditions do not contribute shooting residuals. For an
[`EvaluationLayer`](@ref) keyword, supply a scalar `default` and let the keyword
provide the name.
"""
Constant(; kwargs...)

function scalar_annotations(annotation::AbstractAnnotation)
    index, sym = get_index(annotation), get_sym(annotation)
    selectors = index isa AbstractVector ? index : sym
    selectors isa AbstractVector || return (annotation,)
    isempty(selectors) && throw(ArgumentError("An annotation must select at least one entry."))
    n = length(selectors)
    default = get_default(annotation)
    lowerbound, upperbound = get_bounds(annotation)
    transform, prior = get_transform(annotation), get_prior(annotation)
    for (field, value) in (
            (:index, index), (:sym, sym), (:default, default),
            (:lowerbound, lowerbound), (:upperbound, upperbound),
            (:transform, transform), (:prior, prior),
        )
        if field in (:index, :sym, :default) && !isnothing(value)
            value isa AbstractVector || throw(ArgumentError("Grouped annotation $field must be a vector."))
        end
        value isa AbstractVector && length(value) != n &&
            throw(DimensionMismatch("Grouped annotation $field must have $n entries."))
    end
    entry(value, i) = value isa AbstractVector ? value[i] : value
    return map(eachindex(selectors)) do i
        remake(
            annotation;
            index = entry(index, i), sym = entry(sym, i),
            default = entry(default, i),
            lowerbound = entry(lowerbound, i),
            upperbound = entry(upperbound, i),
            transform = entry(transform, i),
            prior = entry(prior, i)
        )
    end
end


process_definition(y, x::Val, ks::Tuple, v; @nospecialize(problem = nothing)) = reduce(
    vcat, map(ks) do k
        process_definition(y, x, k, v; problem)
    end
)

process_definition(y, x::Val, ks::AbstractArray, v; @nospecialize(problem = nothing)) = map(ks) do k
    process_definition(y, x, k, v; problem)
end

function process_definition(indep, kind::Val, k, v; @nospecialize(problem = nothing))
    var = Tunable(k, kind = kind)
    return update_annotation(var, indep, problem) => v
end

function process_definition(indep, kind::Val, annotation::AbstractAnnotation, grid; @nospecialize(problem = nothing))
    has_kind(annotation) && get_kind(annotation) != kind &&
        throw(ArgumentError("Annotation kind does not match the layer being constructed."))
    resolved = map(scalar_annotations(annotation)) do scalar
        update_annotation(set_kind(scalar, kind), indep, problem) => grid
    end
    return resolved isa Tuple ? only(resolved) : resolved
end

"""
$(TYPEDEF)

A block of parameters stored together as one vector of Lux parameters, such as the
weights of a neural network. Wrap a [`Tunable`](@ref) or [`Constant`](@ref)
annotation that selects the parameters by a vector of indices or symbols, or by
one symbol whose parameter index is a vector, and pass the block to a
[`ShootingLayer`](@ref) or [`Experiments`](@ref) alone or paired with `nothing`.

A block is constant in time and shared by all experiments. Its entries share one
transform, one pair of bounds and one prior, which applies to each entry. `default`
is a scalar, a vector with one value per entry, or a callback `(rng, n::Int) -> values`;
without one, the entries keep their values in the problem. Integer blocks are not
supported.

# Fields
$(FIELDS)
"""
struct ParameterBlock{A <: AbstractAnnotation}
    "The block's name, which keys its Lux parameters."
    name::Symbol
    "The annotation selecting the block's parameters."
    annotation::A
end

is_variable(::ParameterBlock) = false
is_parameter(::ParameterBlock) = true

Base.show(io::IO, ::MIME"text/plain", x::ParameterBlock) =
    print(io, "ParameterBlock ", x.name, " (", is_tunable(x.annotation) ? "free" : "fixed", ")")

# A block given alone, or paired with `nothing` as constant definitions are.
block_definition(x::ParameterBlock) = x
function block_definition(x::Pair{<:ParameterBlock})
    isnothing(last(x)) || throw(ArgumentError("Parameter block $(first(x).name) is constant in time; pair it with `nothing` or pass it alone."))
    return first(x)
end
block_definition(::Any) = nothing

"""
$(SIGNATURES)

Resolve the integer parameter indices selected by [`ParameterBlock`](@ref) `x`
against symbolic index provider `sys`. Validates that the indices are non-empty
and unique, returning a `Vector{Int}`.
"""
function block_indices(sys, x::ParameterBlock)
    annotation = x.annotation
    index, sym = get_index(annotation), get_sym(annotation)
    indices = if !isnothing(index)
        index isa Integer ? [index] : index
    elseif sym isa AbstractVector
        map(s -> SymbolicIndexingInterface.parameter_index(sys, s), sym)
    elseif !isnothing(sym)
        resolved = SymbolicIndexingInterface.parameter_index(sys, sym)
        resolved isa Integer ? [resolved] : resolved
    else
        throw(ArgumentError("Select the parameters of block $(x.name) by indices or symbols."))
    end
    indices isa AbstractVector && all(i -> i isa Integer, indices) ||
        throw(ArgumentError("Parameters of block $(x.name) must resolve to integer indices."))
    isempty(indices) && throw(ArgumentError("Parameter block $(x.name) must select at least one parameter."))
    allunique(indices) || throw(ArgumentError("Parameter block $(x.name) selects a parameter more than once."))
    return collect(Int, indices)
end

"""
$(SIGNATURES)

Resolve a [`ParameterBlock`](@ref) against `sys` and the canonical tunable values
`values` of a problem. Return a construction entry with the block's indices and a
[`ParameterCollection`](@ref) holding one value per entry.
"""
function resolve_parameter_block(sys, x::ParameterBlock, values)
    annotation = x.annotation
    has_kind(annotation) && !is_parameter(annotation) &&
        throw(ArgumentError("Parameter block $(x.name) must select parameters."))
    something(get_integer(annotation), false) && throw(ArgumentError("Parameter block $(x.name) cannot be integer-valued."))
    indices = block_indices(sys, x)
    all(i -> 1 <= i <= length(values), indices) ||
        throw(ArgumentError("Parameter block $(x.name) selects indices outside the tunable parameters."))
    transform = resolve_transform(get_transform(annotation), (-Inf, Inf))
    validate_transform(transform)
    lowerbound, upperbound = get_bounds(transform)
    lowerbound <= upperbound || throw(ArgumentError("Lower bound exceeds upper bound."))
    prior = get_prior(annotation)
    validate_prior(prior)
    default = has_default(annotation) ? get_default(annotation) : values[indices]
    default isa Number && validate_annotation_default(default, transform)
    initialize = (rng, n) -> initialize_annotation_values(default, rng, n, nothing, transform)
    parameter = ParameterCollection(initialize, length(indices), transform, prior)
    return (;
        index = first(indices), indices, sym = nothing, name = x.name, grid = nothing,
        parameter, fixed = !is_tunable(annotation), block = true,
    )
end

is_block_entry(entry) = get(entry, :block, false)
group_indices(group) = is_block_entry(first(group)) ? copy(first(group).indices) : [entry.index for entry in group]

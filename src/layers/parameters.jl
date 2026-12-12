"""
$(TYPEDEF)

A layer storing tunable values initialized during Lux setup. Lux parameters hold
internal values and calls return natural values. The default BoundedTransform
uses identity coordinates.

# Fields
$(FIELDS)

Calling with `(index, ps, st)` returns the natural value of `ps.ps[index]` and `st`.
"""
@concrete terse struct ParameterCollection <: LuxCore.AbstractLuxLayer
    "The initializer called as `init_parameters(rng, out_dims)` during Lux setup."
    init_parameters
    "The number of stored parameter values."
    out_dims
    "An increasing scalar transform from stored internal values to natural values, or a BoundedTransform identity."
    transform
    "A univariate prior on natural values, or `nothing`."
    prior
end

ParameterCollection(init_parameters, out_dims) = ParameterCollection(init_parameters, out_dims, BoundedTransform(), nothing)

LuxCore.initialparameters(rng::Random.AbstractRNG, x::ParameterCollection) =
    (; ps = internal_values(x.transform, x.init_parameters(rng, x.out_dims)))
LuxCore.initialstates(::Random.AbstractRNG, ::ParameterCollection) = (;)
# Shape queries must not execute user initializers or consume RNG values.
LuxCore.parameterlength(x::ParameterCollection) = x.out_dims
LuxCore.statelength(::ParameterCollection) = 0

function (x::ParameterCollection)(index, ps, st::NamedTuple)
    return natural_values(x.transform, getindex(ps.ps, index)), st
end

"""
$(TYPEDEF)

A wrapper that stores the inner layer's parameters and state in Lux state.
The wrapper has no trainable parameters. Calling it forwards its stored values
to the inner layer and retains that layer's updated state.

# Fields
$(FIELDS)
"""
@concrete terse struct FixedLayer <: LuxCore.AbstractLuxWrapperLayer{:layer}
    "The inner layer whose parameters are held fixed in Lux state."
    layer
end


LuxCore.initialparameters(::Random.AbstractRNG, ::FixedLayer) = (;)
LuxCore.parameterlength(::FixedLayer) = 0
LuxCore.statelength(x::FixedLayer) = LuxCore.parameterlength(x.layer) + LuxCore.statelength(x.layer)
LuxCore.initialstates(rng::Random.AbstractRNG, x::FixedLayer) = (;
    states = LuxCore.initialstates(rng, x.layer),
    parameters = LuxCore.initialparameters(rng, x.layer),
)

function (x::FixedLayer)(val, ps, st::NamedTuple)
    out, new_st = x.layer(val, st.parameters, st.states)
    return out, (; states = new_st, parameters = st.parameters)
end

"""
$(TYPEDEF)

A [`ParameterBlock`](@ref) of parameters that are constant in time, stored as one
[`ParameterCollection`](@ref). Calling with `(t, ps, st)` returns the natural values
of all entries as a vector and `st`.

# Fields
$(FIELDS)
"""
@concrete terse struct VectorParameter <: LuxCore.AbstractLuxWrapperLayer{:parameter}
    "The block's name."
    name
    "The collection holding one value per block entry."
    parameter
end

(x::VectorParameter)(t, ps, st::NamedTuple) = natural_values(x.parameter.transform, ps.ps), st

is_block_layer(x) = x isa VectorParameter || (x isa FixedLayer && x.layer isa VectorParameter)
is_block_type(type) =
    type <: VectorParameter || (type <: FixedLayer && fieldtype(type, :layer) <: VectorParameter) || is_passthrough_block(type)

# Resolve the lookup once, then sample scalar buffers using the same index.
apply_scalar_collections(layer::LuxCore.AbstractLuxLayer, index, ps, st) = LuxCore.apply(layer, index, ps, st)

@generated function apply_scalar_collections(layers::NamedTuple{names}, index, ps, st) where {names}
    outs = [gensym(:out) for _ in names]
    states = [gensym(:state) for _ in names]
    calls = [:(($(outs[i]), $(states[i])) = layers.$name(index, ps.$name, st.$name)) for (i, name) in enumerate(names)]
    return quote
        $(calls...)
        return [$(outs...)], NamedTuple{$names}(($(states...),))
    end
end

# Construction metadata. Every numerical leaf still owns a scalar-valued vector.
function group_scalar_collections(entries; separate = (), merge_passthrough = false)
    groups = Vector{eltype(entries)}[]
    for entry in entries
        position = if entry.index in separate || is_block_entry(entry)
            nothing
        elseif isnothing(entry.parameter)
            # Undefined variables share one pass-through block when requested.
            merge_passthrough ? findfirst(group -> isnothing(first(group).parameter) && first(group).index ∉ separate, groups) : nothing
        else
            findfirst(groups) do group
                first(group).index ∉ separate && !isnothing(first(group).parameter) && !is_block_entry(first(group)) &&
                    isequal(first(group).grid, entry.grid)
            end
        end
        isnothing(position) ? push!(groups, [entry]) : push!(groups[position], entry)
    end
    return groups
end

# A single undefined variable keeps its scalar pass-through; several form one block.
passthrough_layer(group) = length(group) == 1 ? PassThrough(first(group).name) :
    PassThrough(first(group).name, length(group))

# Singleton groups keep their existing parameter layout. Larger groups wrap
# fixed scalar buffers individually so tunable and fixed values share a lookup.
function shared_grid_layer(constructor, group, lookup)
    entry = first(group)
    if is_block_entry(entry)
        layer = VectorParameter(entry.name, entry.parameter)
        return entry.name => (entry.fixed ? FixedLayer(layer) : layer)
    end
    if length(group) == 1
        layer = constructor(entry.name, lookup, entry.parameter)
        return entry.name => (entry.fixed ? FixedLayer(layer) : layer)
    end
    parameters = NamedTuple(Tuple(item.name => (item.fixed ? FixedLayer(item.parameter) : item.parameter) for item in group))
    return entry.name => constructor(entry.name, lookup, parameters)
end

collection_permutation(indices) = sortperm(reduce(vcat, indices; init = Int[]))
number_of_tunable_collections(::ParameterCollection) = 1
number_of_tunable_collections(::FixedLayer) = 0
number_of_tunable_collections(layers::NamedTuple) = sum(number_of_tunable_collections, values(layers); init = 0)

function collection_scalar_type(layer::ParameterCollection, ps, st)
    values = ps.ps
    isempty(values) && return eltype(values)
    T = eltype(values)
    return isconcretetype(T) ? typeof(first(values)) : mapreduce(typeof, promote_type, values)
end
collection_scalar_type(layer::FixedLayer, ps, st) = collection_scalar_type(layer.layer, st.parameters, st.states)
@generated function collection_scalar_type(layers::NamedTuple{names}, ps, st) where {names}
    types = [:(collection_scalar_type(layers.$name, ps.$name, st.$name)) for name in names]
    return :(promote_type($(types...)))
end
ChainRulesCore.@non_differentiable collection_scalar_type(layer, ps, st)

# Called only while generating code: scalar extraction precedes vector assembly.
function child_scalar_expressions(type, out)
    type <: FixedLayer && return child_scalar_expressions(fieldtype(type, :layer), out)
    :parameter in fieldnames(type) || return [out]
    collection = fieldtype(type, :parameter)
    return collection <: NamedTuple ? [:($out[$i]) for i in 1:fieldcount(collection)] : [out]
end

function canonical_output_expression(types, outs)
    any(is_block_type, types) && return block_output_expression(types, outs)
    scalars = reduce(vcat, map(child_scalar_expressions, types, outs); init = Any[])
    isempty(scalars) && return :(Any[])
    flat = gensym(:flat)
    promoted = gensym(:promoted)
    scalar_types = [:(typeof($flat[$i])) for i in eachindex(scalars)]
    assembly = Expr(:vect, [:(convert($promoted, $flat[permutation[$i]])) for i in eachindex(scalars)]...)
    return Expr(:block, :($flat = ($(scalars...),)), :($promoted = promote_type($(scalar_types...))), assembly)
end

# With parameter blocks, children are concatenated in declaration order and then
# permuted. Scalars still enter through vector literals; blocks are converted
# elementwise, so every segment is a plain vector of one promoted element type.
function block_output_expression(types, outs)
    flat = gensym(:flat)
    promoted = gensym(:promoted)
    scalars = Any[]
    segments = Any[]
    element_types = Any[]
    for (type, out) in zip(types, outs)
        if is_block_type(type)
            push!(segments, :(block_values($promoted, $out)))
            push!(element_types, :(eltype($out)))
            continue
        end
        members = child_scalar_expressions(type, out)
        positions = length(scalars) .+ eachindex(members)
        append!(scalars, members)
        push!(segments, Expr(:vect, [:(convert($promoted, $flat[$i])) for i in positions]...))
        append!(element_types, [:(typeof($flat[$i])) for i in positions])
    end
    return quote
        $flat = ($(scalars...),)
        $promoted = promote_type($(element_types...))
        vcat($(segments...))[permutation]
    end
end

block_values(::Type{T}, values) where {T} = map(value -> convert(T, value), values)

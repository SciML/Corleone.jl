"""
$(TYPEDEF)

One or more piecewise-constant parameters sharing a lookup. Lookup times separate intervals, so a grid
of `n` switching times stores `n + 1` values. A `nothing` grid stores one constant
value. Calling with `(t, ps, st)` returns `(value, next_st)`.

# Fields
$(FIELDS)
"""
@concrete terse struct PiecewiseConstant <: LuxCore.AbstractLuxContainerLayer{(:lookup, :parameter)}
    "The optional name of the parameter."
    name
    "The time lookup selecting a piecewise-constant interval."
    lookup
    "A scalar parameter collection or NamedTuple of scalar collections sharing this grid."
    parameter
end

"""
$(SIGNATURES)

Construct interval values on `timegrid` from a scalar, vector, or count/timepoint
initializer as described by [`Tunable`](@ref). Each switching time belongs to the
following interval. Supply switching times in sorted order. A `nothing` grid creates
one value. Time-based callbacks require
`initialization_times`, one per interval; `Parameter` supplies the problem start
followed by the switching times. `cache` optionally caches time lookups. Output
length and `bounds` are checked during Lux setup.
"""
function PiecewiseConstant(
        timegrid::Union{AbstractVector{<:Number}, Nothing}, default;
        name = nothing, cache = nothing, initialization_times = nothing,
        bounds = (-Inf, Inf), transform = nothing, prior = nothing, kwargs...
    )
    lookup = LookUp(timegrid, cache)
    n = isnothing(timegrid) ? 1 : length(timegrid) + 1
    isnothing(initialization_times) || length(initialization_times) == n ||
        throw(DimensionMismatch("Expected $n parameter initialization times."))
    transform = annotation_transform(transform, bounds...)
    initialize = (rng, n) -> initialize_annotation_values(default, rng, n, initialization_times, transform)
    return PiecewiseConstant(name, lookup, ParameterCollection(initialize, n, transform, prior))
end

function PiecewiseConstant(timegrid::Union{AbstractVector{<:Number}, Nothing}, parameters::NamedTuple; name = nothing, cache = nothing)
    return PiecewiseConstant(name, LookUp(timegrid, cache), parameters)
end

function (pc::PiecewiseConstant)(t, ps, st)
    (; lookup, parameter) = pc
    (idx, _), lookup_st = LuxCore.apply(lookup, t, ps.lookup, st.lookup)
    params, parameter_st = apply_scalar_collections(parameter, idx, ps.parameter, st.parameter)
    return params, (; lookup = lookup_st, parameter = parameter_st)
end

get_timestops(pc::PiecewiseConstant, ps, st, ::Type{T}) where {T} = get_timestops(pc.lookup, nothing, st.lookup, T)
get_timestops(::VectorParameter, ps, st, ::Type{T}) where {T} = T[]
get_timestops(pc::FixedLayer, ps, st, ::Type{T}) where {T} = get_timestops(pc.layer, st.parameters, st.states, T)

"""
$(TYPEDEF)

A collection of per-parameter piecewise-constant layers. Calling with `(t, ps, st)`
returns the reconstructed problem parameters and updated Lux state. Fixed values
are held in Lux state through [`FixedLayer`](@ref).

# Fields
$(FIELDS)
"""
@concrete terse struct Parameter <: LuxCore.AbstractLuxContainerLayer{(:parameters,)}
    "The optional name of the parameter collection."
    name
    "Reconstructs the problem parameters from their canonical tunable values."
    repack
    "Shared-grid parameter layers, keyed by the first member's symbol."
    parameters
    "Original parameter indices represented by each shared-grid layer."
    indices
end

Parameter(name, repack, parameters) = Parameter(name, repack, parameters, Tuple([i] for i in 1:length(parameters)))

function LuxCore.initialstates(rng::Random.AbstractRNG, layer::Parameter)
    return (;
        parameters = map(child -> LuxCore.initialstates(rng, child), layer.parameters),
        permutation = collection_permutation(layer.indices),
    )
end

"""
$(SIGNATURES)

Construct parameter layers from `annotation => timegrid` definitions and
[`ParameterBlock`](@ref)s. Unspecified parameters receive one tunable value initialized
from the problem. `Constant` annotations and entries selected by `fixed` store values
in Lux state; `fixed` holds a block when it selects all of the block's entries. Two or
more `fixed` parameters without a definition are held as one block named after the
first of them, so layers do not grow with the number of fixed parameters (for example
the weights of a network). `sys` supplies symbols, defaults, and annotation bounds.
"""
function Parameter(
        prob::SciMLBase.AbstractSciMLProblem,
        raw_definitions...;
        name = nothing,
        fixed = [],
        sys = get_symbolic_container(prob),
    )
    blocks = Any[block for block in map(block_definition, collect(Any, raw_definitions)) if !isnothing(block)]
    raw_definitions = filter(definition -> isnothing(block_definition(definition)), collect(Any, raw_definitions))
    definitions = reduce(
        vcat, map(raw_definitions) do definition
            process_definition(sys, Val(:parameter), definition...; problem = prob)
        end; init = Pair[]
    )
    vals, repack, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), prob.p)
    fixed_indices = map(k -> k isa Integer ? k : SymbolicIndexingInterface.parameter_index(sys, k), fixed)
    automatic = automatic_fixed_block(sys, definitions, blocks, fixed_indices)
    isnothing(automatic) || push!(blocks, automatic)
    block_entries = map(blocks) do block
        entry = resolve_parameter_block(sys, block, vals)
        selected = count(in(fixed_indices), entry.indices)
        0 < selected < length(entry.indices) &&
            throw(ArgumentError("`fixed` must select all or none of the entries of parameter block $(entry.name)."))
        return selected > 0 ? merge(entry, (; fixed = true)) : entry
    end
    in_blocks = reduce(vcat, map(entry -> entry.indices, block_entries); init = Int[])
    indices = vcat(map(definition -> get_index(first(definition)), definitions), in_blocks)
    allunique(indices) || throw(ArgumentError("Define each parameter only once."))
    symbols = SymbolicIndexingInterface.parameter_symbols(sys)
    blocked = Set(in_blocks)
    entries = map(filter(i -> i ∉ blocked, eachindex(vals))) do i
        sym = only(filter(s -> SymbolicIndexingInterface.parameter_index(sys, s) == i, symbols))
        position = findfirst(==(i), indices)
        if isnothing(position)
            grid, default, tunable, transform, prior = nothing, vals[i], true, BoundedTransform(), nothing
        else
            annotation, grid = definitions[position]
            default, tunable = get_default(annotation), is_tunable(annotation)
            transform, prior = get_transform(annotation), get_prior(annotation)
        end
        times = isnothing(grid) ? [first(prob.tspan)] : vcat([first(prob.tspan)], grid)
        n = length(times)
        initialize = (rng, n) -> initialize_annotation_values(default, rng, n, times, transform)
        parameter = ParameterCollection(initialize, n, transform, prior)
        fixed_value = !tunable || i in fixed_indices
        return (; index = i, name = Symbol(sym), grid, parameter, fixed = fixed_value)
    end
    groups = group_scalar_collections(vcat(Any[], entries, block_entries))
    parameters = map(groups) do group
        entry = first(group)
        return shared_grid_layer(PiecewiseConstant, group, LookUp(entry.grid, nothing))
    end
    names = map(first, parameters)
    allunique(names) || throw(ArgumentError("Parameter block names must differ from each other and from parameter names."))
    return Parameter(name, repack, NamedTuple(parameters), Tuple(map(group_indices, groups)))
end


# Fixed parameters without a definition or block of their own share one block.
function automatic_fixed_block(sys, definitions, blocks, fixed_indices)
    defined = Set{Int}(get_index(first(definition)) for definition in definitions)
    foreach(block -> union!(defined, block_indices(sys, block)), blocks)
    free = sort!(collect(Int, setdiff(fixed_indices, defined)))
    length(free) < 2 && return nothing
    symbols = SymbolicIndexingInterface.parameter_symbols(sys)
    name = Symbol(only(filter(s -> SymbolicIndexingInterface.parameter_index(sys, s) == first(free), symbols)))
    return ParameterBlock(name, Constant(free))
end

function get_timestops(pc::Parameter, ps, st, ::Type{T} = Float64) where {T}
    tstops = reduce(
        vcat, map(keys(pc.parameters)) do id
            get_timestops(pc.parameters[id], nothing, st.parameters[id], T)
        end; init = T[]
    )
    sort!(tstops)
    unique!(tstops)
    return tstops
end

function (layer::Parameter)(t, ps, st)
    (; repack, parameters) = layer
    out, new_st = apply_parameters(parameters, t, ps.parameters, st.parameters, st.permutation)
    return repack(out), merge(st, (; parameters = new_st))
end

@generated function apply_parameters(params::NamedTuple{names}, t, ps, st::NamedTuple{names}, permutation) where {names}
    outs = Symbol[]
    sts = Symbol[]
    exprs = Expr[]
    for n in names
        push!(outs, gensym(:out))
        push!(sts, gensym(:st))
        push!(
            exprs,
            :(($(last(outs)), $(last(sts))) = params.$(n)(t, ps.$(n), st.$(n)))
        )
    end
    push!(
        exprs,
        :(new_st = NamedTuple{$(names)}(($(sts...),)))
    )
    # Children return scalars. A vector literal preserves scalar tracking;
    # ReverseDiff's vcat overload would instead track the array as a whole.
    push!(
        exprs,
        :(vals = $(canonical_output_expression(fieldtypes(params), outs)))
    )
    push!(exprs, :(return vals, new_st))
    return Expr(:block, exprs...)
end

(layer::Parameter)(prob::SciMLBase.AbstractDEProblem, ps, st) = layer(first(prob.tspan), ps, st)
(layer::Parameter)(sol::SciMLBase.AbstractTimeseriesSolution, ps, st) = layer(last(current_time(sol)), ps, st)

# Rebuild only changed parameter fields; extensions can preserve their own axes.
replace_parameter_fields(ps::NamedTuple, fields::NamedTuple) = merge(ps, fields)

function parameter_segment_layout(collection, inserted, times)
    added = filter(t -> isnothing(collection) || t ∉ collection, times)
    isempty(added) && return nothing
    grid = sort!(unique!(isnothing(collection) ? collect(added) : vcat(collection, added)))
    source = vcat(1, [isnothing(collection) ? 1 : searchsortedlast(collection, t) + 1 for t in grid])
    marked = [
        i + 1 for (i, t) in enumerate(grid)
            if t in added || (!isnothing(collection) && searchsortedlast(collection, t) + 1 in inserted)
    ]
    return grid, source, marked
end
ChainRulesCore.@non_differentiable parameter_segment_layout(collection, inserted, times)

function add_parameter_segments!(layer::PiecewiseConstant, ps, st, times)
    number_of_tunable_collections(layer.parameter) == 0 && return ps, st
    layout = parameter_segment_layout(st.lookup.collection, st.lookup.inserted, times)
    isnothing(layout) && return ps, st
    grid, source, inserted = layout
    parameters, parameter_state = expand_parameter_collections(layer.parameter, ps.parameter, st.parameter, source)
    next_ps = replace_parameter_fields(ps, (; parameter = parameters))
    lookup = merge(
        st.lookup, (;
            collection = grid, inserted,
            cache = isnothing(st.lookup.cache) ? nothing : empty(st.lookup.cache),
        )
    )
    return next_ps, merge(st, (; lookup, parameter = parameter_state))
end

add_parameter_segments!(::Union{FixedLayer, VectorParameter}, ps, st, times) = (ps, st)

function add_parameter_segments!(layer::Parameter, ps, st, times)
    names = keys(layer.parameters)
    updated = map(names) do name
        add_parameter_segments!(layer.parameters[name], getproperty(ps.parameters, name), st.parameters[name], times)
    end
    parameters = NamedTuple{names}(map(first, updated))
    states = NamedTuple{names}(map(last, updated))
    return replace_parameter_fields(ps, (; parameters)), merge(st, (; parameters = states))
end


function expand_parameter_collections(::ParameterCollection, ps, st, source)
    return replace_parameter_fields(ps, (; ps = ps.ps[source])), st
end
function expand_parameter_collections(layer::FixedLayer, ps, st, source)
    parameters, state = expand_parameter_collections(layer.layer, st.parameters, st.states, source)
    return ps, merge(st, (; parameters, states = state))
end
function expand_parameter_collections(layers::NamedTuple, ps, st, source)
    names = keys(layers)
    updated = map(names) do name
        expand_parameter_collections(layers[name], getproperty(ps, name), st[name], source)
    end
    return NamedTuple{names}(map(first, updated)), NamedTuple{names}(map(last, updated))
end

# Time-grid adaptation. `plan` lists `(a, b, w)` per new interval: the new value
# is `v[a] + w * (v[b] - v[a])`, so constant sampling uses `w = 0`.
function resample_values(values, plan)
    return [w == 0 ? values[a] : values[a] + w * (values[b] - values[a]) for (a, b, w) in plan]
end

function resample_parameter_collections(collection::ParameterCollection, ps, st, f, name)
    return replace_parameter_fields(ps, (; ps = f(ps.ps, collection, name))), st
end
function resample_parameter_collections(layer::FixedLayer, ps, st, f, name)
    parameters, state = resample_parameter_collections(layer.layer, st.parameters, st.states, f, name)
    return ps, merge(st, (; parameters, states = state))
end
function resample_parameter_collections(layers::NamedTuple, ps, st, f, name)
    names = keys(layers)
    updated = map(names) do member
        resample_parameter_collections(layers[member], getproperty(ps, member), st[member], f, member)
    end
    return NamedTuple{names}(map(first, updated)), NamedTuple{names}(map(last, updated))
end

grid_lookup_state(::PiecewiseConstant, st) = st.lookup
grid_lookup_state(layer::FixedLayer, st) = grid_lookup_state(layer.layer, st.states)
grid_lookup_state(::VectorParameter, st) = (; collection = nothing, inserted = Int[])

# Replace one shared-grid group's lookup and resample all of its members.
# `f(values, plan, collection, member)` returns the member's new values.
function adapt_parameter_grid(pc::PiecewiseConstant, ps, st, grid, plan_for, f, name)
    plan = plan_for(st.lookup.collection)
    member_values = (values, collection, member) -> f(values, plan, collection, member)
    parameters, parameter_state = resample_parameter_collections(pc.parameter, ps.parameter, st.parameter, member_values, name)
    lookup = merge(
        st.lookup, (;
            collection = grid, inserted = Int[],
            cache = isnothing(st.lookup.cache) ? nothing : empty(st.lookup.cache),
        )
    )
    return replace_parameter_fields(ps, (; parameter = parameters)), merge(st, (; lookup, parameter = parameter_state))
end
adapt_parameter_grid(layer::VectorParameter, args...) =
    throw(ArgumentError("Parameter block $(layer.name) is constant in time and has no time grid."))
function adapt_parameter_grid(layer::FixedLayer, ps, st, args...)
    parameters, state = adapt_parameter_grid(layer.layer, st.parameters, st.states, args...)
    return ps, merge(st, (; parameters, states = state))
end

number_of_parameter_constraints(layer::PiecewiseConstant, st) =
    number_of_tunable_collections(layer.parameter) * length(st.lookup.inserted)
number_of_parameter_constraints(::Union{FixedLayer, VectorParameter}, st) = 0
function number_of_parameter_constraints(layer::Parameter, st)
    return sum(keys(layer.parameters); init = 0) do name
        number_of_parameter_constraints(layer.parameters[name], st.parameters[name])
    end
end
ChainRulesCore.@non_differentiable number_of_parameter_constraints(layer, st)

parameter_constraint_entry(::FixedLayer, ps, inserted) = (; fixed = true, values = nothing, inserted)
parameter_constraint_entry(::ParameterCollection, ps, inserted) = (; fixed = false, values = ps.ps, inserted)
function parameter_constraint_entries(layer::PiecewiseConstant, ps, st)
    layers = layer.parameter
    if layers isa NamedTuple
        return map(keys(layers)) do name
            parameter_constraint_entry(layers[name], getproperty(ps.parameter, name), st.lookup.inserted)
        end
    end
    return (parameter_constraint_entry(layers, ps.parameter, st.lookup.inserted),)
end
parameter_constraint_entries(layer::FixedLayer, ps, st) =
    layer.layer isa VectorParameter ? () : ((; fixed = true, values = nothing, inserted = Int[]),)
# Blocks are constant in time and never segmented, so they have no constraint entries.
parameter_constraint_entries(::VectorParameter, ps, st) = ()
# Entries in declaration order. Fixed and tunable entries have different types,
# so the tuple is heterogeneous; `st.permutation` maps canonical to declaration order.
function declared_parameter_constraint_entries(layer::Parameter, ps, st)
    names = Val(keys(layer.parameters))
    parts = map(
        parameter_constraint_entries, values(layer.parameters),
        property_values(ps.parameters, names), property_values(st.parameters, names)
    )
    return concatenate_tuples(parts...)
end
# Constant property names keep NamedTuple and ComponentArray access inferable.
@generated function property_values(x, ::Val{names}) where {names}
    return Expr(:tuple, (:(getproperty(x, $(QuoteNode(name)))) for name in names)...)
end
# Recursion keeps the element types concrete; foldl over splats widens them.
concatenate_tuples() = ()
concatenate_tuples(a::Tuple, rest::Tuple...) = (a..., concatenate_tuples(rest...)...)
function parameter_constraint_entries(layer::Parameter, ps, st)
    flat = declared_parameter_constraint_entries(layer, ps, st)
    return map(i -> flat[i], constraint_permutation(layer, st.permutation))
end

# Constraint entries skip parameter blocks; map the canonical permutation onto the
# remaining scalar entries in declaration order.
function constraint_permutation(layer::Parameter, permutation)
    any(is_block_layer, values(layer.parameters)) || return permutation
    block = reduce(
        vcat, map((child, indices) -> fill(is_block_layer(child), length(indices)), values(layer.parameters), layer.indices);
        init = Bool[]
    )
    rank = cumsum(.!block)
    return [rank[i] for i in permutation if !block[i]]
end
ChainRulesCore.@non_differentiable constraint_permutation(layer, permutation)

parameter_constraint_values(::Nothing, inserted, residuals) = similar(residuals, 0)
parameter_constraint_values(values, inserted, residuals) = [values[i] - values[i - 1] for i in inserted]

function append_parameter_constraints(layer::Parameter, ps, st, residuals)
    number_of_parameter_constraints(layer, st) == 0 && return residuals
    # Convert entries to residual vectors before permuting: indexing a tuple of equal
    # vector types with a runtime index stays concrete, whereas the entries do not.
    parts = map(declared_parameter_constraint_entries(layer, ps, st)) do entry
        parameter_constraint_values(entry.values, entry.inserted, residuals)
    end
    return vcat(residuals, reduce(vcat, [parts[i] for i in constraint_permutation(layer, st.permutation)]))
end

write_parameter_entry!(res, index, ::Nothing, inserted) = index
write_parameter_entry!(res, index, values, inserted) =
    write_values!(res, index, (values[i] - values[i - 1] for i in inserted))
function write_parameter_constraints!(res, index, layer::Parameter, ps, st)
    flat = declared_parameter_constraint_entries(layer, ps, st)
    for i in constraint_permutation(layer, st.permutation)
        entry = flat[i]
        index = write_parameter_entry!(res, index, entry.values, entry.inserted)
    end
    return index
end

active_parameter_columns(::FixedLayer, ids, st, t) = BitSet()
active_parameter_columns(::VectorParameter, ids, st, t) = BitSet(Int(i) for i in ids.ps)
function active_parameter_columns(layer::PiecewiseConstant, ids, st, t)
    position = isnothing(st.lookup.collection) ? 1 : searchsortedlast(st.lookup.collection, t) + 1
    if layer.parameter isa NamedTuple
        columns = BitSet()
        for name in keys(layer.parameter)
            layer.parameter[name] isa FixedLayer && continue
            push!(columns, Int(getproperty(ids.parameter, name).ps[position]))
        end
        return columns
    end
    return BitSet([Int(ids.parameter.ps[position])])
end
function active_parameter_columns(layer::Parameter, ids, st, t)
    columns = BitSet()
    for name in keys(layer.parameters)
        union!(columns, active_parameter_columns(layer.parameters[name], getproperty(ids.parameters, name), st.parameters[name], t))
    end
    return columns
end

# Resolve only the selected signal. Build the canonical index-to-group mapping
# once so repeated queries do not scan groups or materialize unused dependencies.
function parameter_signal_locations(layer::Parameter, st)
    locations = Tuple{Symbol, Union{Nothing, Symbol, Int}}[]
    sizehint!(locations, sum(length, layer.indices; init = 0))
    for (group, name) in enumerate(keys(layer.parameters))
        child = layer.parameters[name]
        grouped = !(child isa FixedLayer) && child.parameter isa NamedTuple
        for position in eachindex(layer.indices[group])
            # A block entry is located by its position in the block.
            member = is_block_layer(child) ? position : grouped ? keys(child.parameter)[position] : nothing
            push!(locations, (name, member))
        end
    end
    return locations[st.permutation]
end
function parameter_signal_dependency(layer::Parameter, ids, st, location, t)
    name, member = location
    child = layer.parameters[name]
    child isa FixedLayer && return BitSet()
    child isa VectorParameter && return BitSet([Int(getproperty(ids.parameters, name).ps[member])])
    parameters = getproperty(ids.parameters, name).parameter
    if !isnothing(member)
        child.parameter[member] isa FixedLayer && return BitSet()
        parameters = getproperty(parameters, member)
    end
    grid = st.parameters[name].lookup.collection
    intervals = if t isa Tuple
        lookup!(nothing, grid, first(t)):lookup!(nothing, grid, last(t))
    else
        interval = lookup!(nothing, grid, t)
        interval:interval
    end
    return BitSet(Int(parameters.ps[i]) for i in intervals)
end

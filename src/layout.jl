const ContainerType{names} = Union{NamedTuple{names}, LuxCore.AbstractLuxContainerLayer{names}}
function append_tunable!(coll, x::Union{Corleone.FixedLayer, Corleone.PassThrough}) end
function append_tunable!(coll, name, x::Union{Corleone.FixedLayer, Corleone.PassThrough}) end
append_tunable!(coll, name, x::Corleone.ParameterCollection) = push!(coll, name => x)
append_tunable!(coll, name, x::C) where {C <: ContainerType{(:ps,)}} = push!(coll, name => x.ps)
function append_tunable!(coll, name, x::AbstractVector)
    isempty(x) || push!(coll, name => x)
    return nothing
end
# Converting packed parameters can expose an empty named tuple as an empty vector.
function append_tunable!(coll, x::AbstractVector)
    isempty(x) || throw(ArgumentError("Expected a named parameter collection."))
    return nothing
end
function append_tunable!(coll, x::NamedTuple)
    for (name, pc) in pairs(x)
        append_tunable!(coll, name, pc)
    end
    return
end
append_tunable!(coll, name, x::NamedTuple) = append_tunable!(coll, x)
function append_tunable!(coll, x::C) where {C <: ContainerType{(:lookup, :parameter)}}
    return append_tunable!(coll, x.name, x.parameter)
end
append_tunable!(coll, name, x::C) where {C <: ContainerType{(:lookup, :parameter)}} = append_tunable!(coll, name, x.parameter)
append_tunable!(coll, x::C) where {C <: ContainerType{(:parameters,)}} = append_tunable!(coll, x.parameters)
append_tunable!(coll, x::C) where {C <: ContainerType{(:initialconditions,)}} = append_tunable!(coll, x.initialconditions)

"""
    structured_unitrange(ps::Union{Number, AbstractArray}, start)

Return the packed index range for a parameter leaf and advance `start` to
the next available index. A scalar uses one index and an array uses
`length(ps)` indices.
"""
function structured_unitrange(psNT::Union{Number, AbstractArray}, start::Ref{I}) where {I <: Integer}
    return UnitRange(start[], (start[] += I(length(psNT))) - I(1))
end
"""
    structured_unitrange(ps::NamedTuple, start=Ref(1))

Return a named tuple of packed index ranges with the same nesting as `ps`.
Visit fields in order and advance `start` for each parameter leaf.
"""
function structured_unitrange(psNT::NamedTuple{names}, start::Ref{I} = Ref{Int}(1)) where {names, I <: Integer}
    return NamedTuple{names}((structured_unitrange(psNT[key], start) for key in names))
end


layout_parameter_tree(ps::NamedTuple) = ps
layout_parameter_tree(ps) = NamedTuple(ps)
layout_parameter_indices(ps, start = Ref(1)) = structured_unitrange(layout_parameter_tree(ps), start)


multilookup(::Union{FixedLayer, PassThrough}, index, indices, ps, st) = Int[], Int[], st
function multilookup(::Corleone.ParameterCollection, idx::AbstractVector, indices, ps, st)
    return getindex(ps.ps, idx), indices, st
end
multilookup(layer::Corleone.ParameterCollection, idx::AbstractVector, indices::AbstractVector, ps, st) = multilookup(layer, idx, only(indices), ps, st)

function multilookup(layer::Corleone.InitialCondition, t, indices::AbstractVector{I}, ps, st) where {I <: Integer}
    haskey(layer.lookup, t, ps.lookup, st.lookup) || return Int[], Int[], st
    (idx, _), lookup_st = LuxCore.apply(layer.lookup, t, ps.lookup, st.lookup)
    params, indices, parameter_st = multilookup(layer.parameter, [idx], indices, ps.parameter, st.parameter)
    return params, indices, (; lookup = lookup_st, parameter = parameter_st)
end
function multilookup(layer::Corleone.PiecewiseConstant, t, indices::AbstractVector{I}, ps, st) where {I <: Integer}
    (idx, _), lookup_st = LuxCore.apply(layer.lookup, t, ps.lookup, st.lookup)
    params, indices, parameter_st = multilookup(layer.parameter, [idx], indices, ps.parameter, st.parameter)
    return params, indices, (; lookup = lookup_st, parameter = parameter_st)
end
multilookup(layer::Union{Corleone.InitialCondition, Corleone.PiecewiseConstant}, t, indices::AbstractVector{V}, ps, st) where {V <: AbstractVector} = multilookup(layer, t, only(indices), ps, st)


@generated function multilookup(collection::NamedTuple{names}, t_or_idx, indices, ps::NamedTuple{names}, st::NamedTuple{names}) where {names}
    outs = [gensym(:out) for _ in names]
    inds = [gensym(:index) for _ in names]
    states = [gensym(:state) for _ in names]
    calls = [:(($(outs[i]), $(inds[i]), $(states[i])) = multilookup(collection.$name, t_or_idx, indices[$i], ps.$name, st.$name)) for (i, name) in enumerate(names)]
    return quote
        $(calls...)
        return reduce(append!, ($(outs...),); init = Int[]), reduce(append!, ($(inds...),); init = Int[]), NamedTuple{$names}(($(states...),))
    end
end


function multilookup(parameter::Corleone.Parameter, t, ps, st)
    ind = 0
    indicesvec = sortperm(st.permutation)
    indices = parameter.indices .|> length |> collect .|> l -> indicesvec[(ind + 1):(ind += l)]
    ret, indices, ret_st = multilookup(parameter.parameters, t, indices, ps.parameters, st.parameters)
    return reduce(append!, ret; init = Int[]), merge(st, (; parameters = ret_st))
end

function multilookup(initialcondition::Corleone.InitialConditions, t, ps, st)
    ind = 0
    indicesvec = sortperm(st.permutation)
    indices = initialcondition.indices .|> length |> collect .|> l -> indicesvec[(ind + 1):(ind += l)]
    ret, indices, ret_st = multilookup(initialcondition.initialconditions, t, indices, ps.initialconditions, st.initialconditions)
    ret = reduce(append!, ret; init = Int[])[sortperm(indices)]
    return ret, merge(st, (; initialconditions = ret_st))
end

function multilookup(mslayer::Corleone.ShootingLayer, t, msps, msst)
    init_ret, init_st = multilookup(mslayer.initialcondition, t, msps.initialcondition, msst.initialcondition)
    param_ret, param_st = multilookup(mslayer.parameter, t, msps.parameter, msst.parameter)
    return isempty(param_ret) ? init_ret : isempty(init_ret) ? param_ret : vcat(init_ret, param_ret), merge(msst, (; initialcondition = init_st, parameter = param_st))
end

"""
    get_collection_layout(layer::ShootingLayer, ps, st)

Return `(layout, st)` with one-based indices for each tunable collection.
`layout.initialcondition` maps state symbols to indices and `layout.parameter`
maps parameter and control symbols to indices. The layout numbers state
collections first, followed by parameter and control collections. Pass the
initialized parameters as a named tuple or a packed `ComponentArray`.
"""
function get_collection_layout(::ShootingLayer, ps, st)
    parameters = layout_parameter_tree(ps)
    indices = Base.Fix2(structured_unitrange, Ref(1))
    initialcondition = collection_layout(indices, parameters.initialcondition)
    parameter = collection_layout(indices, parameters.parameter)
    return (; initialcondition, parameter), st
end

function collection_layout(indices, parameters)
    collections = Pair{Symbol, AbstractVector}[]
    append_tunable!(collections, parameters)
    names = Tuple(first.(collections))
    columns = map(collections) do (_, values)
        return collect(indices(values))
    end
    return NamedTuple{names}(Tuple(columns))
end

"""
    get_collection_layout(stages::Stages, ps, st)

Return `(layout, st)` with a collection group for each `stage_k` in the
original container. Columns index the full packed parameter vector. Pass
`ps` as a named tuple or a packed `ComponentArray`.

Each shooting phase has its own `initialcondition` and `parameter` collections,
including phases connected by a [`StageTransition`](@ref). Each connector has
an empty `initialcondition` group and a `parameter` group containing its
transition parameters under `p` or its linkage parameters under `θ`.

The columns of a [`StageLinkage`](@ref)'s lifted interface state are prepended
to the corresponding state collections of the following shooting phase.
States without tunable resets in that phase get a collection containing just
their interface column.
"""
function get_collection_layout(stages::Stages, ps, st)
    layers = stages.layers
    check_shooting_stage_sequence(layers)
    names = _multistage_keys(stages)
    ids = layout_parameter_indices(ps)
    groups = map(eachindex(layers)) do i
        layer = layers[i]
        columns = ids[names[i]]
        if layer isa StageTransition
            return (; initialcondition = (;), parameter = (; p = collect(columns.p)))
        elseif layer isa StageLinkage
            return (; initialcondition = (;), parameter = (; θ = collect(columns.θ)))
        end

        initialcondition = collection_layout(identity, columns.initialcondition)
        if i > 1 && layers[i - 1] isa StageLinkage
            initialcondition = prepend_linkage_initialconditions(
                layer, initialcondition, ids[names[i - 1]].u0
            )
        end
        return (; initialcondition, parameter = collection_layout(identity, columns.parameter))
    end
    return NamedTuple{names}(Tuple(groups)), st
end

function prepend_linkage_initialconditions(layer::ShootingLayer, initialcondition, incoming)
    symbols = Tuple(variable_symbols(layer.sys))
    length(incoming) == length(symbols) ||
        throw(DimensionMismatch("StageLinkage must supply the full initial state of the following shooting phase."))
    names = map(Symbol, symbols)
    columns = map(symbols, names) do symbol, name
        column = incoming[variable_index(layer.sys, symbol)]
        return [column; get(initialcondition, name, Int[])]
    end
    return NamedTuple{names}(columns)
end


"""
    get_shooting_layout(layer::ShootingLayer, ps, st)

Return `(layout, next_st)`. The `interval_k` entries of `layout` contain one-based
column indices into the original packed parameter vector.

- `u0` contains tunable state assignments at the interval's left boundary in
  canonical state order. At later boundaries this is also the matching-row
  order. At the start of the phase these assignments are free initial values.
- `p` contains tunable parameters and controls used in the interval, along
  with tunable state assignments at interior resets.

A parameter column can appear in more than one interval when the value is shared.
Use [`add_parameter_segments!`](@ref) if each interval needs its own parameter copy.
"""
get_shooting_layout(layer::ShootingLayer, ps, st) =
    shooting_layout(layer, layout_parameter_indices(ps), st)

function shooting_layout(mslayer::ShootingLayer, msps_indices, msst)
    tstops = msst.timestops
    sranges = shooting_ranges(mslayer, msst, tstops)

    interval_layouts = NamedTuple[]
    for srange in sranges
        ret_dependent, msst_init = multilookup(mslayer.initialcondition, tstops[srange[1]], msps_indices.initialcondition, msst.initialcondition)
        msst = merge(msst, (; initialcondition = msst_init))

        ret_free, msst_param = multilookup(mslayer.parameter, tstops[srange[1]], msps_indices.parameter, msst.parameter)
        msst = merge(msst, (; parameter = msst_param))

        for t_index in srange[2:(end - 1)]
            temp_ret_free, msst = multilookup(mslayer, tstops[t_index], msps_indices, msst)
            append!(ret_free, temp_ret_free)
        end
        unique!(ret_free)
        push!(interval_layouts, (u0 = ret_dependent, p = ret_free))
    end
    return numbered_layout(:interval_, interval_layouts), msst
end


"""
    get_constraint_layout(layer::ShootingLayer, ps, st; nuser=0)

Return `(layout, st)` with one-based row ranges into the vector returned by
[`optimization_constraints`](@ref). The first `nuser` rows belong to the
flattened user constraints and are returned in `layout.user`.

For each shooting interval, `layout.state.interval_k.u0` covers the matching
rows at its left boundary and `layout.state.interval_k.interior` covers later
partial resets in the interval. Within each reset, rows follow canonical state
order. `layout.parameter` contains the inserted-parameter matching rows in
canonical parameter order, then increasing inserted index.

Extraction uses the shooting schedule and does not run the dynamics.
"""
function get_constraint_layout(layer::ShootingLayer, ps, st; nuser::Integer = 0)
    nuser >= 0 || throw(ArgumentError("The user constraint count must be nonnegative."))
    state, parameter = shooting_constraint_layout(layer, st, nuser)
    return (; user = 1:nuser, state, parameter), st
end

function shooting_constraint_layout(layer::ShootingLayer, st, row_offset)
    times = st.timestops
    intervals = shooting_ranges(layer, st, times)
    # offsets[i] is the last packed row before the reset at times[i].
    offsets = fill(Int(row_offset), length(times))
    for i in 1:(length(times) - 1)
        offsets[i + 1] = offsets[i] + state_matching_count(layer.initialcondition, st.initialcondition, times[i], first(layer.problem.tspan))
    end
    state = map(intervals) do interval
        i = first(interval)
        boundary = offsets[min(i + 1, last(interval))]
        (; u0 = (offsets[i] + 1):boundary, interior = (boundary + 1):offsets[last(interval)])
    end
    offset = last(offsets)
    parameter = (offset + 1):(offset + number_of_parameter_constraints(layer.parameter, st.parameter))
    return numbered_layout(:interval_, state), parameter
end

"""
    get_constraint_layout(layer::EvaluationLayer, ps, st; nuser=nothing)

Return `(layout, st)` with the same fields as the shooting-layer layout.
`nuser` is the flattened user row count. When omitted, a cached pattern can
supply the count if the shooting stops and matching row count agree with the
prepared layout. Supply `nuser` or prepare a new problem after rescheduling.
A layer with neither a cached pattern nor user constraints uses zero.
"""
function get_constraint_layout(layer::EvaluationLayer, ps, st; nuser = nothing)
    if isnothing(nuser)
        sparsity = layer.sparsity
        nuser = if !isnothing(sparsity)
            # Splitting parameters can add matching rows at existing shooting stops.
            nshooting = get_number_of_shooting_constraints(layer, ps, st)
            if optimization_schedule(layer, st) != sparsity.source_timestops || nshooting != sparsity.nshooting
                throw(ArgumentError("The cached constraint layout uses a different shooting schedule. Supply nuser or prepare a new CorleoneDynamicOptProblem."))
            end
            size(sparsity.jacobian, 1) - sparsity.nshooting
        elseif isempty(layer.constraints)
            0
        else
            throw(ArgumentError("Pass the prepared problem or supply the flattened user constraint count as nuser."))
        end
    end
    layout, _ = get_constraint_layout(layer.shooting, ps.shooting, st.shooting; nuser)
    return layout, st
end

"""
    get_constraint_layout(prob::CorleoneDynamicOptProblem{<:Union{EvaluationLayer, ShootingLayer}})

Return `(layout, prob.st)` for the prepared problem. The layout uses the
problem's evaluation grid and obtains the flattened user row count from the
constraint bounds and shooting constraint count.
"""
function get_constraint_layout(prob::CorleoneDynamicOptProblem{<:Union{EvaluationLayer, ShootingLayer}})
    check_optimization_schedule(prob.source_timestops, optimization_schedule(prob.layer, prob.st))
    st = optimization_state(prob.layer, prob.st, prob.evaluation_grid)
    layout, _ = get_constraint_layout(prob.layer, prob.ps, st; nuser = length(prob.lcons) - prob.nshooting)
    last(layout.parameter) == length(prob.lcons) ||
        throw(ArgumentError("Shooting layout changed; reconstruct CorleoneDynamicOptProblem."))
    return layout, prob.st
end


numbered_layout(prefix, entries) =
    NamedTuple{Tuple(Symbol(prefix, i) for i in eachindex(entries))}(Tuple(entries))


function check_shooting_stage_sequence(layers)
    if isempty(layers) || iseven(length(layers)) ||
            !all(layer -> layer isa ShootingLayer, layers[1:2:end]) ||
            !all(layer -> layer isa Union{StageTransition, StageLinkage}, layers[2:2:end])
        throw(ArgumentError("A multistage layout requires shooting phases separated by StageTransition or StageLinkage."))
    end
    return nothing
end

"""
    shooting_systems(stages::Stages)

Return a vector of step-two ranges indexing the `ShootingLayer` entries in
`stages.layers`. A `StageTransition` keeps the adjacent phases in the same range.
A `StageLinkage` starts a new range at the following phase. The container must
begin and end with a `ShootingLayer`, with exactly one connector between
consecutive phases.
"""
function shooting_systems(stages::Stages)
    layers = stages.layers
    check_shooting_stage_sequence(layers)
    starts = [1; [i + 1 for i in 2:2:length(layers) if layers[i] isa StageLinkage]]
    stops = [starts[2:end] .- 2; length(layers)]
    return [start:2:stop for (start, stop) in zip(starts, stops)]
end

"""
    get_shooting_layout(stages::Stages, ps, st)

Return `(layout, next_st)` with shooting systems named `stage_1`, `stage_2`,
and so on in application order. Each system has consecutive `interval_k`
entries with `u0` and `p` column indices into the original packed parameter
vector. Tunable state assignments at a phase's start are included in `p`.
The container must begin and end with a `ShootingLayer`, with exactly one
`StageTransition` or `StageLinkage` between consecutive phases. Shared
parameter columns can appear in more than one interval.

A `StageTransition` merges the preceding phase's last interval with the next
phase's first interval and includes the transition parameters in the merged
interval's `p`. The merged interval keeps the preceding interval's `u0`.
For a block-diagonal Hessian, the transition should read data from the
preceding phase's last shooting interval.

A `StageLinkage` starts a new system. The first interval's `u0` contains the
linkage's interface state, and the preceding system's last interval includes
the jump parameters in `p`. The first system has an empty initial `u0`.
"""
get_shooting_layout(stages::Stages, ps, st) =
    shooting_layout(stages, layout_parameter_indices(ps), st)

function shooting_layout(stages::Stages, ids, st)
    names = _multistage_keys(stages)
    next_st = st
    groups = map(shooting_systems(stages)) do phases
        intervals = NamedTuple[]
        for i in phases
            key = names[i]
            phase, phase_st = shooting_layout(stages.layers[i], ids[key], st[key])
            next_st = merge(next_st, NamedTuple{(key,)}((phase_st,)))
            first_interval = first(phase)
            free = vcat(first_interval.u0, first_interval.p)
            if i != first(phases)
                outgoing = last(intervals)
                intervals[end] = (; u0 = outgoing.u0, p = vcat(outgoing.p, ids[names[i - 1]].p, free))
            else
                incoming = i == 1 ? Int[] : collect(ids[names[i - 1]].u0)
                if i > 1 && length(incoming) != length(stages.layers[i].problem.u0)
                    throw(DimensionMismatch("StageLinkage before $key must supply the full initial state."))
                end
                push!(intervals, (; u0 = incoming, p = free))
            end
            append!(intervals, Base.tail(Tuple(phase)))
        end
        connector = last(phases) + 1
        if connector <= length(names)
            outgoing = last(intervals)
            intervals[end] = (; u0 = outgoing.u0, p = vcat(outgoing.p, ids[names[connector]].θ))
        end
        return numbered_layout(:interval_, intervals)
    end
    return numbered_layout(:stage_, groups), next_st
end

"""
    get_constraint_layout(stages::Stages, ps, st; nuser=0, nparameter=0)

Return `(layout, st)` with one-based row indices into the vector returned by
[`optimization_constraints`](@ref). The container follows the phase and
connector sequence accepted by [`get_shooting_layout`](@ref).

- `layout.user` covers the first `nuser` path constraint rows.
- `layout.state` uses the shooting system and interval names from
  [`get_shooting_layout`](@ref). Each interval has `u0` rows for left-boundary
  state matches and `interior` rows for partial resets. An interval merged at
  a `StageTransition` keeps the preceding interval's `u0` and collects
  interior rows from both intervals.
- `layout.parameter_matches.stage_k` covers inserted-parameter matching rows
  from the phases in that shooting system.
- `layout.linkage.stage_k` covers the `StageLinkage` residual entering that
  system. It is empty for the first system.
- `layout.parameter` covers the final `nparameter` rows for problem-wide
  parameter constraints.
"""
function get_constraint_layout(stages::Stages, ps, st; nuser::Integer = 0, nparameter::Integer = 0)
    nuser >= 0 && nparameter >= 0 || throw(ArgumentError("Constraint counts must be nonnegative."))
    names = _multistage_keys(stages)
    systems = shooting_systems(stages)
    row_offset = nuser
    link_offset = nuser + get_number_of_shooting_constraints(stages, ps, st)
    states, links, parameter_matches = NamedTuple[], UnitRange{Int}[], Vector{Int}[]
    for phases in systems
        intervals, parameters = NamedTuple[], Int[]
        for i in phases
            phase, rows = shooting_constraint_layout(stages.layers[i], st[names[i]], row_offset)
            if i == first(phases)
                append!(intervals, values(phase))
            else
                outgoing = last(intervals)
                intervals[end] = (; u0 = outgoing.u0, interior = vcat(outgoing.interior, first(phase).interior))
                append!(intervals, Base.tail(Tuple(phase)))
            end
            append!(parameters, rows)
            row_offset = last(rows)
        end
        width = first(phases) == 1 ? 0 : get_number_of_linkage_constraints(stages.layers[first(phases) - 1])
        push!(links, (link_offset + 1):(link_offset + width))
        link_offset += width
        push!(states, numbered_layout(:interval_, intervals))
        push!(parameter_matches, parameters)
    end
    return (;
            user = 1:nuser, state = numbered_layout(:stage_, states),
            linkage = numbered_layout(:stage_, links), parameter_matches = numbered_layout(:stage_, parameter_matches),
            parameter = (link_offset + 1):(link_offset + nparameter),
        ), st
end

"""
    get_constraint_layout(prob::CorleoneDynamicOptProblem{<:Stages})

Return `(layout, prob.st)` for a prepared multistage problem. The layout has
the same fields as the `Stages` method and infers the flattened path and
problem-wide parameter constraint counts from the prepared constraints.
"""
function get_constraint_layout(prob::CorleoneDynamicOptProblem{<:Stages})
    nuser = sum(prob.constraints.path; init = 0) do (_, f, tidx, series)
        # Timed expressions compile to literal vectors.
        return isnothing(tidx) ? length(f.components) : series ? length(tidx) : 1
    end
    nlink = get_number_of_linkage_constraints(prob.layer)
    nparameter = length(prob.lcons) - nuser - prob.nshooting - nlink
    nshooting = get_number_of_shooting_constraints(prob.layer, prob.ps, prob.st)
    nshooting == prob.nshooting || throw(ArgumentError("Shooting layout changed; reconstruct CorleoneDynamicOptProblem."))
    return get_constraint_layout(prob.layer, prob.ps, prob.st; nuser, nparameter)
end

function transformed_state_columns(layer::ShootingLayer, ids, st)
    columns = BitSet()
    for (collection, coords, _) in parameter_collections(layer.initialcondition, ids.initialcondition, st.initialcondition)
        collection.transform isa BoundedTransform || union!(columns, coords.ps)
    end
    return columns
end

function transformed_state_columns(stages::Stages, ids, st)
    columns = BitSet()
    for (key, layer) in zip(_multistage_keys(stages), stages.layers)
        layer isa ShootingLayer && union!(columns, transformed_state_columns(layer, ids[key], st[key]))
    end
    return columns
end


"""
    get_variable_layout(layer, ps, st)

Return the variable layout of a `ShootingLayer`, `EvaluationLayer`, or `Stages`
for use by solver extensions. All column indices refer to the original packed
parameter vector.

- `shooting` has the structure returned by [`get_shooting_layout`](@ref). For
  an evaluation layer it describes the wrapped shooting layer.
- `evaluation` lists evaluation-only parameter columns in packed order.
- `transformed` lists state columns with a nonidentity parameter transform.
- `nvariables` is the length of the packed parameter vector.
"""
function get_variable_layout(layer::Union{ShootingLayer, EvaluationLayer, Stages}, ps, st)
    start = Ref(1)
    ids = layout_parameter_indices(ps, start)
    shooting, shooting_ids, shooting_st = shooting_components(layer, ids, st)
    intervals, _ = shooting_layout(shooting, shooting_ids, shooting_st)
    evaluation = evaluation_layout_columns(layer, ids)
    transformed = transformed_state_columns(shooting, shooting_ids, shooting_st)
    return (; shooting = intervals, evaluation, transformed, nvariables = start[] - 1)
end

evaluation_layout_columns(::Union{ShootingLayer, Stages}, ids) = Int[]
evaluation_layout_columns(::EvaluationLayer, ids) =
    Int[column for columns in values(ids.evaluation) for column in columns]

"""
    get_layout_inputs(prob::CorleoneDynamicOptProblem)

Return `(layer, ps, st)` with the model and initialized parameters and state
used to extract layouts from a prepared problem.
"""
get_layout_inputs(prob::CorleoneDynamicOptProblem) = (prob.layer, prob.ps, prob.st)

"""
    get_hessian_pattern(layer::ShootingLayer)

Return `nothing` for a bare shooting layer.
"""
get_hessian_pattern(::ShootingLayer) = nothing

"""
    get_hessian_pattern(layer::EvaluationLayer)

Return the cached structural Lagrangian Hessian pattern in the original packed
coordinates, or `nothing` if no pattern is cached.
"""
function get_hessian_pattern(layer::EvaluationLayer)
    sparsity = layer.sparsity
    return isnothing(sparsity) ? nothing : sparsity.hessian
end

"""
    get_hessian_pattern(prob::CorleoneDynamicOptProblem{<:Union{ShootingLayer, EvaluationLayer}})

Return the structural Lagrangian Hessian pattern in the original packed
coordinates. Reuse the evaluation layer's cached pattern when available, or
compute the pattern with [`lagrangian_hessian_sparsity`](@ref).
"""
function get_hessian_pattern(prob::CorleoneDynamicOptProblem{<:Union{ShootingLayer, EvaluationLayer}})
    layer, _, _ = get_layout_inputs(prob)
    pattern = get_hessian_pattern(layer)
    return isnothing(pattern) ? lagrangian_hessian_sparsity(prob) : pattern
end

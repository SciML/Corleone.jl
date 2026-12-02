ContainerType{vals} = Union{NamedTuple{(vals)}, LuxCore.AbstractLuxContainerLayer{vals}}
function appendTunable!(coll, x::Union{Corleone.FixedLayer, Corleone.PassThrough}) end
function appendTunable!(coll, name, x::Union{Corleone.FixedLayer, Corleone.PassThrough}) end
appendTunable!(coll, name, x::Corleone.ParameterCollection) = push!(coll, name => x)
appendTunable!(coll, name, x::C) where {C <: ContainerType{(:ps,)}} = push!(coll, name => x.ps)
appendTunable!(coll, name, x::AbstractVector) = push!(coll, name => x)    
function appendTunable!(coll, x::NamedTuple)
    for (name, pc) in pairs(x)
        appendTunable!(coll, name, pc)
    end
end
appendTunable!(coll, name, x::NamedTuple) = appendTunable!(coll, x)
function appendTunable!(coll, x::C) where {C <: ContainerType{(:lookup, :parameter)}}
    appendTunable!(coll, x.name, x.parameter)
end
appendTunable!(coll, name, x::C) where {C <: ContainerType{(:lookup, :parameter)}} = appendTunable!(coll, name, x.parameter)
appendTunable!(coll, x::C) where {C <: ContainerType{(:parameters,)}} = appendTunable!(coll, x.parameters)
appendTunable!(coll, x::C) where {C <: ContainerType{(:initialconditions,)}} = appendTunable!(coll, x.initialconditions)

leaflength(x::AbstractVector) = length(x)
leaflength(x::Corleone.ParameterCollection) = x.out_dims


function structured_unitrange(psNT::AbstractVector, start::Ref{I}) where I <: Integer
    return UnitRange(start[], (start[] += I(length(psNT))) - I(1))
end
function structured_unitrange(psNT::NamedTuple{names}, start::Ref{I} = Ref{Int}(1)) where {names, I <: Integer}
    return NamedTuple{names}((structured_unitrange(psNT[key], start) for key in names))
end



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
@generated function multilookup(collection::NamedTuple{names}, t_or_idx, ps::NamedTuple{names}, st::NamedTuple{names}) where {names}
    outs = [gensym(:out) for _ in names]
    states = [gensym(:state) for _ in names]
    calls = [:(($(outs[i]), $(states[i])) = multilookup(collection.$name, t_or_idx, ps.$name, st.$name)) for (i, name) in enumerate(names)]
    return quote
        $(calls...)
        return reduce(append!, ($(outs...),); init = Int[]), NamedTuple{$names}(($(states...),))
    end
end


function multilookup(parameter::Corleone.Parameter, t, ps, st)
    ind = 0
    indicesvec = sortperm(st.permutation)
    indices = parameter.indices .|> length |> collect .|> l -> indicesvec[(ind+1):(ind+=l)]
    ret, indices, ret_st = multilookup(parameter.parameters, t, indices, ps.parameters, st.parameters)
    return reduce(append!, ret; init = Int[]), merge(st, (; parameters = ret_st))
end

function multilookup(initialcondition::Corleone.InitialConditions, t, ps, st) 
    ind = 0
    indicesvec = sortperm(st.permutation)
    indices = initialcondition.indices .|> length |> collect .|> l -> indicesvec[(ind+1):(ind+=l)]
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
    get_collection_layout(mslayer::ShootingLayer, msps, msst)
    
Obtain control problem function symbols together with the indices
of the parameterization variables, with state symbols and parameter
symbols being grouped together.
"""
function get_collection_layout(::ShootingLayer, msps, msst)
    ind = 0
    state_collections = Pair{Symbol, AbstractVector}[]
    appendTunable!(state_collections, msps.initialcondition)
    state_indices = NamedTuple{((state_collections .|> first)...,)}(state_collections .|> last .|> sc -> collect((ind + 1):(ind += leaflength(sc)))) 
    
    parameter_collections = Pair{Symbol, AbstractVector}[]
    appendTunable!(parameter_collections, msps.parameter)
    parameter_indices = NamedTuple{((parameter_collections .|> first)...,)}(parameter_collections .|> last .|> sc -> collect((ind + 1):(ind += leaflength(sc))))
    
    return (; initialcondition = state_indices, parameter = parameter_indices), msst
end


"""
    get_shooting_layout(mslayer::Corleone.Shootinglayer, msps, msst)

Compute a permutation to sort variables according to the shooting stages
or the given layer. Within each stage, the variables will be grouped
into a free and a dependent segment, i.e
||free||dependent|free||dependent|free||...||dependent|free||
Return the permutation as a NamedTuple where
:interval_k ~ Shooting stages
    :u0 ~ initial shooting stage states (dependent)
    :p  ~ stage parameters and controls (free)
"""
function get_shooting_layout(mslayer::Corleone.ShootingLayer, msps, msst)
    tstops = Corleone.get_timestops(mslayer, msps, msst)
    sranges = Corleone.shooting_ranges(mslayer, msst, tstops)
    msps_indices = structured_unitrange(msps)
    
    interval_layouts = NamedTuple[]
    for srange in sranges
        ret_dependent, msst_init = multilookup(mslayer.initialcondition, tstops[srange[1]], msps_indices.initialcondition, msst.initialcondition)
        msst = merge(msst, (; initialcondition = msst_init))
        
        ret_free, msst_param = multilookup(mslayer.parameter, tstops[srange[1]], msps_indices.parameter, msst.parameter)
        msst = merge(msst, (; parameter = msst_param))
        
        for t_index in srange[2:end-1]
            temp_ret_free, msst = multilookup(mslayer, tstops[t_index], msps_indices, msst)
            append!(ret_free, temp_ret_free)
        end
        unique!(ret_free)
        push!(interval_layouts, (u0 = ret_dependent, p = ret_free))
    end
    return NamedTuple{((Symbol(:interval_, i) for i in 1:length(sranges))...,)}(interval_layouts), msst
end


"""
    get_constraint_layout(prob::CorleoneDynamicOptProblem)
    get_constraint_layout(layer::ShootingLayer, ps, st; nuser=0)
    get_constraint_layout(layer::EvaluationLayer, ps, st; nuser)

Return `(layout, st)` with one-based row ranges in the order used by
[`optimization_constraints`](@ref). `layout.user` covers the flattened user
constraints. For each shooting interval, `layout.state.interval_k.u0` covers
matching rows at its left boundary and `interior` covers later partial resets
in the interval. Within each reset, rows follow canonical state order.
`layout.parameter` contains the remaining inserted-parameter matching rows
in canonical parameter order, then increasing inserted index.

Prefer the prepared problem to obtain the user row count from its bounds.
For a layer alone, `nuser` is the flattened user row count. A prepared
evaluation layer can infer it from its cached Jacobian pattern for the same
schedule. Extraction uses schedule metadata and does not run the dynamics.
"""
function get_constraint_layout(layer::ShootingLayer, ps, st; nuser::Integer = 0)
    nuser >= 0 || throw(ArgumentError("The user constraint count must be nonnegative."))
    times = st.timestops
    intervals = shooting_ranges(layer, st, times)
    names = Tuple(Symbol(:interval_, k) for k in eachindex(intervals))
    # offsets[i] is the last packed row before the reset at times[i].
    offsets = fill(Int(nuser), length(times))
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
    return (; user = 1:nuser, state = NamedTuple{names}(Tuple(state)), parameter), st
end

function get_constraint_layout(layer::EvaluationLayer, ps, st; nuser = nothing)
    if isnothing(nuser)
        nuser = if !isnothing(layer.sparsity)
            size(layer.sparsity.jacobian, 1) - get_number_of_shooting_constraints(layer, ps, st)
        elseif isempty(layer.constraints)
            0
        else
            throw(ArgumentError("Pass the prepared problem or supply the flattened user constraint count as nuser."))
        end
    end
    layout, _ = get_constraint_layout(layer.shooting, ps.shooting, st.shooting; nuser)
    return layout, st
end

function get_constraint_layout(prob::CorleoneDynamicOptProblem{<:Union{EvaluationLayer, ShootingLayer}})
    check_optimization_schedule(prob.source_timestops, optimization_schedule(prob.layer, prob.st))
    st = optimization_state(prob.layer, prob.st, prob.evaluation_grid)
    layout, _ = get_constraint_layout(prob.layer, prob.ps, st; nuser = length(prob.lcons) - prob.nshooting)
    last(layout.parameter) == length(prob.lcons) ||
        throw(ArgumentError("Shooting layout changed; reconstruct CorleoneDynamicOptProblem."))
    return layout, prob.st
end

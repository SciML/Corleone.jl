module CorleoneTablesExtension

import Corleone
using Corleone: Experiment, Trajectory, Observation, PEtabFormat
import Tables
import SymbolicIndexingInterface: variable_symbols, symbolic_container, variable_index

blank(x) = ismissing(x) || isnothing(x) || x == ""

function identifier(x, column)
    x isa Union{AbstractString, Symbol} && !isempty(string(x)) ||
        throw(ArgumentError("$column must contain nonempty string or symbol IDs."))
    return string(x)
end

function lookup(mapping, id)
    haskey(mapping, Symbol(id)) && return mapping[Symbol(id)]
    if !(mapping isa NamedTuple) && haskey(mapping, id)
        return mapping[id]
    end
    throw(ArgumentError("No mapping supplied for ID `$id`."))
end

function noise_scale(x)
    blank(x) && return 1.0
    value = x isa AbstractString ? tryparse(Float64, x) : x
    value isa Real && isfinite(value) && value > 0 ||
        throw(ArgumentError("noiseParameters must contain positive numeric standard deviations; parameter IDs and noise formulas require full PEtab support."))
    return value
end

# Row indices grouped by key, with groups and rows in first-appearance order.
function grouped(keys, rows = eachindex(keys))
    order = eltype(keys)[]
    groups = Dict{eltype(keys), Vector{Int}}()
    for row in rows
        key = keys[row]
        haskey(groups, key) || (push!(order, key); groups[key] = Int[])
        push!(groups[key], row)
    end
    return [key => groups[key] for key in order]
end

function measurement_columns(table)
    Tables.istable(table) || throw(ArgumentError("Expected a Tables.jl table, got $(typeof(table))."))
    columns = Tables.columntable(table)
    present = propertynames(columns)
    required = (:observableId, :experimentId, :time, :measurement)
    all(in(present), required) ||
        throw(ArgumentError("Expected PEtab 2 columns observableId, experimentId, time, measurement."))
    isempty(columns.time) && throw(ArgumentError("Supply at least one measurement."))
    for column in (:observableParameters, :preequilibrationConditionId, :simulationConditionId)
        if column in present && any(x -> !blank(x), getproperty(columns, column))
            throw(ArgumentError("$column is unsupported; supply observable mappings and experiment configuration separately."))
        end
    end
    return columns
end

# Text selectors are formulas read with `parser`; code-defined selectors pass through.
selector_formula(selector, parser, time) = selector
selector_formula(selector::AbstractString, parser, time) = PEtabFormat.observable_formula(selector; parser, time)

function Corleone.experiments_from_table(
        table; observables = nothing, initial_states = nothing, parser = PEtabFormat.PEtabMath(), time::Symbol = :t
    )
    columns = measurement_columns(table)
    all(t -> t isa Real && isfinite(t), columns.time) ||
        throw(ArgumentError("Measurement times must be finite real numbers; steady-state measurements are unsupported."))
    all(y -> y isa Real && isfinite(y), columns.measurement) ||
        throw(ArgumentError("Measurements must be finite real numbers."))
    # Normalize string and symbol identifiers into new vectors; the input stays unchanged.
    ids = identifier.(columns.experimentId, Ref(:experimentId))
    observable_ids = identifier.(columns.observableId, Ref(:observableId))
    # Signed zeros compare equal when sampling but not as dictionary keys.
    times = map(t -> iszero(t) ? zero(t) : t, columns.time)
    measured = collect(columns.measurement)
    scales = :noiseParameters in propertynames(columns) ? noise_scale.(columns.noiseParameters) : nothing
    names = Symbol[]
    experiments = Experiment[]
    for (id, rows) in grouped(ids)
        observations = Observation[]
        for (observable_id, observable_rows) in grouped(observable_ids, rows)
            selector = isnothing(observables) ? Symbol(observable_id) :
                selector_formula(lookup(observables, observable_id), parser, time)
            # Put the nth measurement at each time into lane n. Each lane has
            # unique sorted times while all replicates remain in the objective.
            counts = Dict{eltype(times), Int}()
            lanes = Vector{Int}[]
            for row in observable_rows[sortperm(times[observable_rows])]
                lane = get(counts, times[row], 0) + 1
                counts[times[row]] = lane
                lane > length(lanes) && push!(lanes, Int[])
                push!(lanes[lane], row)
            end
            for lane in lanes
                data = (times[lane], measured[lane])
                isnothing(scales) || (data = (data..., scales[lane]))
                push!(observations, Observation(selector => data))
            end
        end
        u0 = isnothing(initial_states) ? nothing : lookup(initial_states, id)
        sampled = sort!(unique!(reduce(vcat, map(o -> o.t, observations))))
        push!(names, Symbol(id))
        push!(experiments, Experiment(Tuple(observations), u0, sampled))
    end
    return NamedTuple{Tuple(names)}(Tuple(experiments))
end

# Deprecated in Corleone 2.4; remove in 3.0.
function Corleone.experiments_from_dataframe(table; observables = nothing, initial_states = nothing)
    Base.depwarn(
        "`experiments_from_dataframe` is deprecated and will be removed in Corleone 3.0; use `experiments_from_table`, which accepts DataFrames and any other Tables.jl table.",
        :experiments_from_dataframe
    )
    return Corleone.experiments_from_table(table; observables, initial_states)
end

function output_observables(traj, observables)
    mappings = isnothing(observables) ?
        [string(sym) => variable_index(traj, sym) for sym in variable_symbols(symbolic_container(traj))] :
        collect(Base.pairs(observables))
    # Also accept a vector/tuple of ID => selector pairs.
    if observables isa Union{AbstractVector, Tuple} && !(observables isa NamedTuple)
        mappings = collect(observables)
    end
    all(p -> p isa Pair, mappings) || throw(ArgumentError("observables must map IDs to selectors."))
    ids = [identifier(first(p), :observableId) for p in mappings]
    allunique(ids) || throw(ArgumentError("Output observable IDs must be unique."))
    return [id => last(p) for (id, p) in zip(ids, mappings)]
end

# State selectors are resolved to storage indices once and read directly from the
# saved states; resolving an index again through the symbolic provider can fail
# for providers that only know names.
function state_storage_index(traj, selector)
    selector isa Symbol || return selector
    index = variable_index(traj, selector)
    isnothing(index) && throw(ArgumentError("Unknown trajectory state `$selector`."))
    return index
end

# A function barrier specializes each callback independently, including callable
# structs, so sample collection need not start from an untyped accumulator.
function simulation_values(traj, selector)
    selector isa Expr && throw(ArgumentError("Export selectors must be state symbols, indices, or scalar callbacks."))
    resolved = state_storage_index(traj, selector)
    if resolved isa Integer && !(resolved isa Bool)
        n = length(first(traj.u))
        1 <= resolved <= n || throw(ArgumentError("State index $resolved must lie within 1:$n."))
        return [traj.u[k][resolved] for k in eachindex(traj.t)]
    end
    return map(eachindex(traj.t)) do k
        value = Corleone.observe(resolved, traj, k)
        value isa Real || throw(ArgumentError("Export observables must return real scalars."))
        return value
    end
end

function Corleone.trajectories_table(traj::Trajectory; experiment_id = "experiment1", observables = nothing)
    id = identifier(experiment_id, :experimentId)
    mappings = output_observables(traj, observables)
    # vcat promotes different numeric result types, preserving e.g. BigFloat or
    # dual-valued callbacks rather than converting them to the saved state type.
    columns = map(mapping -> simulation_values(traj, last(mapping)), mappings)
    simulations = isempty(columns) ? eltype(first(traj.u))[] : reduce(vcat, columns)
    n, m = length(traj.t), length(mappings)
    outgoing = Set(traj.reset_indices)
    incoming = Set(traj.reset_indices .- 1)
    sides = map(eachindex(traj.t)) do k
        k in outgoing ? "outgoing" : k in incoming ? "incoming" : "none"
    end
    return (;
        observableId = repeat(first.(mappings); inner = n), experimentId = fill(id, n * m),
        time = repeat(traj.t, m), simulation = simulations,
        sampleIndex = repeat(collect(eachindex(traj.t)), m), resetSide = repeat(sides, m),
    )
end

function Corleone.trajectories_table(
        trajectories::Union{AbstractVector, Tuple, NamedTuple}; experiment_ids = nothing, observables = nothing
    )
    all(t -> t isa Trajectory, values(trajectories)) || throw(ArgumentError("Expected a collection of Trajectories."))
    isempty(trajectories) && throw(ArgumentError("Supply at least one trajectory."))
    ids = isnothing(experiment_ids) ?
        (trajectories isa NamedTuple ? string.(keys(trajectories)) : ["experiment$i" for i in 1:length(trajectories)]) :
        collect(experiment_ids)
    length(ids) == length(trajectories) || throw(DimensionMismatch("Supply one experiment ID per trajectory."))
    ids = identifier.(ids, Ref(:experimentId))
    allunique(ids) || throw(ArgumentError("Each trajectory must have a unique experiment ID."))
    tables = [
        Corleone.trajectories_table(traj; experiment_id = id, observables)
            for (traj, id) in zip(values(trajectories), ids)
    ]
    # Concatenate column by column; vcat promotes the simulation types.
    names = keys(first(tables))
    return NamedTuple{names}(map(name -> reduce(vcat, map(table -> getproperty(table, name), tables)), names))
end

end

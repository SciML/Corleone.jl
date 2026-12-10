# Assemble the networks of a PEtab SciML problem. Network parameters follow the
# model parameters in the parameter vector, as one block per parameter-table row,
# followed by parameters for network inputs. Network outputs become calls of a
# NetworkCall in formulas: observables and conditions read them through aliases,
# pre-initialization networks set initial values, and simulation networks replace
# model parameters in the right-hand side.

array_entry_name(id, k) = Symbol(id, "[", k, "]")
network_parameter_name(network, k) = Symbol(network, ".parameters[", k, "]")

# The most specific parameter-table row of each network array: array, layer, network.
function network_rows(network, arrays, rows)
    specific(layer, array) = get(rows, (network, layer, array), get(rows, (network, layer, nothing), get(rows, (network, nothing, nothing), nothing)))
    for (net, layer, array) in keys(rows)
        net == network || continue
        isnothing(layer) || any(entry -> entry[1] == layer && (isnothing(array) || entry[2] == array), arrays) ||
            throw(ArgumentError("Network $network has no parameters $(isnothing(array) ? layer : "$layer.$array")."))
    end
    return [specific(layer, array) for (layer, array, _) in arrays]
end

# Parameter blocks of one network, one per parameter-table row, and one constant
# block for arrays without a row.
function network_blocks(network, arrays, values, offset, rows, priors)
    selected = network_rows(network, arrays, rows)
    groups = Dict{Any, Vector{Int}}()
    for ((_, _, range), row) in zip(arrays, selected)
        append!(get!(groups, isnothing(row) ? nothing : row.id, Int[]), range)
    end
    blocks = Any[]
    for (id, indices) in sort!(collect(groups); by = group -> string(first(group)))
        sort!(indices)
        row = isnothing(id) ? nothing : only(unique(filter(r -> !isnothing(r) && r.id == id, selected)))
        default = values[indices .- offset]
        if isnothing(row) || !row.estimate
            isnothing(row) || row.array || (default = fill(row.nominal, length(indices)))
            name = isnothing(row) ? Symbol(network, "_constant") : row.id
            push!(blocks, Corleone.ParameterBlock(name, Corleone.Constant(indices; default)) => nothing)
            continue
        end
        row.array || isnan(row.nominal) || (default = fill(row.nominal, length(indices)))
        options = (; default, lowerbound = row.lower, upperbound = row.upper)
        haskey(priors, row.id) && (options = merge(options, (; prior = priors[row.id])))
        push!(blocks, Corleone.ParameterBlock(row.id, Corleone.Tunable(indices; options...)) => nothing)
    end
    return blocks
end

# The value of a network input: its hybridization formula, or the input as a parameter.
function scalar_input(id, hybridization, rename)
    haskey(hybridization, id) || return id
    value = hybridization[id]
    value isa PEtabArrayValue && throw(ArgumentError("Network input $id is a scalar and cannot take an array value."))
    return rename(value)
end

"""
    sciml_assembly(problem, names, n; rename = identity, rng = Random.default_rng())

Prepare the networks of a PEtab SciML problem for [`assemble`](@ref), for a model
with parameter names `names` and `n` parameters. Returns the parameters to append
(`names`, `values`), parameter `blocks` of network parameters, `aliases` from network
output IDs to network calls, `initial_values` set by pre-initialization networks,
`model_parameters`, formulas replacing model parameters in the right-hand side,
`inputs`, the appended input parameters, `conditions`, changes of array inputs
by condition ID, and `arrays`, array inputs of pre-initialization networks by input
and condition ID.
"""
function sciml_assembly(problem::PEtabProblem, model_parameters, n; rename = identity, rng = Random.default_rng())
    sciml = problem.sciml
    networks = sciml.networks
    entities = Dict{Symbol, Any}()
    for (id, text) in problem.mapping
        entity = network_entity(text, networks)
        isnothing(entity) || (entities[id] = entity)
    end
    hybridization = Dict(sciml.hybridization)
    priors = parameter_priors(problem.parameters)
    rows = Dict{Any, PEtabParameter}()
    for parameter in problem.parameters
        entity = get(entities, parameter.id, nothing)
        isnothing(entity) && continue
        entity.kind === :outputs &&
            throw(ArgumentError("Parameter $(parameter.id) maps to the network output $(problem.mapping[parameter.id]), which cannot be in the parameter table."))
        # Network inputs in the table are ordinary parameters.
        entity.kind === :parameters && (rows[(entity.network, entity.layer, entity.array)] = parameter)
    end
    for parameter in problem.parameters
        parameter.array && (!haskey(entities, parameter.id) || entities[parameter.id].kind !== :parameters) &&
            throw(ArgumentError("Parameter $(parameter.id) has the nominal value `array` but is not network parameters."))
    end

    names, network_values, blocks, layouts = Symbol[], Float64[], Any[], Dict{Symbol, Any}()
    built = Dict{Symbol, Any}()
    for id in sort!(collect(keys(networks)))
        network = network_model(networks[id].spec)
        ps, state = LuxCore.setup(rng, network)
        if haskey(sciml.parameters, id)
            stored = sciml.parameters[id]
            ps = network_parameters(network, stored.arrays, ps; pytorch = stored.pytorch)
        else
            any(row -> row.array && !row.estimate, (rows[k] for k in keys(rows) if k[1] == id)) &&
                throw(ArgumentError("The fixed parameters of network $id have the nominal value `array`, but no array file holds them."))
        end
        offset = n + length(network_values)
        layout, flat = parameter_layout(ps, offset)
        append!(names, [network_parameter_name(id, k) for k in eachindex(flat)])
        append!(network_values, flat)
        append!(blocks, network_blocks(id, network_arrays(layout), flat, offset, rows, priors))
        built[id] = (; network, state)
        layouts[id] = layout
    end

    # Inputs: scalar inputs are formulas or parameters; array inputs are parameters.
    inputs, input_values = Symbol[], Float64[]
    conditions = Dict{Symbol, Vector{Pair{Symbol, Any}}}()
    arrays = Dict{Symbol, Dict{Symbol, Array{Float64}}}()
    # Array inputs of pre-initialization networks are constant per experiment: they
    # are arguments, given or substituted by the experiment's first condition. Those
    # of simulation networks are parameters that conditions change.
    function array_input(id, pre_initialization, scalars)
        haskey(sciml.inputs, id) || throw(ArgumentError("No array file holds the input $id."))
        datasets = sciml.inputs[id]
        shape = size(first(values(datasets)))
        all(x -> size(x) == shape, values(datasets)) || throw(ArgumentError("The datasets of input $id differ in size."))
        if pre_initialization
            if haskey(datasets, "0")
                push!(scalars, datasets["0"])
            else
                push!(scalars, id)
                arrays[id] = Dict(Symbol(condition) => data for (name, data) in datasets for condition in split(name, ';'))
                # Conditions may appear only in array files.
                foreach(condition -> get!(conditions, condition, Pair{Symbol, Any}[]), keys(arrays[id]))
            end
            return (:argument, shape)
        end
        start = n + length(network_values) + length(inputs)
        entries = [array_entry_name(id, k) for k in 1:prod(shape)]
        append!(inputs, entries)
        append!(input_values, vec(get(datasets, "0", zeros(shape))))
        for (name, data) in datasets
            name == "0" && continue
            for condition in split(name, ';')
                changes = get!(conditions, Symbol(condition), Pair{Symbol, Any}[])
                append!(changes, [entry => Float64(x) for (entry, x) in zip(entries, vec(data))])
            end
        end
        return (:parameters, (start + 1):(start + prod(shape)), shape)
    end
    scalar_ids = Symbol[]
    calls = Dict{Symbol, Any}()
    for id in sort!(collect(keys(networks)))
        arguments = Dict{Int, Any}()
        for (entity_id, entity) in entities
            entity.network == id && entity.kind === :inputs || continue
            push!(get!(arguments, entity.argument, Any[]), (entity_id, entity.index))
        end
        isempty(arguments) && throw(ArgumentError("The mapping table maps no inputs of network $id."))
        sort!(collect(keys(arguments))) == 1:length(arguments) ||
            throw(ArgumentError("The mapping table must map every input argument of network $id."))
        specification, scalars = Any[], Any[]
        for argument in 1:length(arguments)
            mapped = arguments[argument]
            if length(mapped) == 1 && isempty(last(only(mapped)))
                push!(specification, array_input(first(only(mapped)), networks[id].pre_initialization, scalars))
                continue
            end
            all(entry -> length(last(entry)) == 1, mapped) ||
                throw(ArgumentError("Inputs of network $id must be whole arguments or vector entries, as in $id.inputs[0][0]."))
            sort!(mapped; by = entry -> only(last(entry)))
            [only(last(entry)) for entry in mapped] == 1:length(mapped) ||
                throw(ArgumentError("The mapping table must map every entry of input argument $(argument - 1) of network $id."))
            push!(specification, (:scalars, length(mapped)))
            for (entity_id, _) in mapped
                push!(scalars, scalar_input(entity_id, hybridization, rename))
                haskey(hybridization, entity_id) || push!(scalar_ids, entity_id)
            end
        end
        outputs = sort!([(entity_id, entity) for (entity_id, entity) in entities if entity.network == id && entity.kind === :outputs]; by = x -> (x[2].argument, x[2].index))
        isempty(outputs) && throw(ArgumentError("The mapping table maps no outputs of network $id."))
        call = NetworkCall(built[id].network, built[id].state, layouts[id], Tuple(specification), Tuple((entity.argument, entity.index) for (_, entity) in outputs))
        calls[id] = (; call, scalars, outputs = first.(outputs))
    end

    # Scalar inputs read from parameters: model parameters, table parameters, or
    # new parameters that conditions set.
    tabulated = Dict(p.id => p for p in problem.parameters)
    input_parameters = Symbol[]
    for id in unique(scalar_ids)
        id in model_parameters && continue
        push!(input_parameters, id)
        push!(inputs, id)
        push!(input_values, haskey(tabulated, id) ? tabulated[id].nominal : 0.0)
    end

    aliases = Dict{Symbol, Any}()
    for (id, (; call, scalars, outputs)) in calls
        expression = Expr(:call, call, scalars...)
        for (k, output) in enumerate(outputs)
            aliases[output] = Expr(:ref, expression, k)
        end
    end
    initial_values, replaced = Dict{Symbol, Any}(), Dict{Symbol, Any}()
    for (target, value) in sciml.hybridization
        haskey(entities, target) && entities[target].kind === :inputs && continue
        value isa Symbol && haskey(entities, value) && entities[value].kind === :outputs ||
            throw(ArgumentError("Hybridization target $target must be a network input or be set to a network output."))
        network = networks[entities[value].network]
        if network.pre_initialization
            initial_values[rename(target)] = aliases[value]
        else
            rename(target) in model_parameters ||
                throw(ArgumentError("Network $(network.id) sets $target during simulation, which must be a model parameter."))
            replaced[rename(target)] = aliases[value]
        end
    end
    for (id, network) in networks
        network.pre_initialization || continue
        for entity_id in keys(entities)
            entity = entities[entity_id]
            entity.network == id && entity.kind === :inputs && haskey(hybridization, entity_id) || continue
            value = hybridization[entity_id]
            value isa PEtabArrayValue || value isa Symbol ||
                throw(ArgumentError("Input $entity_id of the pre-initialization network $id must be a parameter or `array`."))
        end
    end
    return (;
        names = vcat(names, inputs), values = vcat(network_values, input_values), blocks, aliases, initial_values,
        model_parameters = replaced, inputs, input_parameters, conditions, arrays,
    )
end

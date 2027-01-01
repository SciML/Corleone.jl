get_lower_bound(layer::ShootingLayer, ps, st = nothing) = shooting_parameter_bounds(
    get_lower_bound, (child, cache, sym) -> first(internal_bounds(collection_transform(child), get_bounds(cache, sym))), layer, ps, st
)
get_upper_bound(layer::ShootingLayer, ps, st = nothing) = shooting_parameter_bounds(
    get_upper_bound, (child, cache, sym) -> last(internal_bounds(collection_transform(child), get_bounds(cache, sym))), layer, ps, st
)
get_integrality(layer::ShootingLayer, ps, st = nothing) =
    shooting_parameter_bounds(get_integrality, shooting_integrality, layer, ps, st)

# Integer values are only meaningful when the optimizer sees natural values.
function shooting_integrality(child, cache, sym)
    is_integer_variable(cache, sym) || return false
    collection_transform(child) isa BoundedTransform ||
        throw(ArgumentError("Integer parameter $sym requires the identity (bounded) transform; the optimizer sees transformed values."))
    return true
end

# `select(child, cache, sym)` gives each scheduled value's entry for its symbol.
function shooting_parameter_bounds(operation, select, layer, ps, st)
    # Build the parameter tree through the same generic Lux recursion. Applying
    # symbolic metadata is the only ShootingLayer-specific part of this protocol.
    bounds = container_parameter_bounds(operation, layer, ps, st, (:initialcondition, :parameter))
    variable_bounds = symbolic_parameter_bounds(
        bounds.initialcondition.initialconditions,
        layer.sys, variable_symbols(layer.sys), select, layer.initialcondition.initialconditions
    )
    parameter_bounds = symbolic_parameter_bounds(
        bounds.parameter.parameters,
        layer.sys, parameter_symbols(layer.sys), select, layer.parameter.parameters
    )
    return merge(
        bounds, (;
            initialcondition = merge(bounds.initialcondition, (; initialconditions = variable_bounds)),
            parameter = merge(bounds.parameter, (; parameters = parameter_bounds)),
        )
    )
end

# Parameter blocks carry their bounds in their transform rather than in symbolic metadata.
struct BlockBounds{B}
    bounds::B
end
get_bounds(cache::BlockBounds, ::Nothing) = cache.bounds
is_integer_variable(::BlockBounds, ::Nothing) = false

function symbolic_parameter_bounds(template::NamedTuple, cache, symbols, select, layers)
    names = keys(template)
    fields = map(names) do name
        child = layers[name]
        if child isa VectorParameter
            cache = BlockBounds(get_bounds(child.parameter.transform))
            return parameter_bound_tree(template[name], select(child, cache, nothing))
        end
        is_block_layer(child) && return template[name]
        if child isa Union{InitialCondition, PiecewiseConstant} && child.parameter isa NamedTuple
            inner_names = keys(template[name].parameter)
            inner = NamedTuple{inner_names}(
                map(inner_names) do variable
                    # Layer keys are Symbols; MTK stores the original symbolic names.
                    sym = only(filter(sym -> Symbol(sym) == variable, symbols))
                    parameter_bound_tree(template[name].parameter[variable], select(child.parameter[variable], cache, sym))
                end
            )
            return merge(template[name], (; parameter = inner))
        end
        # Layer keys are Symbols; MTK stores the original symbolic names.
        sym = only(filter(sym -> Symbol(sym) == name, symbols))
        parameter_bound_tree(template[name], select(child, cache, sym))
    end
    return NamedTuple{names}(fields)
end

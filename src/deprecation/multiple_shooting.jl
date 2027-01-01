"""
$(SIGNATURES)

Deprecated multiple-shooting constructor returning a [`ShootingLayer`](@ref).
Accept a problem and algorithm, or an existing `ShootingLayer`, followed by shooting
points as a vector or positional arguments. Every state, including quadratures,
is lifted at interior shooting points. `ensemble_alg` selects block execution.

The returned layer uses the native per-variable parameter layout, free tunable
initial values, and interior matching residuals. Parameters and controls remain
shared across shooting blocks.
Legacy stage-parameter/control lifting and whole-layer `initialization` callbacks
are not restored; express initial guesses through annotation defaults instead.
Priors on lifted initial conditions are rejected.
"""
function MultipleShootingLayer(
        prob::SciMLBase.AbstractDEProblem,
        alg::SciMLBase.AbstractSciMLAlgorithm, times...;
        ensemble_alg = EnsembleSerial(), initialization = nothing, kwargs...
    )
    Base.depwarn("MultipleShootingLayer is deprecated; use ShootingLayer with scheduled variable annotations and ensemblealg. All states, including quadratures, use native continuity residuals.", :MultipleShootingLayer)
    isnothing(initialization) || throw(ArgumentError("Use annotation defaults instead of a legacy multiple-shooting initialization callback."))
    layer = legacy_shooting_layer(prob, alg; kwargs...)
    return legacy_lift_states(layer, times, ensemble_alg)
end

function MultipleShootingLayer(
        layer::ShootingLayer, times...;
        ensemble_alg = layer.ensemblealg, initialization = nothing
    )
    Base.depwarn("MultipleShootingLayer is deprecated; define scheduled variable annotations on ShootingLayer and select ensemblealg.", :MultipleShootingLayer)
    isnothing(initialization) || throw(ArgumentError("Use annotation defaults instead of a legacy multiple-shooting initialization callback."))
    return legacy_lift_states(layer, times, ensemble_alg)
end

# One collection holds one prior, which would then also weight the lifted node values.
check_unlifted_prior(collection) = isnothing(collection.prior) ||
    throw(ArgumentError("Priors on lifted initial conditions are unsupported; define native ShootingLayer annotations."))

function legacy_lift_states(layer, times, ensemblealg)
    points = length(times) == 1 && only(times) isa AbstractVector ? collect(only(times)) : collect(times)
    all(t -> t isa Real && first(layer.problem.tspan) <= t <= last(layer.problem.tspan), points) ||
        throw(ArgumentError("Shooting points must lie inside the problem time span."))
    sort!(unique!(points))
    filter!(t -> first(layer.problem.tspan) < t < last(layer.problem.tspan), points)
    values, _, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), layer.problem.u0)
    children = map(enumerate(Base.values(layer.initialcondition.initialconditions))) do (index, ic)
        isempty(points) && return ic
        ic isa FixedLayer && throw(ArgumentError("A fixed reset schedule cannot be combined with tunable shooting resets for the same variable. Construct the desired native annotations explicitly."))
        selected = layer.initialcondition.indices[index]
        if is_passthrough_block(ic)
            # Lift every variable of the block on the shared shooting grid.
            parameter = map(selected) do i
                sym = only(filter(sym -> variable_index(layer.sys, sym) == i, variable_symbols(layer.sys)))
                bounds = get_bounds(layer.sys, sym)
                fallback = clamp(values[i], bounds...)
                transform = annotation_transform(nothing, bounds...)
                initialize = let fallback = fallback, transform = transform, points = points
                    (rng, n) -> initialize_annotation_values(fallback, rng, n, points, transform)
                end
                Symbol(sym) => ParameterCollection(initialize, length(points), transform, nothing)
            end |> NamedTuple
            return InitialCondition(points, parameter; name = ic.name)
        end
        if ic isa InitialCondition && ic.parameter isa NamedTuple
            any(child -> child isa FixedLayer, Base.values(ic.parameter)) &&
                throw(ArgumentError("Fixed reset schedules cannot be combined with tunable shooting resets; use native annotations."))
            original = ic.lookup.collection
            grid = sort!(unique!(vcat(collect(keys(original)), points)))
            parameter = map(enumerate(keys(ic.parameter)) |> collect) do (j, name)
                child = ic.parameter[name]
                check_unlifted_prior(child)
                i = selected[j]
                sym = only(filter(sym -> variable_index(layer.sys, sym) == i, variable_symbols(layer.sys)))
                fallback = clamp(values[i], get_bounds(layer.sys, sym)...)
                initialize = function (rng, n)
                    existing = child.init_parameters(rng, child.out_dims)
                    return [haskey(original, t) ? existing[original[t]] : fallback for t in grid]
                end
                name => ParameterCollection(initialize, length(grid), child.transform, nothing)
            end |> NamedTuple
            return InitialCondition(grid, parameter; name = ic.name)
        end
        index = only(selected)
        sym = only(filter(sym -> variable_index(layer.sys, sym) == index, variable_symbols(layer.sys)))
        bounds = get_bounds(layer.sys, sym)
        fallback = clamp(values[index], bounds...)
        if ic isa PassThrough
            return InitialCondition(points, fallback; name = ic.name, bounds)
        end
        check_unlifted_prior(ic.parameter)
        original = ic.lookup.collection
        grid = sort!(unique!(vcat(collect(keys(original)), points)))
        initialize = function (rng, times::AbstractVector)
            existing = ic.parameter.init_parameters(rng, ic.parameter.out_dims)
            return [haskey(original, t) ? existing[original[t]] : fallback for t in times]
        end
        return InitialCondition(
            grid, initialize; name = ic.name, bounds,
            transform = ic.parameter.transform
        )
    end
    initialcondition = InitialConditions(
        layer.initialcondition.name, layer.initialcondition.repack,
        NamedTuple{keys(layer.initialcondition.initialconditions)}(Tuple(children)), layer.initialcondition.indices
    )
    return ShootingLayer(
        layer.name, layer.problem, layer.alg, ensemblealg,
        initialcondition, layer.parameter, layer.sys, layer.assignments
    )
end

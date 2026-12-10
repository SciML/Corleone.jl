# PEtab v2 tables. The readers take a named tuple of column vectors; the Tables
# extension accepts any Tables.jl table, and the CSV and YAML extension reads files.

## Cells

function cell_error(table, column, row, message)
    throw(ArgumentError("PEtab $table table, column $column, row $row: $message"))
end

function column(columns, name, table; required = true)
    name in propertynames(columns) && return getproperty(columns, name)
    required && throw(ArgumentError("The PEtab $table table needs a `$name` column."))
    return nothing
end
cell(values, row) = isnothing(values) ? missing : values[row]

text(x) = blank(x) ? "" : String(strip(string(x)))

function id_cell(x, table, column, row)
    is_petab_id(text(x)) || cell_error(table, column, row, "`$x` is not a valid PEtab ID.")
    return Symbol(text(x))
end
optional_id(x, table, column, row) = blank(x) ? nothing : id_cell(x, table, column, row)

# A number, or `inf` and `-inf` where `infinite` admits them.
function number_cell(x, table, column, row; infinite = ())
    x isa Real && !(x isa Bool) && (isfinite(x) || x in infinite) && return Float64(x)
    value = text(x)
    lowercase(value) == "inf" && Inf in infinite && return Inf
    lowercase(value) == "-inf" && -Inf in infinite && return -Inf
    occursin(NUMBER, value) && return parse(Float64, value)
    occursin(r"^[-+]", value) && occursin(NUMBER, value[2:end]) && return parse(Float64, value)
    return cell_error(table, column, row, "`$x` is not a number$(isempty(infinite) ? "" : " or $(join(map(i -> i > 0 ? "inf" : "-inf", infinite), " or "))").")
end

function unique_ids(ids, table, column)
    seen = Set{Symbol}()
    for (row, id) in enumerate(ids)
        id in seen && cell_error(table, column, row, "ID `$id` is not unique.")
        push!(seen, id)
    end
    return ids
end

## Observables

"""
    PEtabObservable

One row of a PEtab observable table. `formula` and `noise` are parsed but not yet
closed; [`observation`](@ref) replaces the placeholders of a measurement.
"""
struct PEtabObservable
    id::Symbol
    name::String
    formula::Any
    noise::Any
    distribution::String
    observable_placeholders::Vector{Symbol}
    noise_placeholders::Vector{Symbol}
end

formula_cell(parser, x, time) = x isa Real ? Float64(x) : parse_formula(parser, text(x); time)

"""
    read_observables(columns; parser = PEtabMath(), time = :t) -> Vector{PEtabObservable}

Read a PEtab observable table with columns `observableId`, `observableFormula`, and
`noiseFormula`, and optionally `observableName`, `noiseDistribution`,
`observablePlaceholders`, and `noisePlaceholders`. Formulas are read with `parser`.
"""
function read_observables(columns::NamedTuple; parser = PEtabMath(), time::Symbol = :t)
    table = "observable"
    ids = column(columns, :observableId, table)
    formulas, noises = column(columns, :observableFormula, table), column(columns, :noiseFormula, table)
    names, distributions = column(columns, :observableName, table; required = false), column(columns, :noiseDistribution, table; required = false)
    placeholders = column(columns, :observablePlaceholders, table; required = false)
    noise_placeholders = column(columns, :noisePlaceholders, table; required = false)
    observables = map(eachindex(ids)) do row
        id = id_cell(ids[row], table, :observableId, row)
        kind = blank(cell(distributions, row)) ? "normal" : text(cell(distributions, row))
        haskey(DISTRIBUTIONS, kind) || cell_error(table, :noiseDistribution, row, "unsupported distribution `$kind`.")
        blank(formulas[row]) && cell_error(table, :observableFormula, row, "the formula is empty.")
        blank(noises[row]) && cell_error(table, :noiseFormula, row, "the formula is empty.")
        PEtabObservable(
            id, text(cell(names, row)), formula_cell(parser, formulas[row], time), formula_cell(parser, noises[row], time), kind,
            map(petab_id, parse_list(cell(placeholders, row))), map(petab_id, parse_list(cell(noise_placeholders, row))),
        )
    end
    unique_ids(map(o -> o.id, observables), table, :observableId)
    return observables
end

"""
    observation(observable, observable_parameters = (), noise_parameters = (); renames = Dict())

The observation selector and noise of `observable` for one measurement, whose
`observableParameters` and `noiseParameters` replace the placeholders. `renames`
then maps PEtab IDs to the names of the model's symbols. The selector is a
closed formula; the noise is a standard deviation or a noise map in which the
observable ID is the prediction.
"""
function observation(observable::PEtabObservable, observable_parameters = (), noise_parameters = (); renames = Dict{Symbol, Any}())
    function replacements(names, values, what)
        length(names) == length(values) ||
            throw(ArgumentError("Observable $(observable.id) has $(length(names)) $what placeholders, but the measurement gives $(length(values)) values."))
        return Dict{Symbol, Any}(zip(names, values))
    end
    selector = closed(substitute(substitute(observable.formula, replacements(observable.observable_placeholders, observable_parameters, "observable")), renames))
    σ = substitute(substitute(observable.noise, replacements(observable.noise_placeholders, noise_parameters, "noise")), renames)
    return selector, noise_expression(σ, observable.distribution, observable.id)
end

## Measurements

"""
    PEtabMeasurement

One row of a PEtab measurement table. `experiment` and `model` are `nothing` when
blank; `time` is `Inf` for steady-state measurements.
"""
struct PEtabMeasurement
    observable::Symbol
    experiment::Union{Nothing, Symbol}
    time::Float64
    value::Float64
    observable_parameters::Vector{Union{Float64, Symbol}}
    noise_parameters::Vector{Union{Float64, Symbol}}
    model::Union{Nothing, Symbol}
end

"""
    read_measurements(columns) -> Vector{PEtabMeasurement}

Read a PEtab measurement table with columns `observableId`, `experimentId`, `time`,
and `measurement`, and optionally `observableParameters`, `noiseParameters`, and
`modelId`.
"""
function read_measurements(columns::NamedTuple)
    table = "measurement"
    observables, experiments = column(columns, :observableId, table), column(columns, :experimentId, table)
    times, values = column(columns, :time, table), column(columns, :measurement, table)
    observable_parameters = column(columns, :observableParameters, table; required = false)
    noise_parameters = column(columns, :noiseParameters, table; required = false)
    models = column(columns, :modelId, table; required = false)
    return map(eachindex(observables)) do row
        parameters(cell_value, column) = try
            Vector{Union{Float64, Symbol}}(parse_parameter_values(cell_value))
        catch error
            error isa ArgumentError || rethrow()
            cell_error(table, column, row, error.msg)
        end
        PEtabMeasurement(
            id_cell(observables[row], table, :observableId, row),
            optional_id(experiments[row], table, :experimentId, row),
            number_cell(times[row], table, :time, row; infinite = (Inf,)),
            number_cell(values[row], table, :measurement, row),
            parameters(cell(observable_parameters, row), :observableParameters),
            parameters(cell(noise_parameters, row), :noiseParameters),
            optional_id(cell(models, row), table, :modelId, row),
        )
    end
end

## Conditions and experiments

"""
    PEtabCondition

A PEtab condition: the parsed `targetValue` assigned to each `targetId`.
"""
struct PEtabCondition
    id::Symbol
    changes::Vector{Pair{Symbol, Any}}
end

"""
    read_conditions(columns; parser = PEtabMath(), time = :t) -> Vector{PEtabCondition}

Read a PEtab condition table with columns `conditionId`, `targetId`, and
`targetValue`. Rows with the same `conditionId` form one condition; each target
may change once per condition.
"""
function read_conditions(columns::NamedTuple; parser = PEtabMath(), time::Symbol = :t)
    table = "condition"
    ids = [id_cell(x, table, :conditionId, row) for (row, x) in enumerate(column(columns, :conditionId, table))]
    targets, values = column(columns, :targetId, table), column(columns, :targetValue, table)
    return map(Corleone.grouped_rows(ids)) do (id, rows)
        changes = map(rows) do row
            blank(targets[row]) && cell_error(table, :targetId, row, "the target is empty.")
            blank(values[row]) && cell_error(table, :targetValue, row, "the value is empty.")
            Symbol(text(targets[row])) => formula_cell(parser, values[row], time)
        end
        targets_changed = first.(changes)
        allunique(targets_changed) || throw(ArgumentError("PEtab condition $id changes a target more than once."))
        PEtabCondition(id, changes)
    end
end

"""
    PEtabPeriod

A period of a PEtab experiment: from `time` on, `conditions` apply. A time of
`-Inf` denotes pre-equilibration to a steady state.
"""
struct PEtabPeriod
    time::Float64
    conditions::Vector{Symbol}
end

"""
    PEtabExperiment

A PEtab experiment: its periods in ascending time.
"""
struct PEtabExperiment
    id::Symbol
    periods::Vector{PEtabPeriod}
end

"""
    read_experiments(columns) -> Vector{PEtabExperiment}

Read a PEtab experiment table with columns `experimentId`, `time`, and
`conditionId`. Rows with the same experiment and time form one period, whose
conditions apply together; a blank `conditionId` changes nothing.
"""
function read_experiments(columns::NamedTuple)
    table = "experiment"
    ids = [id_cell(x, table, :experimentId, row) for (row, x) in enumerate(column(columns, :experimentId, table))]
    times = [number_cell(x, table, :time, row; infinite = (-Inf,)) for (row, x) in enumerate(column(columns, :time, table))]
    conditions = column(columns, :conditionId, table)
    return map(Corleone.grouped_rows(ids)) do (id, rows)
        periods = map(Corleone.grouped_rows(times, rows)) do (t, period_rows)
            PEtabPeriod(t, [id_cell(conditions[row], table, :conditionId, row) for row in period_rows if !blank(conditions[row])])
        end
        PEtabExperiment(id, sort!(periods; by = p -> p.time))
    end
end

## Parameters and priors

"""
    PEtabPrior(distribution, parameters)

A PEtab prior: a `priorDistribution` name and its `priorParameters`.
"""
struct PEtabPrior
    distribution::String
    parameters::Vector{Float64}
end

Base.:(==)(a::PEtabPrior, b::PEtabPrior) = a.distribution == b.distribution && a.parameters == b.parameters
Base.hash(prior::PEtabPrior, h::UInt) = hash(prior.parameters, hash(prior.distribution, hash(:PEtabPrior, h)))

const PRIOR_ARITY = Dict(
    "cauchy" => 2, "chisquare" => 1, "exponential" => 1, "gamma" => 2, "laplace" => 2,
    "log-laplace" => 2, "log-normal" => 2, "log-uniform" => 2, "normal" => 2, "rayleigh" => 1, "uniform" => 2,
)

"""
    PEtabParameter

One row of a PEtab parameter table. Unset bounds are infinite and an unset
nominal value is `NaN`. `array` marks the nominal value `array` of PEtab SciML,
whose values come from array files; its `nominal` is `NaN`.
"""
struct PEtabParameter
    id::Symbol
    name::String
    lower::Float64
    upper::Float64
    nominal::Float64
    estimate::Bool
    prior::Union{Nothing, PEtabPrior}
    array::Bool
end
PEtabParameter(id, name, lower, upper, nominal, estimate, prior) =
    PEtabParameter(id, name, lower, upper, nominal, estimate, prior, false)

function estimate_cell(x, table, row)
    x isa Bool && return x
    value = text(x)
    value in ("true", "false") || cell_error(table, :estimate, row, "`$x` must be `true` or `false`.")
    return value == "true"
end

"""
    read_parameters(columns) -> Vector{PEtabParameter}

Read a PEtab parameter table with columns `parameterId` and `estimate`, and
optionally `parameterName`, `lowerBound`, `upperBound`, `nominalValue`,
`priorDistribution`, and `priorParameters`. Estimated parameters need finite or
infinite bounds with `lowerBound <= upperBound`; fixed parameters need a nominal value.
"""
function read_parameters(columns::NamedTuple)
    table = "parameter"
    ids, estimates = column(columns, :parameterId, table), column(columns, :estimate, table)
    names = column(columns, :parameterName, table; required = false)
    lowers, uppers = column(columns, :lowerBound, table; required = false), column(columns, :upperBound, table; required = false)
    nominals = column(columns, :nominalValue, table; required = false)
    priors, prior_parameters = column(columns, :priorDistribution, table; required = false), column(columns, :priorParameters, table; required = false)
    parameters = map(eachindex(ids)) do row
        id = id_cell(ids[row], table, :parameterId, row)
        estimate = estimate_cell(estimates[row], table, row)
        bound(values, name, default) = blank(cell(values, row)) ? default : number_cell(cell(values, row), table, name, row; infinite = (-Inf, Inf))
        lower, upper = bound(lowers, :lowerBound, -Inf), bound(uppers, :upperBound, Inf)
        array = !blank(cell(nominals, row)) && text(cell(nominals, row)) == "array"
        nominal = array ? NaN : bound(nominals, :nominalValue, NaN)
        if estimate
            !blank(cell(lowers, row)) && !blank(cell(uppers, row)) || cell_error(table, :lowerBound, row, "estimated parameters need lowerBound and upperBound.")
            lower <= upper || cell_error(table, :lowerBound, row, "lowerBound exceeds upperBound.")
        else
            isnan(nominal) && !array && cell_error(table, :nominalValue, row, "fixed parameters need a nominal value.")
        end
        prior = nothing
        if !blank(cell(priors, row))
            kind = text(cell(priors, row))
            haskey(PRIOR_ARITY, kind) || cell_error(table, :priorDistribution, row, "unsupported prior `$kind`.")
            values = [number_cell(x, table, :priorParameters, row) for x in parse_list(cell(prior_parameters, row))]
            length(values) == PRIOR_ARITY[kind] ||
                cell_error(table, :priorParameters, row, "`$kind` takes $(PRIOR_ARITY[kind]) parameters, got $(length(values)).")
            # Priors of fixed parameters are ignored.
            estimate && (prior = PEtabPrior(kind, values))
        end
        PEtabParameter(id, text(cell(names, row)), lower, upper, nominal, estimate, prior, array)
    end
    unique_ids(map(p -> p.id, parameters), table, :parameterId)
    return parameters
end

"""
    parameter_priors(parameters) -> Dict{Symbol, Any}

The prior density of every estimated parameter, following PEtab: without any
prior the problem is maximum likelihood and the result is empty. Otherwise
estimated parameters without a prior get `uniform(lowerBound, upperBound)`, which
requires finite bounds. Priors are not renormalized to the bounds; that factor is
constant in the parameters.
"""
function parameter_priors(parameters)
    estimated = filter(p -> p.estimate, parameters)
    any(p -> !isnothing(p.prior), estimated) || return Dict{Symbol, Any}()
    return Dict{Symbol, Any}(
        map(estimated) do p
            prior = p.prior
            if isnothing(prior)
                isfinite(p.lower) && isfinite(p.upper) ||
                    throw(ArgumentError("Parameter $(p.id) has infinite bounds and no prior, while other parameters have priors; give it a proper prior."))
                prior = PEtabPrior("uniform", [p.lower, p.upper])
            end
            p.id => prior_density(prior)
        end
    )
end

"""
    prior_density(prior::PEtabPrior)

The density of a PEtab prior. `normal`, `laplace`, `log-normal`, and `log-laplace`
become [`CorleoneNormal`](@ref) and [`CorleoneLaplace`](@ref); the log priors take
the location and scale of the logarithm. The other PEtab priors need
Distributions.jl.
"""
function prior_density(prior::PEtabPrior)
    μ, σ = length(prior.parameters) == 2 ? prior.parameters : (NaN, NaN)
    prior.distribution == "normal" && return Corleone.CorleoneNormal(μ, σ)
    prior.distribution == "laplace" && return Corleone.CorleoneLaplace(μ, σ)
    prior.distribution == "log-normal" && return Corleone.CorleoneNormal(exp(μ), σ; log = true)
    prior.distribution == "log-laplace" && return Corleone.CorleoneLaplace(exp(μ), σ; log = true)
    return distribution_prior(Val(Symbol(prior.distribution)), prior.parameters...)
end

"""
    distribution_prior(::Val{name}, parameters...)

The Distributions.jl density of the PEtab prior `name`; methods come with the
Distributions extension.
"""
function distribution_prior(::Val{name}, parameters...) where {name}
    throw(ArgumentError("The PEtab prior `$name` requires Distributions.jl; load it with `using Distributions`."))
end

## Mapping

"""
    read_mapping(columns) -> Dict{Symbol, String}

Read a PEtab mapping table with columns `petabEntityId` and `modelEntityId`.
Rows with a blank `modelEntityId` only annotate and are skipped.
"""
function read_mapping(columns::NamedTuple)
    table = "mapping"
    ids, entities = column(columns, :petabEntityId, table), column(columns, :modelEntityId, table)
    mapping = Dict{Symbol, String}()
    for row in eachindex(ids)
        id = id_cell(ids[row], table, :petabEntityId, row)
        haskey(mapping, id) && cell_error(table, :petabEntityId, row, "ID `$id` is not unique.")
        blank(entities[row]) || (mapping[id] = text(entities[row]))
    end
    return mapping
end

## Problems

"""
    PEtabModelFile

A model of a PEtab problem: its file `location`, resolved against the problem
file, and its `language`, such as `sbml`.
"""
struct PEtabModelFile
    location::String
    language::String
end

"""
    PEtabProblem

The tables of a PEtab v2 problem, as read by [`read_problem`](@ref). Models are
keyed by model ID. `sciml` holds the networks, hybridizations, and arrays of the
PEtab SciML extension, or `nothing`.
"""
Base.@kwdef struct PEtabProblem
    id::Union{Nothing, Symbol} = nothing
    format_version::String = "2.0.0"
    models::Dict{Symbol, PEtabModelFile} = Dict{Symbol, PEtabModelFile}()
    parameters::Vector{PEtabParameter} = PEtabParameter[]
    observables::Vector{PEtabObservable} = PEtabObservable[]
    measurements::Vector{PEtabMeasurement} = PEtabMeasurement[]
    conditions::Vector{PEtabCondition} = PEtabCondition[]
    experiments::Vector{PEtabExperiment} = PEtabExperiment[]
    mapping::Dict{Symbol, String} = Dict{Symbol, String}()
    extensions::Dict{String, Any} = Dict{String, Any}()
    sciml::Union{Nothing, PEtabSciML} = nothing
end

"""
    read_problem(path; parser = PEtabMath(), time = :t) -> PEtabProblem

Read a PEtab v2 problem file and all tables it lists. Requires CSV and YAML.
Model files are recorded, not read. Problems requiring an unsupported extension
are rejected.
"""
function read_problem end

"""
    import_model(problem::PEtabProblem; model = nothing, tspan = (0.0, 1.0))
    import_model(file::PEtabModelFile; tspan = (0.0, 1.0))

Import a PEtab model. Returns a named tuple with `problem`, an `ODEProblem` whose
symbols carry the model's identifiers, `initial_values`, a dictionary from state
and parameter identifiers to the formulas of their initial values, such as SBML
initial assignments, and `events`, the model's time events. Constant initial values
are omitted. SBML models require SBMLImporter and ModelingToolkit. With several
models, select one with `model`.

Each event is a named tuple with `id`, `trigger`, the number or parameter that time
must reach, `initial_value`, whether the trigger is true at the start, and
`assignments`, pairs of states and formulas evaluated with the values before the
event. SBML events must be triggered by `time >= c` or `time > c` and have no delays
or priorities. An event that resizes a compartment keeps the amounts of the species
in it that are stored as concentrations.
"""
function import_model end
import_model(problem::PEtabProblem; model = nothing, kwargs...) = import_model(model_file(problem, model); kwargs...)

"""
    load_model(problem::PEtabProblem; model = nothing, tspan = (0.0, 1.0))
    load_model(file::PEtabModelFile; tspan = (0.0, 1.0))

The `ODEProblem` of [`import_model`](@ref).
"""
load_model(model; kwargs...) = import_model(model; kwargs...).problem

function model_file(problem::PEtabProblem, model)
    isempty(problem.models) && throw(ArgumentError("The PEtab problem has no model."))
    if isnothing(model)
        length(problem.models) == 1 || throw(ArgumentError("The PEtab problem has models $(join(keys(problem.models), ", ")); select one with `model`."))
        return only(values(problem.models))
    end
    haskey(problem.models, model) || throw(ArgumentError("The PEtab problem has no model $model."))
    return problem.models[model]
end

const TABLE_READERS = (read_observables, read_measurements, read_conditions, read_experiments, read_parameters, read_mapping)

## Experiments

"""
    measurement_experiments(measurements, observables; model = nothing, renames = Dict())

Group PEtab measurements into a named tuple of Corleone [`Experiment`](@ref Corleone.Experiment)s keyed
by experiment ID; measurements without an experiment use the key `:_`. Each
observable and set of placeholder values becomes an observation, with replicates
in separate observations. With several models, select one with `model`. `renames`
maps PEtab IDs in the formulas to the names of model symbols.

Conditions and experiment periods are not applied; steady-state measurements are
rejected.
"""
function measurement_experiments(measurements, observables; model = nothing, renames = Dict{Symbol, Any}())
    catalogue = Dict(o.id => o for o in observables)
    models = unique(m.model for m in measurements)
    if isnothing(model)
        count(!isnothing, models) <= 1 ||
            throw(ArgumentError("The measurements use models $(join(filter(!isnothing, models), ", ")); select one with `model`."))
    else
        measurements = filter(m -> m.model == model || isnothing(m.model), measurements)
    end
    isempty(measurements) && throw(ArgumentError("There are no measurements to group."))
    any(m -> isinf(m.time), measurements) && throw(ArgumentError("Steady-state measurements (time `inf`) are not supported yet."))
    any(m -> m.experiment === :_, measurements) && throw(ArgumentError("The experiment ID `_` is reserved for measurements without an experiment."))
    experiment_ids = map(m -> something(m.experiment, :_), measurements)
    times = map(m -> iszero(m.time) ? zero(m.time) : m.time, measurements)
    values = map(m -> m.value, measurements)
    keys = map(m -> (m.observable, m.observable_parameters, m.noise_parameters), measurements)
    names, experiments = Symbol[], Corleone.Experiment[]
    for (id, rows) in Corleone.grouped_rows(experiment_ids)
        observations = Corleone.Observation[]
        for ((observable_id, observable_parameters, noise_parameters), group) in Corleone.grouped_rows(keys, rows)
            haskey(catalogue, observable_id) || throw(ArgumentError("Measurements use the unknown observable $observable_id."))
            selector, σ = observation(catalogue[observable_id], observable_parameters, noise_parameters; renames)
            for lane in Corleone.replicate_lanes(times, group)
                push!(observations, Corleone.Observation(selector => (times[lane], values[lane], σ)))
            end
        end
        push!(names, id)
        push!(experiments, Corleone.Experiment(Tuple(observations), nothing, sort!(unique!(reduce(vcat, map(o -> o.t, observations))))))
    end
    return NamedTuple{Tuple(names)}(Tuple(experiments))
end
measurement_experiments(problem::PEtabProblem; kwargs...) = measurement_experiments(problem.measurements, problem.observables; kwargs...)

function __init__()
    Base.Experimental.register_error_hint(MethodError) do io, exception, argtypes, kwargs
        if exception.f === read_problem
            print(io, "\nReading PEtab problem files requires CSV and YAML; load them with `using CSV, YAML`.")
        elseif exception.f === import_model
            print(io, "\nLoading SBML models requires SBMLImporter and ModelingToolkit; load them with `using SBMLImporter, ModelingToolkit`.")
        elseif exception.f === network_model || exception.f === network_parameters
            print(io, "\nPEtab SciML networks require Lux and NNlib; load them with `using Lux, NNlib`.")
        elseif exception.f === load_network
            print(io, "\nReading PEtab SciML networks requires YAML, Lux, and NNlib; load them with `using YAML, Lux, NNlib`.")
        elseif exception.f === read_arrays
            print(io, "\nReading PEtab SciML array files requires HDF5; load it with `using HDF5`.")
        elseif exception.f in TABLE_READERS
            print(io, "\nPEtab readers take a named tuple of columns; load Tables, or a package that loads it such as DataFrames or CSV, for other tables.")
        end
    end
    return nothing
end

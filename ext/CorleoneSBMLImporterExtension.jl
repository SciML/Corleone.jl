module CorleoneSBMLImporterExtension

using Corleone: PEtabFormat
using Corleone.PEtabFormat: PEtabModelFile
import Catalyst
import ModelingToolkit
import SBMLImporter
using ModelingToolkit: Symbolics, SymbolicUtils

# SBMLImporter's own SBML.jl, which it reads models with.
const SBML = SBMLImporter.SBML

function PEtabFormat.import_model(file::PEtabModelFile; tspan = (0.0, 1.0))
    lowercase(file.language) == "sbml" ||
        throw(ArgumentError("Model $(file.location) is written in $(file.language); only SBML models can be loaded."))
    # Piecewise expressions stay in the equations. SBMLImporter's event callbacks are
    # not used: time events become assignments (see `sbml_events`).
    events = sbml_events(file.location)
    network, _ = SBMLImporter.load_SBML(file.location; ifelse_to_callback = false)
    model = Catalyst.ode_model(network)
    # Simplification would turn constant species into parameters; pure ODEs need none.
    differential = all(ModelingToolkit.isdiffeq, ModelingToolkit.equations(model)) && isempty(ModelingToolkit.observed(model))
    system = differential ? ModelingToolkit.complete(model; split = false) : ModelingToolkit.mtkcompile(model; split = false)
    u0_map, parameter_map = SBMLImporter.get_u0_map(network), SBMLImporter.get_parameter_map(network)
    problem = ModelingToolkit.ODEProblem(system, merge(Dict(u0_map), Dict(parameter_map)), tspan; build_initializeprob = false)
    # Initial values computed from parameters, such as SBML initial assignments.
    initial_values = Dict{Symbol, Any}()
    for (sym, value) in Iterators.flatten((u0_map, parameter_map))
        formula = petab_formula(value)
        formula isa Real || (initial_values[PEtabFormat.model_identifier(sym)] = formula)
    end
    return (; problem, initial_values, events)
end

# SBML math functions as Julia functions that Corleone resolves.
const SBML_FUNCTIONS = Dict(
    "+" => :+, "-" => :-, "*" => :*, "/" => :/, "power" => :^, "exp" => :exp, "ln" => :log,
    "log2" => :log2, "log10" => :log10, "abs" => :abs, "floor" => :floor, "ceiling" => :ceil,
    "min" => :min, "max" => :max, "sin" => :sin, "cos" => :cos, "tan" => :tan, "sinh" => :sinh,
    "cosh" => :cosh, "tanh" => :tanh, "arcsin" => :asin, "arccos" => :acos, "arctan" => :atan,
)

# The time events of the SBML model at `path`, in document order.
function sbml_events(path)
    text = read(path, String)
    occursin("<listOfEvents", text) || return NamedTuple[]
    # SBML.jl drops delays and priorities, so they are found in the text.
    occursin("<delay", text) && throw(ArgumentError("Model $path has SBML events with delays, which are not supported."))
    occursin("<priority", text) && throw(ArgumentError("Model $path has SBML events with priorities, which are not supported."))
    model = SBML.readSBMLFromString(
        text, doc -> begin
            SBML.set_level_and_version(3, 2)(doc)
            SBML.convert_promotelocals_expandfuns(doc)
        end
    )
    return map(enumerate(model.events)) do (k, (name, event))
        id = Symbol(something(name, "event$k"))
        trigger = time_threshold(event.trigger.math, id)
        assignments = Pair{Symbol, Any}[]
        for assignment in event.event_assignments
            target, formula = Symbol(assignment.variable), sbml_formula(assignment.math, model, id)
            species = get(model.species, assignment.variable, nothing)
            # Species values are concentrations; species stored as amounts scale by the
            # compartment size after the event.
            if !isnothing(species) && stored_as_amount(species) && species.only_substance_units !== true
                compartment = Symbol(species.compartment)
                size = something(assigned(assignments, compartment), compartment)
                formula = :($formula * $size)
            end
            push!(assignments, target => formula)
        end
        # A compartment of new size keeps the amounts of the species stored as
        # concentrations that the event does not assign.
        for (compartment, size) in filter(a -> haskey(model.compartments, string(first(a))), copy(assignments))
            for (name, species) in model.species
                Symbol(species.compartment) === compartment && !stored_as_amount(species) || continue
                isnothing(assigned(assignments, Symbol(name))) || continue
                push!(assignments, Symbol(name) => :($(Symbol(name)) * $compartment / $size))
            end
        end
        (; id, trigger, initial_value = event.trigger.initial_value, assignments)
    end
end

assigned(assignments, target) = (k = findfirst(a -> first(a) === target, assignments); isnothing(k) ? nothing : last(assignments[k]))

# Whether SBMLImporter stores a species as an amount rather than a concentration.
function stored_as_amount(species)
    species.only_substance_units === true && return true
    isnothing(species.initial_concentration) || return false
    isnothing(species.initial_amount) || return true
    return species.substance_units == "substance"
end

# The threshold `c` of a trigger `time >= c` or `time > c`: a number or a parameter.
function time_threshold(math, id)
    if math isa SBML.MathApply && length(math.args) == 2
        time, threshold = math.fn in ("geq", "gt") ? math.args : math.fn in ("leq", "lt") ? reverse(math.args) : (nothing, nothing)
        if time isa SBML.MathTime
            threshold isa SBML.MathVal && return Float64(threshold.val)
            threshold isa SBML.MathIdent && return Symbol(threshold.id)
        end
    end
    throw(ArgumentError("Event $id is not triggered by time reaching a number or parameter; only such time events are supported."))
end

# An SBML math expression as a formula of model identifiers. Species stored as
# amounts read as concentrations, as SBML formulas expect.
sbml_formula(math::SBML.MathVal, model, id) = Float64(math.val)
sbml_formula(::SBML.MathTime, model, id) = :t
sbml_formula(::SBML.MathAvogadro, model, id) = 6.02214076e23
function sbml_formula(math::SBML.MathConst, model, id)
    math.id == "exponentiale" && return Float64(ℯ)
    math.id == "pi" && return Float64(π)
    throw(ArgumentError("Event $id uses the constant $(math.id), which is not supported."))
end
function sbml_formula(math::SBML.MathIdent, model, id)
    name = Symbol(math.id)
    species = get(model.species, math.id, nothing)
    if !isnothing(species) && stored_as_amount(species) && species.only_substance_units !== true
        return :($name / $(Symbol(species.compartment)))
    end
    haskey(model.reactions, math.id) && throw(ArgumentError("Event $id reads the reaction rate $name, which is not supported."))
    return name
end
function sbml_formula(math::SBML.MathApply, model, id)
    args = [sbml_formula(arg, model, id) for arg in math.args]
    if math.fn == "log"
        # One argument is base 10; two are the base and the value.
        length(args) == 1 && return :(log10($(only(args))))
        return :(log($(args[1]), $(args[2])))
    elseif math.fn == "root"
        length(args) == 1 && return :(sqrt($(only(args))))
        return :($(args[2])^(1 / $(args[1])))
    end
    isempty(args) && math.fn in ("+", "*") && return math.fn == "+" ? 0.0 : 1.0
    haskey(SBML_FUNCTIONS, math.fn) || throw(ArgumentError("Event $id uses the function $(math.fn), which is not supported."))
    return Expr(:call, SBML_FUNCTIONS[math.fn], args...)
end
sbml_formula(math, model, id) = throw(ArgumentError("Event $id has math that is not supported: $math."))

# A symbolic value as a formula of PEtab identifiers.
function petab_formula(value)
    x = Symbolics.unwrap(value)
    x isa Real && return Float64(x)
    SymbolicUtils.isconst(x) && return Float64(SymbolicUtils.unwrap_const(x))
    Symbolics.hasname(x) && return Symbol(ModelingToolkit.getname(x))
    SymbolicUtils.iscall(x) || throw(ArgumentError("Cannot translate the initial value $value."))
    return Expr(:call, SymbolicUtils.operation(x), map(petab_formula, SymbolicUtils.arguments(x))...)
end

end

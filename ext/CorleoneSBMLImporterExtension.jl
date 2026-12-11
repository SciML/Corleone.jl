module CorleoneSBMLImporterExtension

using Corleone: PEtabFormat
using Corleone.PEtabFormat: PEtabModelFile
import Catalyst
import ModelingToolkit
import SBMLImporter
using ModelingToolkit: Symbolics, SymbolicUtils

function PEtabFormat.import_model(file::PEtabModelFile; tspan = (0.0, 1.0))
    lowercase(file.language) == "sbml" ||
        throw(ArgumentError("Model $(file.location) is written in $(file.language); only SBML models can be loaded."))
    # Piecewise expressions stay in the equations; SBML events would need callbacks.
    network, callbacks = SBMLImporter.load_SBML(file.location; ifelse_to_callback = false)
    isempty(callbacks.continuous_callbacks) && isempty(callbacks.discrete_callbacks) ||
        throw(ArgumentError("Model $(file.location) has SBML events, which are not supported yet."))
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
    return (; problem, initial_values)
end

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

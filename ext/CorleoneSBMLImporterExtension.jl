module CorleoneSBMLImporterExtension

using Corleone: PEtabFormat
using Corleone.PEtabFormat: PEtabModelFile, PEtabProblem
import Catalyst
import ModelingToolkit
import SBMLImporter

function PEtabFormat.load_model(file::PEtabModelFile; tspan = (0.0, 1.0))
    lowercase(file.language) == "sbml" ||
        throw(ArgumentError("Model $(file.location) is written in $(file.language); only SBML models can be loaded."))
    # Piecewise expressions stay in the equations; SBML events would need callbacks.
    network, callbacks = SBMLImporter.load_SBML(file.location; ifelse_to_callback = false)
    isempty(callbacks.continuous_callbacks) && isempty(callbacks.discrete_callbacks) ||
        throw(ArgumentError("Model $(file.location) has SBML events, which are not supported yet."))
    system = ModelingToolkit.mtkcompile(Catalyst.ode_model(network); split = false)
    values = merge(Dict(SBMLImporter.get_u0_map(network)), Dict(SBMLImporter.get_parameter_map(network)))
    return ModelingToolkit.ODEProblem(system, values, tspan; build_initializeprob = false)
end

end

module CorleoneLuxYAMLExtension

using Corleone: PEtabFormat
import Lux
import NNlib
import YAML

PEtabFormat.load_network(path::AbstractString) = PEtabFormat.network_model(YAML.load_file(path))

end

module CorleoneDistributionsExtension

import Corleone
using Distributions: Distribution, Univariate

# DensityInterface evaluates Distributions.jl priors; each prior applies to one value.
function Corleone.validate_prior(prior::Distribution)
    prior isa Distribution{Univariate} ||
        throw(ArgumentError("Unsupported prior $(typeof(prior)); priors must be univariate."))
    return nothing
end

end

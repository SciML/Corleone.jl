module CorleoneDistributionsExtension

import Corleone
using Corleone: PEtabFormat
using Distributions: Cauchy, Chisq, Distribution, Exponential, Gamma, LogUniform, Rayleigh, Uniform, Univariate

# DensityInterface evaluates Distributions.jl priors; each prior applies to one value.
function Corleone.validate_prior(prior::Distribution)
    prior isa Distribution{Univariate} ||
        throw(ArgumentError("Unsupported prior $(typeof(prior)); priors must be univariate."))
    return nothing
end

# PEtab priors without a Corleone density, with PEtab's parameter order.
PEtabFormat.distribution_prior(::Val{:cauchy}, μ, σ) = Cauchy(μ, σ)
PEtabFormat.distribution_prior(::Val{:chisquare}, ν) = Chisq(ν)
PEtabFormat.distribution_prior(::Val{:exponential}, θ) = Exponential(θ)
PEtabFormat.distribution_prior(::Val{:gamma}, α, θ) = Gamma(α, θ)
PEtabFormat.distribution_prior(::Val{Symbol("log-uniform")}, a, b) = LogUniform(a, b)
PEtabFormat.distribution_prior(::Val{:rayleigh}, σ) = Rayleigh(σ)
PEtabFormat.distribution_prior(::Val{:uniform}, a, b) = Uniform(a, b)

end

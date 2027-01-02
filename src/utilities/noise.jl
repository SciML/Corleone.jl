"""
$(TYPEDEF)

The normal distribution of a measurement with mean `μ` and standard deviation `σ`,
implementing [DensityInterface](https://github.com/JuliaMath/DensityInterface.jl).
With `log = true`, the natural logarithm of the measurement is normally distributed
around `log(μ)` (log-normal noise); the density then includes the Jacobian `1 / y`
and is zero for nonpositive measurements or means. A nonpositive `σ` has zero density.

Use it in a noise map of an [`Observation`](@ref), such as
`:(ŷ -> CorleoneNormal(ŷ, sd; log = true))`.

# Fields
$(FIELDS)
"""
@concrete terse struct CorleoneNormal
    "The mean, on the natural scale also when `log = true`."
    μ
    "The standard deviation, on the log scale when `log = true`."
    σ
    "Whether the measurement is compared on the natural-log scale."
    log::Bool
end

"""
$(SIGNATURES)

Construct [`CorleoneNormal`](@ref) with mean `μ` and standard deviation `σ`, on the
natural-log scale if `log = true`.
"""
CorleoneNormal(μ, σ; log::Bool = false) = CorleoneNormal(μ, σ, log)

"""
$(TYPEDEF)

The Laplace distribution of a measurement with location `μ` and scale `b`,
implementing [DensityInterface](https://github.com/JuliaMath/DensityInterface.jl).
With `log = true`, the natural logarithm of the measurement is Laplace distributed
around `log(μ)` (log-Laplace noise), as for [`CorleoneNormal`](@ref).

# Fields
$(FIELDS)
"""
@concrete terse struct CorleoneLaplace
    "The location, on the natural scale also when `log = true`."
    μ
    "The scale, on the log scale when `log = true`."
    b
    "Whether the measurement is compared on the natural-log scale."
    log::Bool
end

"""
$(SIGNATURES)

Construct [`CorleoneLaplace`](@ref) with location `μ` and scale `b`, on the natural-log
scale if `log = true`.
"""
CorleoneLaplace(μ, b; log::Bool = false) = CorleoneLaplace(μ, b, log)

const CorleoneDensity = Union{CorleoneNormal, CorleoneLaplace}

DensityInterface.DensityKind(::CorleoneDensity) = HasDensity()

density_scale(d::CorleoneNormal) = d.σ
density_scale(d::CorleoneLaplace) = d.b

# The standardized deviation of `y`, and the log Jacobian of the measurement scale.
function standardized(d::CorleoneDensity, y)
    d.log || return (y - d.μ) / density_scale(d), zero(float(y))
    return (log(y) - log(d.μ)) / density_scale(d), log(y)
end

# Outside the support the log density is -Inf; `nothing` marks a point inside it.
function zero_density(d::CorleoneDensity, y)
    inside = density_scale(d) > 0 && (!d.log || (y > 0 && d.μ > 0))
    return inside ? nothing : convert(typeof(float(y * d.μ * density_scale(d))), -Inf)
end

function DensityInterface.logdensityof(d::CorleoneNormal, y)
    outside = zero_density(d, y)
    isnothing(outside) || return outside
    r, jacobian = standardized(d, y)
    return -(log(2π) / 2 + log(d.σ) + r^2 / 2 + jacobian)
end

function DensityInterface.logdensityof(d::CorleoneLaplace, y)
    outside = zero_density(d, y)
    isnothing(outside) || return outside
    r, jacobian = standardized(d, y)
    return -(log(2d.b) + abs(r) + jacobian)
end

fixed_scale(σ) = σ isa Union{Real, AbstractArray}

"""
$(SIGNATURES)

Return whether the noise `σ` of an [`Observation`](@ref) defines noise-scaled residuals,
so that least squares is its maximum-likelihood fit: no noise or fixed standard
deviations of additive normal noise. Noise maps require the
[`negative_log_likelihood`](@ref) objective.
"""
least_squares_noise(σ) = isnothing(σ) || fixed_scale(σ)

function check_noise(σ::Union{Real, AbstractArray}, y, selector)
    (σ isa Real ? σ > 0 : all(>(0), σ)) || throw(ArgumentError("Noise scales of $selector must be positive."))
    σ isa Real || length(σ) == length(y) ||
        throw(DimensionMismatch("Noise scales of $selector must be scalar or match its values."))
    return nothing
end
function check_noise(σ::Expr, y, selector)
    σ.head === :-> && first(σ.args) isa Symbol ||
        throw(ArgumentError("The noise expression of $selector must have the form `ŷ -> density`, e.g. `ŷ -> CorleoneNormal(ŷ, sd)`."))
    return nothing
end
check_noise(σ::Union{Number, AbstractString, Symbol, Missing}, y, selector) = throw(
    ArgumentError(
        "The noise of $selector must be a positive standard deviation, a vector of them, " *
            "a map (ŷ, u, p, t) -> density, or an expression `ŷ -> density`."
    )
)
# Any other object is a noise map `(ŷ, u, p, t) -> density`.
check_noise(σ, y, selector) = nothing

no_residual_form() = throw(
    ArgumentError(
        "Noise maps have no residual form; use the negative log-likelihood, or a fixed standard deviation for residuals."
    )
)

# The measurement density of sample `k`, which holds measurement `i`.
sample_density(σ::Real, prediction, traj, k, i, values) = CorleoneNormal(prediction, σ)
sample_density(σ::AbstractArray, prediction, traj, k, i, values) = CorleoneNormal(prediction, σ[i])
function sample_density(f, prediction, traj, k, i, values)
    t = traj.t[k]
    return f(prediction, traj.u[k], SymbolicIndexingInterface.parameter_values_at_time(traj, traj, t), t)
end

function sample_likelihood_term(σ, y, traj, k, i, selector, values)
    d = sample_density(σ, observe(selector, traj, k, values), traj, k, i, values)
    check_density(d)
    return -logdensityof(d, y)
end

check_density(d) = DensityKind(d) === HasDensity() || throw(
    ArgumentError(
        "Noise maps must return a density implementing DensityInterface, such as CorleoneNormal, " *
            "CorleoneLaplace, or a Distributions.jl distribution; got $(typeof(d))."
    )
)
ChainRulesCore.@non_differentiable check_density(::Any)

# The noise map read along the trajectory, or `nothing` for fixed scales.
noise_scale_map(σ) = least_squares_noise(σ) ? nothing : σ

# Compile a noise expression once against the trajectory's symbols.
"""
$(SIGNATURES)

Prepare an observation noise specification `σ` against symbolic container `sys`
and saved `times`. Non-expression noise values are returned unchanged; `Expr`
noise maps are compiled once using `eval_module` and `evaluator`.
"""
prepare_noise(σ, sys, times, layer, eval_module, evaluator) = σ
prepare_noise(σ::Expr, sys, times, layer, eval_module, evaluator) =
    compile_distribution_expression(σ, sys, times, layer, eval_module, evaluator)

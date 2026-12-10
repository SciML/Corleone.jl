using Test, Corleone, LuxCore, OrdinaryDiffEqTsit5, StableRNGs, ForwardDiff
using DensityInterface: DensityKind, HasDensity, logdensityof
using Distributions: Gamma, Laplace, LogNormal, Normal, Poisson, logpdf

# u(t) = 1 + p₁ t, so every prediction is known in closed form.
problem = ODEProblem((u, p, t) -> [p[1]], [1.0], (0.0, 2.0), [2.0])
layer = ShootingLayer(problem, Tsit5())
ps, st = LuxCore.setup(StableRNG(1), layer)
t = [0.5, 1.0, 2.0]
prediction = 1 .+ 2 .* t
y = [2.1, 2.8, 5.3]

function predict(experiment)
    trajectory, _ = layer(experiment, ps, experiment_state(layer, experiment, st))
    return trajectory
end
trajectory = predict(Experiment(:u₁ => (t, y)))
nll(experiment) = negative_log_likelihood(experiment, trajectory; eval_module = @__MODULE__)

@testset "Corleone densities match Distributions" begin
    for (μ, s, x) in ((1.5, 0.3, 1.2), (2.0, 0.5, 4.0))
        @test DensityKind(CorleoneNormal(μ, s)) === HasDensity()
        @test logdensityof(CorleoneNormal(μ, s), x) ≈ logpdf(Normal(μ, s), x)
        @test logdensityof(CorleoneLaplace(μ, s), x) ≈ logpdf(Laplace(μ, s), x)
        # Log-scale noise is the density of y when log(y) follows the base distribution.
        @test logdensityof(CorleoneNormal(μ, s; log = true), x) ≈ logpdf(LogNormal(log(μ), s), x)
        @test logdensityof(CorleoneLaplace(μ, s; log = true), x) ≈ logpdf(Laplace(log(μ), s), log(x)) - log(x)
    end
    # Outside the support the density is zero.
    @test logdensityof(CorleoneNormal(1.0, 0.0), 1.0) == -Inf
    @test logdensityof(CorleoneNormal(1.0, 0.1; log = true), -1.0) == -Inf
    @test logdensityof(CorleoneLaplace(-1.0, 0.1; log = true), 1.0) == -Inf
    @test ForwardDiff.derivative(s -> logdensityof(CorleoneNormal(1.0, s), 1.4), 0.3) ≈
        ForwardDiff.derivative(s -> logpdf(Normal(1.0, s), 1.4), 0.3)
end

@testset "Plain standard deviations" begin
    for σ in (0.2, [0.1, 0.2, 0.3])
        experiment = Experiment(:u₁ => (t, y, σ))
        @test Corleone.least_squares_noise(experiment.observations[1].σ)
        @test residual(experiment, trajectory) ≈ (y .- prediction) ./ σ
        @test nll(experiment) ≈ -sum(logpdf.(Normal.(prediction, σ), y))
    end
    # The same noise written as a map has no residual form.
    mapped = Experiment(:u₁ => (t, y, (ŷ, u, p, t) -> CorleoneNormal(ŷ, 0.2)))
    @test !Corleone.least_squares_noise(mapped.observations[1].σ)
    @test_throws ArgumentError residual(mapped, trajectory)
    @test nll(mapped) ≈ nll(Experiment(:u₁ => (t, y, 0.2)))
end

@testset "Noise maps" begin
    lognormal = Experiment(:u₁ => (t, y, :(ŷ -> CorleoneNormal(ŷ, 0.1; log = true))))
    @test nll(lognormal) ≈ -sum(logpdf.(LogNormal.(log.(prediction), 0.1), y))
    laplace = Experiment(:u₁ => (t, y, :(m -> CorleoneLaplace(m, 0.3))))
    @test nll(laplace) ≈ -sum(logpdf.(Laplace.(prediction, 0.3), y))
    # Expressions read states and parameters, here a proportional error σ = 0.1 p₁ u₁.
    proportional = Experiment(:u₁ => (t, y, :(ŷ -> CorleoneNormal(ŷ, 0.1 * p₁ * u₁))))
    @test nll(proportional) ≈ -sum(logpdf.(Normal.(prediction, 0.2 .* prediction), y))
    @test negative_log_likelihood(proportional.observations[1], trajectory) ≈ nll(proportional)
    # Distributions.jl densities work through DensityInterface.
    gamma = Experiment(:u₁ => (t, y, (ŷ, u, p, t) -> Gamma(4.0, ŷ / 4)))
    @test nll(gamma) ≈ -sum(logpdf.(Gamma.(4.0, prediction ./ 4), y))
    counts = round.(y)
    poisson = Experiment(:u₁ => (t, counts, :(ŷ -> Poisson(ŷ))))
    @test nll(poisson) ≈ -sum(logpdf.(Poisson.(prediction), counts))
    @test negative_log_likelihood((a = laplace, b = gamma), (a = trajectory, b = trajectory)) ≈
        nll(laplace) + nll(gamma)

    # The prediction name must not shadow a signal, and maps must return densities.
    shadowing = Experiment(:u₁ => (t, y, :(u₁ -> CorleoneNormal(u₁, 1.0))))
    @test_throws ArgumentError nll(shadowing)
    @test_throws ArgumentError nll(Experiment(:u₁ => (t, y, (ŷ, u, p, t) -> ŷ)))
end

@testset "Differentiation through noise maps" begin
    objective(s) = negative_log_likelihood(Experiment(:u₁ => (t, y, (ŷ, u, p, t) -> CorleoneNormal(ŷ, s))), trajectory)
    @test ForwardDiff.derivative(objective, 0.2) ≈
        ForwardDiff.derivative(s -> -sum(logpdf.(Normal.(prediction, s), y)), 0.2)
end

@testset "Noise validation" begin
    @test_throws ArgumentError Experiment(:u₁ => (t, y, :(CorleoneNormal(1.0, 1.0))))
    @test_throws ArgumentError Experiment(:u₁ => (t, y, :σ))
    @test_throws ArgumentError Experiment(:u₁ => (t, y, "σ"))
    @test_throws ArgumentError Experiment(:u₁ => (t, y, 0.0))
    @test_throws DimensionMismatch Experiment(:u₁ => (t, y, [0.1, 0.2]))
    @test_throws ArgumentError nll(Experiment(:u₁ => (t, y)))
end

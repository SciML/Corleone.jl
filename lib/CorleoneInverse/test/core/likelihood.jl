using Test, CorleoneInverse, OrdinaryDiffEqTsit5, LuxCore, StableRNGs, NonlinearSolve
using Optimization, OptimizationMOI, Ipopt
using CorleoneInverse: pack, default_vectorizer
using Corleone: optimization_trajectory
using Distributions: Gamma, logpdf
using ForwardDiff: ForwardDiff

# u(t) = u₀ + a t is linear in (u₀, a); the maximum-likelihood fit with an
# estimated noise scale is ordinary least squares with σ̂² = RSS / n.
problem = ODEProblem((u, p, t) -> [p[1]], [0.0], (0.0, 4.0), [0.5]; abstol = 1.0e-12, reltol = 1.0e-12)
layer = ShootingLayer(
    problem, Tsit5(),
    Tunable(1; kind = Val(:parameter)) => nothing, Tunable(1; kind = Val(:variable)) => [0.0]
)
t = collect(0.0:0.5:4.0)
noise = [0.3, -0.5, 0.2, 0.1, -0.4, 0.6, -0.2, 0.0, 0.1] ./ 10
y = 1.0 .+ 2.0 .* t .+ noise
X = [ones(length(t)) t]
β = X \ y
n = length(t)
σ̂ = sqrt(sum(abs2, y - X * β) / n)
ps, st = LuxCore.setup(StableRNG(1), layer)

@testset "Estimated normal noise scale" begin
    experiment = Experiment(:u₁ => (t, y, :(ŷ -> CorleoneNormal(ŷ, sd))))
    model = CorleoneDynamicOptProblem(
        layer, experiment; ps, st, reducer = negative_log_likelihood,
        observation_parameters = (sd = Tunable(default = 1.0, lowerbound = 1.0e-3, upperbound = 10.0),)
    )
    fit = solve(OptimizationProblem(model, AutoForwardDiff()), Ipopt.Optimizer(); print_level = 0)
    _, reconstruct = pack(default_vectorizer(), model.ps)
    fitted = reconstruct(fit.u)
    @test only(fitted.evaluation.sd) ≈ σ̂ rtol = 1.0e-5
    @test fit.objective ≈ n / 2 * (log(2π * σ̂^2) + 1) rtol = 1.0e-8
    @test only(fitted.shooting.parameter.parameters.p₁.parameter.ps) ≈ β[2] rtol = 1.0e-5

    # The noise scale couples with every prediction in the Hessian pattern.
    @test all(lagrangian_hessian_sparsity(model))

    # Residual-based tools need fixed noise scales.
    @test_throws ArgumentError residual(model)
    @test_throws ArgumentError NonlinearLeastSquaresProblem(model)
    @test_throws ArgumentError ParameterEstimate(model, fit.u)
    @test_throws ArgumentError CorleoneDynamicOptProblem(
        layer, experiment; ps, st,
        observation_parameters = (sd = Tunable(default = 1.0, lowerbound = 1.0e-3),)
    )
end

@testset "Fixed noise likelihoods" begin
    σ = 0.05
    experiment = Experiment(:u₁ => (t, y, σ))
    likelihood = CorleoneDynamicOptProblem(layer, experiment; ps, st, reducer = negative_log_likelihood)
    halfsum = CorleoneDynamicOptProblem(layer, experiment; ps, st, reducer = x -> sum(x) / 2)
    # The likelihood adds only the normalization constant to half the weighted sum.
    @test optimization_objective(likelihood) ≈ optimization_objective(halfsum) + n * (log(2π) / 2 + log(σ))
    @test ParameterEstimate(likelihood, [0.5, 0.0]).x == ParameterEstimate(halfsum, [0.5, 0.0]).x

    laplace = Experiment(:u₁ => (t, y, :(ŷ -> CorleoneLaplace(ŷ, 0.05))))
    @test_throws ArgumentError CorleoneDynamicOptProblem(layer, laplace; ps, st)
    model = CorleoneDynamicOptProblem(layer, laplace; ps, st, reducer = negative_log_likelihood)
    prediction = 0.5 .* t
    @test optimization_objective(model) ≈ sum(@. log(2σ) + abs(y - prediction) / σ)

    @test_throws ArgumentError CorleoneDynamicOptProblem(
        layer, Experiment(:u₁ => (t, y)); ps, st, reducer = negative_log_likelihood
    )
end

@testset "Distributions.jl noise with an estimated shape" begin
    # Gamma noise with mean u(t) and estimated shape. Bounds keep every mean positive.
    positive = ShootingLayer(
        remake(problem; u0 = [0.5]), Tsit5(),
        Tunable(1; kind = Val(:parameter), lowerbound = 0.1, upperbound = 10.0) => nothing,
        Tunable(1; kind = Val(:variable), lowerbound = 0.1, upperbound = 10.0) => [0.0]
    )
    ps, st = LuxCore.setup(StableRNG(1), positive)
    experiment = Experiment(:u₁ => (t, y, :(ŷ -> Gamma(shape, ŷ / shape))))
    @test_throws ArgumentError CorleoneDynamicOptProblem(
        positive, experiment; ps, st, eval_module = @__MODULE__,
        observation_parameters = (shape = Tunable(default = 10.0, lowerbound = 0.1, upperbound = 1.0e4),)
    )
    model = CorleoneDynamicOptProblem(
        positive, experiment; ps, st, reducer = negative_log_likelihood, eval_module = @__MODULE__,
        observation_parameters = (shape = Tunable(default = 10.0, lowerbound = 0.1, upperbound = 1.0e4),)
    )
    optimization = OptimizationProblem(model, AutoForwardDiff())
    fit = solve(optimization, Ipopt.Optimizer(); print_level = 0)
    _, reconstruct = pack(default_vectorizer(), model.ps)
    fitted = reconstruct(fit.u)
    shape = only(fitted.evaluation.shape)
    slope = only(fitted.shooting.parameter.parameters.p₁.parameter.ps)
    trajectory = first(optimization_trajectory(model, fitted, model.st))
    ŷ = [trajectory.u[findfirst(==(ti), trajectory.t)][1] for ti in t]
    @test fit.objective ≈ -sum(logpdf.(Gamma.(shape, ŷ ./ shape), y))
    @test 0.1 < shape < 1.0e4
    @test slope ≈ 2.0 rtol = 0.05
    # Interior optimum: the objective is stationary in every coordinate.
    @test maximum(abs, ForwardDiff.gradient(u -> optimization.f(u, optimization.p), fit.u)) < 1.0e-4
    @test all(lagrangian_hessian_sparsity(model))
end

using Test, CorleoneInverse, OrdinaryDiffEqTsit5, NonlinearSolve
using Optimization, OptimizationOptimJL, LikelihoodProfiler
using TransformVariables: asℝ₊
using Distributions: Chisq, quantile

t = collect(0.1:0.1:2.0)
ode = ODEProblem((u, p, t) -> [p[1] * t + p[2]], [1.0], (0.0, 2.0), [0.5, 0.2]; abstol = 1.0e-11, reltol = 1.0e-11)
measurements = 1 .+ 0.7 .* t .^ 2 ./ 2 .+ 0.3 .* t
data = Experiment(1 => (t, measurements, 0.1))

# Record the resolved arguments without profiling to test backend-independent handling.
struct RecordingMethod end
function CorleoneInverse.profile_backend(::RecordingMethod, problem, x, idxs, lower, upper, threshold; kwargs...)
    endpoints = fill((; left = nothing, right = nothing), length(idxs))
    return endpoints, [], (; problem, x, idxs, lower, upper, threshold, kwargs = NamedTuple(kwargs))
end
record(problem, estimate; kwargs...) = profile_likelihood(problem, estimate, RecordingMethod(); kwargs...).solution
profiler(step) = OptimizationProfiler(;
    optimizer = LBFGS(), stepper = FixedStep(initial_step = step),
    optimizer_opts = (; abstol = 1.0e-10)
)

# Eliminate the nuisance control from the weighted linear design matrix.
function linear_profile_precision(t, noise_scale)
    rate, control = t .^ 2 / 2, t
    return (sum(abs2, rate) - sum(rate .* control)^2 / sum(abs2, control)) / noise_scale^2
end

@testset "Missing control metadata requires explicit targeting" begin
    problem = OptimizationProblem(
        OptimizationFunction((q, p) -> sum(abs2, q) / 2, AutoForwardDiff()), zeros(2);
        lb = fill(-1.0, 2), ub = fill(1.0, 2)
    )
    estimate = ParameterEstimate(
        zeros(2), [1.0 0.0; 0.0 1.0], ones(2), [(-1.0, 1.0), (-1.0, 1.0)],
        0.95, 0.0, 1, zeros(2), nothing
    )
    @test_throws ArgumentError record(problem, estimate)

    all_profile = record(problem, estimate; include_controls = true)
    @test all_profile.idxs == [1, 2]
    @test all_profile.x == estimate.internal_x

    selected_profile = record(problem, estimate; idxs = 2)
    @test selected_profile.idxs == [2]
    @test selected_profile.x == estimate.internal_x
end

@testset "Profiling methods and keywords" begin
    problem = OptimizationProblem(
        OptimizationFunction((q, p) -> sum(abs2, q) / 2, AutoForwardDiff()), zeros(2);
        lb = fill(-1.0, 2), ub = fill(1.0, 2)
    )
    estimate = ParameterEstimate(
        zeros(2), [1.0 0.0; 0.0 1.0], ones(2), [(-1.0, 1.0), (-1.0, 1.0)],
        0.95, 0.0, 1, zeros(2), nothing
    )
    @test_throws "OptimizationProfiler" profile_likelihood(problem, estimate, :unknown; idxs = 1)
    result = profile_likelihood(problem, estimate, RecordingMethod(); idxs = 1, maxiters = 7)
    @inferred profile_likelihood(problem, estimate, RecordingMethod(); idxs = [2, 1], threshold = 1.0)
    @test result isa ProfileLikelihoodResult
    @test result.idxs == [1]
    @test result.level == 0.95
    @test result.threshold ≈ quantile(Chisq(1), 0.95) / 2
    @test result.solution.kwargs == (; maxiters = 7)
    @test record(problem, estimate; idxs = 1, df = 2).threshold ≈ quantile(Chisq(2), 0.95) / 2
    @test record(problem, estimate; idxs = 1, conf_level = 0.9).threshold ≈ quantile(Chisq(1), 0.9) / 2
    @test record(problem, estimate; idxs = 1, threshold = 1.0).threshold == 1.0
    @test_throws ArgumentError record(problem, estimate; idxs = 1, threshold = 0.0)
    for conf_level in (0, 1, 1.5)
        @test_throws ArgumentError record(problem, estimate; idxs = 1, conf_level)
    end
    @test_throws ArgumentError record(problem, estimate; idxs = 1, df = 0)
    @test_throws ArgumentError record(problem, estimate; idxs = Int[])
    @test_throws ArgumentError record(problem, estimate; idxs = [1, 1])
    @test_throws ArgumentError record(problem, estimate; idxs = 1, include_controls = true)
    @test_throws TypeError record(problem, estimate; idxs = true)
    @test_throws TypeError record(problem, estimate; idxs = [true, false])
    @test_throws TypeError record(problem, estimate; idxs = Integer[true, 2])
    @test_throws ArgumentError record(problem, estimate; idxs = Int32[1, 1])
    @test_throws ArgumentError record(problem, estimate; idxs = typemax(UInt64))
end

@testset "Vector bounds follow the order of idxs" begin
    # Optimum [0.7, 0.3]; with threshold 0.0225 each profile crosses at ±0.15.
    problem = OptimizationProblem(
        OptimizationFunction((q, p) -> sum(abs2, q .- [0.7, 0.3]), AutoForwardDiff()), [0.7, 0.3];
        lb = zeros(2), ub = ones(2)
    )
    estimate = ParameterEstimate(
        [0.7, 0.3], [1.0 0.0; 0.0 1.0], ones(2), [(0.0, 1.0), (0.0, 1.0)],
        0.95, 0.0, 1, [0.7, 0.3], nothing
    )
    profile = record(
        problem, estimate; idxs = [2, 1],
        profile_lower = [0.1, 0.2], profile_upper = [0.9, 0.8], threshold = 0.0225
    )
    @test profile.idxs == [2, 1]
    @test profile.lower == [0.1, 0.2]
    @test profile.upper == [0.9, 0.8]
    inherited = record(problem, estimate; idxs = [2, 1])
    @test inherited.lower == [0.0, 0.0]
    @test inherited.upper == [1.0, 1.0]
    scalar = record(problem, estimate; idxs = [2, 1], profile_lower = 0.1, profile_upper = 0.9)
    @test scalar.lower == [0.1, 0.1]
    @test scalar.upper == [0.9, 0.9]
    @test_throws DimensionMismatch record(
        problem, estimate; idxs = 2, profile_lower = [0.1, 0.2], profile_upper = [0.9, 0.8]
    )
    @test_throws ArgumentError record(problem, estimate; idxs = [2, 3])
    @test_throws TypeError record(problem, estimate; idxs = :a)

    result = profile_likelihood(
        problem, estimate, profiler(0.01); idxs = [2, 1],
        profile_lower = [0.1, 0.2], profile_upper = [0.9, 0.8], threshold = 0.0225, maxiters = 200
    )
    @test result.idxs == [2, 1]
    @test length(result.curves) == 2
    # The endpoint type does not depend on whether a crossing was found.
    @test eltype(result.endpoints) == @NamedTuple{left::Union{Nothing, Float64}, right::Union{Nothing, Float64}}
    for curve in result.curves
        @test all(q -> all(problem.lb .<= q .<= problem.ub), curve.parameters)
    end
    second, first = result.endpoints
    @test second.left ≈ 0.15 atol = 1.0e-3
    @test second.right ≈ 0.45 atol = 1.0e-3
    @test first.left ≈ 0.55 atol = 1.0e-3
    # The right crossing at 0.85 lies beyond the requested upper bound of 0.8.
    @test isnothing(first.right)
    @test all(x -> x <= 0.8, result.curves[2].x)

    # Selectors of any integer type give the same profiles as native indices.
    int32_vector = profile_likelihood(
        problem, estimate, profiler(0.01); idxs = Int32[2, 1],
        profile_lower = [0.1, 0.2], profile_upper = [0.9, 0.8], threshold = 0.0225, maxiters = 200
    )
    @test int32_vector.idxs == [2, 1]
    @test int32_vector.idxs isa Vector{Int}
    second, first = int32_vector.endpoints
    @test second.left ≈ 0.15 atol = 1.0e-3
    @test second.right ≈ 0.45 atol = 1.0e-3
    @test first.left ≈ 0.55 atol = 1.0e-3
    @test isnothing(first.right)
    @test all(x -> x <= 0.8, int32_vector.curves[2].x)
    int32_scalar = profile_likelihood(
        problem, estimate, profiler(0.01); idxs = Int32(1),
        profile_lower = 0.2, profile_upper = 0.9, threshold = 0.0225, maxiters = 200
    )
    @test int32_scalar.idxs == [1]
    @test only(int32_scalar.endpoints).left ≈ 0.55 atol = 1.0e-3
    @test only(int32_scalar.endpoints).right ≈ 0.85 atol = 1.0e-3

    # Integer bounds are promoted; endpoints keep the floating optimizer type.
    integer_bounds = profile_likelihood(
        problem, estimate, profiler(0.01); idxs = [2, 1],
        profile_lower = [0, 0], profile_upper = [1, 1], threshold = 0.0225, maxiters = 200
    )
    @test eltype(integer_bounds.endpoints) == eltype(result.endpoints)
    second, first = integer_bounds.endpoints
    @test second.left ≈ 0.15 atol = 1.0e-3
    @test second.right ≈ 0.45 atol = 1.0e-3
    @test first.left ≈ 0.55 atol = 1.0e-3
    @test first.right ≈ 0.85 atol = 1.0e-3

    # A Float32 threshold gives the same crossings as the Float64 threshold.
    float32_threshold = profile_likelihood(
        problem, estimate, profiler(0.01); idxs = [2, 1],
        profile_lower = [0, 0], profile_upper = [1, 1], threshold = 0.0225f0, maxiters = 200
    )
    @test float32_threshold.threshold == Float32(0.0225)
    for (e32, e64) in zip(float32_threshold.endpoints, integer_bounds.endpoints)
        @test e32.left ≈ e64.left atol = 1.0e-6
        @test e32.right ≈ e64.right atol = 1.0e-6
    end
end

@testset "Endpoints keep the precision of the profile" begin
    # Optimum 1e6, where Float32 resolves only steps of 0.0625. The default
    # threshold for a Float32 level gives crossings at 1e6 ± sqrt(threshold).
    optimum = [1.0e6, 0.3]
    problem = OptimizationProblem(
        OptimizationFunction((q, p) -> sum(abs2, q .- optimum), AutoForwardDiff()), optimum;
        lb = [0.99e6, 0.0], ub = [1.01e6, 1.0]
    )
    estimate = ParameterEstimate(
        optimum, [1.0 0.0; 0.0 1.0], ones(2), [(0.99e6, 1.01e6), (0.0, 1.0)],
        0.95, 0.0, 1, optimum, nothing
    )
    result = profile_likelihood(
        problem, estimate, profiler(0.01); idxs = 1, conf_level = 0.9f0,
        profile_lower = 999998.0f0, profile_upper = 1000002.0f0, maxiters = 1000
    )
    @test result.threshold ≈ quantile(Chisq(1), Float64(0.9f0)) / 2
    interval = only(result.endpoints)
    @test interval isa @NamedTuple{left::Union{Nothing, Float64}, right::Union{Nothing, Float64}}
    @test interval.left ≈ 1.0e6 - sqrt(result.threshold) atol = 1.0e-3
    @test interval.right ≈ 1.0e6 + sqrt(result.threshold) atol = 1.0e-3
    @test interval == only(LikelihoodProfiler.endpoints(result.solution))
end

@testset "Quadratic approximation through the wrapper" begin
    # The approximation is symmetric about the optimum; its width is upstream's.
    problem = OptimizationProblem(
        OptimizationFunction((q, p) -> sum(abs2, q .- [0.7, 0.3]), AutoForwardDiff()), [0.7, 0.3];
        lb = zeros(2), ub = ones(2)
    )
    estimate = ParameterEstimate(
        [0.7, 0.3], [1.0 0.0; 0.0 1.0], ones(2), [(0.0, 1.0), (0.0, 1.0)],
        0.95, 0.0, 1, [0.7, 0.3], nothing
    )
    result = profile_likelihood(
        problem, estimate, QuadraticApproxProfiler(); idxs = [2, 1],
        profile_lower = 0.0f0, profile_upper = 1.0f0, threshold = 0.0225
    )
    @test eltype(result.endpoints) == @NamedTuple{left::Union{Nothing, Float64}, right::Union{Nothing, Float64}}
    @test result.endpoints == LikelihoodProfiler.endpoints(result.solution)
    for (endpoint, optimum) in zip(result.endpoints, (0.3, 0.7))
        @test endpoint.left < optimum < endpoint.right
        @test endpoint.right - optimum ≈ optimum - endpoint.left
    end
end

@testset "Documented LikelihoodProfiler methods reach the backend" begin
    extension = Base.get_extension(CorleoneInverse, :CorleoneInverseLikelihoodProfilerExtension)
    for method in (OptimizationProfiler, IntegrationProfiler, CICOProfiler, QuadraticApproxProfiler)
        backend = which(CorleoneInverse.profile_backend, Tuple{method, Vararg{Any, 6}})
        @test parentmodule(backend) === extension
    end
end

@testset "Fitted profile and control selection" begin
    # Both parameters share a grid, but only the second is a control.
    shooting = ShootingLayer(ode, Tsit5(); controls = [2])
    model = CorleoneDynamicOptProblem(shooting, data; reducer = x -> sum(x) / 2)
    problem = OptimizationProblem(model, AutoForwardDiff())
    fit = solve(NonlinearLeastSquaresProblem(model), LevenbergMarquardt())
    estimate = ParameterEstimate(model, fit.u; α = 0.1)
    @test estimate.control_indices == [2]
    @test estimate.internal_x ≈ fit.u
    @test estimate.internal_x !== fit.u
    profile = record(problem, estimate; profile_lower = -1.0, profile_upper = 2.0)
    @test profile.problem === problem
    @test profile.x ≈ fit.u
    @test profile.x !== estimate.internal_x
    @test profile.idxs == [1]
    @test profile.threshold ≈ quantile(Chisq(1), estimate.level) / 2
    all_profile = record(problem, estimate; include_controls = true, profile_lower = -1.0, profile_upper = 2.0)
    @test all_profile.idxs == [1, 2]
    control_profile = record(problem, estimate; idxs = 2, profile_lower = -1.0, profile_upper = 2.0, conf_level = 0.95, threshold = 1.0)
    @test control_profile.idxs == [2]
    @test control_profile.threshold == 1.0

    # Actual nuisance-parameter reoptimization follows the analytical quadratic.
    result = profile_likelihood(
        problem, estimate, profiler(0.05);
        profile_lower = -1.0, profile_upper = 2.0, maxiters = 100
    )
    @test result.level == estimate.level
    curve = only(result.curves)
    precision = linear_profile_precision(t, 0.1)
    for (x, objective) in zip(curve.x, curve.objective)
        @test objective ≈ precision * (x - 0.7)^2 / 2 atol = 1.0e-6
    end
    @test length(curve.x) > 2

    wrong = OptimizationProblem(OptimizationFunction((q, p) -> sum(abs2, q), AutoForwardDiff()), zeros(3))
    @test_throws DimensionMismatch record(wrong, estimate)
    standalone = ParameterEstimate(estimate.x, estimate.covariance, estimate.std_errors, estimate.confidence_intervals, estimate.level, estimate.rss, estimate.dof)
    @test_throws ArgumentError record(problem, standalone)
end

@testset "Transforms retain internal coordinates" begin
    shooting = ShootingLayer(ode, Tsit5(), Tunable(1; transform = asℝ₊) => nothing; controls = [2])
    model = CorleoneDynamicOptProblem(shooting, data; reducer = x -> sum(x) / 2)
    problem = OptimizationProblem(model, AutoForwardDiff())
    q = [log(0.7), 0.3]
    estimate = ParameterEstimate(model, q)
    profile = record(problem, estimate; profile_lower = -2.0, profile_upper = 1.0)
    @test estimate.x ≈ [0.7, 0.3]
    @test profile.x ≈ q
    @test profile.idxs == [1]
    @test profile.problem.f(profile.x, problem.p) < 1.0e-12

    bounded = OptimizationProblem(model, AutoForwardDiff(); lb = [log(0.2), -0.5], ub = [log(1.5), 1.0])
    bounded_profile = record(bounded, estimate; profile_lower = log(0.3), profile_upper = log(1.0))
    @test bounded_profile.lower == [log(0.3)]
    @test bounded_profile.upper == [log(1.0)]
    @test_throws ArgumentError record(bounded, estimate; profile_lower = log(0.1), profile_upper = log(1.0))
end

@testset "Experiment-local and fixed controls" begin
    shooting = ShootingLayer(ode, Tsit5(); controls = [2])
    experiments = Experiments(
        shooting, (
            a = (annotations = (Tunable(2) => nothing,), observations = data),
            b = (annotations = (Constant(2; default = 0.3) => nothing,), observations = data),
        )
    )
    model = CorleoneDynamicOptProblem(shooting, experiments; reducer = x -> sum(x) / 2)
    problem = OptimizationProblem(model, AutoForwardDiff())
    estimate = ParameterEstimate(model, [0.7, 0.3])
    @test estimate.control_indices == [2]
    profile = record(problem, estimate; profile_lower = -1.0, profile_upper = 2.0)
    @test profile.idxs == [1]
    @test length(profile.x) == 2

    all_controls = ShootingLayer(ode, Tsit5(); controls = [1, 2])
    model = CorleoneDynamicOptProblem(all_controls, data)
    problem = OptimizationProblem(model, AutoForwardDiff())
    estimate = ParameterEstimate(model, [0.7, 0.3])
    @test_throws ArgumentError record(problem, estimate; profile_lower = -1.0, profile_upper = 2.0)
    @test record(problem, estimate; include_controls = true, profile_lower = -1.0, profile_upper = 2.0).idxs == [1, 2]
end

@testset "General constraints are rejected" begin
    shooting = ShootingLayer(ode, Tsit5(); controls = [2])
    for (lower, upper) in ((1.65, 1.65), (-Inf, 2.0))
        model = CorleoneDynamicOptProblem(shooting, data, :(u₁(1.0)); lcons = [lower], ucons = [upper], reducer = x -> sum(x) / 2)
        problem = OptimizationProblem(model, AutoForwardDiff())
        estimate = ParameterEstimate(model, [0.7, 0.3])
        @test_throws ArgumentError record(problem, estimate; profile_lower = -1.0, profile_upper = 2.0)
    end
end

@testset "Integer constraints are rejected, including nuisance parameters" begin
    shooting = ShootingLayer(
        remake(ode; p = [1.0, 0.3]), Tsit5(), Tunable(1; integer = true) => nothing;
        controls = [2]
    )
    model = CorleoneDynamicOptProblem(shooting, data; reducer = x -> sum(x) / 2)
    problem = OptimizationProblem(model, AutoForwardDiff(); lb = [0.5, -0.5], ub = [1.5, 1.0])
    estimate = ParameterEstimate(model, [1.0, 0.3])
    @test problem.int == [true, false]
    @test isnothing(problem.f.cons)
    @test_throws ArgumentError record(problem, estimate)
    @test_throws ArgumentError record(problem, estimate; include_controls = true)
    # Profiling the continuous control still leaves an integer nuisance parameter.
    @test_throws ArgumentError record(problem, estimate; idxs = 2)

    continuous = remake(problem; int = falses(length(problem.u0)))
    profile = record(continuous, estimate)
    @test profile.problem === continuous
    @test profile.idxs == [1]
end

@testset "Profile ranges respect optimization bounds" begin
    noise_scale = 0.025
    observations = Experiment(1 => (t, measurements, noise_scale))
    shooting = ShootingLayer(remake(ode; p = [0.7, 0.3]), Tsit5(); controls = [2])
    model = CorleoneDynamicOptProblem(shooting, observations; reducer = x -> sum(x) / 2)
    problem = OptimizationProblem(model, AutoForwardDiff(); lb = [0.6, -0.5], ub = [0.75, 1.0])
    estimate = ParameterEstimate(model, [0.7, 0.3])
    @test_throws ArgumentError record(problem, estimate; profile_lower = 0.4, profile_upper = 1.0)
    @test_throws ArgumentError record(problem, estimate; profile_lower = 0.4, profile_upper = 0.75)
    @test_throws ArgumentError record(problem, estimate; profile_lower = 0.6, profile_upper = 1.0)
    @test_throws ArgumentError record(problem, estimate; idxs = 2, profile_lower = -1.0, profile_upper = 1.0)
    @test_throws ArgumentError record(
        problem, estimate; include_controls = true,
        profile_lower = [0.4, -0.5], profile_upper = [1.0, 1.0]
    )

    cutoff = quantile(Chisq(1), estimate.level)
    profile = record(problem, estimate)
    @test profile.lower == [0.6]
    @test profile.upper == [0.75]
    # The final right step lands on the box edge after crossing the cutoff.
    result = profile_likelihood(problem, estimate, profiler(0.02); maxiters = 100)
    @test result.threshold ≈ cutoff / 2
    curve = only(result.curves)
    @test all(x -> 0.6 <= x <= 0.75, curve.x)
    @test all(q -> all(problem.lb .<= q .<= problem.ub), curve.parameters)
    @test curve.x[end] == 0.75
    @test curve.x[end - 1] ≈ 0.74
    @test curve.objective[end - 1] < cutoff / 2 < curve.objective[end]
    @test LikelihoodProfiler.retcodes(only(result.solution.profiles)).right == :Identifiable
    interval = only(result.endpoints)
    @test !isnothing(interval.left) && !isnothing(interval.right)
    if !isnothing(interval.left) && !isnothing(interval.right)
        @test 0.6 <= interval.left < estimate.x[1] < interval.right <= 0.75
        halfwidth = sqrt(cutoff / linear_profile_precision(t, noise_scale))
        # The left bracket is 0.02 wide; the clamped right bracket is 0.01.
        @test interval.left ≈ 0.7 - halfwidth atol = 1.0e-3
        @test interval.right ≈ 0.7 + halfwidth atol = 5.0e-4
        # Independently interpolate the analytical likelihood on the last bracket.
        precision = linear_profile_precision(t, noise_scale)
        for (lo, hi, endpoint) in ((0.64, 0.66, interval.left), (0.74, 0.75, interval.right))
            f_lo, f_hi = precision .* (lo - 0.7, hi - 0.7) .^ 2 ./ 2
            interpolated = lo + (hi - lo) * (cutoff / 2 - f_lo) / (f_hi - f_lo)
            @test endpoint ≈ interpolated atol = 1.0e-6
        end
    end

    unbounded = OptimizationProblem(problem.f, problem.u0, problem.p)
    wide_profile = record(unbounded, estimate; profile_lower = 0.4, profile_upper = 1.0)
    @test wide_profile.lower == [0.4]
    @test wide_profile.upper == [1.0]
    # Infinite optimization bounds require explicit profile bounds, named by side.
    @test_throws ArgumentError record(unbounded, estimate)
    @test_throws "finite profile_upper" record(unbounded, estimate; profile_lower = 0.4)
    @test_throws "finite profile_lower" record(unbounded, estimate; profile_upper = 1.0)
end

@testset "Piecewise controls and finite optimization bounds" begin
    shooting = ShootingLayer(
        ode, Tsit5(),
        Tunable(1; lowerbound = 0.0, upperbound = 2.0) => nothing,
        Tunable(2; default = [0.2, 0.4]) => [1.0]; controls = [2]
    )
    model = CorleoneDynamicOptProblem(shooting, data; reducer = x -> sum(x) / 2)
    problem = OptimizationProblem(model, AutoForwardDiff())
    estimate = ParameterEstimate(model, [0.7, 0.3, 0.3])
    @test estimate.control_indices == [2, 3]
    profile = record(problem, estimate)
    @test profile.idxs == [1]
    @test profile.lower == [0.0]
    @test profile.upper == [2.0]
    @test profile.problem.lb === problem.lb
    @test profile.problem.ub === problem.ub
end

@testset "No controls and experiment-owned control metadata" begin
    shooting = ShootingLayer(ode, Tsit5())
    model = CorleoneDynamicOptProblem(shooting, data)
    estimate = ParameterEstimate(model, [0.7, 0.3])
    @test isempty(estimate.control_indices)
    profile = record(
        OptimizationProblem(model, AutoForwardDiff()), estimate;
        profile_lower = -1.0, profile_upper = 2.0
    )
    @test profile.idxs == [1, 2]

    experiments = Experiments(
        ode; controls = [1], experiments = (
            a = (annotations = (Tunable(1) => nothing,), observations = data),
            b = (annotations = (Tunable(1) => nothing,), observations = data),
        )
    )
    model = CorleoneDynamicOptProblem(shooting, experiments)
    estimate = ParameterEstimate(model, [0.3, 0.7, 0.7])
    @test estimate.control_indices == [2, 3]
    profile = record(
        OptimizationProblem(model, AutoForwardDiff()), estimate;
        profile_lower = -1.0, profile_upper = 2.0
    )
    @test profile.idxs == [1]
end

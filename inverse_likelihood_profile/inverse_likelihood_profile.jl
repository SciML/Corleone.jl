using CorleoneInverse, OrdinaryDiffEqTsit5, Optimization, OptimizationOptimJL
using LikelihoodProfiler, CairoMakie
using Distributions: Chisq, quantile #hide
using TransformVariables: asℝ₊
using SciMLBase: successful_retcode #hide

t = collect(0.1:0.1:2.0)
σ = 0.05
observed = 1 .+ 0.7 .* t .^ 2 ./ 2 .+ 0.3 .* t .+ 0.01 .* cos.(1:length(t))
experiment = Experiment(1 => (t, observed, σ))
ode = ODEProblem(
    (u, p, t) -> [p[1] * t + p[2]], [1.0], (0.0, 2.0), [0.5, 0.2];
    abstol = 1.0e-10, reltol = 1.0e-10
)
shooting = ShootingLayer(
    ode, Tsit5(), Tunable(1; transform = asℝ₊) => nothing; controls = [2]
);

model = CorleoneDynamicOptProblem(shooting, experiment; reducer = x -> sum(x) / 2)
problem = OptimizationProblem(
    model, Optimization.AutoForwardDiff();
    lb = [log(0.2), -0.5], ub = [log(1.5), 1.0]
)
fit = solve(problem, LBFGS(); abstol = 1.0e-10)
@assert successful_retcode(fit) #hide
estimate = ParameterEstimate(model, fit.u)
@assert maximum(abs.(estimate.x .- [0.7, 0.3])) < 0.05 #hide
show(stdout, MIME"text/plain"(), estimate)
println()

method = OptimizationProfiler(;
    optimizer = LBFGS(), stepper = FixedStep(initial_step = 0.025),
    optimizer_opts = (; abstol = 1.0e-10)
)
result = profile_likelihood(
    problem, estimate, method;
    profile_lower = log(0.2), profile_upper = log(1.5), maxiters = 200
)
@assert result.idxs == [1] #hide
@assert result.threshold ≈ quantile(Chisq(1), estimate.level) / 2 #hide
log_interval = only(result.endpoints)
@assert !isnothing(log_interval.left) && !isnothing(log_interval.right) #hide
interval = map(exp, log_interval)
@assert interval.left < estimate.x[1] < interval.right #hide
println("Profile interval for a: ", interval)

with_controls = profile_likelihood(
    problem, estimate, method; include_controls = true,
    profile_lower = [log(0.2), -0.5], profile_upper = [log(1.5), 1.0], maxiters = 200
)
@assert with_controls.idxs == [1, 2] #hide
control_interval = with_controls.endpoints[2]
println("Profile interval for b: ", (left = control_interval.left, right = control_interval.right))

curve = only(result.curves)
@assert length(curve.x) > 2 #hide
figure = Figure(; size = (900, 360))
data_axis = CairoMakie.Axis(figure[1, 1]; xlabel = "Time", ylabel = "Observed state")
scatter!(data_axis, t, observed; label = "Observations")
prediction = 1 .+ estimate.x[1] .* t .^ 2 ./ 2 .+ estimate.x[2] .* t
lines!(data_axis, t, prediction; label = "Fitted trajectory")
axislegend(data_axis; position = :lt)
profile_axis = CairoMakie.Axis(
    figure[1, 2]; xlabel = "Rate a", ylabel = "2 Δ negative log-likelihood"
)
lines!(profile_axis, exp.(curve.x), 2 .* (curve.objective .- minimum(curve.objective)); label = "Profile")
hlines!(profile_axis, [2 * result.threshold]; color = :red, label = "95% cutoff")
vlines!(profile_axis, collect(estimate.confidence_intervals[1]); linestyle = :dash, color = :gray, label = "Asymptotic interval")
axislegend(profile_axis; position = :ct)
figure

        using Pkg
        Pkg.status()

        using InteractiveUtils
        InteractiveUtils.versioninfo()

        using Pkg
        Pkg.status(; mode = PKGMODE_MANIFEST)

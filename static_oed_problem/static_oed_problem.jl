using CorleoneOED, LuxCore, Random, LinearAlgebra
using Optimization, OptimizationMOI, Ipopt, ComponentArrays, CairoMakie

michaelis_menten(x, p) = p[1] * x[1] / (p[2] + x[1])
problem = StaticProblem(
    michaelis_menten, [1.0], [2.0, 1.5];
    xnames = [:s], pnames = [:Vmax, :Km], bounds = Dict(:s => (0.0, 10.0)),
)

layer = StaticOEDLayer(problem, 6)
ps, st = LuxCore.setup(Xoshiro(1), layer)
F, _ = fisher_information(layer, nothing, ps, st)

optimization_problem = OptimizationProblem(layer, FisherDCriterion(); M = [2.0], ps, st)
solution = solve(
    optimization_problem, Ipopt.Optimizer(); tol = 1.0e-9,
    hessian_approximation = "limited-memory", max_iter = 500, print_level = 0,
)
optimum = ComponentArray(solution.u, getaxes(ComponentArray(ps)))
design = [(s = optimum.design[1, i], w = optimum.weights[i]) for i in 1:6 if optimum.weights[i] > 0.05]
design

s_max, K_m = 10.0, 1.5
theory = sort([s_max, K_m * s_max / (2K_m + s_max)])
found = sort([d.s for d in design])
(found = round.(found; digits = 3), theory = round.(theory; digits = 3))

s = range(0.0, 10.0; length = 200)
sensitivities = [(s / (K_m + s), -2.0 * s / (K_m + s)^2) for s in s]
fig = Figure(size = (720, 320))
ax = CairoMakie.Axis(fig[1, 1]; xlabel = "substrate concentration s", ylabel = "∂y/∂p")
lines!(ax, s, first.(sensitivities); label = "∂y/∂Vmax")
lines!(ax, s, last.(sensitivities); label = "∂y/∂Km")
vlines!(ax, [d.s for d in design]; color = :gray, linestyle = :dash)
axislegend(ax; position = :rb)
fig

replicated = StaticOEDLayer(problem, 6; max_replicates = 3)
replicated_problem = OptimizationProblem(
    replicated, FisherDCriterion(); M = [6.0], integer_weights = true,
);

function multivariate(x, p)
    return [p[1] * exp(-p[2] * sum(abs2, x)), p[3] * sum(x)]
end
multivariate_problem = StaticProblem(
    multivariate, zeros(3), [1.0, 0.5, 2.0];
    bounds = Dict(:x₁ => (0.0, 1.0), :x₂ => (0.0, 1.0), :x₃ => (0.0, 1.0)),
)
multivariate_layer = StaticOEDLayer(multivariate_problem, 8)
size(LuxCore.initialparameters(Xoshiro(1), multivariate_layer).design)

        using Pkg
        Pkg.status()

        using InteractiveUtils
        InteractiveUtils.versioninfo()

        using Pkg
        Pkg.status(; mode = PKGMODE_MANIFEST)

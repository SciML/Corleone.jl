# ---
# title: Designing experiments for a static model
# description: Optimal inputs and replicates for a Michaelis–Menten model without dynamics.
# id: static_oed
# julia: "1.10"
# notebook: false
# generate_cover: false
# ---

# Not every model is a differential equation. Enzymatic kinetics, dose–response curves,
# and calibration models map an experimental input to a prediction directly:
# ``y = f(x, p)``. This tutorial designs experiments for the Michaelis–Menten
# model
# ```math
# y = \frac{V_{\max}\, s}{K_m + s},
# ```
# where the substrate concentration ``s`` is the design input, and we want to
# estimate ``V_{\max}`` and ``K_m`` as precisely as possible.
#
# !!! info "Prerequisites"
#     The [measurement and information conventions](@ref oed_formulation).

using CorleoneOED, LuxCore, Random, LinearAlgebra
using Optimization, OptimizationMOI, Ipopt, ComponentArrays, CairoMakie

# ## The static model
#
# A [`StaticProblem`](@ref CorleoneOED.StaticProblem) plays the role the `ODEProblem` plays for dynamic
# designs: it holds the model `f(x, p)`, a nominal input and parameter vector, names,
# and input bounds. The input `x` is always a vector, so multidimensional designs
# (temperature, pH, dose, …) need no special treatment.
michaelis_menten(x, p) = p[1] * x[1] / (p[2] + x[1])
problem = StaticProblem(
    michaelis_menten, [1.0], [2.0, 1.5];
    xnames = [:s], pnames = [:Vmax, :Km], bounds = Dict(:s => (0.0, 10.0)),
)

# ## The design layer
#
# A [`StaticOEDLayer`](@ref CorleoneOED.StaticOEDLayer) considers `npoints` candidate experiments, each with
# its own input and a sampling weight in `[0, 1]`. The information matrix is
# ``F = \sum_i w_i J_i^\top J_i`` with the output Jacobians ``J_i`` at the nominal
# parameters; there is no solve, only one forward-mode Jacobian per candidate.
layer = StaticOEDLayer(problem, 6)
ps, st = LuxCore.setup(Xoshiro(1), layer)
F, _ = fisher_information(layer, nothing, ps, st)

# ## Optimizing inputs and weights
#
# The budget `M` limits the summed weights: with `M = [2]` we ask for the best
# two-experiment design. The inputs and the weights are optimized jointly.
optimization_problem = OptimizationProblem(layer, FisherDCriterion(); M = [2.0], ps, st)
solution = solve(
    optimization_problem, Ipopt.Optimizer(); tol = 1.0e-9,
    hessian_approximation = "limited-memory", max_iter = 500, print_level = 0,
)
optimum = ComponentArray(solution.u, getaxes(ComponentArray(ps)))
design = [(s = optimum.design[1, i], w = optimum.weights[i]) for i in 1:6 if optimum.weights[i] > 0.05]
design

# The D-optimal design for this model is known: one experiment at the largest
# admissible concentration and one at ``K_m s_{\max} / (2K_m + s_{\max})``, equally
# weighted. The optimizer recovers both points; the remaining candidates receive
# zero weight.
s_max, K_m = 10.0, 1.5
theory = sort([s_max, K_m * s_max / (2K_m + s_max)])
found = sort([d.s for d in design])
(found = round.(found; digits = 3), theory = round.(theory; digits = 3))

# ## What the design looks like
#
# The information is carried by the sensitivity of the output to each parameter.
# The selected inputs sit where the two sensitivity curves are most different.
s = range(0.0, 10.0; length = 200)
sensitivities = [(s / (K_m + s), -2.0 * s / (K_m + s)^2) for s in s]
fig = Figure(size = (720, 320))
ax = CairoMakie.Axis(fig[1, 1]; xlabel = "substrate concentration s", ylabel = "∂y/∂p")
lines!(ax, s, first.(sensitivities); label = "∂y/∂Vmax")
lines!(ax, s, last.(sensitivities); label = "∂y/∂Km")
vlines!(ax, [d.s for d in design]; color = :gray, linestyle = :dash)
axislegend(ax; position = :rb)
fig

# ## Exact designs and replicates
#
# Weights are relaxed yes/no decisions for their candidate. Pass
# `integer_weights = true` to the solver for an exact design, and set
# `max_replicates = r` on the layer to allow up to `r` repeated experiments at one
# input; the budget then counts replicates.
replicated = StaticOEDLayer(problem, 6; max_replicates = 3)
replicated_problem = OptimizationProblem(
    replicated, FisherDCriterion(); M = [6.0], integer_weights = true,
);

# ## Array-valued inputs and several outputs
#
# Inputs and outputs may be vectors. The model below has a three-dimensional input
# and two outputs; the design variables are then a `3 × npoints` matrix.
function multivariate(x, p)
    return [p[1] * exp(-p[2] * sum(abs2, x)), p[3] * sum(x)]
end
multivariate_problem = StaticProblem(
    multivariate, zeros(3), [1.0, 0.5, 2.0];
    bounds = Dict(:x₁ => (0.0, 1.0), :x₂ => (0.0, 1.0), :x₃ => (0.0, 1.0)),
)
multivariate_layer = StaticOEDLayer(multivariate_problem, 8)
size(LuxCore.initialparameters(Xoshiro(1), multivariate_layer).design)

# ## Gradients
#
# The design objective is differentiable by [ForwardDiff](https://juliadiff.org/ForwardDiff.jl/stable/) and [Zygote](https://fluxml.ai/Zygote.jl/stable/). Zygote
# differentiates through the Jacobian computation by a dedicated reverse rule
# (one extra forward sweep over the input per candidate), so both backends agree.

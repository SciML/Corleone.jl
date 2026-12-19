using Corleone

using LuxCore
using Random
using OrdinaryDiffEqRosenbrock
using OrdinaryDiffEqBDF
using SymbolicIndexingInterface
using Optimization
using OptimizationMOI
using Ipopt
using ComponentArrays
using ForwardDiff
using LinearAlgebra
using CairoMakie
using Corleone: SciMLBase
Makie.inline!()

function lotka_dae(du, u, p, t)
    x, y, z, w, cost = u
    v, c₁, c₂ = p
    du[1] = x * z
    du[2] = y * w
    du[3] = z - (1.0 - y - c₁ * v)
    du[4] = w - (-1.0 + x - c₂ * v)
    du[5] = (x - 1.0)^2 + (y - 1.0)^2
    return nothing
end

tspan = (0.0, 12.0)
u0 = [0.5, 0.7, 0.3, -0.5, 0.0]
p0 = [0.0, 0.4, 0.2]

prob = ODEProblem(
    ODEFunction(lotka_dae; mass_matrix = diagm([1.0, 1.0, 0.0, 0.0, 1.0])),
    u0, tspan, p0; abstol = 1.0e-9, reltol = 1.0e-9,
    initializealg = SciMLBase.NoInit()
);

cgrid = collect(0.1:0.1:11.9)
control = Tunable(
    1; kind = Val(:parameter), default = 0.0,
    lowerbound = 0.0, upperbound = 1.0
) => cgrid
catch_coefficients = Constant([2, 3]; kind = Val(:parameter)) => nothing
algebraic_initial_conditions = (
    Tunable(i; kind = Val(:variable)) => nothing for i in 3:4
)
layer = ShootingLayer(
    prob, Rodas5P(), control, catch_coefficients, algebraic_initial_conditions...;
    controls = [1], quadratures = [5]
);

dae_initialization = (
    :(u₃(0.0) - (1.0 - u₂(0.0) - p₂(0.0) * p₁(0.0))),
    :(u₄(0.0) - (-1.0 + u₁(0.0) - p₃(0.0) * p₁(0.0))),
)

dynprob = CorleoneDynamicOptProblem(
    layer, :(u₅(12.0)), dae_initialization...;
    lcons = [0.0, 0.0], ucons = [0.0, 0.0]
)
opt = OptimizationProblem(dynprob, AutoForwardDiff(); function_kwargs = (;))
uopt = solve(
    opt, Ipopt.Optimizer();
    tol = 1.0e-8, hessian_approximation = "limited-memory",
    max_iter = 1000, print_level = 0
);
@assert successful_retcode(uopt) #hide

_, reconstruct = pack(default_vectorizer(), dynprob.ps)
optimized_parameters = reconstruct(uopt.u)
optsol, _ = layer(nothing, optimized_parameters, opt.p)
trajectoryplot(optsol)

(;
    retcode = uopt.retcode,
    objective = uopt.objective,
    initialization_residual = maximum(
        abs, optimization_constraints(
            dynprob, optimized_parameters, opt.p
        )
    ),
)

function lotka_dae_residual(res, du, u, p, t)
    x, y, z, w, cost = u
    v, c₁, c₂ = p
    res[1] = du[1] - x * z
    res[2] = du[2] - y * w
    res[3] = z - (1.0 - y - c₁ * v)
    res[4] = w - (-1.0 + x - c₂ * v)
    res[5] = du[5] - ((x - 1.0)^2 + (y - 1.0)^2)
    return nothing
end

du0 = [u0[1] * u0[3], u0[2] * u0[4], 0.0, 0.0, (u0[1] - 1.0)^2 + (u0[2] - 1.0)^2]
dae_prob = DAEProblem(
    lotka_dae_residual, du0, u0, tspan, p0;
    differential_vars = [true, true, false, false, true],
    abstol = 1.0e-9, reltol = 1.0e-9, initializealg = SciMLBase.NoInit()
);
dae_layer = ShootingLayer(
    dae_prob, DFBDF(), control, catch_coefficients, algebraic_initial_conditions...;
    controls = [1], quadratures = [5]
);

_, dae_state = LuxCore.setup(Random.default_rng(), dae_layer)
function terminal_cost(layer, state, q)
    trajectory, _ = layer(nothing, reconstruct(q), state)
    return last(trajectory.u)[5]
end
q_opt = uopt.u
dae_cost = terminal_cost(dae_layer, dae_state, q_opt)
gradient_mass_matrix = ForwardDiff.gradient(q -> terminal_cost(layer, opt.p, q), q_opt)
gradient_dae = ForwardDiff.gradient(q -> terminal_cost(dae_layer, dae_state, q), q_opt)
(;
    dae_cost,
    cost_difference = abs(dae_cost - uopt.objective),
    gradient_difference = maximum(abs, gradient_dae - gradient_mass_matrix),
)

        using Pkg
        Pkg.status()

        using InteractiveUtils
        InteractiveUtils.versioninfo()

        using Pkg
        Pkg.status(; mode = PKGMODE_MANIFEST)

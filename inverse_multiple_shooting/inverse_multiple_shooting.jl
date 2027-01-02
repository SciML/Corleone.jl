using Corleone: SciMLBase #hide
using CorleoneInverse, LuxCore, ComponentArrays, OrdinaryDiffEqTsit5, NonlinearSolve
using Optimization, OptimizationMOI, Ipopt, StableRNGs, CairoMakie, LinearAlgebra
include(joinpath(pkgdir(CorleoneInverse), "examples", "lotka_oed_control", "design.jl"))

rng = StableRNG(7)
design = fishing_design(rng)
data = fishing_observations(design, design.controls, rng)

parameters = (
    Tunable(2:3; default = [1.3, 0.8], lowerbound = 0.1, upperbound = 3.0) => nothing,
    Constant(1; default = design.controls) => design.switches,
    catch_coefficients,
)
single = ShootingLayer(design.problem, Tsit5(), parameters...; controls = [1])
ps_1, st_1 = LuxCore.setup(rng, single)
single_model = CorleoneDynamicOptProblem(single, data; ps = ps_1, st = st_1)
fit_1 = solve(NonlinearLeastSquaresProblem(single_model), LevenbergMarquardt())
@assert SciMLBase.successful_retcode(fit_1) #hide
_, reconstruct_1 = pack(default_vectorizer(), ps_1)
initial_trajectory, _ = single(
    data, reconstruct_1(fit_1.u), experiment_state(single, data, st_1)
)
node = initial_trajectory.u[findfirst(==(6.0), initial_trajectory.t)]
(; single_shooting_rates = ParameterEstimate(single_model, fit_1.u).x, node)

multiple = ShootingLayer(
    design.problem, Tsit5(), parameters...,
    Tunable(
        1:2; kind = Val(:variable), default = node, lowerbound = 0.0, upperbound = 10.0
    ) => [6.0];
    controls = [1]
)
ps, st = LuxCore.setup(rng, multiple)
model = CorleoneDynamicOptProblem(multiple, data; ps, st)
opt = OptimizationProblem(model, Optimization.AutoForwardDiff())
@assert length(opt.lcons) == 2 #hide
fit = solve(
    opt, Ipopt.Optimizer(); print_level = 0, tol = 1.0e-9,
    hessian_approximation = "limited-memory", max_iter = 500
)
@assert SciMLBase.successful_retcode(fit) #hide
estimate = ParameterEstimate(model, fit.u)

_, reconstruct = pack(default_vectorizer(), ps)
trajectory, _ = multiple(data, reconstruct(fit.u), experiment_state(multiple, data, st))
gap = shooting_constraints(trajectory)
@assert norm(gap) < 1.0e-6 #hide
gap

figure = Figure()
axis = CairoMakie.Axis(figure[1, 1]; xlabel = "Time", ylabel = "Population")
for (i, observation) in enumerate(data.observations)
    lines!(axis, trajectory.t, getindex.(trajectory.u, i); label = "Fitted species $i")
    scatter!(axis, observation.t, observation.y; label = "Observed species $i")
end
vlines!(axis, [6.0]; color = :gray, linestyle = :dash, label = "Shooting node")
axislegend(axis)
figure

        using Pkg
        Pkg.status()

        using InteractiveUtils
        InteractiveUtils.versioninfo()

        using Pkg
        Pkg.status(; mode = PKGMODE_MANIFEST)

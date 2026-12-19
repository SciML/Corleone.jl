using Corleone

using LuxCore
using Random
using OrdinaryDiffEqBDF
using OrdinaryDiffEqRosenbrock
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

const cp = (1.0, 1.5, 2.0)         # heat capacities of A, B, C
const ΔH = (60.0, 40.0)            # heat released per mole of the two reactions
const T_ref = 350.0
const E = (4000.0, 8000.0)         # activation energies divided by the gas constant
const k_ref = (1.0, 0.5)           # rate coefficients at the reference temperature
const T₀ = 330.0
const t_final = 4.0
const Q_max = 150.0

rate(i, T) = k_ref[i] * exp(E[i] * (1 / T_ref - 1 / T))

function reactor_residual(res, du, u, p, t)
    nA, nB, nC, T, r₁, r₂ = u
    Q = p[1]
    res[1] = du[1] + r₁
    res[2] = du[2] - r₁ + r₂
    res[3] = du[3] - r₂
    res[4] = (cp[1] * nA + cp[2] * nB + cp[3] * nC) * du[4] +
        T * (cp[1] * du[1] + cp[2] * du[2] + cp[3] * du[3]) -
        (Q + ΔH[1] * r₁ + ΔH[2] * r₂)
    res[5] = r₁ - rate(1, T) * nA
    res[6] = r₂ - rate(2, T) * nB
    return nothing
end

r₁₀ = rate(1, T₀)
u0 = [1.0, 0.0, 0.0, T₀, r₁₀, 0.0]
dn₀ = [-r₁₀, r₁₀, 0.0]
du0 = [dn₀; (ΔH[1] * r₁₀ - T₀ * (cp[1] * dn₀[1] + cp[2] * dn₀[2])) / cp[1]; 0.0; 0.0]
tspan = (0.0, t_final)

prob = DAEProblem(
    reactor_residual, du0, u0, tspan, [0.0];
    differential_vars = [true, true, true, true, false, false],
    abstol = 1.0e-8, reltol = 1.0e-8, initializealg = SciMLBase.NoInit()
);

control_grid = collect(range(0.0, t_final; length = 41))[2:(end - 1)]
control = Tunable(
    1; kind = Val(:parameter), default = 0.0,
    lowerbound = -Q_max, upperbound = Q_max
) => control_grid
layer = ShootingLayer(prob, DFBDF(), control; controls = [1]);

dynprob = CorleoneDynamicOptProblem(layer, :(-u₂(4.0)))
opt = OptimizationProblem(dynprob, AutoForwardDiff(); function_kwargs = (;))
uopt = solve(
    opt, Ipopt.Optimizer();
    tol = 1.0e-6, hessian_approximation = "limited-memory",
    max_iter = 500, print_level = 0
);
@assert successful_retcode(uopt) #hide

_, reconstruct = pack(default_vectorizer(), dynprob.ps)
optimized_parameters = reconstruct(uopt.u)
plot_layer = ShootingLayer(
    remake(prob; saveat = 0.02), DFBDF(), control; controls = [1]
)
_, plot_state = LuxCore.setup(Random.default_rng(), plot_layer)
optsol, _ = plot_layer(nothing, optimized_parameters, plot_state)
times = optsol.t
states = reduce(hcat, optsol.u)

figure = Figure(size = (800, 700))
power_axis = Makie.Axis(figure[1, 1]; ylabel = "heating power Q")
stairs!(
    power_axis, [0.0; control_grid; t_final], [uopt.u; uopt.u[end]];
    step = :post, color = :black
)
hlines!(power_axis, [-Q_max, Q_max]; color = :gray, linestyle = :dash)
temperature_axis = Makie.Axis(figure[2, 1]; ylabel = "temperature T")
lines!(temperature_axis, times, states[4, :]; color = :firebrick)
amount_axis = Makie.Axis(figure[3, 1]; xlabel = "time", ylabel = "amount")
for (index, name) in enumerate(("A", "B", "C"))
    lines!(amount_axis, times, states[index, :]; label = name)
end
axislegend(amount_axis; position = :rc)
linkxaxes!(power_axis, temperature_axis, amount_axis)
figure

(; retcode = uopt.retcode, product = -uopt.objective)

function reactor_mass_matrix(du, u, p, t)
    nA, nB, nC, U, r₁, r₂, T = u
    du[1] = -r₁
    du[2] = r₁ - r₂
    du[3] = r₂
    du[4] = p[1] + ΔH[1] * r₁ + ΔH[2] * r₂
    du[5] = r₁ - rate(1, T) * nA
    du[6] = r₂ - rate(2, T) * nB
    du[7] = T - U / (cp[1] * nA + cp[2] * nB + cp[3] * nC)
    return nothing
end

function mass_matrix_layer(tolerance)
    problem = ODEProblem(
        ODEFunction(reactor_mass_matrix; mass_matrix = Diagonal([1.0, 1, 1, 1, 0, 0, 0])),
        [u0[1:3]; cp[1] * T₀; u0[5:6]; T₀], tspan, [0.0];
        abstol = tolerance, reltol = tolerance, initializealg = SciMLBase.NoInit()
    )
    return ShootingLayer(problem, Rodas5P(), control; controls = [1])
end

function final_product(layer, controls)
    parameters, state = LuxCore.setup(Random.default_rng(), layer)
    _, rebuild = pack(default_vectorizer(), parameters)
    trajectory, _ = layer(nothing, rebuild(controls), state)
    return last(trajectory.u)[2]
end

reference = final_product(mass_matrix_layer(1.0e-12), uopt.u)
product_dae = final_product(layer, uopt.u)
(; product_dae, product_mass_matrix = reference, difference = abs(product_dae - reference))

for (name, algorithm) in (
            "DFBDF" => DFBDF(), "DABDF2" => DABDF2(), "DImplicitEuler" => DImplicitEuler(),
        ), tolerance in (1.0e-6, 1.0e-8, 1.0e-10)
    problem = remake(prob; abstol = tolerance, reltol = tolerance)
    candidate = ShootingLayer(problem, algorithm, control; controls = [1])
    error = abs(final_product(candidate, uopt.u) - reference)
    println(rpad(name, 16), "tolerance ", tolerance, "   error ", error)
end

        using Pkg
        Pkg.status()

        using InteractiveUtils
        InteractiveUtils.versioninfo()

        using Pkg
        Pkg.status(; mode = PKGMODE_MANIFEST)

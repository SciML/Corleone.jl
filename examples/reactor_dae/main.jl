# ---
# title: Batch reactor as an implicit DAE
# description: Optimize the heating of a batch reactor whose energy balance needs the implicit residual form of a DAE
# id: reactor_dae
# julia: "1.10"
# notebook: false
# generate_cover: false
# ---

# A batch reactor converts a reactant `A` into the product `B`, which decays further
# into `C`. The heating power is the control. It trades a fast first reaction against
# losing `B` to the second one. This example shows how to shoot a true index-1
# `DAEProblem` in implicit residual form `F(du, u, p, t) = 0`, and why that form is
# the natural one here.

# ## [Setup](@id reactor_dae_setup)

# Corleone defines the shooting layer and the optimization model. The other packages
# provide layer initialization (`LuxCore`, `Random`), the BDF DAE solver
# (`OrdinaryDiffEqBDF`), a reference solver (`OrdinaryDiffEqRosenbrock`),
# optimization (`Optimization`, `OptimizationMOI`, `Ipopt`, `ComponentArrays`),
# derivatives (`ForwardDiff`) and plots (`CairoMakie`).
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

# ## The model

# The reactor holds the amounts `nA`, `nB`, `nC` and has the temperature `T`. The
# reaction rates `r₁ = k₁(T) nA` and `r₂ = k₂(T) nB` are algebraic states with
# Arrhenius coefficients `kᵢ(T) = kᵢ,ref exp(Eᵢ (1/T_ref - 1/T))`.
#
# ```math
# \begin{aligned}
# \dot n_A &= -r_1, \qquad \dot n_B = r_1 - r_2, \qquad \dot n_C = r_2, \\
# \frac{d}{dt}\Big[\big(\textstyle\sum_i c_{p,i} n_i\big)\, T\Big]
#   &= Q + \Delta H_1 r_1 + \Delta H_2 r_2, \\
# 0 &= r_1 - k_1(T)\, n_A, \qquad 0 = r_2 - k_2(T)\, n_B .
# \end{aligned}
# ```
#
# The control `Q` is the heating power, bounded by `±150`. We maximize the amount of
# `B` at the final time `t = 4`.
#
# The energy balance differentiates the product of the heat capacity of the mixture
# and the temperature. Its coefficient on `Ṫ` is `Σ cpᵢ nᵢ`, which depends on the
# state, so the equations cannot be written as `M u̇ = f(u, p, t)` with a constant mass
# matrix. The residual form states them directly. (Taking the energy `U = (Σ cpᵢ nᵢ) T`
# as the state and `T` as an additional algebraic variable does give a constant mass
# matrix, at the price of an extra variable. We use this form below as a reference.)

const cp = (1.0, 1.5, 2.0)         # heat capacities of A, B, C
const ΔH = (60.0, 40.0)            # heat released per mole of the two reactions
const T_ref = 350.0
const E = (4000.0, 8000.0)         # activation energies divided by the gas constant
const k_ref = (1.0, 0.5)           # rate coefficients at the reference temperature
const T₀ = 330.0
const t_final = 4.0
const Q_max = 150.0

rate(i, T) = k_ref[i] * exp(E[i] * (1 / T_ref - 1 / T))

# The state is `u = [nA, nB, nC, T, r₁, r₂]` and the parameter is `p = [Q]`. The
# fourth residual is the energy balance, expanded by the product rule.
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

# The reactor starts with pure `A` at `T₀`. The initial state is fixed, so the
# algebraic rates at `t = 0` are known and the DAE is consistent from the start:
# there is nothing to lift here, unlike in the [Lotka–Volterra DAE](@ref lotka_dae_setup),
# where the consistent algebraic values depend on a control. `du0` is the derivative
# that solves the residual at `u0` for `Q = 0`. For other heating powers it is stale,
# which does not matter: with `NoInit()` the BDF solver does not use `du0`.
r₁₀ = rate(1, T₀)
u0 = [1.0, 0.0, 0.0, T₀, r₁₀, 0.0]
dn₀ = [-r₁₀, r₁₀, 0.0]
du0 = [dn₀; (ΔH[1] * r₁₀ - T₀ * (cp[1] * dn₀[1] + cp[2] * dn₀[2])) / cp[1]; 0.0; 0.0]
tspan = (0.0, t_final)

# !!! note "Skipping the DAE initialization"
#     The initial state is consistent, so we skip the solver's DAE initialization with
#     `NoInit()`. Corleone carries the final derivative of each segment, from the
#     integrator, into the next one, so no initialization is needed at the control
#     switches either.
prob = DAEProblem(
    reactor_residual, du0, u0, tspan, [0.0];
    differential_vars = [true, true, true, true, false, false],
    abstol = 1.0e-8, reltol = 1.0e-8, initializealg = SciMLBase.NoInit()
);

# ## Single shooting with `DFBDF`

# The heating power is piecewise constant on 40 intervals. `DFBDF` is the variable
# order BDF method for implicit DAEs in [OrdinaryDiffEq](https://docs.sciml.ai/OrdinaryDiffEq/stable/). Its objective values are noisy
# at the level of the solver tolerance (about 20 times it, see the note at the end), so
# we solve with `abstol = reltol = 1e-8` and ask [Ipopt](https://github.com/jump-dev/Ipopt.jl) for a tolerance of `1e-6`.
control_grid = collect(range(0.0, t_final; length = 41))[2:(end - 1)]
control = Tunable(
    1; kind = Val(:parameter), default = 0.0,
    lowerbound = -Q_max, upperbound = Q_max
) => control_grid
layer = ShootingLayer(prob, DFBDF(), control; controls = [1]);

# Maximize `nB` at the final time by minimizing its negative.
dynprob = CorleoneDynamicOptProblem(layer, :(-u₂(4.0)))
opt = OptimizationProblem(dynprob, AutoForwardDiff(); function_kwargs = (;))
uopt = solve(
    opt, Ipopt.Optimizer();
    tol = 1.0e-6, hessian_approximation = "limited-memory",
    max_iter = 500, print_level = 0
);
@assert successful_retcode(uopt) #hide

# Reconstruct the optimized parameters. The layer saves only the segment boundaries,
# so we evaluate the optimized controls with a copy of the problem that saves
# every `0.02` time units, and plot the heating power with the resulting trajectory.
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

# The optimal heating drives the temperature up early, while there is plenty of `A`,
# and lets the reactor cool before `B` decays into `C`.
(; retcode = uopt.retcode, product = -uopt.objective)

# !!! tip "Reverse mode"
#     `AutoZygote()` works for this layer as well. The pullback of each segment is a
#     small dense Jacobian computed by forward mode, so the cost of a gradient grows
#     linearly with the number of controls. Load `Zygote` and `ForwardDiff`, and
#     pass `AutoZygote()` to `OptimizationProblem` in place of `AutoForwardDiff()`.

# ## Checking against the mass-matrix form

# To validate the residual form, we also write the model with the energy `U` as the
# state. Then `T` becomes algebraic and the mass matrix is constant, so the
# Rosenbrock method `Rodas5P` applies. We evaluate the final amount of `B` for the
# optimized controls in both forms.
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

# ## Choosing the solver

# `DFBDF` is the only residual-form solver here that reaches the tolerances needed for
# an optimizer. `DABDF2` and `DImplicitEuler` are low-order methods, and their error at
# the same tolerance is orders of magnitude larger. `Rodas5P` and the other
# Rosenbrock and Runge–Kutta methods only solve `ODEProblem`s, so they need the
# mass-matrix form. The table lists the error of the final amount of `B` at the
# optimized controls against the mass-matrix reference above.
for (name, algorithm) in (
            "DFBDF" => DFBDF(), "DABDF2" => DABDF2(), "DImplicitEuler" => DImplicitEuler(),
        ), tolerance in (1.0e-6, 1.0e-8, 1.0e-10)
    problem = remake(prob; abstol = tolerance, reltol = tolerance)
    candidate = ShootingLayer(problem, algorithm, control; controls = [1])
    error = abs(final_product(candidate, uopt.u) - reference)
    println(rpad(name, 16), "tolerance ", tolerance, "   error ", error)
end

# Variable-step BDF solvers change the step and the order from one evaluation to the
# next, so the computed objective jumps by a small multiple of the tolerance. Gradients
# stay accurate. That is why Ipopt runs with `tol = 1e-6` above: a much tighter `tol`
# can stall in the line search at the noise level of the objective. Either keep `tol`
# at about `1e-6` for this solver tolerance, or tighten the solver tolerance. See [Automatic differentiation](@ref automatic_differentiation) for the DAE details.

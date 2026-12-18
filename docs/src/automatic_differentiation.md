# [Automatic differentiation](@id automatic_differentiation)

Corleone's layers can be differentiated with several AD backends. Whether a
particular setup works depends on two choices: the outer AD backend, and the
sensitivity algorithm used inside the SciML solve. A forward solve working is not
evidence that its gradient does.

## Supported configurations

The test suite checks these configurations on full ODE solves, including losses on
saved states and continuity residuals:

| Backend | Serial | Threaded layer | Distributed layer |
|---|---|---|---|
| ForwardDiff | ✓ | ✓ | ✓ (with a named objective) |
| ReverseDiff | ✓ (pass-through sensitivities, see below) | — | — |
| Zygote | ✓ (default sensitivities) | ✓ (reverse pass runs serially) | — |

True index-1 `DAEProblem`s (residual form, BDF solvers) are checked separately on a
linear DAE with an analytic gradient, solved serially over four segments:

| Backend | `DFBDF()` | `DFBDF(; autodiff = AutoFiniteDiff())` |
|---|---|---|
| ForwardDiff | ✓ | ✓ |
| Zygote | ✓ (plain vectors with ForwardDiff loaded; otherwise needs SciMLSensitivity) | ✓ (same) |
| ReverseDiff | ✗ (the solver's Jacobian AD fails on tracked values) | ✗ (`SensitivityADPassThrough` rejects the algorithm) |

Configurations outside the table may work but are not tested. That includes
compiled [ReverseDiff](https://juliadiff.org/ReverseDiff.jl/) tapes, GPU solves, threaded or distributed DAE layers, SDEs, higher-order derivatives other
than the [sparse Hessians](@ref sparse_derivatives), and derivatives with respect to
switching or reset times. Earlier experiments with [Mooncake](https://chalk-lab.github.io/Mooncake.jl/stable/) and [Enzyme](https://enzymead.github.io/Enzyme.jl/stable/) are recorded
in the [validation archive](automatic_differentiation_history.md).

**Recommendation:** start with [ForwardDiff](https://juliadiff.org/ForwardDiff.jl/stable/). For problems with many parameters, try
[Zygote](https://fluxml.ai/Zygote.jl/stable/).

## ForwardDiff

ForwardDiff works with the default solver settings. Reconstruct the structured
parameters from the vector *inside* the differentiated function, so that they
carry dual numbers:

```@example forwarddiff
using Corleone, LuxCore, OrdinaryDiffEqTsit5, Random, ComponentArrays, ForwardDiff

problem = ODEProblem((x, p, t) -> [p[1] * x[1]], [1.0], (0.0, 2.0), [-1.0];
    abstol = 1e-10, reltol = 1e-10)
layer = ShootingLayer(problem, Tsit5())
ps, st = LuxCore.setup(MersenneTwister(42), layer)
q0, reconstruct = pack(default_vectorizer(), ps)
loss(q) = begin
    trajectory, _ = layer(nothing, reconstruct(q), st)
    last(trajectory.u)[1]^2 + sum(abs2, shooting_constraints(trajectory))
end
gradient = ForwardDiff.gradient(loss, q0)
@assert isapprox(only(gradient), 4exp(-4); rtol = 1e-7) # hide
gradient
```

Fixed initial states are promoted to dual numbers automatically.
`OptimizationProblem(model, AutoForwardDiff())` does all of this for you; see
[objectives and constraints](@ref optimization_guide).

## ReverseDiff

ReverseDiff needs a fully specialized ODE function and pass-through sensitivities,
which let ReverseDiff trace the solver directly:

```julia
using SciMLBase, SciMLSensitivity, ReverseDiff

rhs!(dx, x, p, t) = (dx[1] = p[1] * x[1]; nothing)
f = ODEFunction{true, SciMLBase.FullSpecialize}(rhs!)
problem = ODEProblem(f, [1.0], (0.0, 2.0), [-1.0];
    sensealg = SciMLSensitivity.SensitivityADPassThrough(),
    abstol = 1e-10, reltol = 1e-10)
```

Build the shooting layer from this problem as usual. Memory use and run time differ
from an adjoint method. The tests use uncompiled tapes.

!!! warning "The default ReverseDiff sensitivity does not work"
    With [SciMLSensitivity](https://docs.sciml.ai/SciMLSensitivity/stable/)'s default route, the solve returns a plain array instead
    of a solution object, and the shooting layer needs the saved times and solver
    metadata of the full solution. Use pass-through sensitivities as above. The
    [archive](automatic_differentiation_history.md#ReverseDiff) records the details.

## Zygote

Zygote works with the default SciMLSensitivity path. Corleone provides the rules it
needs for its own trajectory assembly, but not for mutation in your callbacks: use
allocating objective and constraint functions. For threaded layers, the forward
solve runs in parallel but the reverse pass runs serially.

## What is differentiated

Everything numerical that you pass in is differentiable, including values marked
`Constant`: "constant" means "not an optimization variable", not "detached from
AD". Grids, sample selection, and symbolic metadata are discrete and are not
differentiated, so derivatives hold for a fixed schedule. Don't mutate the
trajectory's data between the forward and the reverse pass; see
[trajectories](@ref trajectory_ownership).

## [Validation sources](@id ad_validation)

`test/README.md` lists the maintained test groups. Reproduction commands and dated
measurements are in the
[validation archive](automatic_differentiation_history.md#Reproducing-checks-and-measurements).

## DAEs

Corleone hands the state and the derivative over at every control switch of a
`DAEProblem`: the integrator's final derivative becomes the next segment's `du0`, so
`initializealg = NoInit()` with lifted algebraic initial states needs no
re-initialization per switch (see `examples/lotka_dae`). The integrator itself is
restarted for the next segment instead of rebuilt, which removes about half of the
primal solve time; a segment with other scalar types (for example AD duals after a
`Float64` segment) gets a new integrator.

The derivative is only a startup guess, also for the first segment, where it is the
problem's own `du0`: it need not match the optimized initial control, and with
`NoInit()` the BDF solvers (`DFBDF`, `DABDF2`, `DImplicitEuler`) return identical
solutions for any `du0`. Reverse mode treats the carried derivative as a guess without a gradient. For
a consistent index-1 DAE the solution depends on `(u0, p)` only, so the segment
pullback differentiates with respect to `u0` and `p` and never with respect to `du0`.
With ForwardDiff loaded and plain vector states and parameters, the pullback is a
matrix-vector product with the segment's dense Jacobian, obtained from one
forward-mode solve per segment, for any number of states and parameters. Other
parameter types fall back to SciMLSensitivity's DAE adjoint (load SciMLSensitivity for
Zygote), which cannot differentiate BDF DAE segments with more than 100 inputs. Each
segment is differentiated separately, so the cost per gradient does not grow with the number of controls the way
chunked forward mode does. On the Lotka fishing DAE with 120 controls and `DFBDF()` at
`abstol = reltol = 1e-9`, one gradient takes about 33 ms with Zygote and about 120 ms
with ForwardDiff. Through the optimization facade, use `AutoZygote()` with the default
in-place constraints.

### Optimizing with BDF solvers

True `DAEProblem`s are solved by variable-step, variable-order BDF methods. When the
adaptive step or order sequence changes between nearby parameter values, the computed
objective jumps by about 20 times the solver tolerance (measured on the Lotka DAE:
2e-8 at `1e-9`, 5e-10 at `1e-11`, flattening near 5e-11). The same problem in
mass-matrix form with `Rodas5P` is about 1000 times smoother. The gradients are
accurate (relative error about 2e-8 at `1e-9`), but an interior-point method asked
for a stationarity residual of `1e-8` then stalls in the line search: [Ipopt](https://github.com/jump-dev/Ipopt.jl) reported
`Error in step computation` at solver tolerance `1e-9`, hit the iteration limit
(1000) at `1e-10`, and was still stalled after more than 750 iterations at `1e-11` and
`1e-12`. Tightening the Newton tolerance of the BDF solver does not change this.

Match the optimizer tolerance to the noise instead. With `abstol = reltol = 1e-9`
or `1e-10` and Ipopt `tol = 1e-6` (limited-memory Hessian), the 120-control fishing
problem converges in about 130 iterations to the published optimum 1.34434, with
`ReturnCode.Success`, for ForwardDiff and for Zygote. If you need tighter
optimizer tolerances, use the mass-matrix form when your DAE has a constant mass
matrix.

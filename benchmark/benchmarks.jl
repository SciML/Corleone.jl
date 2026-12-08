using Corleone, BenchmarkTools
using OrdinaryDiffEqTsit5, StableRNGs, LuxCore

const SUITE = BenchmarkGroup()
const rng = StableRNG(42)

function lotka_dynamics!(du, u, p, t)
    du[1] = u[1] - p[2] * prod(u[1:2]) - 0.4 * p[1] * u[1]
    du[2] = -u[2] + p[3] * prod(u[1:2]) - 0.2 * p[1] * u[2]
    return du[3] = (u[1] - 1.0)^2 + (u[2] - 1.0)^2
end

tspan = (0.0, 12.0)
u0 = [0.5, 0.7, 0.0]
p0 = [0.0, 1.0, 1.0]

prob = ODEProblem(
    lotka_dynamics!, u0, tspan, p0; abstol = 1.0e-8, reltol = 1.0e-6
)
cgrid = collect(0.0:0.1:11.9)
N = length(cgrid)
control = Corleone.PiecewiseConstant(cgrid[2:end], zeros(N); name = :fishing)
SUITE["control"] = BenchmarkGroup()
SUITE["control"]["construct"] = @benchmarkable Corleone.PiecewiseConstant(
    $(cgrid[2:end]), zeros($N); name = :fishing
)
SUITE["control"]["setup"] = @benchmarkable LuxCore.setup($rng, $control)
cps, cst = LuxCore.setup(rng, control)
SUITE["control"]["lookup"] = @benchmarkable $control(1.25, $cps, $cst)

control_definition = Tunable(1; default = zeros(N), lowerbound = 0.0, upperbound = 1.0) => cgrid[2:end]
resets = map(1:3) do i
    Tunable(i; kind = Val(:variable), default = u0[i], lowerbound = 0.0, upperbound = 100.0) => [3.0, 6.0, 9.0]
end
SUITE["layer"] = BenchmarkGroup()
SUITE["layer"]["single_shooting"] = @benchmarkable ShootingLayer(
    $prob, Tsit5(), $control_definition; fixed_parameters = [2, 3]
)
SUITE["layer"]["multiple_shooting"] = @benchmarkable ShootingLayer(
    $prob, Tsit5(), $control_definition, $(resets)...; fixed_parameters = [2, 3]
)
layer = ShootingLayer(prob, Tsit5(), control_definition; fixed_parameters = [2, 3])
mlayer = ShootingLayer(prob, Tsit5(), control_definition, resets...; fixed_parameters = [2, 3])

ps, st = LuxCore.setup(rng, layer)
mps, mst = LuxCore.setup(rng, mlayer)
SUITE["layer"]["setup"] = @benchmarkable LuxCore.setup($rng, $layer)
SUITE["layer"]["forward"] = @benchmarkable $layer(nothing, $ps, $st)
SUITE["layer"]["ms_forward"] = @benchmarkable $mlayer(nothing, $mps, $mst)

# AirspeedVelocity loads only Corleone and the workflow's extra packages, so
# ComponentArrays is unavailable. This vectorizer flattens the nested NamedTuple
# parameters for `pack`, as the `pack` docstring allows.
struct FlatVectorizer end
flat_values(x::Real) = [x]
flat_values(x::AbstractArray{<:Real}) = vec(collect(x))
flat_values(x::Union{Tuple, NamedTuple}) = reduce(vcat, map(flat_values, Tuple(x)); init = Float64[])
unflatten(x::Real, q, i) = (q[i], i + 1)
unflatten(x::AbstractArray, q, i) = (reshape(q[i:(i + length(x) - 1)], size(x)), i + length(x))
function unflatten(x::NamedTuple{K}, q, i) where {K}
    entries, next = unflatten(Tuple(x), q, i)
    return NamedTuple{K}(entries), next
end
unflatten(::Tuple{}, q, i) = ((), i)
function unflatten(x::Tuple, q, i)
    head, next = unflatten(first(x), q, i)
    tail, last_index = unflatten(Base.tail(x), q, next)
    return (head, tail...), last_index
end
struct Unflatten{T}
    template::T
end
(reconstruct::Unflatten)(q) = first(unflatten(reconstruct.template, q, 1))
Corleone.pack(::FlatVectorizer, ps) = (flat_values(ps), Unflatten(ps))

# A two-stage problem: the Lotka model on [0, 6], a transition that keeps the
# state, and a second Lotka stage on [6, 12], each with 60 control intervals.
function lotka_stage(span)
    stage_prob = ODEProblem(lotka_dynamics!, u0, span, p0; abstol = 1.0e-8, reltol = 1.0e-6)
    return ShootingLayer(
        stage_prob, Tsit5(),
        Tunable(1; default = zeros(60), lowerbound = 0.0, upperbound = 1.0) => collect(span[1] .+ (0.1:0.1:5.9));
        fixed_parameters = [2, 3]
    )
end
function lotka_stages()
    transition = StageTransition((trajectory, _) -> last(trajectory.u))
    return Stages(lotka_stage((0.0, 6.0)), transition, lotka_stage((6.0, 12.0)))
end

# Terminal quadrature plus a penalty on the shooting constraints, as a function of
# the flat parameter vector.
function shooting_loss(layer, reconstruct, st)
    return function (q)
        trajectory, _ = layer(nothing, reconstruct(q), st)
        return last(trajectory.u)[3] + 0.1 * sum(abs2, shooting_constraints(trajectory))
    end
end

# forward_comparison.jl measures first forward calls after including this file. It
# defines `CORE_SUITE_ONLY` so that the cases below, whose setup solves ODEs, do not
# compile the forward path before its timer starts.
const EXTENDED_SUITE = !(@isdefined(CORE_SUITE_ONLY) && CORE_SUITE_ONLY)

if EXTENDED_SUITE
    # Structural constraint Jacobian pattern of the multiple-shooting problem: nine
    # matching constraints plus two timed state reads, over 129 columns.
    SUITE["sparsity"] = BenchmarkGroup()
    sparse_problem = CorleoneDynamicOptProblem(
        mlayer, trajectory -> last(trajectory.u)[3], :([u₁(6.0), u₂(12.0)]);
        lcons = zeros(2), ucons = fill(Inf, 2), ps = mps, st = mst
    )
    SUITE["sparsity"]["constraint_jacobian"] = @benchmarkable constraint_jacobian_sparsity(
        $sparse_problem; vectorize = $(FlatVectorizer())
    )

    SUITE["multistage"] = BenchmarkGroup()
    stages = lotka_stages()
    sps, sst = LuxCore.setup(rng, stages)
    stage_problem = CorleoneDynamicOptProblem(stages, (:u₃, 2); ps = sps, st = sst)
    SUITE["multistage"]["construct"] = @benchmarkable lotka_stages()
    SUITE["multistage"]["setup"] = @benchmarkable LuxCore.setup($rng, $stages)
    SUITE["multistage"]["forward"] = @benchmarkable $stages(nothing, $sps, $sst)
    SUITE["multistage"]["objective"] = @benchmarkable optimization_objective($stage_problem, $sps, $sst)
end

# The workflow does not install ForwardDiff for AirspeedVelocity. The gradient case
# runs wherever ForwardDiff can be loaded, for example in a local benchmark
# environment or once the workflow adds it to `extra-pkgs`.
const HAS_FORWARDDIFF = EXTENDED_SUITE && !isnothing(Base.find_package("ForwardDiff"))
HAS_FORWARDDIFF && @eval using ForwardDiff
if HAS_FORWARDDIFF
    # Gradient over all 129 multiple-shooting parameters, with nine shooting
    # constraints in the penalty. The configuration is prepared once.
    SUITE["gradient"] = BenchmarkGroup()
    mq, mreconstruct = Corleone.pack(FlatVectorizer(), mps)
    ms_loss = shooting_loss(mlayer, mreconstruct, mst)
    gradient_config = ForwardDiff.GradientConfig(ms_loss, mq)
    gradient_output = similar(mq)
    SUITE["gradient"]["forwarddiff_ms_loss"] = @benchmarkable ForwardDiff.gradient!(
        $gradient_output, $ms_loss, $mq, $gradient_config
    )
end

using Corleone, LuxCore, OrdinaryDiffEqTsit5, Random, Test, ComponentArrays
using SciMLBase, SciMLSensitivity, ForwardDiff, ReverseDiff, Zygote
using DiffEqBase: SensitivityADPassThrough
using OrdinaryDiffEqBDF, OrdinaryDiffEqNonlinearSolve
using ADTypes: AutoFiniteDiff

include("../shared/shooting_ad_case.jl")
using .ShootingADCase
include("../shared/dae_shooting_case.jl")
using .DAEShootingCase

@testset "Full-solver gradients against an analytic reference" begin
    for (name, gradient, pass_through, algorithms) in (
            (:ForwardDiff, ForwardDiff.gradient, false, (EnsembleSerial(), EnsembleThreads())),
            (:ReverseDiff, ReverseDiff.gradient, true, (EnsembleSerial(),)),
            (:Zygote, (f, q) -> only(Zygote.gradient(f, q)), false, (EnsembleSerial(), EnsembleThreads())),
        )
        @testset "$name / $(typeof(ensemblealg))" for ensemblealg in algorithms
            loss = backend_case(pass_through, ensemblealg)
            for q in ([0.2, 1.0, 1.5, 2.5, 3.0], [0.3, 1.2, 2.0, 3.5, 4.0])
                original = copy(q)
                @test loss(q) ≈ analytic_loss(q) rtol = 1.0e-8
                @test gradient(loss, q) ≈ ForwardDiff.gradient(analytic_loss, q) rtol = 1.0e-7 atol = 1.0e-8
                @test q == original
            end
        end
    end
end


@testset "Shared-grid gradients include fixed numerical state" begin
    for (name, gradient, pass_through, algorithms) in (
            (:ForwardDiff, ForwardDiff.gradient, false, (EnsembleSerial(), EnsembleThreads())),
            (:ReverseDiff, ReverseDiff.gradient, true, (EnsembleSerial(),)),
            (:Zygote, (f, q) -> only(Zygote.gradient(f, q)), false, (EnsembleSerial(), EnsembleThreads())),
        )
        @testset "$name / $(typeof(ensemblealg))" for ensemblealg in algorithms
            loss = shared_grid_case(pass_through, ensemblealg)
            @test length(loss.layer.parameter.parameters) == 1
            @test length(loss.layer.initialcondition.initialconditions) == 1
            for q in ([0.2, 0.4, 1.5, 2.5, 3.0, 0.1], [0.3, 0.5, 1.8, 2.9, 4.0, 0.2])
                original = copy(q)
                @test loss(q) ≈ analytic_shared_grid_loss(q) rtol = 1.0e-8
                @test gradient(loss, q) ≈ ForwardDiff.gradient(analytic_shared_grid_loss, q) rtol = 1.0e-7 atol = 1.0e-8
                @test q == original
            end
        end
    end
end


# True DAEProblem (residual form, BDF) over four segments. Reverse mode goes through
# the rule on `solve_dae_segment`: a dense forward-mode Jacobian per segment for small
# segments, SciMLSensitivity's DAE adjoint otherwise. The carried derivative is a
# startup guess and carries no gradient.
@testset "DAE shooting gradients against the analytic solution" begin
    for alg in (DFBDF(), DFBDF(; autodiff = AutoFiniteDiff()))
        c = dae_case(alg)
        for q in ([0.5, 1.0, 1.5, 2.0], [0.3, 0.3, 0.9, 0.1])
            expected = ForwardDiff.gradient(analytic_dae_objective, q)
            @test ForwardDiff.gradient(c.objective, q) ≈ expected rtol = 1.0e-6
            @test only(Zygote.gradient(c.objective, q)) ≈ expected rtol = 1.0e-6
        end
    end
end

# Segments above the size limit take the generic SciMLSensitivity route; forcing the
# limit to zero checks that route against the analytic gradient.
@testset "DAE segment pullback fallback route" begin
    c = dae_case(DFBDF())
    q = [0.5, 1.0, 1.5, 2.0]
    expected = ForwardDiff.gradient(analytic_dae_objective, q)
    limit = Corleone.DENSE_SEGMENT_JACOBIAN_MAX[]
    try
        Corleone.DENSE_SEGMENT_JACOBIAN_MAX[] = 0
        @test only(Zygote.gradient(c.objective, q)) ≈ expected rtol = 1.0e-6
    finally
        Corleone.DENSE_SEGMENT_JACOBIAN_MAX[] = limit
    end
end

# A `sensealg` on the problem is honored: the dense Jacobian would silently ignore it.
@testset "DAE segment pullback honors a problem sensealg" begin
    c = dae_case(DFBDF(); sensealg = ForwardDiffSensitivity())
    prob = c.layer.problem
    @test Corleone.dense_segment_jacobian(prob, [1.0, 0.0], [0.5]) == Val(false)
    @test Corleone.dense_segment_jacobian(dae_case(DFBDF()).layer.problem, [1.0, 0.0], [0.5]) == Val(true)
    q = [0.5, 1.0, 1.5, 2.0]
    @test only(Zygote.gradient(c.objective, q)) ≈ ForwardDiff.gradient(analytic_dae_objective, q) rtol = 1.0e-6
end

# The dense pullback re-solves with dual numbers; solvers outside OrdinaryDiffEq (e.g.
# Sundials' `IDA`) take the generic route even when ForwardDiff is loaded.
struct OtherDAEAlgorithm <: SciMLBase.AbstractDAEAlgorithm end
@testset "DAE dense pullback is limited to solvers that take dual numbers" begin
    prob = dae_case(DFBDF()).layer.problem
    @test Corleone.supports_dense_pullback(DFBDF())
    @test !Corleone.supports_dense_pullback(OtherDAEAlgorithm())
    @test Corleone.dense_pullback_route(DFBDF(), prob, [1.0, 0.0], [0.5]) == Val(true)
    @test Corleone.dense_pullback_route(OtherDAEAlgorithm(), prob, [1.0, 0.0], [0.5]) == Val(false)
end

# A segment with more than 100 inputs (states plus parameters) cannot go through the
# generic route: SciMLSensitivity defaults to `ReverseDiffAdjoint` there, which the BDF
# solver rejects. The dense Jacobian handles it; the extra parameters are unused.
@testset "DAE segments with many parameters" begin
    function wide_residual!(res, du, u, p, t)
        res[1] = du[1] + p[1] * u[1]
        res[2] = u[1] + u[2] - 1
        return nothing
    end
    prob = DAEProblem(
        wide_residual!, [-0.5, 0.0], [0.5, 0.5], (0.0, 1.0), [1.0; zeros(119)];
        differential_vars = [true, false], abstol = 1.0e-10, reltol = 1.0e-10,
        initializealg = SciMLBase.NoInit()
    )
    final_algebraic(x) = last(
        first(Corleone.solve_dae_segment(nothing, prob, DFBDF(), x[1:2], [-0.5, 0.0], x[3:end], prob.tspan, (;))).u
    )[2]
    x = vcat([0.5, 0.5], 1.0, zeros(119))
    @test length(x) > 100
    expected = ForwardDiff.gradient(final_algebraic, x)
    @test only(Zygote.gradient(final_algebraic, x)) ≈ expected rtol = 1.0e-6
end

# Each segment's pullback re-solves with the `du0` that segment started from, not with the
# derivative a later segment left in the shared integrator. The recording hook below is a
# test-only trait value; with `RECORD_PULLBACKS` off it reproduces the extension's choice.
const RECORD_PULLBACKS = Ref(false)
const RECORDED_FORWARD = Vector{Float64}[]
const RECORDED_BACKWARD = Vector{Float64}[]
Corleone.dense_segment_jacobian(prob, u0::Vector{Float64}, p::Vector{Float64}) =
    RECORD_PULLBACKS[] ? Val(:record) : Val(length(u0) + length(p) <= Corleone.DENSE_SEGMENT_JACOBIAN_MAX[])
function Corleone.segment_pullback(::Val{:record}, config, result, prob, alg, u0, du0, p, tspan, so)
    push!(RECORDED_FORWARD, copy(du0))
    inner = Corleone.segment_pullback(Val(true), config, result, prob, alg, u0, du0, p, tspan, so)
    return Δ -> (push!(RECORDED_BACKWARD, copy(du0)); inner(Δ))
end

@testset "DAE segment pullback keeps its own du0" begin
    c = dae_case(DFBDF())
    q = [0.5, 1.0, 1.5, 2.0]
    RECORD_PULLBACKS[] = true
    try
        gradient = only(Zygote.gradient(c.objective, q))
        @test gradient ≈ ForwardDiff.gradient(analytic_dae_objective, q) rtol = 1.0e-6
    finally
        RECORD_PULLBACKS[] = false
    end
    @test length(RECORDED_FORWARD) == 4
    @test RECORDED_BACKWARD == reverse(RECORDED_FORWARD)
end

# The dense pullback must never turn a failed segment into a silent zero gradient, and must
# accept cotangents that carry no state tangent.
@testset "DAE dense pullback edge cases" begin
    ext = Base.get_extension(Corleone, :CorleoneForwardDiffExtension)
    @test ext.flat_state_cotangent((; u = Corleone.NoTangent()), 3, 2) == zeros(6)
    @test ext.flat_state_cotangent((; u = nothing), 3, 2) == zeros(6)
    @test ext.flat_state_cotangent((; u = [nothing, [1.0, 2.0], Corleone.ZeroTangent()]), 3, 2) == [0, 0, 1, 2, 0, 0]

    c = dae_case(DFBDF())
    prob = c.layer.problem
    segment = remake(prob; p = [2.0], tspan = (0.0, 0.5))
    result = Corleone.solve_dae_segment(nothing, segment, DFBDF(), segment.u0, segment.du0, segment.p, segment.tspan, (;))
    pullback = Corleone.segment_pullback(
        Val(true), nothing, result, segment, DFBDF(), segment.u0, segment.du0, segment.p, segment.tspan, (;)
    )
    # Two saved states, so a cotangent for three of them cannot belong to this segment.
    wrong = (; u = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    grads = @test_logs (:warn, r"saved states") pullback((wrong,))
    @test all(g -> g isa Corleone.NoTangent, grads)
    # A matching cotangent gives the gradient of the terminal differential state.
    right = (; u = [Corleone.NoTangent(), [1.0, 0.0]])
    grads = pullback((right,))
    @test grads[7][1] ≈ -0.5 * exp(-1) rtol = 1.0e-6   # d u₁(0.5) / dp = -0.5 exp(-0.5 p)
end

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

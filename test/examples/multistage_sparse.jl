using ComponentArrays
using Corleone
using DifferentiationInterface
using LuxCore
using OrdinaryDiffEqTsit5
using Optimization
using Random
using SparseMatrixColorings
using Test

@testset "Stages sparse derivative flags" begin
    stage1 = ShootingLayer(
        ODEProblem((x, p, t) -> [p[1]], [0.0], (0.0, 1.0), [0.5]), Tsit5(),
        Tunable(1; default = 0.5, lowerbound = -2.0, upperbound = 2.0) => nothing;
        controls = [1],
    )
    stage2 = ShootingLayer(
        ODEProblem((x, p, t) -> [p[1], x[1]^2], [0.0, 0.0], (0.0, 1.0), [0.5]), Tsit5(),
        Tunable(1; default = 0.5, lowerbound = -2.0, upperbound = 2.0) => nothing;
        controls = [1], quadratures = [2],
    )
    stages = Stages(stage1, StageTransition((trajectory, _) -> [last(trajectory.u)[1], 0.0]), stage2)
    ps, st = LuxCore.setup(MersenneTwister(1), stages)
    ad = AutoForwardDiff()
    loss = :u₁
    constraints = ((:u₁, 2) => (t = [1.0], bounds = (0.5, Inf)),)
    model = CorleoneDynamicOptProblem(stages, loss, constraints...; ps, st)
    shooting_layer_error = "Structural derivatives currently require a shooting layer."

    # Constrained Stages problems still use the dedicated multistage path, so the
    # shared sparsity analysis rejects them.
    @test_throws shooting_layer_error OptimizationProblem(model, ad; sparse_constraints = true)
    @test_throws shooting_layer_error OptimizationProblem(model, ad; sparse_hessian = true)
    @test_throws shooting_layer_error OptimizationProblem(
        model, ad; sparse_constraints = true, sparse_hessian = true
    )
    @test_throws shooting_layer_error OptimizationFunction(model, ad; sparse_constraints = true)
    @test_throws shooting_layer_error OptimizationFunction(model, ad; sparse_hessian = true)

    unconstrained = CorleoneDynamicOptProblem(stages, loss; ps, st)
    @test isempty(unconstrained.lcons)
    # With no constraints there is no Jacobian to prepare, so this flag is a no-op.
    sparse_opt = OptimizationProblem(unconstrained, ad; sparse_constraints = true)
    @test sparse_opt.f.cons === nothing
    @test sparse_opt.f.cons_j === nothing
    # Hessian preparation still asks for a shooting-layer sparsity pattern.
    @test_throws shooting_layer_error OptimizationProblem(unconstrained, ad; sparse_hessian = true)

    # The Stages constructor forwards the same flags.
    @test_throws shooting_layer_error OptimizationProblem(
        stages, ad; loss, constraints, ps, st, sparse_constraints = true
    )
    @test_throws shooting_layer_error OptimizationProblem(
        stages, ad; loss, constraints, ps, st, sparse_hessian = true
    )
    stages_sparse = OptimizationProblem(stages, ad; loss, ps, st, sparse_constraints = true)
    @test stages_sparse.f.cons === nothing
    @test stages_sparse.f.cons_j === nothing
    @test_throws shooting_layer_error OptimizationProblem(
        stages, ad; loss, ps, st, sparse_hessian = true
    )
end

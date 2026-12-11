using Test, Corleone, LuxCore, Random, SciMLBase, OrdinaryDiffEqTsit5, ForwardDiff

# Scales its argument by one parameter.
struct Scaled <: Corleone.ParameterFunction
    index::Int
end
(f::Scaled)(p, x) = p[f.index] * x
Corleone.parameter_dependencies(f::Scaled) = [f.index]

function decay!(du, u, p, t)
    du[1] = -p[1] * u[1]
    return nothing
end

@testset "Parameter functions in formulas" begin
    problem = ODEProblem(decay!, [1.0], (0.0, 1.0), [0.5, 3.0]; abstol = 1.0e-10, reltol = 1.0e-10)
    schedule = [
        0.0 => (:u₁ => Expr(:call, Scaled(2), 2.0),),
        0.5 => (:p₁ => Expr(:call, Scaled(2), :p₁),),
    ]
    layer = ShootingLayer(problem, Tsit5(); assignments = Corleone.Assignments(problem, schedule))
    ps, st = LuxCore.setup(Xoshiro(1), layer)
    trajectory, _ = layer(nothing, ps, st)
    @test first(trajectory.u) == [6.0]
    @test last(trajectory.u)[1] ≈ 6 * exp(-0.5 * 0.5 - 1.5 * 0.5) rtol = 1.0e-8

    sys = layer.sys
    observation = Corleone.compile_observation_expression(Expr(:call, Scaled(2), :u₁), sys, trajectory.t, nothing, @__MODULE__, default_evaluator())
    @test observation([2.0], [0.5, 3.0], 0.0) == 6.0
    @test Set(observation.dependencies) == Set([(:parameters, 2, nothing), (:states, 1, nothing)])
    @test ForwardDiff.gradient(p -> observation([2.0], p, 0.0), [0.5, 3.0]) == [0.0, 2.0]
    indices = Corleone.signal_symbol_indices(sys)
    @test_throws ArgumentError Corleone.compile_trajectory_expression(Expr(:call, Scaled(2), :u₁), indices, trajectory.t, @__MODULE__, default_evaluator())
end

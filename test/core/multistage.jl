using Corleone
using ComponentArrays
using LuxCore
using OrdinaryDiffEqTsit5
using Random
using Test

struct CountingStage <: LuxCore.AbstractLuxLayer end

LuxCore.initialparameters(::AbstractRNG, ::CountingStage) = (increment = 2,)
LuxCore.initialstates(::AbstractRNG, ::CountingStage) = (count = 0,)

function (::CountingStage)(input, ps, st)
    return input + ps.increment, (count = st.count + 1,)
end

@testset "Stages preserves updated layer states" begin
    rng = MersenneTwister(7)
    for stages in (
            Stages(),
            Stages(CountingStage()),
            Stages(CountingStage(), StageTransition((input, p) -> 3input), CountingStage()),
        )
        ps, st = LuxCore.setup(rng, stages)
        output, next_st = stages(1, ps, st)
        expected = isempty(stages.layers) ? 1 : length(stages.layers) == 1 ? 3 : 11
        @test output == expected
        @test keys(next_st) == keys(st)
        for (layer, old, updated) in zip(stages.layers, values(st), values(next_st))
            if layer isa CountingStage
                @test old.count == 0
                @test updated.count == 1
            else
                @test updated == old
            end
        end

        output_again, final_st = stages(1, ps, next_st)
        @test output_again == expected
        for (layer, updated) in zip(stages.layers, values(final_st))
            layer isa CountingStage && @test updated.count == 2
        end
    end
end

@testset "Stage connector bounds dimensions" begin
    identity_map = (x, p) -> x
    for bounds in ((Float64[], [1.0]), ([0.0], Float64[]))
        @test_throws DimensionMismatch StageTransition(identity_map; p = [0.5], bounds)
        @test_throws DimensionMismatch StageLinkage([0.5]; bounds_u0 = bounds)
        @test_throws DimensionMismatch StageLinkage([0.5]; θ = [0.5], bounds_θ = bounds)
        @test_throws DimensionMismatch StageLinkage([0.5]; bounds)
    end
    @test StageTransition(identity_map).bounds == (Float64[], Float64[])
    @test StageTransition(identity_map; p = [0.5]).bounds == ([-Inf], [Inf])
    @test StageLinkage([0.5]).bounds == ([0.0], [0.0])
end

@testset "Stages objective and constraints infer for packed parameters" begin
    stage1 = ShootingLayer(
        ODEProblem((x, p, t) -> [p[1]], [0.0], (0.0, 1.0), [0.5]), Tsit5(),
        Tunable(1; lowerbound = -2.0, upperbound = 2.0) => nothing; controls = [1]
    )
    stage2 = ShootingLayer(
        ODEProblem((x, p, t) -> [p[1], x[1]^2], [0.0, 0.0], (0.0, 1.0), [0.5]), Tsit5(),
        Tunable(1; lowerbound = -2.0, upperbound = 2.0) => nothing;
        controls = [1], quadratures = [2]
    )
    transition = StageTransition((trajectory, _) -> [last(trajectory.u)[1], 0.0])
    stages = Stages(stage1, transition, stage2)
    ps, st = LuxCore.setup(MersenneTwister(1), stages)
    packed = ComponentArray(ps)
    problem = CorleoneDynamicOptProblem(
        stages, :u₂, (:u₁, 2) => (t = [1.0], bounds = (0.5, Inf)); ps, st
    )
    @test Corleone._multistage_keys(stages) === (:stage_1, :stage_2, :stage_3)
    for parameters in (ps, packed)
        trajectory, next_st = @inferred stages(nothing, parameters, st)
        @test trajectory isa Trajectory
        @test keys(next_st) == keys(st)
        objective = @inferred optimization_objective(problem, parameters, st)
        constraints = @inferred optimization_constraints(problem, parameters, st)
        @test objective isa Float64
        @test constraints isa Vector{Float64}
        @test optimization_objective(problem, parameters, st) == objective
        @test optimization_constraints(problem, parameters, st) == constraints
    end
    @test optimization_objective(problem, packed, st) == optimization_objective(problem, ps, st)
    @test optimization_constraints(problem, packed, st) == optimization_constraints(problem, ps, st)
end

using Test, Corleone, LuxCore, Random, ComponentArrays, OrdinaryDiffEqTsit5
using TransformVariables: asℝ₊

@testset "State-generated experiment traversal infers concrete results" begin
    problem = ODEProblem((u, p, t) -> [-p[1] * u[1] + p[2]], [1.0], (0.0, 1.0), [0.7, 0.2])
    shooting = ShootingLayer(problem, Tsit5())
    definitions = (Tunable(1; kind = Val(:variable)) => [0.0], Tunable(2) => nothing)
    variants = (
        same = (annotations = definitions,),
        fixed_grid = (
            annotations = (
                Tunable(1; kind = Val(:variable), default = [2.0, 1.0]) => [0.0, 0.5],
                Constant(2; default = 0.3) => nothing,
            ),
        ),
        transformed = (
            annotations = (
                Tunable(1; kind = Val(:variable), default = 2.0, transform = asℝ₊) => [0.0],
                Tunable(2; default = 1.1, transform = asℝ₊) => nothing,
            ),
        ),
    )
    for variant in values(variants)
        experiments = Experiments(problem; controls = [2], experiments = (a = (annotations = definitions,), b = variant))
        native, st = LuxCore.setup(Xoshiro(1), experiments)
        for ps in (native, ComponentArray(native))
            calls, prepared = @inferred experiments(nothing, ps, st)
            @test prepared === st
            a, _ = @inferred shooting(nothing, calls[1]...)
            b, _ = @inferred shooting(nothing, calls[2]...)
            trajectories, next = @inferred shooting(experiments, ps, st)
            @test trajectories[1].u ≈ a.u
            @test trajectories[2].u ≈ b.u
            @test eltype(trajectories) === Union{typeof(a), typeof(b)}
            @test all(isconcretetype, Base.uniontypes(eltype(trajectories)))
            @test keys(next.experiments) == (:a, :b)
            @test keys(next.execution) == (:a, :b)
        end
        # Generation uses state schemas, but outputs retain declaration order.
        reordered = merge(
            st, (;
                experiments = (; b = st.experiments.b, a = st.experiments.a),
                execution = (; b = st.execution.b, a = st.execution.a),
            )
        )
        calls, _ = @inferred experiments(nothing, native, reordered)
        trajectories, next = @inferred shooting(experiments, native, reordered)
        @test keys(next.experiments) == (:a, :b)
        @test first(shooting(nothing, calls[1]...)).u ≈ trajectories[1].u
        @test first(shooting(nothing, calls[2]...)).u ≈ trajectories[2].u
        missing = merge(st, (; experiments = (; a = st.experiments.a)))
        @test_throws ArgumentError experiments(nothing, native, missing)
        @test_throws ArgumentError shooting(experiments, native, missing)
    end
end

@testset "Generated traversal handles one and three experiments" begin
    problem = ODEProblem((u, p, t) -> [-p[1] * u[1] + p[2]], [1.0], (0.0, 1.0), [0.7, 0.2])
    shooting = ShootingLayer(problem, Tsit5())
    specs = (
        shared = (annotations = (Tunable(1; kind = Val(:variable)) => [0.0], Tunable(2) => nothing),),
        fixed = (annotations = (Tunable(1; kind = Val(:variable), default = [2.0, 1.0]) => [0.0, 0.5], Constant(2) => nothing),),
        transformed = (annotations = (Tunable(1; kind = Val(:variable), default = 2.0, transform = asℝ₊) => [0.0], Tunable(2; default = 1.1, transform = asℝ₊) => nothing),),
    )
    for definitions in ((only = specs.shared,), specs)
        experiments = Experiments(problem; controls = [2], experiments = definitions)
        ps, st = LuxCore.setup(Xoshiro(1), experiments)
        for parameters in (ps, ComponentArray(ps))
            calls, _ = @inferred experiments(nothing, parameters, st)
            trajectories, next = @inferred shooting(experiments, parameters, st)
            @test length(trajectories) == length(definitions)
            @test length(Base.uniontypes(eltype(trajectories))) == length(definitions)
            @test all(isconcretetype, Base.uniontypes(eltype(trajectories)))
            @test keys(next.experiments) == keys(definitions)
            for i in eachindex(calls)
                direct, _ = @inferred shooting(nothing, calls[i]...)
                @test trajectories[i].u ≈ direct.u
            end
        end
    end
end

@testset "Mixed experiment trajectories and ShootingLayer unions print" begin
    problem = ODEProblem((u, p, t) -> [-p[1] * u[1] + p[2]], [1.0], (0.0, 1.0), [0.7, 0.2])
    shooting = ShootingLayer(problem, Tsit5())
    free = (annotations = (Tunable(1; kind = Val(:variable)) => [0.0], Tunable(2) => nothing),)
    fixed = (
        annotations = (
            Tunable(1; kind = Val(:variable), default = [2.0, 1.0]) => [0.0, 0.5],
            Constant(2; default = 0.3) => nothing,
        ),
    )
    experiments = Experiments(problem; controls = [2], experiments = (a = free, b = fixed))
    ps, st = LuxCore.setup(Xoshiro(1), experiments)
    trajectories, _ = shooting(experiments, ps, st)
    @test eltype(trajectories) isa Union
    @test string(typeof(trajectories[1])) == "Trajectory{}"
    @test string(Trajectory) == "Trajectory"
    printed_union = sprint(show, eltype(trajectories))
    @test startswith(printed_union, "Union{")
    @test occursin("Trajectory", printed_union)
    printed_union_plain = sprint(show, MIME("text/plain"), eltype(trajectories))
    @test occursin("Trajectory", printed_union_plain)
    printed_vector = sprint(show, trajectories)
    @test occursin("Vector{", printed_vector)
    printed_vector_plain = sprint(show, MIME("text/plain"), trajectories)
    @test occursin("Trajectory", printed_vector_plain)

    problem32 = ODEProblem((u, p, t) -> [-p[1] * u[1] + p[2]], [1.0f0], (0.0f0, 1.0f0), [0.7f0, 0.2f0])
    shooting32 = ShootingLayer(problem32, Tsit5())
    @test string(typeof(shooting)) == "ShootingLayer{}"
    @test string(ShootingLayer) == "ShootingLayer"
    layer_union = Union{typeof(shooting), typeof(shooting32)}
    @test layer_union isa Union
    printed_layers = sprint(show, layer_union)
    @test startswith(printed_layers, "Union{")
    @test occursin("ShootingLayer", printed_layers)
    printed_layers_plain = sprint(show, MIME("text/plain"), layer_union)
    @test occursin("ShootingLayer", printed_layers_plain)
end

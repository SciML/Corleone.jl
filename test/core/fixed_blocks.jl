using Corleone, LuxCore, OrdinaryDiffEqTsit5, Random, Test, ComponentArrays, SciMLBase
using ForwardDiff, ReverseDiff, Zygote
using DiffEqBase: SensitivityADPassThrough

# Several fixed parameters without a time grid share one `FixedBlock` holding their
# values as a vector in Lux state, so the layer type does not grow with the number of
# fixed parameters (e.g. fixed network weights of hybrid models). A single fixed
# parameter keeps its `FixedLayer` layout.

@testset "Fixed block: layout, values and promotion" begin
    p0 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    problem = ODEProblem((u, p, t) -> zeros(1), [0.0], (0.0, 4.0), p0)
    layer = Parameter(
        problem, Tunable(1; kind = Val(:parameter), default = [10.0, 11.0]) => [2.0],
        Constant(6; kind = Val(:parameter), default = 60.0) => nothing;
        fixed = [2, 4, 5],
    )
    @test keys(layer.parameters) == (:p₁, :p₂, :p₃)
    @test layer.parameters.p₂ isa Corleone.FixedBlock
    @test length(layer.parameters.p₂) == 4
    @test layer.indices == ([1], [2, 4, 5, 6], [3])
    ps, st = LuxCore.setup(MersenneTwister(1), layer)
    @test ps.parameters.p₂ == (;)
    @test st.parameters.p₂.values == [2.0, 4.0, 5.0, 60.0]
    @test LuxCore.parameterlength(layer) == 3
    @test Corleone.get_timestops(layer, ps, st, Float64) == [2.0]
    for (t, first_value) in ((0.0, 10.0), (3.0, 11.0))
        value, next_st = layer(t, ps, st)
        @test value == [first_value, 2.0, 3.0, 4.0, 5.0, 60.0]
        @test value isa Vector{Float64}
        @test next_st.parameters.p₂ === st.parameters.p₂
        @test (@inferred layer(t, ps, st)) == (value, next_st)
    end
    # Dual tunables promote the whole output; fixed entries carry zero partials.
    parameters = ComponentArray(ps)
    axes = getaxes(parameters)
    q = collect(parameters)
    output(x, t) = first(layer(t, ComponentArray(x, axes), st))
    weights = collect(1.0:6.0)
    jac = ForwardDiff.jacobian(x -> output(x, 3.0), q)
    @test size(jac) == (6, 3)
    @test count(!iszero, jac) == 2
    @test jac[1, 2] == 1.0 && jac[3, 3] == 1.0
    # Reverse mode through the block assembly.
    for t in (0.0, 3.0)
        loss(x) = sum(weights .* output(x, t))
        dq = only(Zygote.gradient(loss, q))
        @test dq ≈ ForwardDiff.gradient(loss, q)
        @test ReverseDiff.gradient(loss, q) ≈ dq
    end

    # One fixed parameter keeps its FixedLayer member in the shared group.
    single = Parameter(problem; fixed = [3])
    @test keys(single.parameters) == (:p₁,)
    @test single.parameters.p₁.parameter.p₃ isa Corleone.FixedLayer
    sps, sst = LuxCore.setup(MersenneTwister(1), single)
    @test first(single(0.0, sps, sst)) == p0

    # Only fixed parameters: one block, no scalar children.
    only_block = Parameter(problem; fixed = 1:6)
    @test length(only_block.parameters) == 1
    ops, ost = LuxCore.setup(MersenneTwister(1), only_block)
    @test first(only_block(0.0, ops, ost)) == p0
end

@testset "Fixed block: segments, constraints and dependencies" begin
    problem = ODEProblem((u, p, t) -> [p[1] + p[2] + p[3] + p[4]], [0.0], (0.0, 4.0), [1.0, 2.0, 3.0, 4.0])
    layer = ShootingLayer(
        problem, Tsit5(), Tunable(1; kind = Val(:variable)) => [2.0],
        Tunable(1; kind = Val(:parameter), default = [1.0, 1.5]) => [1.0];
        fixed_parameters = [2, 3],
    )
    @test layer.parameter.parameters.p₂ isa Corleone.FixedBlock
    ps, st = LuxCore.setup(MersenneTwister(1), layer)
    expanded, state = add_parameter_segments!(layer, ps, st)
    @test state.parameter.parameters.p₂ === st.parameter.parameters.p₂
    @test expanded.parameter.parameters.p₁.parameter.ps == [1.0, 1.5, 1.5]
    entries = Corleone.parameter_constraint_entries(layer.parameter, expanded.parameter, state.parameter)
    @test map(entry -> entry.fixed, entries) == [false, true, true, false]
    @test entries[1].inserted == [3]
    # One state matching constraint and one continuity constraint for each tunable
    # parameter (p₁, p₄) split at the reset; the fixed block adds none.
    @test get_number_of_shooting_constraints(layer, expanded, state) == 3
    traj, _ = layer(nothing, expanded, state)
    # p = [1.0 then 1.5, 2, 3, 4]: the free reset at 2.0 starts at its default 0.
    @test last(traj.u)[1] ≈ 2.0 * (1.5 + 9.0) rtol = 1.0e-8
end

@testset "Fixed block: solves and gradients" begin
    n = 5
    function decay!(du, u, p, t)
        du .= -p[1] .* u .+ sum(p[2:end])
        return nothing
    end
    function decay_layer(pass_through)
        f = pass_through ? ODEFunction{true, SciMLBase.FullSpecialize}(decay!) : ODEFunction(decay!)
        kwargs = pass_through ? (; sensealg = SensitivityADPassThrough()) : (;)
        problem = ODEProblem(f, [1.0], (0.0, 2.0), vcat(0.3, fill(0.1, n)); abstol = 1.0e-11, reltol = 1.0e-11, kwargs...)
        return ShootingLayer(problem, Tsit5(); fixed_parameters = collect(2:(n + 1)))
    end
    # analytic: u(T) = c/p + (u0 - c/p) exp(-p T) with c = 0.1 n
    p, c, T = 0.3, 0.1 * n, 2.0
    total = c / p + (1.0 - c / p) * exp(-p * T)
    dtotal = -c / p^2 + c / p^2 * exp(-p * T) - (1.0 - c / p) * T * exp(-p * T)
    for (pass_through, backend) in ((false, :ForwardDiff), (true, :ReverseDiff))
        layer = decay_layer(pass_through)
        @test any(child -> child isa Corleone.FixedBlock, values(layer.parameter.parameters))
        ps, st = LuxCore.setup(MersenneTwister(1), layer)
        parameters = ComponentArray(ps)
        @test length(parameters) == 1
        axes = getaxes(parameters)
        loss(q) = only(last(first(layer(nothing, ComponentArray(q, axes), st)).u))
        q = collect(parameters)
        @test loss(q) ≈ total rtol = 1.0e-8
        gradient = backend === :ForwardDiff ? ForwardDiff.gradient(loss, q) : ReverseDiff.gradient(loss, q)
        @test only(gradient) ≈ dtotal rtol = 1.0e-6
    end
end

@testset "Fixed block: experiments" begin
    problem = ODEProblem((u, p, t) -> [-p[1] * u[1] + p[2] + p[3] + p[4]], [1.0], (0.0, 1.0), [0.5, 0.1, 0.2, 0.3])
    base = ShootingLayer(problem, Tsit5(); fixed_parameters = [2, 3, 4])
    @test length(base.parameter.parameters.p₂) == 3
    # Experiments regroup the shared parameters and keep the block.
    batch = Experiments(
        base, (
            a = (annotations = (),),
            b = (annotations = (Tunable(1; kind = Val(:variable), default = 2.0) => [0.0],),),
        )
    )
    ps, st = LuxCore.setup(Xoshiro(1), batch)
    y, _ = base(batch, ps, st)
    decay(u0) = 0.6 / 0.5 + (u0 - 0.6 / 0.5) * exp(-0.5)
    @test only(last(y[1].u)) ≈ decay(1.0) rtol = 1.0e-6
    @test only(last(y[2].u)) ≈ decay(2.0) rtol = 1.0e-6
end

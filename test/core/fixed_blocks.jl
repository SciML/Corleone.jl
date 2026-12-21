using Corleone, LuxCore, OrdinaryDiffEqTsit5, Random, Test, ComponentArrays, SciMLBase
using ForwardDiff, ReverseDiff, Zygote
using DiffEqBase: SensitivityADPassThrough

# Two or more fixed parameters without a definition are held as one parameter block, so
# the layer type does not grow with their number (e.g. fixed network weights of hybrid
# models). A single fixed parameter keeps its `FixedLayer` layout.

@testset "Automatic fixed block: layout, values and promotion" begin
    p0 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    problem = ODEProblem((u, p, t) -> zeros(1), [0.0], (0.0, 4.0), p0)
    layer = Parameter(problem, Tunable(1; kind = Val(:parameter), default = [10.0, 11.0]) => [2.0]; fixed = [2, 4, 5])
    @test keys(layer.parameters) == (:p₁, :p₃, :p₂)
    block = layer.parameters.p₂
    @test block isa Corleone.FixedLayer && block.layer isa Corleone.VectorParameter
    @test layer.indices == ([1], [3, 6], [2, 4, 5])
    ps, st = LuxCore.setup(MersenneTwister(1), layer)
    @test isempty(ps.parameters.p₂)
    @test LuxCore.parameterlength(layer) == 4
    for (t, first_value) in ((0.0, 10.0), (3.0, 11.0))
        value, _ = layer(t, ps, st)
        @test value == [first_value, 2.0, 3.0, 4.0, 5.0, 6.0]
        @test value isa Vector{Float64}
    end
    # Dual tunables promote the whole output; the fixed entries carry zero partials.
    parameters = ComponentArray(ps)
    axes = getaxes(parameters)
    q = collect(parameters)
    output(x, t) = first(layer(t, ComponentArray(x, axes), st))
    weights = collect(1.0:6.0)
    for t in (0.0, 3.0)
        loss(x) = sum(weights .* output(x, t))
        dq = only(Zygote.gradient(loss, q))
        @test dq ≈ ForwardDiff.gradient(loss, q)
        @test ReverseDiff.gradient(loss, q) ≈ dq
    end

    # One fixed parameter keeps its FixedLayer member in the shared group.
    single = Parameter(problem; fixed = [3])
    @test keys(single.parameters) == (:p₁,)
    sps, sst = LuxCore.setup(MersenneTwister(1), single)
    @test first(single(0.0, sps, sst)) == p0

    # Explicit definitions and blocks are never absorbed into the automatic block.
    explicit = Parameter(problem, Constant(2; default = 20.0) => nothing, ParameterBlock(:w, Tunable([3, 4])); fixed = [2, 5, 6])
    @test explicit.indices[findfirst(==(:w), keys(explicit.parameters))] == [3, 4]
    eps, est = LuxCore.setup(MersenneTwister(1), explicit)
    @test first(explicit(0.0, eps, est)) == [1.0, 20.0, 3.0, 4.0, 5.0, 6.0]

    # Only fixed parameters: one block, no scalar children.
    only_block = Parameter(problem; fixed = 1:6)
    @test length(only_block.parameters) == 1
    ops, ost = LuxCore.setup(MersenneTwister(1), only_block)
    @test first(only_block(0.0, ops, ost)) == p0
end

@testset "Automatic fixed block: solves and gradients" begin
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
        @test any(child -> child isa Corleone.FixedLayer && child.layer isa Corleone.VectorParameter, values(layer.parameter.parameters))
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

@testset "Automatic fixed block: experiments" begin
    problem = ODEProblem((u, p, t) -> [-p[1] * u[1] + p[2] + p[3] + p[4]], [1.0], (0.0, 1.0), [0.5, 0.1, 0.2, 0.3])
    base = ShootingLayer(problem, Tsit5(); fixed_parameters = [2, 3, 4])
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

@testset "Automatic fixed block: forward pass is inferred" begin
    # `Parameter(prob, ...)` assembles its blocks and groups in `Any` collections, so the
    # constructor itself is not inferred (it depends on runtime values). The layer it
    # returns has a concrete type, so the forward pass must be inferred, for plain and
    # dual-valued parameters and independent of the number of fixed parameters.
    rhs!(du, u, p, t) = (du[1] = -sum(p) * u[1] + p[1]; du[2] = u[1] - p[2] * u[2]; nothing)
    control = Tunable(1; default = zeros(4), lowerbound = 0.0, upperbound = 1.0) => [0.5, 1.0, 1.5]
    function build(n, definitions...; fixed)
        problem = ODEProblem(rhs!, [1.0, 0.5], (0.0, 2.0), fill(0.3, n))
        return ShootingLayer(problem, Tsit5(), control, definitions...; fixed_parameters = fixed)
    end
    # The layer type does not grow with the number of fixed parameters.
    @test typeof(build(6; fixed = 2:6)) === typeof(build(60; fixed = 2:60))

    cases = (
        "automatic block" => build(6; fixed = 2:6),
        "no fixed parameters" => build(6; fixed = Int[]),
        "one fixed parameter" => build(6; fixed = [6]),
        "explicit and automatic block" => build(8, ParameterBlock(:w, Tunable([3, 4])); fixed = 5:8),
    )
    for (name, layer) in cases
        @testset "$name" begin
            @test isconcretetype(typeof(layer))
            ps, st = LuxCore.setup(MersenneTwister(1), layer)
            parameters = ComponentArray(ps)
            dual = ComponentArray(ForwardDiff.Dual.(collect(parameters), 1.0), getaxes(parameters))
            # The parameter layer alone, as the segment solver calls it ...
            @inferred layer.parameter(0.0, ps.parameter, st.parameter)
            @inferred layer.parameter(0.0, dual.parameter, st.parameter)
            # ... and the whole forward pass.
            trajectory, _ = @inferred layer(nothing, ps, st)
            @test trajectory isa Trajectory
            @inferred layer(nothing, dual, st)
        end
    end
end

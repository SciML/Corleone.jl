using Corleone, LuxCore, OrdinaryDiffEqTsit5, Random, Test, ComponentArrays, SciMLBase
using ForwardDiff, ReverseDiff, Zygote
using DiffEqBase: SensitivityADPassThrough

# Variables without an initial-condition definition share one pass-through block, so the
# layer type does not grow with the number of states (compile time and memory of large
# systems, e.g. sensitivity-augmented OED problems). A single undefined variable keeps
# its scalar pass-through layout.

@testset "Pass-through block: layout, values and activity" begin
    problem = ODEProblem((u, p, t) -> zeros(5), collect(1.0:5.0), (0.0, 4.0), [0.0])
    layer = InitialConditions(problem, Tunable(3; default = 30.0) => [1.0], Constant(5; default = 50.0) => [2.0])
    @test keys(layer.initialconditions) == (:u₁, :u₃, :u₅)
    @test layer.initialconditions.u₁ isa Corleone.PassThrough
    @test layer.initialconditions.u₁.length == 3
    @test layer.indices == ([1, 2, 4], [3], [5])
    ps, st = LuxCore.setup(MersenneTwister(1), layer)
    @test ps.initialconditions.u₁ == (;)
    @test LuxCore.parameterlength(layer) == 1
    @test Corleone.get_timestops(layer, ps, st, Float64) == [1.0, 2.0]
    incoming = [1.0, 2.0, 3.0, 4.0, 5.0]
    for (t, expected, residuals, active) in (
            (0.0, incoming, Float64[], falses(5)),
            (1.0, [1.0, 2.0, 30.0, 4.0, 5.0], [27.0], [false, false, true, false, false]),
            (2.0, [1.0, 2.0, 3.0, 4.0, 50.0], Float64[], falses(5)),
        )
        (value, residual), next_st = layer((incoming, t), ps, st)
        @test value == expected
        @test value isa Vector{Float64}
        @test residual == residuals
        @test next_st.active == active
        @test incoming == [1.0, 2.0, 3.0, 4.0, 5.0]
    end
    # Dual incoming values promote the whole output, pass-through entries included.
    dual = ForwardDiff.Dual.(incoming, 1.0)
    (value, _), _ = layer((dual, 1.0), ps, st)
    @test eltype(value) <: ForwardDiff.Dual
    @test ForwardDiff.value.(value) == [1.0, 2.0, 30.0, 4.0, 5.0]
    @test ForwardDiff.partials.(value, 1) == [1.0, 1.0, 0.0, 1.0, 1.0]

    # Reverse mode through the block assembly: d/d(incoming, ps) of a weighted sum.
    weights = [1.0, 2.0, 3.0, 4.0, 5.0]
    axes = getaxes(ComponentArray(ps))
    for t in (0.0, 1.0)
        layer_loss(x, q) = sum(weights .* first(first(layer((x, t), ComponentArray(q, axes), st))))
        q = collect(ComponentArray(ps))
        dx, dq = Zygote.gradient(layer_loss, incoming, q)
        @test dx ≈ (t == 1.0 ? [1.0, 2.0, 0.0, 4.0, 5.0] : weights)
        @test something(dq, [0.0]) ≈ [t == 1.0 ? 3.0 : 0.0]
        @test ReverseDiff.gradient(x -> layer_loss(x, q), incoming) ≈ dx
    end

    # Only undefined variables: one block, no scalar children.
    only_block = InitialConditions(problem)
    @test length(only_block.initialconditions) == 1
    ps0, st0 = LuxCore.setup(MersenneTwister(1), only_block)
    (value, residual), _ = only_block((incoming, 0.0), ps0, st0)
    @test value == incoming
    @test isempty(residual)

    # One undefined variable keeps the scalar layout.
    scalar = InitialConditions(ODEProblem((u, p, t) -> zeros(2), [1.0, 2.0], (0.0, 1.0), [0.0]), Tunable(1) => [0.0])
    @test scalar.initialconditions.u₂ isa Corleone.PassThrough
    @test isnothing(scalar.initialconditions.u₂.length)
end

@testset "Pass-through block: solves and gradients" begin
    n = 6
    function decay!(du, u, p, t)
        du .= -p[1] .* u
        return nothing
    end
    # ReverseDiff uses the pass-through route (docs/src/automatic_differentiation.md).
    # Zygote through full solves needs SciMLSensitivity (Differentiation group); here it
    # is checked on the initial-condition layer alone (first testset).
    function decay_layer(pass_through)
        f = pass_through ? ODEFunction{true, SciMLBase.FullSpecialize}(decay!) : ODEFunction(decay!)
        kwargs = pass_through ? (; sensealg = SensitivityADPassThrough()) : (;)
        problem = ODEProblem(f, collect(1.0:n), (0.0, 2.0), [0.3]; abstol = 1.0e-11, reltol = 1.0e-11, kwargs...)
        return ShootingLayer(
            problem, Tsit5(),
            Tunable(2; kind = Val(:variable), default = 5.0) => [0.0],
            Tunable(1; kind = Val(:parameter), default = 0.3) => nothing,
        )
    end
    # analytic: sum(u0 with u0[2] = x2) * exp(-2p)
    x2, p = 5.0, 0.3
    total = (sum(1.0:n) - 2.0 + x2) * exp(-2p)
    for (pass_through, backends) in ((false, (:ForwardDiff,)), (true, (:ReverseDiff,)))
        layer = decay_layer(pass_through)
        @test length(layer.initialcondition.initialconditions) == 2
        ps, st = LuxCore.setup(MersenneTwister(1), layer)
        parameters = ComponentArray(ps)
        axes = getaxes(parameters)
        loss(q) = sum(last(first(layer(nothing, ComponentArray(q, axes), st)).u))
        q = collect(parameters)
        @test loss(q) ≈ total rtol = 1.0e-8
        analytic = zeros(length(q))
        labels = ComponentArrays.labels(parameters)
        analytic[only(findall(label -> startswith(label, "initialcondition"), labels))] = exp(-2p)
        analytic[only(findall(label -> startswith(label, "parameter"), labels))] = -2 * total
        for backend in backends
            gradient = backend === :ForwardDiff ? ForwardDiff.gradient(loss, q) : ReverseDiff.gradient(loss, q)
            @test gradient ≈ analytic rtol = 1.0e-6
        end
    end
end

@testset "Pass-through block: experiments and legacy lifting" begin
    n = 4
    problem = ODEProblem((u, p, t) -> -p[1] .* u, ones(n), (0.0, 1.0), [0.5])
    base = ShootingLayer(problem, Tsit5(), Tunable(1; kind = Val(:variable), default = 1.0) => [0.0])
    @test base.initialcondition.initialconditions.u₂.length == n - 1
    # A local initial condition for a variable of the global block splits it.
    batch = Experiments(
        base, (
            a = (annotations = (),),
            b = (annotations = (Tunable(3; kind = Val(:variable), default = 2.0) => [0.0],),),
        )
    )
    ps, st = LuxCore.setup(Xoshiro(1), batch)
    y, _ = base(batch, ps, st)
    @test first(y[1].u) ≈ ones(n)
    @test first(y[2].u) ≈ [1.0, 1.0, 2.0, 1.0]
    @test last(y[2].u) ≈ [1.0, 1.0, 2.0, 1.0] .* exp(-0.5) rtol = 1.0e-6

    lifted = @test_deprecated MultipleShootingLayer(base, 0.5)
    lps, lst = LuxCore.setup(Xoshiro(1), lifted)
    @test get_number_of_shooting_constraints(lifted, lps, lst) == n
    traj, _ = lifted(nothing, lps, lst)
    @test first(traj.u) ≈ ones(n)
end

@testset "Pass-through block next to a parameter block" begin
    # A ParameterBlock (parameters) and a pass-through block (initials) in one layer.
    function rhs!(du, u, p, t)
        du[1] = -p[1] * u[1] + p[2] * u[2] + p[3]
        du[2] = -p[4] * u[2]
        du[3] = u[1] - u[3]
        return nothing
    end
    problem = ODEProblem(
        ODEFunction{true, SciMLBase.FullSpecialize}(rhs!), [1.0, 2.0, 3.0], (0.0, 1.0), [0.3, 0.2, 0.1, 0.4];
        sensealg = SensitivityADPassThrough(), abstol = 1.0e-10, reltol = 1.0e-10
    )
    layer = ShootingLayer(
        problem, Tsit5(), ParameterBlock(:w, Tunable([2, 3]; default = [0.25, 0.15])), Tunable(1) => nothing
    )
    @test any(Corleone.is_passthrough_block, values(layer.initialcondition.initialconditions))
    @test any(child -> child isa Corleone.VectorParameter, values(layer.parameter.parameters))
    ps, st = LuxCore.setup(MersenneTwister(1), layer)
    parameters = ComponentArray(ps)
    ax = getaxes(parameters)
    q = collect(parameters)
    loss(x) = sum(abs2, last(first(layer(nothing, ComponentArray(x, ax), st)).u))
    g = ForwardDiff.gradient(loss, q)
    @test ReverseDiff.gradient(loss, q) ≈ g
end

@testset "Legacy lifting preserves each pass-through initial value" begin
    initial = [1.0, 2.0, 3.0, 4.0]
    problem = ODEProblem((u, p, t) -> zero(u), initial, (0.0, 1.0), Float64[])
    layer = @test_deprecated MultipleShootingLayer(problem, Tsit5(), 0.5)
    ps, st = LuxCore.setup(Xoshiro(1), layer)
    parameters = ps.initialcondition.initialconditions.u₁.parameter
    @test [only(child.ps) for child in values(parameters)] == initial
    trajectory, _ = layer(nothing, ps, st)
    @test last(trajectory.u) ≈ initial
    @test only(trajectory.residuals[2:end]) ≈ zeros(4)
end

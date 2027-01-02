using Test, Corleone, LuxCore, Random, ComponentArrays, SparseArrays
using SciMLBase, OrdinaryDiffEqTsit5, ForwardDiff, ReverseDiff, Zygote
using DiffEqBase: SensitivityADPassThrough
using Distributions: Normal, logpdf

function block_rhs!(du, u, p, t)
    du[1] = -p[1] * u[1] + p[2] * p[3] - p[4]
    return nothing
end

const block_problem = ODEProblem(
    ODEFunction{true, SciMLBase.FullSpecialize}(block_rhs!), [1.0], (0.0, 1.0), [0.7, 0.2, 0.5, 0.1];
    sensealg = SensitivityADPassThrough(), abstol = 1.0e-10, reltol = 1.0e-10
)
const block_prior = Normal(0.0, 1.0)
block_annotation(; kwargs...) = ParameterBlock(
    :w, Tunable([2, 4]; default = [0.3, 0.05], lowerbound = -1.0, upperbound = 1.0, prior = block_prior, kwargs...)
)

@testset "Parameter blocks store one vector" begin
    layer = ShootingLayer(
        block_problem, Tsit5(), Tunable(1) => nothing, block_annotation() => nothing,
        Tunable(1; kind = Val(:variable)) => [0.0, 0.5]; controls = [3]
    )
    ps, st = LuxCore.setup(Xoshiro(1), layer)
    @test keys(ps.parameter.parameters) == (:p₁, :w)
    @test ps.parameter.parameters.w == (; ps = [0.3, 0.05])
    @test layer.parameter.indices == ([1, 3], [2, 4])
    @test layer.parameter.parameters.w isa Corleone.VectorParameter
    @test LuxCore.parameterlength(layer.parameter) == 4
    @test first(layer.parameter(0.0, ps.parameter, st.parameter)) == [0.7, 0.3, 0.5, 0.05]
    @test first(layer.parameter(0.0, ComponentArray(ps).parameter, st.parameter)) == [0.7, 0.3, 0.5, 0.05]
    @test isempty(Corleone.get_timestops(layer.parameter, nothing, st.parameter))

    lower = Corleone.get_lower_bound(layer, ps, st).parameter.parameters
    upper = Corleone.get_upper_bound(layer, ps, st).parameter.parameters
    @test lower.w.ps == [-1.0, -1.0]
    @test upper.w.ps == [1.0, 1.0]
    @test Corleone.get_integrality(layer, ps, st).parameter.parameters.w.ps == [false, false]
    @test log_prior(layer, ps, st) ≈ logpdf(block_prior, 0.3) + logpdf(block_prior, 0.05)

    symbols = ShootingLayer(block_problem, Tsit5(), ParameterBlock(:w, Tunable([:p₂, :p₄]; default = 0.1)))
    symbol_ps, symbol_st = LuxCore.setup(Xoshiro(1), symbols)
    @test symbols.parameter.indices[end] == [2, 4]
    @test first(symbols.parameter(0.0, symbol_ps.parameter, symbol_st.parameter)) == [0.7, 0.1, 0.5, 0.1]

    # Without a default, the block keeps the problem's values.
    inherited = ShootingLayer(block_problem, Tsit5(), ParameterBlock(:w, Tunable(2:4)))
    inherited_ps, _ = LuxCore.setup(Xoshiro(1), inherited)
    @test inherited_ps.parameter.parameters.w.ps == [0.2, 0.5, 0.1]
end

@testset "Fixed parameter blocks" begin
    for layer in (
            ShootingLayer(block_problem, Tsit5(), ParameterBlock(:w, Constant([2, 4]; default = 0.0))),
            ShootingLayer(block_problem, Tsit5(), ParameterBlock(:w, Tunable([2, 4]; default = 0.0)); fixed_parameters = [2, 4]),
        )
        ps, st = LuxCore.setup(Xoshiro(1), layer)
        @test layer.parameter.parameters.w isa Corleone.FixedLayer
        @test isempty(ps.parameter.parameters.w)
        @test first(layer.parameter(0.0, ps.parameter, st.parameter)) == [0.7, 0.0, 0.5, 0.0]
        @test LuxCore.parameterlength(layer) == 2 # p₁ and p₃
        @test log_prior(layer, ps, st) == 0.0
    end
end

@testset "Invalid parameter blocks" begin
    shoot(definitions...; kwargs...) = ShootingLayer(block_problem, Tsit5(), definitions...; kwargs...)
    @test_throws ArgumentError shoot(block_annotation() => [0.5])
    @test_throws ArgumentError shoot(block_annotation(), Tunable(2) => nothing)
    @test_throws ArgumentError shoot(block_annotation(), ParameterBlock(:v, Tunable([4, 1])))
    @test_throws ArgumentError shoot(ParameterBlock(:w, Tunable([2, 2])))
    @test_throws ArgumentError shoot(ParameterBlock(:w, Tunable([2, 5])))
    @test_throws ArgumentError shoot(ParameterBlock(:p₁, Tunable([2, 4])))
    @test_throws ArgumentError shoot(ParameterBlock(:w, Tunable([2, 4]; integer = true)))
    @test_throws ArgumentError shoot(ParameterBlock(:w, Tunable([2, 4]; kind = Val(:variable))))
    @test_throws ArgumentError shoot(ParameterBlock(:w, Tunable([2, 4]; lowerbound = 1.0, upperbound = 0.0)))
    @test_throws ArgumentError shoot(ParameterBlock(:w, Tunable([2, 4]; default = 2.0, upperbound = 1.0)))
    @test_throws ArgumentError shoot(ParameterBlock(:w, Tunable([2, 4])); fixed_parameters = [2])
    @test_throws ArgumentError Experiments(block_problem, block_annotation() => nothing; controls = [2], experiments = (a = (;),))
    layer = shoot(block_annotation(), Tunable(1) => [0.5])
    ps, st = LuxCore.setup(Xoshiro(1), layer)
    @test_throws ArgumentError adapt_timegrid!(layer, ps, st, 2 => [0.25], 4 => [0.25])
    # Vector defaults are checked against the block size during setup.
    wrong = shoot(ParameterBlock(:w, Tunable([2, 4]; default = [0.1, 0.2, 0.3])))
    @test_throws DimensionMismatch LuxCore.setup(Xoshiro(1), wrong)
end

@testset "Parameter block differentiation" begin
    layer = ShootingLayer(
        block_problem, Tsit5(), Tunable(1) => nothing, block_annotation() => nothing,
        Tunable(1; kind = Val(:variable)) => [0.0, 0.5]
    )
    ps, st = LuxCore.setup(Xoshiro(1), layer)
    q = ComponentArray(ps)
    axes = getaxes(q)
    packing(x) = sum(abs2, first(layer.parameter(0.3, ComponentArray(x, axes).parameter, st.parameter)))
    function loss(x)
        parameters = ComponentArray(x, axes)
        prediction, _ = layer(nothing, parameters, st)
        return sum(abs2, last(prediction.u)) + sum(abs2, shooting_constraints(prediction)) + log_prior(layer, parameters, st)
    end
    for input in (collect(q), collect(q) .+ 0.01)
        expected = ForwardDiff.gradient(packing, input)
        @test ReverseDiff.gradient(packing, input) ≈ expected
        @test only(Zygote.gradient(packing, input)) ≈ expected
        gradient = ForwardDiff.gradient(loss, input)
        @test all(!iszero, gradient[getaxes(q)[1][:parameter].idx][(end - 1):end])
        @test ReverseDiff.gradient(loss, input) ≈ gradient rtol = 1.0e-6 atol = 1.0e-8
    end
end

@testset "Parameter blocks with shooting segments" begin
    layer = ShootingLayer(
        block_problem, Tsit5(), Tunable(1) => [0.5], block_annotation() => nothing, Tunable(3) => nothing,
        Tunable(1; kind = Val(:variable)) => [0.0, 0.25, 0.75]
    )
    ps, st = LuxCore.setup(Xoshiro(1), layer)
    ps, st = add_parameter_segments!(layer, ps, st)
    @test ps.parameter.parameters.w.ps == [0.3, 0.05]
    @test length(ps.parameter.parameters.p₁.parameter.ps) == 4
    @test length(ps.parameter.parameters.p₃.parameter.ps) == 3
    prediction, _ = layer(nothing, ps, st)
    residuals = shooting_constraints(prediction)
    @test length(residuals) == Corleone.get_number_of_shooting_constraints(layer, ps, st) == 6
    @test residuals[3:end] == zeros(4)

    model = CorleoneDynamicOptProblem(
        layer, traj -> last(traj.u)[1], traj -> last(traj.u);
        ps, st, lcons = [-Inf], ucons = [Inf]
    )
    pattern = constraint_jacobian_sparsity(model)
    flat, rebuild = pack(default_vectorizer(), ps)
    ids = rebuild(collect(eachindex(flat)))
    block = ids.parameter.parameters.w.ps
    axes = getaxes(ComponentArray(ps))
    constraints(x) = shooting_constraints(first(layer(nothing, ComponentArray(x, axes), st)))
    jacobian = ForwardDiff.jacobian(constraints, collect(flat))
    @test all(pattern[2:end, :] .>= (jacobian .!= 0))
    @test all(pattern[2:3, block]) # Both matching residuals depend on the block.
    @test !any(pattern[4:end, block]) # Parameter equality residuals do not.
end

@testset "Experiment entry ordering" begin
    layer = ShootingLayer(
        block_problem, Tsit5(),
        ParameterBlock(:high, Tunable([4])),
        ParameterBlock(:low, Tunable([2, 3]))
    )

    @static if VERSION >= v"1.11"
        @test Base.ispublic(Corleone, :experiment_entries)
    end
    sorted = Corleone.experiment_entries(layer.parameter, layer.sys, false)
    stored = Corleone.experiment_entries(layer.parameter, layer.sys, false; sort_by_index = false)
    @test [entry.index for entry in sorted] == [1, 2, 4]
    @test [entry.index for entry in stored] == [1, 4, 2]
end

@testset "Parameter blocks in experiments" begin
    base = ShootingLayer(block_problem, Tsit5(), Tunable(1) => nothing, block_annotation() => nothing; controls = [3])
    batch = Experiments(
        base, (
            a = (annotations = Tunable(3) => nothing,),
            b = (annotations = Constant(3; default = 1.0) => nothing,),
        )
    )
    ps, st = LuxCore.setup(Xoshiro(1), batch)
    @test keys(ps.shared.parameter.parameters) == (:p₁, :w)
    @test ps.shared.parameter.parameters.w.ps == [0.3, 0.05]
    @test Corleone.get_lower_bound(batch, ps, st).shared.parameter.parameters.w.ps == [-1.0, -1.0]
    @test log_prior(batch, ps, st) ≈ logpdf(block_prior, 0.3) + logpdf(block_prior, 0.05)
    calls, _ = batch(nothing, ps, st)
    parameter = batch.configurations.b.parameter
    @test first(parameter(0.0, calls[2][1].parameter, calls[2][2].parameter)) == [0.7, 0.3, 1.0, 0.05]
    predictions, _ = base(batch, ps, st)
    @test length(predictions) == 2

    ps.shared.parameter.parameters.w.ps .= [0.4, -0.2]
    appended = append_experiment(batch, ps, st, :c => (annotations = Tunable(3) => nothing,))
    @test appended.ps.shared.parameter.parameters.w.ps == [0.4, -0.2]
    @test length(first(base(appended.layer, appended.ps, appended.st))) == 3

    q = ComponentArray(ps)
    axes = getaxes(q)
    loss(x) = sum(prediction -> sum(abs2, last(prediction.u)), first(base(batch, ComponentArray(x, axes), st)))
    @test ReverseDiff.gradient(loss, collect(q)) ≈ ForwardDiff.gradient(loss, collect(q)) rtol = 1.0e-6
end

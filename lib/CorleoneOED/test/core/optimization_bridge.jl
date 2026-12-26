using CorleoneOED, LuxCore, OrdinaryDiffEqTsit5, Random, ForwardDiff, LinearAlgebra, Test

# A native NamedTuple vectorizer exercises the contract independently of
# ComponentArrays and of the Optimization.jl solver frontend.
numeric_length(x::AbstractArray) = length(x)
numeric_length(x::NamedTuple) = sum(numeric_length, values(x); init = 0)
flatten_native(x::AbstractArray) = vec(x)
flatten_native(x::NamedTuple) = reduce(vcat, map(flatten_native, values(x)); init = Float64[])
restore_native(template::AbstractArray, q) = reshape(q, size(template))
function restore_native(template::NamedTuple, q)
    members = values(template)
    restored = map(ntuple(identity, length(members))) do i
        start = 1 + sum(numeric_length, members[1:(i - 1)]; init = 0)
        restore_native(members[i], view(q, start:(start + numeric_length(members[i]) - 1)))
    end
    return NamedTuple{keys(template)}(restored)
end
function Corleone.pack(::Val{:NativeOEDTest}, ps::NamedTuple)
    return collect(flatten_native(ps)), q -> restore_native(ps, q)
end

struct TraceCriterionForBridge <: AbstractCriterion end
(::TraceCriterionForBridge)(F::Symmetric) = tr(F)

problem = ODEProblem((u, p, t) -> p[1] .* u, [1.0], (0.0, 1.0), [-2.0]; abstol = 1.0e-11, reltol = 1.0e-11)
parameter = Tunable(1; default = -2.0, lowerbound = -3.0, upperbound = -1.0) => nothing
measurement = (
    ContinuousMeasurement(:density, [0.25, 0.75], (u, p, t) -> u[1]),
    DiscreteMeasurement(:events, [0.0, 0.5, 1.0], (u, p, t) -> u[1]),
)
layer = OEDLayer(problem, Tsit5(), parameter; measurements = measurement)

@testset "OED uses the core bridge with a native vectorizer" begin
    @test isnothing(Base.get_extension(CorleoneOED, :CorleoneOEDOptimizationExtension))
    for design in (layer, MultiExperimentLayer(layer, 2))
        ps, st = LuxCore.setup(Xoshiro(1), design)
        n = design isa OEDLayer ? 1 : 2
        budgets = repeat([0.5, 1.0], n)
        opt = CorleoneOED.SciMLBase.OptimizationProblem(
            design, TraceCriterionForBridge();
            ps, st, M = budgets, vectorize = Val(:NativeOEDTest), integer_weights = true
        )
        @test sum(opt.int) == 6n
        @test length(opt.int) == length(opt.u0) == 7n
        @test opt.ucons == budgets
        @test opt.lcons == zeros(2n)
        @test all(opt.lb .<= opt.u0 .<= opt.ub)
        q, reconstruct = pack(Val(:NativeOEDTest), ps)
        mask = reconstruct(Float64.(opt.int))
        masks = design isa OEDLayer ? (mask,) : values(mask.experiments)
        for experiment in masks
            parameters = experiment.parameter.parameters
            @test all(iszero, parameters.p₁.parameter.ps)
            @test all(isone, parameters.density.parameter.ps)
            @test all(isone, parameters.events.parameter.ps)
        end
        @test opt.f(q, st) ≈ tr(first(fisher_information(design, nothing, ps, st)))
        loss(q) = opt.f(q, st)
        gradient = ForwardDiff.gradient(loss, q)
        @test all(isfinite, gradient)
        finite = [(loss(q + 1.0e-5 * [j == i for j in eachindex(q)]) - loss(q - 1.0e-5 * [j == i for j in eachindex(q)])) / 2.0e-5 for i in eachindex(q)]
        @test gradient ≈ finite rtol = 1.0e-5
        updated = merge(st, (; F_init = 2one(st.F_init)))
        @test opt.f(q, updated) ≈ opt.f(q, st) + 2size(st.F_init, 1)
        prior_loss(value) = opt.f(q, merge(st, (; F_init = value * one(st.F_init))))
        @test ForwardDiff.derivative(prior_loss, 0.0) ≈ size(st.F_init, 1)
        buffer = zeros(2n)
        opt.f.cons(buffer, q, st)
        @test buffer ≈ sampling_sums(design, nothing, ps, st)
    end
end

@testset "Budget bounds use the shared single-constraint conventions" begin
    ps, st = LuxCore.setup(Xoshiro(3), layer)
    scalar = trajectory -> last(trajectory.u)[1]
    vector = trajectory -> last(trajectory.u)[1:1]
    for (callback, lower, upper) in (
            (scalar, 0.0, 1.0),
            (vector, [0.0], [1.0]),
            (vector, ([0.0],), ([1.0],)),
        )
        model = CorleoneDynamicOptProblem(
            layer, TraceCriterionForBridge(), callback;
            ps, st, M = [0.5, 1.0], lcons = lower, ucons = upper
        )
        @test model.lcons == [0.0, 0.0, 0.0]
        @test model.ucons == [1.0, 0.5, 1.0]
        @test optimization_constraints(model) ≈ [exp(-2), 1.0, 3.0]
    end
end

@testset "Multiple experiments share callback preparation and layout checks" begin
    multi = MultiExperimentLayer(layer, 2)
    ps, st = LuxCore.setup(Xoshiro(2), multi)
    scalar = trajectories -> last(trajectories.experiment_1.u)[1]
    inplace! = (res, trajectories) -> (res[1] = last(trajectories.experiment_2.u)[1]; :ignored)
    model = CorleoneDynamicOptProblem(
        multi, TraceCriterionForBridge(), scalar, inplace!;
        ps, st, M = fill(1.0, 4), lcons = [0.0, [0.0]], ucons = [1.0, [1.0]]
    )
    values = optimization_constraints(model)
    @test length(values) == 6
    @test values[1:2] ≈ fill(exp(-2), 2)
    @test values[3:end] ≈ [1.0, 3.0, 1.0, 3.0]
    buffer = similar(values)
    @test optimization_constraints!(buffer, model) ≈ values
    changed = deepcopy(st)
    push!(changed.experiments.experiment_1.timestops, 0.125)
    @test_throws ArgumentError optimization_objective(model, ps, changed)
    for (bounds, error) in (([0.0], DimensionMismatch), ("bounds", ArgumentError))
        @test_throws error CorleoneDynamicOptProblem(
            multi, TraceCriterionForBridge(), scalar, inplace!;
            ps, st, M = fill(1.0, 4), lcons = bounds, ucons = bounds
        )
    end
    @test_throws ArgumentError CorleoneDynamicOptProblem(multi, :(u₁(1.0)); ps, st)
end

@testset "Sampling budgets ignore switch times outside the problem span" begin
    outside = OEDLayer(
        problem, Tsit5(), Constant(1; default = -2.0) => [-1.0, 2.0];
        measurements = (ContinuousMeasurement(:density, Float64[], (u, p, t) -> u[1]),)
    )
    ps, st = LuxCore.setup(Xoshiro(1), outside)
    @test sampling_sums(outside, nothing, ps, st) == [1.0]
    trajectory, _ = outside(nothing, ps, st)
    @test sampling_sums(outside, trajectory) == [1.0]
    @test continuous_sampling_sums(outside, trajectory) == [1.0]
    model = CorleoneDynamicOptProblem(outside, FisherACriterion(); ps, st, M = [1.0])
    @test model.ucons == [1.0]
    @test optimization_constraints(model) == [1.0]

    # Switches inside the span still bound the intervals of the weight integral.
    mixed = OEDLayer(
        problem, Tsit5(), Constant(1; default = -2.0) => [-1.0, 0.0, 1.0, 2.0];
        measurements = (ContinuousMeasurement(:density, [0.25, 0.75], (u, p, t) -> u[1]),)
    )
    ps, st = LuxCore.setup(Xoshiro(1), mixed)
    ps.parameter.parameters.density.parameter.ps .= [1.0, 0.5, 0.0]
    @test sampling_sums(mixed, nothing, ps, st) == [0.5]
    trajectory, _ = mixed(nothing, ps, st)
    @test sampling_sums(mixed, trajectory) == [0.5]
    model = CorleoneDynamicOptProblem(mixed, FisherACriterion(); ps, st, M = [0.5])
    @test optimization_constraints(model) == [0.5]
end

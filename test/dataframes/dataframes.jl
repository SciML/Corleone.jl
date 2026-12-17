using Test, Corleone, DataFrames, LuxCore, OrdinaryDiffEqTsit5, Random

# DataFrames are Tables.jl tables; export goes through trajectories_table.
tabulate(trajectories; kwargs...) = DataFrame(trajectories_table(trajectories; kwargs...))

measurements = DataFrame(
    observableId = ["x", "x", "x", "x", "x", "offset"],
    experimentId = ["a", "b", "a", "a", "a", "a"],
    time = [1.0, 0.5, 0.0, 1.0, 1.0, 0.5],
    measurement = [3.5, 4.0, 1.5, 4.0, 4.5, 4.0],
    noiseParameters = Any[0.5, "2.0", missing, "", 1.5, 1.0],
    replicateId = [1, 1, 1, 2, 3, 1],
)
selectors = Dict("x" => 1, "offset" => ((u, p, t) -> u[1] + p[1]))
problem = ODEProblem((u, p, t) -> [p[1]], [1.0], (0.0, 2.0), [2.0])
layer = ShootingLayer(problem, Tsit5())
ps, st = LuxCore.setup(Xoshiro(1), layer)

@testset "Import and independent replicate residuals" begin
    original = copy(measurements)
    data = experiments_from_table(
        measurements; observables = selectors,
        initial_states = Dict(:a => [1.0], :b => [3.0])
    )
    @test keys(data) == (:a, :b)
    @test isequal(measurements, original)
    @test n_observations(data) == 6
    @test data.a.t == [0.0, 0.5, 1.0]
    @test all(o -> issorted(o.t) && allunique(o.t), data.a.observations)
    traj, _ = layer(data.a, ps, experiment_state(layer, data.a, st))
    @test residual(data.a, traj) ≈ [0.5, 1.0, 1.0, 1.0, 0.0]
    other, _ = layer(data.b, ps, experiment_state(layer, data.b, st))
    @test residual(data.b, other) ≈ [0.0] atol = 1.0e-12
    @test only(experiments_from_table(view(measurements, [2], :); observables = selectors)).t == [0.5]
    batch = Experiments(layer, data)
    bp, bs = LuxCore.setup(Xoshiro(2), batch)
    trajectories, _ = layer(batch, bp, bs)
    @test length(trajectories) == 2
    @test first(trajectories[2].u) == [3.0]
    raw = select(measurements[[1, 3], :], Not(:noiseParameters))
    raw.observableId .= "u₁"
    one = only(experiments_from_table(raw))
    @test only(one.observations).selector == :u₁
    @test isnothing(only(one.observations).σ)
    @test only(experiments_from_table(raw; observables = (u₁ = 1,))).observations[1].selector == 1
end

@testset "Signed zero times are replicates of zero" begin
    # u(t) = 1 + 2t, so the residuals are the row numbers.
    frame = DataFrame(
        observableId = fill("x", 4), experimentId = fill("a", 4),
        time = [1.0, 0.0, -0.0, 1.0], measurement = [4.0, 3.0, 4.0, 7.0],
    )
    data = only(experiments_from_table(frame; observables = Dict("x" => 1)))
    @test [o.t for o in data.observations] == [[0.0, 1.0], [0.0, 1.0]]
    traj, _ = layer(data, ps, experiment_state(layer, data, st))
    @test residual(data, traj) ≈ [2.0, 1.0, 3.0, 4.0]
end

@testset "Export and round trip" begin
    traj, _ = layer(nothing, ps, merge(st, (; saveat = [0.0, 0.5, 1.0, 2.0])))
    frame = tabulate(traj; experiment_id = "a")
    @test names(frame) == ["observableId", "experimentId", "time", "simulation", "sampleIndex", "resetSide"]
    @test frame.observableId == fill("u₁", length(traj.t))
    @test tabulate([traj]; experiment_ids = ["a"]) == frame
    # Vectors keep the generic DataFrames row-table constructor.
    for table in (DataFrame([traj]), DataFrame([traj]; copycols = false))
        @test nrow(table) == 1
        @test only(table.t) == traj.t
    end
    @test frame.time == traj.t
    @test frame.simulation ≈ first.(traj.u)
    @test frame.sampleIndex == collect(eachindex(traj.t))
    @test all(==("none"), frame.resetSide)
    callback = tabulate(traj; observables = selectors)
    @test callback.simulation[callback.observableId .== "x"] ≈ first.(traj.u)
    @test callback.simulation[callback.observableId .== "offset"] ≈ first.(traj.u) .+ 2
    @test tabulate(traj; observables = [:x => :u₁]).observableId == fill("x", length(traj.t))
    many = tabulate((a = traj, b = traj))
    @test unique(many.experimentId) == ["a", "b"]
    @test unique(tabulate([traj, traj]).experimentId) == ["experiment1", "experiment2"]
    @test unique(tabulate((traj, traj); experiment_ids = [:c, :d]).experimentId) == ["c", "d"]
    data = experiments_from_table(rename(many, :simulation => :measurement))
    @test n_observations(data) == 2length(traj.t)
    @test residual(data.a, traj) ≈ zeros(length(traj.t))
    expression_data = experiments_from_table(
        rename(frame, :simulation => :measurement);
        observables = Dict("u₁" => :(u₁))
    )
    @test only(expression_data.a.observations).selector == :(u₁)
    @test tabulate(traj; observables = (x = 1,)).simulation == frame.simulation
    @test_throws ArgumentError tabulate(traj; observables = Dict("x" => :unknown))
end

@testset "Both reset samples survive export" begin
    reset_layer = ShootingLayer(
        problem, Tsit5(),
        Constant(1; kind = Val(:variable), default = 10.0) => [1.0]
    )
    rp, rs = LuxCore.setup(Xoshiro(3), reset_layer)
    traj, _ = reset_layer(nothing, rp, rs)
    frame = tabulate(traj)
    k = only(traj.reset_indices)
    @test frame.time[k - 1] == frame.time[k] == 1.0
    @test frame.simulation[k - 1] ≈ 3.0
    @test frame.simulation[k] ≈ 10.0
    @test frame.resetSide[(k - 1):k] == ["incoming", "outgoing"]
    @test frame.sampleIndex[(k - 1):k] == [k - 1, k]
end

@testset "Validation" begin
    @test Base.get_extension(Corleone, :CorleoneDataFramesExtension) !== nothing
    @test Base.get_extension(Corleone, :CorleoneTablesExtension) !== nothing
    @test_throws ArgumentError experiments_from_table(DataFrame())
    @test_throws ArgumentError experiments_from_table(measurements[1:0, :])
    @test_throws ArgumentError experiments_from_table(measurements; observables = Dict())
    @test_throws ArgumentError experiments_from_table(measurements; initial_states = Dict())
    for (column, bad) in (
            (:time, Inf), (:measurement, missing), (:observableId, ""),
            (:experimentId, missing), (:noiseParameters, "sigma"), (:noiseParameters, -1.0),
        )
        frame = DataFrame([name => Any[measurements[1, name]] for name in names(measurements)])
        frame[1, column] = bad
        @test_throws ArgumentError experiments_from_table(frame)
    end
    for column in (:observableParameters, :preequilibrationConditionId, :simulationConditionId)
        frame = copy(measurements)
        frame[!, column] = fill("unsupported", nrow(frame))
        @test_throws ArgumentError experiments_from_table(frame)
    end
    traj, _ = layer(nothing, ps, st)
    @test_throws ArgumentError tabulate(Trajectory[])
    @test_throws ArgumentError tabulate([1])
    @test_throws DimensionMismatch tabulate([traj]; experiment_ids = ["a", "b"])
    @test_throws ArgumentError tabulate([traj, traj]; experiment_ids = ["a", "a"])
    @test_throws ArgumentError tabulate(traj; observables = [:a => 1, "a" => 1])
    @test_throws ArgumentError tabulate(traj; observables = Dict("x" => :(u₁ + 1)))
end

# The provider's symbol enumeration deliberately differs from state storage.
import SymbolicIndexingInterface as SII
struct ReorderedStateProvider{S}
    parent::S
end
SII.symbolic_container(provider::ReorderedStateProvider) = provider.parent
SII.variable_symbols(::ReorderedStateProvider) = [:y, :x]

struct TotalWithOffset{T}
    offset::T
end
(callback::TotalWithOffset)(u, p, t) = sum(u) + callback.offset

@testset "Default export follows provider indices" begin
    provider = ReorderedStateProvider(SII.SymbolCache([:x, :y], Symbol[], :t))
    system = ControlSymbolCache(provider)
    stationary!(du, u, p, t) = (fill!(du, zero(eltype(du))); nothing)
    prob = ODEProblem(ODEFunction(stationary!; sys = system), [2.0, 13.0], (0.0, 1.0), Float64[])
    shooting = ShootingLayer(prob, Tsit5())
    parameters, state = LuxCore.setup(Xoshiro(4), shooting)
    traj, _ = shooting(nothing, parameters, state)
    @test SII.variable_symbols(SII.symbolic_container(traj)) == [:y, :x]
    default = tabulate(traj)
    explicit = tabulate(traj; observables = [:y => :y, :x => :x])
    @test default == explicit
    @test all(==(2.0), default.simulation[default.observableId .== "x"])
    @test all(==(13.0), default.simulation[default.observableId .== "y"])
end

# This provider resolves names to storage indices but cannot resolve the indices.
struct NameOnlyProvider{S}
    parent::S
end
SII.symbolic_container(provider::NameOnlyProvider) = provider.parent
SII.is_variable(provider::NameOnlyProvider, sym) = sym isa Symbol && SII.is_variable(provider.parent, sym)
SII.variable_index(provider::NameOnlyProvider, sym) = sym isa Symbol ? SII.variable_index(provider.parent, sym) : nothing

@testset "Export reads resolved indices from the saved states" begin
    provider = NameOnlyProvider(SII.SymbolCache([:x, :y], Symbol[], :t))
    system = ControlSymbolCache(provider)
    stationary!(du, u, p, t) = (fill!(du, zero(eltype(du))); nothing)
    prob = ODEProblem(ODEFunction(stationary!; sys = system), [2.0, 13.0], (0.0, 1.0), Float64[])
    shooting = ShootingLayer(prob, Tsit5())
    parameters, state = LuxCore.setup(Xoshiro(4), shooting)
    traj, _ = shooting(nothing, parameters, state)
    @test isnothing(SII.variable_index(traj, 1))
    for frame in (
            tabulate(traj),
            tabulate(traj; observables = [:x => :x, :y => :y]),
            tabulate(traj; observables = [:x => 1, :y => 2]),
        )
        @test all(==(2.0), frame.simulation[frame.observableId .== "x"])
        @test all(==(13.0), frame.simulation[frame.observableId .== "y"])
    end
    @test_throws ArgumentError tabulate(traj; observables = [:z => 3])
end

@testset "Typed simulation columns and callable observations" begin
    traj, _ = layer(nothing, ps, merge(st, (; saveat = [0.0, 0.5, 1.0, 2.0])))
    @test eltype(tabulate(traj).simulation) === Float64
    integer_values = tabulate(traj; observables = (one = (u, p, t) -> 1,))
    @test eltype(integer_values.simulation) === Int
    @test all(==(1), integer_values.simulation)
    callback = TotalWithOffset(3.0)
    frame = tabulate(traj; observables = (total = callback,))
    @test eltype(frame.simulation) === Float64
    @test frame.simulation ≈ first.(traj.u) .+ 3
    data = only(experiments_from_table(rename(frame, :simulation => :measurement); observables = (total = callback,)))
    @test residual(data, traj) ≈ zeros(length(traj.t))
    precise = TotalWithOffset(BigFloat("1.0000000000000000000000000000001"))
    big = tabulate(traj; observables = (precise = precise, state = 1))
    @test eltype(big.simulation) === BigFloat
    @test big.simulation[1] == precise(first(traj.u), nothing, 0.0)
    @test big.simulation[1] != BigFloat(Float64(big.simulation[1]))
    @test eltype(tabulate(traj; observables = (;)).simulation) === Float64
    @test_throws MethodError tabulate(traj; observables = (invalid = 1.5,))

    switched = ShootingLayer(problem, Tsit5(), Constant(1; default = [2.0, 4.0]) => [1.0])
    parameters, state = LuxCore.setup(Xoshiro(5), switched)
    history, _ = switched(nothing, parameters, state)
    frame = tabulate(history; observables = (rate = (u, p, t) -> p[1],))
    @test frame.simulation == [t < 1.0 ? 2.0 : 4.0 for t in history.t]
end

@testset "Deprecated DataFrames API" begin
    traj, _ = layer(nothing, ps, merge(st, (; saveat = [0.0, 0.5, 1.0, 2.0])))
    frame = tabulate(traj; experiment_id = "a")
    @test (@test_deprecated DataFrame(traj; experiment_id = "a")) == frame
    @test (@test_deprecated trajectories_dataframe(traj; experiment_id = "a")) == frame
    @test (@test_deprecated trajectories_dataframe([traj]; experiment_ids = ["a"])) == frame
    data = @test_deprecated experiments_from_dataframe(measurements; observables = selectors)
    @test keys(data) == (:a, :b)
    @test n_observations(data) == 6
    one = @test_deprecated Experiment(view(measurements, [2], :); observables = selectors, u0 = [3.0])
    @test one.u0 == [3.0]
    @test_throws ArgumentError Experiment(measurements; observables = selectors)
end

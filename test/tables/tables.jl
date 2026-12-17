using Test, Corleone, Tables, CSV, LuxCore, OrdinaryDiffEqTsit5, Random

problem = ODEProblem((u, p, t) -> [p[1]], [1.0], (0.0, 2.0), [2.0])
layer = ShootingLayer(problem, Tsit5())
ps, st = LuxCore.setup(Xoshiro(1), layer)
# u(t) = 1 + 2t; the rows of `b` are exact, those of `a` have unit residuals.
columns = (
    observableId = ["x", "x", "x", "x"],
    experimentId = ["a", "b", "a", "b"],
    time = [1.0, 0.5, 0.0, 1.0],
    measurement = [4.0, 2.0, 2.0, 3.0],
    noiseParameters = [0.5, 1.0, 1.0, 1.0],
)

@testset "Tables extension without DataFrames" begin
    @test Base.get_extension(Corleone, :CorleoneTablesExtension) !== nothing
    @test Base.get_extension(Corleone, :CorleoneDataFramesExtension) === nothing
end

@testset "Import from column, row, and CSV tables" begin
    tsv = sprint() do io
        println(io, join(keys(columns), '\t'))
        for row in Tables.rows(columns)
            println(io, join(values(row), '\t'))
        end
    end
    sources = (columns, Tables.rowtable(columns), CSV.File(IOBuffer(tsv); delim = '\t'))
    for source in sources
        data = experiments_from_table(source; observables = Dict("x" => 1))
        @test keys(data) == (:a, :b)
        @test n_observations(data) == 4
        traj, _ = layer(data.a, ps, experiment_state(layer, data.a, st))
        @test residual(data.a, traj) ≈ [1.0, 2.0]
        other, _ = layer(data.b, ps, experiment_state(layer, data.b, st))
        @test residual(data.b, other) ≈ [0.0, 0.0] atol = 1.0e-12
    end
    @test_throws ArgumentError experiments_from_table([1, 2, 3])
    @test_throws ArgumentError experiments_from_table((; time = [0.0]))
end

@testset "Formula text in observable mappings" begin
    # PEtab math by default; `time` names the independent variable. Both formulas equal u₁.
    for (observables, kwargs) in (
            (Dict("x" => "1 + 2 * time"), (;)),
            (Dict("x" => "1 + 2 * time"), (; time = :τ)),
            (Dict("x" => "u₁ + 0 * t"), (; parser = Corleone.PEtabFormat.JuliaMath())),
        )
        data = experiments_from_table(columns; observables, kwargs...)
        traj, _ = layer(data.a, ps, experiment_state(layer, data.a, st))
        if haskey(kwargs, :time)
            @test_throws ArgumentError residual(data.a, traj) # `τ` is no model name.
        else
            @test residual(data.a, traj) ≈ [1.0, 2.0]
        end
    end
    @test_throws ArgumentError experiments_from_table(columns; observables = Dict("x" => "u₁"))
    @test_throws ArgumentError experiments_from_table(
        columns; observables = Dict("x" => "run(`ls`)"), parser = Corleone.PEtabFormat.JuliaMath()
    )
end

@testset "Export is a Tables.jl table" begin
    traj, _ = layer(nothing, ps, merge(st, (; saveat = [0.0, 0.5, 1.0, 2.0])))
    table = trajectories_table(traj; experiment_id = "a")
    @test Tables.istable(table)
    @test collect(Tables.columnnames(table)) == [:observableId, :experimentId, :time, :simulation, :sampleIndex, :resetSide]
    @test table.simulation ≈ first.(traj.u)
    many = trajectories_table((a = traj, b = traj))
    @test unique(many.experimentId) == ["a", "b"]
    @test length(many.time) == 2length(traj.t)
    # Round trip through a TSV file, renaming the simulation to a measurement.
    path = tempname() * ".tsv"
    CSV.write(path, (; many.observableId, many.experimentId, many.time, measurement = many.simulation); delim = '\t')
    data = experiments_from_table(CSV.File(path; delim = '\t'))
    @test residual(data.b, traj) ≈ zeros(length(traj.t)) atol = 1.0e-12
    rm(path)
end

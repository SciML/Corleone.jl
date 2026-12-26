using Test, Corleone, CSV, YAML, Tables, LuxCore, OrdinaryDiffEqTsit5, StableRNGs
using SymbolicIndexingInterface: SymbolCache
using Distributions: LogNormal, Normal, Uniform, logpdf
using Corleone.PEtabFormat: PEtabFormat, PEtabModelFile, measurement_experiments, parameter_priors, read_problem

directory = joinpath(@__DIR__, "problem")
path = joinpath(directory, "problem.yaml")

@testset "Read a PEtab problem" begin
    @test Base.get_extension(Corleone, :CorleonePEtabFilesExtension) !== nothing
    problem = read_problem(path)
    @test problem.id === :growth && problem.format_version == "2.0.0"
    @test only(problem.models) == (:growth_model => PEtabModelFile(joinpath(directory, "model.xml"), "sbml"))
    @test map(p -> p.id, problem.parameters) == [:k, :scale, :sd_rel, :sd_abs]
    # Both measurement files are read.
    @test length(problem.measurements) == 5
    @test map(o -> o.id, problem.observables) == [:obs_x, :obs_log]
    @test only(problem.conditions).changes == [:k => Expr(:call, GlobalRef(Base, :*), 2.0, :k)]
    @test map(e -> e.id, problem.experiments) == [:control, :treated]
    @test map(p -> p.time, last(problem.experiments).periods) == [-Inf, 0.0]
    # The only mapping row annotates.
    @test isempty(problem.mapping)
    @test problem.extensions["annotations"]["required"] == false
    # `scale` has no prior while others do, so it is uniform on its bounds.
    @test parameter_priors(problem.parameters)[:scale] == Uniform(0.1, 10.0)
end

@testset "Likelihood of the PEtab measurements" begin
    # x(t) = 1 + k t; the observable and noise parameters are model parameters here.
    cache = ControlSymbolCache(SymbolCache([:x], [:k, :scale, :sd_abs, :sd_rel], :t))
    ode = ODEProblem(ODEFunction((u, p, t) -> [p[1]]; sys = cache), [1.0], (0.0, 2.0), [2.0, 2.0, 0.1, 0.05])
    layer = ShootingLayer(ode, Tsit5())
    ps, st = LuxCore.setup(StableRNG(1), layer)
    experiment = measurement_experiments(read_problem(path)).control
    trajectory, _ = layer(experiment, ps, experiment_state(layer, experiment, st))
    x(t) = 1 + 2t
    expected = -sum(logpdf(Normal(2x(t), 0.1 + 0.05 * 2x(t)), y) for (t, y) in ((0.5, 4.3), (1.0, 5.7), (1.0, 6.1))) -
        logpdf(LogNormal(log(x(1)), 0.1), 3.2) - logpdf(LogNormal(log(x(2)), 0.2), 4.8)
    @test negative_log_likelihood(experiment, trajectory) ≈ expected
end

@testset "Problem file validation" begin
    mktempdir() do temporary
        cp(directory, joinpath(temporary, "problem"))
        file = joinpath(temporary, "problem", "problem.yaml")
        original = read(file, String)
        @test read_problem(file).id === :growth
        for change in (
                "format_version: 2.0.0" => "format_version: 1",
                "id: growth\n" => "id: growth\nvisualization_files: []\n",
                "  - tables/observables.tsv" => "  - https://example.org/observables.tsv",
                "    required: false" => "    required: true",
                "    language: sbml\n" => "",
                "observable_files:\n  - tables/observables.tsv\n" => "",
            )
            write(file, replace(original, change))
            @test_throws ArgumentError read_problem(file)
        end
    end
end

@testset "Readers accept Tables.jl tables" begin
    rows = Tables.rowtable((observableId = ["a"], observableFormula = ["x"], noiseFormula = ["1"]))
    @test only(PEtabFormat.read_observables(rows)).id === :a
    @test_throws ArgumentError PEtabFormat.read_observables([1, 2])
end

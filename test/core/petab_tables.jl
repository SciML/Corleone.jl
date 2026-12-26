using Test, Corleone, LuxCore, OrdinaryDiffEqTsit5, StableRNGs
using SymbolicIndexingInterface: SymbolCache
using DensityInterface: logdensityof
using Distributions: Cauchy, Chisq, Exponential, Gamma, Laplace, LogNormal, LogUniform, Normal, Rayleigh, Uniform, logpdf
using Corleone.PEtabFormat: PEtabPrior, distribution_prior, measurement_experiments, observation, parameter_priors,
    prior_density, read_conditions, read_experiments, read_mapping, read_measurements, read_observables, read_parameters,
    read_problem

closed(x) = Expr(:call, GlobalRef(Corleone, :closed_formula), x)

# Cells are text, as read from TSV files.
observables = read_observables(
    (
        observableId = ["obs_x", "obs_log"],
        observableName = ["scaled x", missing],
        observableFormula = ["scale * x", "x"],
        noiseFormula = ["sd_abs + sd_rel * obs_x", "0.1"],
        noiseDistribution = ["normal", "log-normal"],
        observablePlaceholders = ["scale", missing],
        noisePlaceholders = ["sd_abs;sd_rel", ""],
    )
)

@testset "Observable table" begin
    scaled, logged = observables
    @test scaled.id === :obs_x && scaled.name == "scaled x" && logged.name == ""
    @test scaled.observable_placeholders == [:scale] && scaled.noise_placeholders == [:sd_abs, :sd_rel]
    @test logged.distribution == "log-normal" && logged.noise === 0.1
    selector, σ = observation(scaled, [2.0], [0.1, :k])
    @test selector == closed(Expr(:call, GlobalRef(Base, :*), 2.0, :x))
    @test σ.head === :-> && first(σ.args) === :obs_x
    @test observation(logged) == (closed(:x), Expr(:->, :obs_log, closed(Expr(:call, GlobalRef(Corleone, :CorleoneNormal), :obs_log, 0.1, true))))
    @test_throws ArgumentError observation(scaled, [], [0.1, 0.2])
    for (column, bad) in ((:observableId, "1x"), (:noiseDistribution, "poisson"), (:observableFormula, ""), (:noiseFormula, missing))
        cells = (observableId = ["a"], observableFormula = ["x"], noiseFormula = ["1"], noiseDistribution = ["normal"])
        @test_throws ArgumentError read_observables(merge(cells, NamedTuple{(column,)}(([bad],))))
    end
    @test_throws ArgumentError read_observables((observableId = ["a", "a"], observableFormula = ["x", "x"], noiseFormula = ["1", "1"]))
    @test_throws ArgumentError read_observables((observableId = ["a"], observableFormula = ["x"]))
end

measurements = read_measurements(
    (
        observableId = ["obs_x", "obs_x", "obs_x", "obs_log", "obs_log", "obs_x"],
        experimentId = ["e1", "e1", "e1", "e1", "e1", missing],
        time = ["0.5", "1", "1.0", "1", "2", "0.5"],
        measurement = ["4.3", "5.7", "6.1", "3.2", "4.8", "2.2"],
        observableParameters = ["2", "2", "2", "", "", "1"],
        noiseParameters = ["0.1;0.05", "0.1;0.05", "0.1;0.05", "", "", "0.2;0"],
    )
)

# x(t) = 1 + k t with k = 2.
cache = ControlSymbolCache(SymbolCache([:x], [:k], :t))
problem = ODEProblem(ODEFunction((u, p, t) -> [p[1]]; sys = cache), [1.0], (0.0, 2.0), [2.0])
layer = ShootingLayer(problem, Tsit5())
ps, st = LuxCore.setup(StableRNG(1), layer)
x(t) = 1 + 2t

@testset "Measurement table and experiments" begin
    first_row = first(measurements)
    @test first_row.observable === :obs_x && first_row.experiment === :e1 && isnothing(first_row.model)
    @test first_row.observable_parameters == [2.0] && first_row.noise_parameters == [0.1, 0.05]
    @test isnothing(last(measurements).experiment)
    data = measurement_experiments(measurements, observables)
    @test keys(data) == (:e1, :_)
    # The replicate at t = 1 is a second observation of obs_x.
    @test length(data.e1.observations) == 3 && n_observations(data) == 6
    expected = Dict(
        :e1 => -sum(logpdf(Normal(2x(t), 0.1 + 0.05 * 2x(t)), y) for (t, y) in ((0.5, 4.3), (1.0, 5.7), (1.0, 6.1))) -
            sum(logpdf(LogNormal(log(x(t)), 0.1), y) for (t, y) in ((1.0, 3.2), (2.0, 4.8))),
        :_ => -logpdf(Normal(x(0.5), 0.2), 2.2),
    )
    for id in keys(data)
        experiment = data[id]
        trajectory, _ = layer(experiment, ps, experiment_state(layer, experiment, st))
        @test negative_log_likelihood(experiment, trajectory) ≈ expected[id]
    end
    @test read_measurements((observableId = ["a"], experimentId = [""], time = ["inf"], measurement = ["1"]))[1].time == Inf
    @test_throws ArgumentError measurement_experiments(
        read_measurements((observableId = ["obs_log"], experimentId = ["e"], time = ["inf"], measurement = ["1"])), observables
    )
    @test_throws ArgumentError measurement_experiments(
        read_measurements((observableId = ["unknown"], experimentId = ["e"], time = ["1"], measurement = ["1"])), observables
    )
    two_models = read_measurements(
        (observableId = ["obs_log", "obs_log"], experimentId = ["e", "e"], time = ["1", "2"], measurement = ["1", "2"], modelId = ["m1", "m2"])
    )
    @test_throws ArgumentError measurement_experiments(two_models, observables)
    @test only(measurement_experiments(two_models, observables; model = :m2).e.observations).t == [2.0]
    for (column, bad) in ((:time, "-inf"), (:time, "soon"), (:measurement, "inf"), (:experimentId, "1e"), (:noiseParameters, "a;;b"))
        cells = (observableId = ["a"], experimentId = ["e"], time = ["1"], measurement = ["1"], noiseParameters = [""])
        @test_throws ArgumentError read_measurements(merge(cells, NamedTuple{(column,)}(([bad],))))
    end
end

@testset "Condition and experiment tables" begin
    conditions = read_conditions((conditionId = ["c1", "c1", "c2"], targetId = ["x", "k", "k"], targetValue = ["2", "k * 2", "3"]))
    @test map(c -> c.id, conditions) == [:c1, :c2]
    @test first(conditions).changes == [:x => 2.0, :k => Expr(:call, GlobalRef(Base, :*), :k, 2.0)]
    @test_throws ArgumentError read_conditions((conditionId = ["c", "c"], targetId = ["x", "x"], targetValue = ["1", "2"]))
    @test_throws ArgumentError read_conditions((conditionId = ["c"], targetId = [""], targetValue = ["1"]))
    experiments = read_experiments(
        (experimentId = ["e1", "e1", "e1", "e2"], time = ["0", "-inf", "0", "5"], conditionId = ["c1", "c2", "c3", missing])
    )
    e1, e2 = experiments
    @test [p.time for p in e1.periods] == [-Inf, 0.0]
    @test [p.conditions for p in e1.periods] == [[:c2], [:c1, :c3]]
    @test only(e2.periods).conditions == Symbol[]
    @test_throws ArgumentError read_experiments((experimentId = ["e"], time = ["inf"], conditionId = ["c"]))
end

@testset "Parameter table and priors" begin
    columns = (
        parameterId = ["k", "scale", "sd", "fixed"],
        parameterName = ["rate", "", missing, ""],
        lowerBound = ["0", "-inf", "1e-3", ""],
        upperBound = ["10", "inf", "1", ""],
        nominalValue = ["2", "1", "0.1", "3"],
        estimate = ["true", "true", "true", "false"],
        priorDistribution = ["normal", "", "log-normal", "gamma"],
        priorParameters = ["2;0.5", "", "0;1", "1;1"],
    )
    parameters = read_parameters(columns)
    k, scale, sd, fixed = parameters
    @test k.name == "rate" && (k.lower, k.upper, k.nominal) == (0.0, 10.0, 2.0) && k.estimate
    @test (scale.lower, scale.upper) == (-Inf, Inf)
    @test !fixed.estimate && fixed.nominal == 3.0 && isnothing(fixed.prior) # Priors of fixed parameters are ignored.
    @test k.prior == PEtabPrior("normal", [2.0, 0.5])
    # Some parameters have priors, so `scale` needs one too: its bounds are infinite.
    @test_throws ArgumentError parameter_priors(parameters)
    bounded = read_parameters(merge(columns, (lowerBound = ["0", "-1", "1e-3", ""], upperBound = ["10", "3", "1", ""])))
    priors = parameter_priors(bounded)
    @test sort(collect(keys(priors))) == [:k, :scale, :sd]
    @test priors[:scale] == Uniform(-1.0, 3.0)
    @test logdensityof(priors[:k], 1.3) ≈ logpdf(Normal(2.0, 0.5), 1.3)
    @test logdensityof(priors[:sd], 0.4) ≈ logpdf(LogNormal(0.0, 1.0), 0.4)
    @test isempty(parameter_priors(read_parameters(merge(columns, (priorDistribution = fill("", 4), priorParameters = fill("", 4))))))

    @test logdensityof(prior_density(PEtabPrior("laplace", [1.0, 2.0])), 0.3) ≈ logpdf(Laplace(1.0, 2.0), 0.3)
    # log(x) ~ Laplace(μ, b), so x has the extra Jacobian 1/x.
    @test logdensityof(prior_density(PEtabPrior("log-laplace", [0.5, 2.0])), 3.0) ≈ logpdf(Laplace(0.5, 2.0), log(3.0)) - log(3.0)
    for (name, values, expected) in (
            ("cauchy", [1.0, 2.0], Cauchy(1.0, 2.0)), ("chisquare", [3.0], Chisq(3.0)),
            ("exponential", [2.0], Exponential(2.0)), ("gamma", [2.0, 3.0], Gamma(2.0, 3.0)),
            ("log-uniform", [1.0, 10.0], LogUniform(1.0, 10.0)), ("rayleigh", [2.0], Rayleigh(2.0)),
            ("uniform", [0.0, 1.0], Uniform(0.0, 1.0)),
        )
        @test prior_density(PEtabPrior(name, values)) == expected
    end
    @test_throws ArgumentError distribution_prior(Val(:unknown), 1.0)

    for (column, bad) in (
            (:estimate, "1"), (:lowerBound, "20"), (:lowerBound, ""), (:priorDistribution, "beta"),
            (:priorParameters, "1"), (:parameterId, "time"), (:upperBound, "-inf"),
        )
        cells = (
            parameterId = ["k"], lowerBound = ["0"], upperBound = ["10"], nominalValue = ["1"], estimate = ["true"],
            priorDistribution = ["normal"], priorParameters = ["0;1"],
        )
        @test_throws ArgumentError read_parameters(merge(cells, NamedTuple{(column,)}(([bad],))))
    end
    @test_throws ArgumentError read_parameters((parameterId = ["k"], estimate = ["false"]))
    @test_throws ArgumentError read_parameters((parameterId = ["k", "k"], estimate = ["false", "false"], nominalValue = ["1", "1"]))
    @test read_parameters((parameterId = ["k"], estimate = [false], nominalValue = [1]))[1].nominal == 1.0
end

@testset "Mapping table" begin
    @test read_mapping((petabEntityId = ["a", "b"], modelEntityId = ["reaction.a", ""])) == Dict(:a => "reaction.a")
    @test_throws ArgumentError read_mapping((petabEntityId = ["a", "a"], modelEntityId = ["x", "y"]))
end

@testset "Hints for missing packages" begin
    error = try
        read_problem("problem.yaml")
    catch e
        e
    end
    @test error isa MethodError
    @test occursin("using CSV, YAML", sprint(showerror, error))
end

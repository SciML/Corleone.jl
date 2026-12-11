using Test, Corleone, CSV, YAML, LuxCore, OrdinaryDiffEqTsit5, StableRNGs
using SBMLImporter, ModelingToolkit, Catalyst, ComponentArrays
using Distributions: Normal, logpdf
using Corleone.PEtabFormat: PEtabFormat, PEtabModelFile, assemble, load_model, measurement_experiments, read_problem

problem = read_problem(joinpath(@__DIR__, "decay", "problem.yaml"))

@testset "Load an SBML model" begin
    @test Base.get_extension(Corleone, :CorleoneSBMLImporterExtension) !== nothing
    ode = load_model(problem)
    @test ode.u0 == [10.0]
    @test PEtabFormat.model_names(ode).states == Dict(:A => Symbol("A(t)"))
    @test issubset((:k, :feed, :cell), keys(PEtabFormat.model_names(ode).parameters))
    @test_throws ArgumentError load_model(PEtabModelFile("model.py", "python"))
    @test_throws ArgumentError load_model(problem; model = :other)
end

@testset "Assemble and evaluate an SBML problem" begin
    assembled = assemble(problem, load_model(problem))
    @test assembled.problem.tspan == (0.0, 2.0)
    shooting = ShootingLayer(assembled.problem, Tsit5())
    ps, st = LuxCore.setup(StableRNG(1), assembled.experiments)
    # Only k is estimated; generated `Initial` parameters stay fixed.
    @test only(ComponentArray(ps)) == 0.5
    trajectories, _ = shooting(assembled.experiments, ps, st)
    layer = EvaluationLayer(shooting, :(0.0); assembled.observation_parameters...)
    evaluation_ps, evaluation_st = LuxCore.setup(StableRNG(1), layer)
    names = PEtabFormat.model_names(assembled.problem)
    renames = merge(names.states, names.parameters)
    data = measurement_experiments(problem; renames)
    # dA/dt = feed - k A with k = 0.5; the switch experiment is fed from t = 1 and
    # the reset experiment restarts at A = 5 at t = 1.5.
    states = (
        control = t -> 10exp(-t / 2),
        low = t -> 5exp(-t / 2),
        switch = t -> t < 1 ? 10exp(-t / 2) : 2 + (10exp(-1 / 2) - 2) * exp(-(t - 1) / 2),
        reset = t -> t < 1.5 ? 10exp(-t / 2) : 5exp(-(t - 1.5) / 2),
    )
    @test keys(data) == keys(states)
    for (id, trajectory) in zip(keys(states), trajectories)
        rows = filter(m -> m.experiment === id, problem.measurements)
        expected = -sum(logpdf(Normal(2states[id](m.time), 0.1), m.value) for m in rows)
        nll = negative_log_likelihood(layer, data[id], trajectory, evaluation_ps.evaluation; evaluation_state = evaluation_st.evaluation)
        @test nll ≈ expected rtol = 1.0e-5
    end
end

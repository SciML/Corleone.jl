using Test, Corleone, CSV, YAML, LuxCore, OrdinaryDiffEqTsit5, StableRNGs
using SBMLImporter, ModelingToolkit, Catalyst, ComponentArrays
using Distributions: Normal, logpdf
using Corleone.PEtabFormat: PEtabFormat, PEtabModelFile, assemble, import_model, load_model, read_problem

problem = read_problem(joinpath(@__DIR__, "decay", "problem.yaml"))

@testset "Load an SBML model" begin
    @test Base.get_extension(Corleone, :CorleoneSBMLImporterExtension) !== nothing
    ode = load_model(problem)
    @test ode.u0 == [10.0]
    @test PEtabFormat.model_names(ode).states == [:A]
    @test issubset((:k, :feed, :cell), PEtabFormat.model_names(ode).parameters)
    # The initial value is a number, not a formula.
    @test isempty(import_model(problem).initial_values)
    @test_throws ArgumentError load_model(PEtabModelFile("model.py", "python"))
    @test_throws ArgumentError load_model(problem; model = :other)
end

@testset "Assemble and evaluate an SBML problem" begin
    assembled = assemble(problem)
    @test assembled.problem.tspan == (0.0, 2.0)
    shooting = ShootingLayer(assembled.problem, Tsit5())
    ps, st = LuxCore.setup(StableRNG(1), assembled.experiments)
    # Only k is estimated; generated `Initial` parameters stay fixed.
    @test only(ComponentArray(ps)) == 0.5
    trajectories, _ = shooting(assembled.experiments, ps, st)
    layer = EvaluationLayer(shooting, :(0.0); assembled.observation_parameters...)
    evaluation_ps, evaluation_st = LuxCore.setup(StableRNG(1), layer)
    data = assembled.measurements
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

# A compartment of size 2 holds A, stored as a concentration and decaying with
# k = 0.5, and B, stored as an amount. Time events dose A at tdose = 1, double the
# compartment at 1.5, and set B at the start.
function events_model(events)
    return """
    <?xml version="1.0" encoding="UTF-8"?>
    <sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
      <model id="dosing">
        <listOfCompartments><compartment id="cell" size="2" constant="false"/></listOfCompartments>
        <listOfSpecies>
          <species id="A" compartment="cell" initialConcentration="10" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
          <species id="B" compartment="cell" initialAmount="4" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
        </listOfSpecies>
        <listOfParameters>
          <parameter id="k" value="0.5" constant="true"/>
          <parameter id="tdose" value="1" constant="true"/>
        </listOfParameters>
        <listOfReactions>
          <reaction id="degradation" reversible="false">
            <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
            <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
              <apply><times/><ci>k</ci><ci>A</ci><ci>cell</ci></apply>
            </math></kineticLaw>
          </reaction>
        </listOfReactions>
        <listOfEvents>$events</listOfEvents>
      </model>
    </sbml>
    """
end
mathml(body) = """<math xmlns="http://www.w3.org/1998/Math/MathML">$body</math>"""
time_csymbol = """<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol>"""
function event(id, trigger, assignments; initial = false, extra = "")
    return """
    <event id="$id" useValuesFromTriggerTime="true">
      <trigger initialValue="$initial" persistent="true">$(mathml(trigger))</trigger>$extra
      <listOfEventAssignments>$(join(("""<eventAssignment variable="$v">$(mathml(m))</eventAssignment>""" for (v, m) in assignments)))</listOfEventAssignments>
    </event>
    """
end
dosing_events = join(
    (
        event("dose", "<apply><geq/>$time_csymbol<ci>tdose</ci></apply>", ("A" => "<apply><plus/><ci>A</ci><cn>5</cn></apply>",)),
        event("grow", "<apply><geq/>$time_csymbol<cn>1.5</cn></apply>", ("cell" => "<apply><times/><ci>cell</ci><cn>2</cn></apply>",)),
        event("start", "<apply><geq/>$time_csymbol<cn>0</cn></apply>", ("B" => "<cn>6</cn>",)),
        # Initially true at the start, so it never fires.
        event("never", "<apply><leq/><cn>0</cn>$time_csymbol</apply>", ("B" => "<cn>100</cn>",); initial = true),
    )
)
write_model(dir, events) = (path = joinpath(dir, "model.xml"); write(path, events_model(events)); PEtabModelFile(path, "sbml"))

@testset "SBML time events" begin
    dir = mktempdir()
    imported = import_model(write_model(dir, dosing_events); tspan = (0.0, 2.0))
    @test [e.id for e in imported.events] == [:dose, :grow, :start, :never]
    @test [e.trigger for e in imported.events] == [:tdose, 1.5, 0.0, 0.0]
    @test imported.events[1].assignments == [:A => :(A + 5.0)]
    # The compartment keeps A's amount; B, an amount, scales by the compartment.
    @test imported.events[2].assignments == [:cell => :(cell * 2.0), :A => :(A * cell / (cell * 2.0))]
    @test imported.events[3].assignments == [:B => :(6.0 * cell)]

    problem = PEtabFormat.PEtabProblem(;
        parameters = PEtabFormat.read_parameters(
            (parameterId = ["k"], lowerBound = ["0"], upperBound = ["10"], nominalValue = ["0.5"], estimate = ["false"])
        ),
        observables = PEtabFormat.read_observables((observableId = ["obs_A"], observableFormula = ["A"], noiseFormula = ["1"])),
        measurements = PEtabFormat.read_measurements(
            (observableId = fill("obs_A", 3), experimentId = fill("e", 3), time = ["0.5", "1.25", "2"], measurement = ["0", "0", "0"])
        ),
    )
    assembled = assemble(problem, imported.problem; imported.initial_values, imported.events)
    shooting = ShootingLayer(assembled.problem, Tsit5())
    trajectory = only(first(shooting(assembled.experiments, LuxCore.setup(StableRNG(1), assembled.experiments)...)))
    names = PEtabFormat.model_names(assembled.problem).states
    value(name, t) = trajectory.u[findlast(==(t), trajectory.t)][findfirst(==(name), names)]
    dosed = 10exp(-1 / 2) + 5
    A = t -> t < 1 ? 10exp(-t / 2) : t < 1.5 ? dosed * exp(-(t - 1) / 2) : dosed * exp(-(t - 1) / 2) / 2
    @test [value(:A, t) for t in (0.5, 1.25, 2.0)] ≈ A.([0.5, 1.25, 2.0]) rtol = 1.0e-5
    @test value(:B, 0.0) ≈ 12.0
    @test value(:B, 2.0) ≈ 12.0
    @test value(:cell, 2.0) ≈ 4.0

    # State triggers, delays, priorities, and other functions are rejected.
    rejected = (
        event("state", "<apply><leq/><ci>A</ci><cn>5</cn></apply>", ("A" => "<cn>1</cn>",)),
        event("delayed", "<apply><geq/>$time_csymbol<cn>1</cn></apply>", ("A" => "<cn>1</cn>",); extra = "<delay>$(mathml("<cn>1</cn>"))</delay>"),
        event("prioritized", "<apply><geq/>$time_csymbol<cn>1</cn></apply>", ("A" => "<cn>1</cn>",); extra = "<priority>$(mathml("<cn>1</cn>"))</priority>"),
        event("factorial", "<apply><geq/>$time_csymbol<cn>1</cn></apply>", ("A" => "<apply><factorial/><cn>3</cn></apply>",)),
    )
    for (events, message) in zip(rejected, ("only such time events", "delays", "priorities", "factorial"))
        @test_throws message import_model(write_model(mktempdir(), events))
    end
    # Events cannot combine with pre-equilibration, and triggers cannot read estimated parameters.
    preequilibrated = PEtabFormat.PEtabProblem(;
        problem.parameters, problem.observables, problem.measurements,
        experiments = PEtabFormat.read_experiments((experimentId = ["e", "e"], time = ["-inf", "0"], conditionId = ["", ""])),
    )
    @test_throws "not supported with events" assemble(preequilibrated, imported.problem; imported.initial_values, imported.events)
    estimated = PEtabFormat.PEtabProblem(;
        problem.observables, problem.measurements,
        parameters = PEtabFormat.read_parameters(
            (parameterId = ["tdose"], lowerBound = ["0"], upperBound = ["10"], nominalValue = ["1"], estimate = ["true"])
        ),
    )
    @test_throws "estimated parameter tdose" assemble(estimated, imported.problem; imported.initial_values, imported.events)
end

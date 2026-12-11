# The SBML cases of the PEtab v2 test suite, pinned in Artifacts.toml. Each case
# gives the log-likelihood at the nominal parameter values.
using Test, Corleone, CSV, YAML, LuxCore, OrdinaryDiffEqTsit5, StableRNGs, Distributions, LazyArtifacts
using SBMLImporter, ModelingToolkit, Catalyst
using DensityInterface: logdensityof
using Corleone.PEtabFormat: assemble, import_model, parameter_priors, read_problem

const SUITE = artifact"petab_test_suite"
const CASES = joinpath(SUITE, only(readdir(SUITE)), "petabtests", "cases", "v2.0.0", "sbml")

# Cases that need features Corleone does not support yet.
const UNSUPPORTED = Dict(
    "0009" => "pre-equilibration",
    "0010" => "pre-equilibration",
    "0016" => "SBML events",
    "0017" => "pre-equilibration",
    "0018" => "pre-equilibration",
    "0023" => "SBML events",
    "0026" => "an estimated parameter with its nominal value outside its bounds",
    "0030" => "SBML events",
    "0045" => "pre-equilibration",
)
# Priors truncated to the parameter bounds.
const TRUNCATED_PRIORS = ("0024",)

function log_likelihood(problem)
    imported = import_model(problem)
    # The suite's tolerances are absolute, and some likelihoods are large.
    ode = remake(imported.problem; reltol = 1.0e-10, abstol = 1.0e-10)
    assembled = assemble(problem, ode; imported.initial_values)
    shooting = ShootingLayer(assembled.problem, Tsit5())
    ps, st = LuxCore.setup(StableRNG(1), assembled.experiments)
    trajectories, _ = shooting(assembled.experiments, ps, st)
    # EvaluationLayer needs at least one parameter.
    parameters = isempty(assembled.observation_parameters) ? (; unused = Constant(default = 0.0)) : assembled.observation_parameters
    layer = EvaluationLayer(shooting, :(0.0); parameters...)
    evaluation_ps, evaluation_st = LuxCore.setup(StableRNG(1), layer)
    data = assembled.measurements
    return -sum(
        negative_log_likelihood(layer, data[id], trajectory, evaluation_ps.evaluation; evaluation_state = evaluation_st.evaluation)
            for (id, trajectory) in zip(keys(data), trajectories)
    )
end

@testset "PEtab v2 test suite" begin
    for case in sort(filter(name -> isdir(joinpath(CASES, name)), readdir(CASES)))
        directory = joinpath(CASES, case)
        solution = YAML.load_file(joinpath(directory, "_$(case)_solution.yaml"))
        @testset "Case $case" begin
            problem = read_problem(joinpath(directory, "_$case.yaml"))
            if haskey(UNSUPPORTED, case)
                @test_broken try
                    isapprox(log_likelihood(problem), solution["llh"]; atol = solution["tol_llh"])
                catch
                    false
                end
                continue
            end
            @test log_likelihood(problem) ≈ solution["llh"] atol = solution["tol_llh"]
            if haskey(solution, "log_prior")
                priors = parameter_priors(problem.parameters)
                matches = all(problem.parameters) do parameter
                    expected = get(solution["log_prior"], String(parameter.id), nothing)
                    isnothing(expected) || isapprox(logdensityof(priors[parameter.id], parameter.nominal), expected; atol = solution["tol_log_prior"])
                end
                case in TRUNCATED_PRIORS ? (@test_broken matches) : (@test matches)
            end
        end
    end
end

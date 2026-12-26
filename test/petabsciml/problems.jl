# The hybrid problem cases of the PEtab SciML test suite, pinned in Artifacts.toml:
# networks in the right-hand side, in observables, and setting parameters or initial
# values before simulation. Each case gives the log-likelihood, or the log-posterior
# with priors, and its gradients at the nominal parameters.
using Test, Corleone, CSV, YAML, LuxCore, OrdinaryDiffEqTsit5, StableRNGs, Distributions, LazyArtifacts
using Lux, NNlib, HDF5, ForwardDiff, ComponentArrays, LinearAlgebra
using SBMLImporter, ModelingToolkit, Catalyst
using Corleone.PEtabFormat: PEtabFormat, PEtabArrayValue, PEtabProblem, assemble, import_model, network_model,
    network_parameters, parameter_layout, read_arrays, read_hybridization, read_problem

const SUITE = artifact"petab_sciml_testsuite"
const CASES = joinpath(SUITE, only(readdir(SUITE)), "test_cases", "sciml_problem_import")
# Gradients are checked for cases covering each kind of hybridization.
const GRADIENT_CASES = ("001", "004", "007", "011", "015", "019", "024", "027", "033", "036", "038")

function assembled_case(problem)
    imported = import_model(problem)
    ode = remake(imported.problem; reltol = 1.0e-10, abstol = 1.0e-10)
    assembled = assemble(problem, ode; imported.initial_values, imported.events)
    shooting = ShootingLayer(assembled.problem, Tsit5())
    ps, st = LuxCore.setup(StableRNG(1), assembled.experiments)
    parameters = isempty(assembled.observation_parameters) ? (; unused = Constant(default = 0.0)) : assembled.observation_parameters
    layer = EvaluationLayer(shooting, :(0.0); parameters...)
    evaluation_ps, evaluation_st = LuxCore.setup(StableRNG(1), layer)
    function objective(ps; posterior)
        trajectories, _ = shooting(assembled.experiments, ps, st)
        data = assembled.measurements
        llh = -sum(
            negative_log_likelihood(layer, data[id], trajectory, evaluation_ps.evaluation; evaluation_state = evaluation_st.evaluation)
                for (id, trajectory) in zip(keys(data), trajectories)
        )
        return posterior ? llh + log_prior(assembled.experiments, ps, st) : llh
    end
    return (; assembled, ps, st, objective, n = length(ode.p))
end

# The gradient of each mechanistic parameter, a scalar child or a member of a group.
function parameter_gradient(shared, id)
    for name in keys(shared)
        child = getproperty(shared, name)
        hasproperty(child, :parameter) || continue
        hasproperty(child.parameter, :ps) && name == id && return only(child.parameter.ps)
        hasproperty(child.parameter, id) && return only(getproperty(child.parameter, id).ps)
    end
    return error("No gradient of $id.")
end

relative_error(computed, expected) = norm(computed - expected) / norm(expected)

function gradient_errors(directory, solution, case)
    problem = read_problem(joinpath(directory, "petab", "problem.yaml"))
    posterior = !haskey(solution, "llh")
    q = ComponentArray(case.ps)
    axes = getaxes(q)
    gradient = ComponentArray(ForwardDiff.gradient(x -> case.objective(ComponentArray(x, axes); posterior), collect(q)), axes)
    shared = gradient.shared.parameter.parameters
    mechanistic = CSV.File(joinpath(directory, solution["grad_files"]["mech"]); delim = '\t')
    errors = [relative_error([parameter_gradient(shared, Symbol(row.parameterId)) for row in mechanistic], [row.value for row in mechanistic])]
    # Network gradients by parameter index; fixed blocks have none.
    layer = case.assembled.experiments.shared.parameter
    by_index = zeros(length(case.assembled.problem.p))
    for (name, indices) in zip(keys(layer.parameters), layer.indices)
        layer.parameters[name] isa Corleone.VectorParameter && (by_index[indices] .= getproperty(shared, name).ps)
    end
    offset = case.n
    for id in sort!(collect(keys(problem.sciml.networks)))
        network = network_model(problem.sciml.networks[id].spec)
        template, _ = LuxCore.setup(StableRNG(1), network)
        n = LuxCore.parameterlength(network)
        file = get(solution["grad_files"], String(id), nothing)
        if !isnothing(file)
            content = read_arrays(joinpath(directory, file))
            # Frozen arrays have empty gradients in the reference.
            arrays = Dict(
                layer => Dict(name => x for (name, x) in values if !isempty(x))
                    for (layer, values) in content.arrays["parameters"][String(id)]
            )
            _, expected = parameter_layout(network_parameters(network, arrays, template; pytorch = content.pytorch_format))
            computed = by_index[(offset + 1):(offset + n)]
            estimated = computed .!= 0
            any(estimated) && push!(errors, relative_error(computed[estimated], expected[estimated]))
        end
        offset += n
    end
    return errors
end

@testset "PEtab SciML problems" begin
    for name in sort(filter(name -> isdir(joinpath(CASES, name)), readdir(CASES)))
        directory = joinpath(CASES, name)
        solution = YAML.load_file(joinpath(directory, "solutions.yaml"))
        @testset "Case $name" begin
            problem = read_problem(joinpath(directory, "petab", "problem.yaml"))
            case = assembled_case(problem)
            if haskey(solution, "llh")
                @test case.objective(case.ps; posterior = false) ≈ solution["llh"] atol = solution["tol_llh"]
            else
                @test case.objective(case.ps; posterior = true) ≈ solution["log_posterior"] atol = solution["tol_log_posterior"]
            end
            if name in GRADIENT_CASES
                @test all(<=(solution["tol_grad"]), gradient_errors(directory, solution, case))
            end
        end
    end
end

@testset "Hybridization tables and network entities" begin
    hybridization = read_hybridization((; targetId = ["net1_input1", "gamma", "input0"], targetValue = ["prey + 1", "net1_output1", "array"]))
    @test hybridization[2] == (:gamma => :net1_output1)
    @test hybridization[3] == (:input0 => PEtabArrayValue())
    @test_throws ArgumentError read_hybridization((; targetId = ["a", "a"], targetValue = ["1", "2"]))
    networks = Dict(:net1 => nothing)
    entity = PEtabFormat.network_entity("net1.inputs[0][1]", networks)
    @test (entity.kind, entity.argument, entity.index) == (:inputs, 1, (2,))
    @test PEtabFormat.network_entity("net1.inputs[1]", networks).index == ()
    @test PEtabFormat.network_entity("net1.parameters[layer1].weight", networks).array == :weight
    @test PEtabFormat.network_entity("other.inputs[0]", networks) === nothing
    @test PEtabFormat.network_entity("net1_input", networks) === nothing
    @test_throws ArgumentError PEtabFormat.network_entity("net1.outputs", networks)
    @test_throws ArgumentError PEtabFormat.network_entity("net1.parameters[layer1].weight[0]", networks)
end

@testset "Network calls read parameters from the parameter vector" begin
    network = Lux.Chain(Lux.Dense(2 => 3, tanh), Lux.Dense(3 => 2))
    ps, st = LuxCore.setup(StableRNG(1), network)
    layout, values = parameter_layout(ps, 1)
    p = vcat(0.5, values)
    call = PEtabFormat.NetworkCall(network, st, layout, ((:scalars, 2),), ((1, (2,)), (1, (1,))))
    y, _ = network([0.1, 0.2], ps, st)
    @test call(p, 0.1, 0.2) ≈ [y[2], y[1]]
    @test Corleone.parameter_dependencies(call) == collect(2:length(p))
    gradient = ForwardDiff.gradient(q -> sum(call(q, 0.1, 0.2)), p)
    @test iszero(gradient[1]) && !iszero(gradient[2:end])
    image = PEtabFormat.NetworkCall(network, st, layout, ((:argument, (2,)),), ((1, (1,)),))
    @test only(image(p, [0.1, 0.2])) ≈ y[1]
end

@testset "Invalid hybrid problems" begin
    directory = joinpath(CASES, "001", "petab")
    problem = read_problem(joinpath(directory, "problem.yaml"))
    imported = import_model(problem)
    changed(; kwargs...) = PEtabProblem(; (name => getfield(problem, name) for name in fieldnames(PEtabProblem))..., kwargs...)
    sciml(; kwargs...) = PEtabFormat.PEtabSciML(; (name => getfield(problem.sciml, name) for name in fieldnames(PEtabFormat.PEtabSciML))..., kwargs...)
    assembled(p) = assemble(p, imported.problem; imported.initial_values)
    @test assembled(problem).problem isa ODEProblem
    # A simulation network can only replace model parameters.
    @test_throws ArgumentError assembled(changed(; sciml = sciml(; hybridization = [:net1_input1 => :prey, :net1_input2 => :predator, :prey => :net1_output1])))
    # Inputs must be mapped.
    mapping = filter(entry -> first(entry) != :net1_input2, problem.mapping)
    @test_throws ArgumentError assembled(changed(; mapping))
    # Outputs cannot be table parameters.
    output = PEtabFormat.PEtabParameter(:net1_output1, "", -Inf, Inf, 1.0, false, nothing)
    @test_throws ArgumentError assembled(changed(; parameters = vcat(problem.parameters, output)))
    # Rows must name existing layers.
    mapping = merge(problem.mapping, Dict(:missing_layer => "net1.parameters[layer9]"))
    row = PEtabFormat.PEtabParameter(:missing_layer, "", -Inf, Inf, 0.0, false, nothing)
    @test_throws ArgumentError assembled(changed(; mapping, parameters = vcat(problem.parameters, row)))
end

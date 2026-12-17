# The network import cases of the PEtab SciML test suite, pinned in Artifacts.toml.
# Each case gives a YAML network, parameters, inputs, and the expected outputs.
using Test, Corleone, Lux, NNlib, HDF5, YAML, StableRNGs, Zygote, LazyArtifacts
using Corleone.PEtabFormat: load_network, network_parameters, read_arrays

const SUITE = artifact"petab_sciml_testsuite"
const CASES = joinpath(SUITE, only(readdir(SUITE)), "test_cases", "ml_model_import")

# Cases that need features Corleone does not support yet.
const UNSUPPORTED = Dict(
    # The reference averages training-mode passes; their mean is not the identity.
    "020" => "AlphaDropout",
)

# The arrays of one group of an array file, ordered by their IDs.
group_arrays(path, group) = [arrays["data"] for (_, arrays) in sort(collect(read_arrays(path).arrays[group]); by = first)]

function case_error(dir, solution)
    network = load_network(joinpath(dir, solution["net_file"]))
    ps, st = Lux.setup(StableRNG(1), network)
    inputs = haskey(solution, "net_input") ? [[file] for file in solution["net_input"]] :
        [[solution["net_input_arg0"][i], solution["net_input_arg1"][i]] for i in eachindex(solution["net_input_arg0"])]
    worst = 0.0
    for (i, files) in enumerate(inputs)
        parameters = if haskey(solution, "net_ps")
            file = read_arrays(joinpath(dir, solution["net_ps"][i]))
            network_parameters(network, only(values(file.arrays["parameters"])), ps; pytorch = file.pytorch_format)
        else
            ps
        end
        x = Tuple(Float64.(x) for file in files for x in group_arrays(joinpath(dir, file), "inputs"))
        y, _ = network(x, Lux.fmap(a -> a isa AbstractArray ? Float64.(a) : a, parameters), st)
        expected = Float64.(only(group_arrays(joinpath(dir, solution["net_output"][i]), "outputs")))
        worst = max(worst, maximum(abs, reshape(y, size(expected)) .- expected) / max(1, maximum(abs, expected)))
    end
    return worst
end

@testset "PEtab SciML network import" begin
    for dir in sort(filter(isdir, readdir(CASES; join = true)))
        case = basename(dir)
        solution = YAML.load_file(joinpath(dir, "solutions.yaml"))
        # Dropout references average 40000 training-mode passes.
        tolerance = haskey(solution, "dropout") ? 5.0e-2 : 5.0e-4
        @testset "$case" begin
            if haskey(UNSUPPORTED, case)
                @test_broken try
                    case_error(dir, solution) < tolerance
                catch
                    false
                end
            else
                @test case_error(dir, solution) < tolerance
            end
        end
    end
end

@testset "Gradients through an imported network" begin
    dir = joinpath(CASES, "018")
    network = load_network(joinpath(dir, "net.yaml"))
    ps, st = Lux.setup(StableRNG(1), network)
    x = (randn(StableRNG(2), 20, 20, 1, 1),)
    loss(ps) = sum(abs2, first(network(x, ps, st)))
    zygote = only(Zygote.gradient(loss, ps))
    # A directional derivative against central differences.
    direction = Lux.fmap(a -> a isa AbstractArray ? randn(StableRNG(3), size(a)) : a, ps)
    shift(h) = Lux.fmap((a, d) -> a isa AbstractArray ? a .+ h .* d : a, ps, direction)
    numeric = (loss(shift(1.0e-6)) - loss(shift(-1.0e-6))) / 2.0e-6
    dot(a::AbstractArray, b) = sum(a .* b)
    dot(a::NamedTuple, b) = sum((dot(a[k], b[k]) for k in keys(a)); init = 0.0)
    dot(::Nothing, b) = 0.0
    @test dot(zygote, direction) ≈ numeric rtol = 1.0e-4
end

@testset "Invalid networks" begin
    base = Dict(
        "nn_model_id" => "net", "inputs" => [Dict("input_id" => "x")],
        "layers" => [Dict("layer_id" => "layer1", "layer_type" => "Linear", "args" => Dict("in_features" => 2, "out_features" => 1))],
        "forward" => [
            Dict("name" => "x", "op" => "placeholder", "target" => "x", "args" => [], "kwargs" => Dict()),
            Dict("name" => "layer1", "op" => "call_module", "target" => "layer1", "args" => ["x"], "kwargs" => Dict()),
            Dict("name" => "output", "op" => "output", "target" => "output", "args" => ["layer1"], "kwargs" => Dict()),
        ],
    )
    network = Corleone.PEtabFormat.network_model(base)
    ps, st = Lux.setup(StableRNG(1), network)
    @test size(first(network(([1.0, 2.0],), ps, st))) == (1,)
    # PyTorch stores Linear weights as (out, in), which HDF5 reads as (in, out).
    loaded = network_parameters(network, Dict("layer1" => Dict("weight" => [1.0; 2.0;;], "bias" => [0.5])), ps)
    @test first(network(([1.0, 2.0],), loaded, st)) ≈ [5.5]
    @test_throws DimensionMismatch network_parameters(network, Dict("layer1" => Dict("weight" => ones(3, 1))), ps)
    @test_throws ArgumentError network_parameters(network, Dict("layer1" => Dict("scale" => ones(1))), ps)
    unsupported_layer = merge(base, Dict("layers" => [Dict("layer_id" => "layer1", "layer_type" => "AlphaDropout", "args" => Dict())]))
    @test_throws "AlphaDropout" Corleone.PEtabFormat.network_model(unsupported_layer)
    unknown_function = merge(base, Dict("forward" => [base["forward"][1], Dict("name" => "y", "op" => "call_function", "target" => "erf", "args" => ["x"], "kwargs" => Dict()), base["forward"][3]]))
    @test_throws "erf" Corleone.PEtabFormat.network_model(unknown_function)
end

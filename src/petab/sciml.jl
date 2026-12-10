# PEtab SciML: neural networks in the PEtab SciML YAML format and array files.

"""
    network_model(spec) -> layer

Build a Lux layer from a parsed PEtab SciML network: a dictionary with
`nn_model_id`, `inputs`, `layers`, and `forward`, as in the YAML network format.
Requires Lux and NNlib.

Layers and functions follow PyTorch. Arrays use Julia's column-major layout, which
reverses PyTorch's dimensions: PyTorch's `(N, C, H, W)` is `(W, H, C, N)`, as HDF5
array files read in Julia. Convolutions and pooling accept inputs without a batch
dimension, like PyTorch. Dropout is the identity, normalization layers use batch
statistics, and `AlphaDropout` is not supported.

The layer is called with a tuple of the network's input arguments and returns its
output, or a tuple of outputs.
"""
function network_model end

"""
    load_network(path) -> layer

Read a PEtab SciML YAML network file and build its layer with
[`network_model`](@ref). Requires YAML, Lux, and NNlib.
"""
function load_network end

"""
    network_parameters(layer, arrays, ps; pytorch = true) -> ps

Return the Lux parameters `ps` of a [`network_model`](@ref) layer with the values in
`arrays`, a dictionary from layer IDs to dictionaries from array names such as
`weight` and `bias` to arrays, as in the `parameters/<network>` group of a PEtab
SciML array file. Arrays in PyTorch format (`pytorch = true`, as `pytorch_format`
from [`read_arrays`](@ref) reports) are reordered for Lux. Layers or arrays missing
from `arrays` keep their values in `ps`.
"""
function network_parameters end

"""
    read_arrays(path) -> NamedTuple

Read a PEtab SciML HDF5 array file. Returns `pytorch_format`, whether arrays follow
PyTorch's layout, and `arrays`, a nested dictionary of the file's groups, such as
`inputs` and `parameters`, with arrays in Julia's column-major layout. Requires HDF5.
"""
function read_arrays end

## Problems with networks

"""
    PEtabNetworkModel

A network of a PEtab SciML problem: `spec`, its parsed YAML file, and
`pre_initialization`, whether it is evaluated once before simulation rather than
during it.
"""
struct PEtabNetworkModel
    id::Symbol
    spec::Dict{String, Any}
    pre_initialization::Bool
end

"""
    PEtabArrayValue()

The value `array` of PEtab SciML hybridization tables: the values come from array files.
"""
struct PEtabArrayValue end

"""
    PEtabSciML

The PEtab SciML extension of a problem: `networks` by ID, `hybridization`, pairs of
targets and formulas or [`PEtabArrayValue`](@ref)s, `inputs`, array inputs by input
ID and dataset name (`0` for all conditions, otherwise condition IDs separated by
semicolons), and `parameters`, network parameters by network ID as dictionaries
from layer IDs to arrays, with whether they are in PyTorch format.
"""
Base.@kwdef struct PEtabSciML
    networks::Dict{Symbol, PEtabNetworkModel} = Dict{Symbol, PEtabNetworkModel}()
    hybridization::Vector{Pair{Symbol, Any}} = Pair{Symbol, Any}[]
    inputs::Dict{Symbol, Dict{String, Array{Float64}}} = Dict{Symbol, Dict{String, Array{Float64}}}()
    parameters::Dict{Symbol, Any} = Dict{Symbol, Any}()
end

"""
    read_hybridization(columns; parser = PEtabMath(), time = :t) -> Vector{Pair{Symbol, Any}}

Read a PEtab SciML hybridization table with columns `targetId` and `targetValue`.
The value `array` becomes [`PEtabArrayValue`](@ref); other values are formulas.
"""
function read_hybridization(columns::NamedTuple; parser = PEtabMath(), time::Symbol = :t)
    table = "hybridization"
    targets, values = column(columns, :targetId, table), column(columns, :targetValue, table)
    hybridization = map(eachindex(targets)) do row
        target = id_cell(targets[row], table, :targetId, row)
        blank(values[row]) && cell_error(table, :targetValue, row, "the value is empty.")
        value = text(values[row]) == "array" ? PEtabArrayValue() : formula_cell(parser, values[row], time)
        target => value
    end
    unique_ids(first.(hybridization), table, :targetId)
    return hybridization
end

# Network entities of mapping tables, such as `net.inputs[0][1]`. Indices are zero-based.
function network_entity(text::AbstractString, networks)
    m = match(r"^([A-Za-z_]\w*)\.(inputs|outputs|parameters)(.*)$", text)
    isnothing(m) && return nothing
    network = Symbol(m.captures[1])
    haskey(networks, network) || return nothing
    kind, rest = Symbol(m.captures[2]), m.captures[3]
    if kind === :parameters
        isempty(rest) && return (; network, kind, layer = nothing, array = nothing)
        p = match(r"^\[([A-Za-z_]\w*)\](?:\.([A-Za-z_]\w*))?$", rest)
        isnothing(p) && throw(ArgumentError("Network parameters $text are not supported; select a network, layer, or array."))
        return (; network, kind, layer = Symbol(p.captures[1]), array = isnothing(p.captures[2]) ? nothing : Symbol(p.captures[2]))
    end
    indices = [parse(Int, i) for i in eachmatch(r"\[(\d+)\]", rest) for i in i.captures]
    join("[$i]" for i in indices) == rest && !isempty(indices) ||
        throw(ArgumentError("Network entity $text must index an argument, as in $network.$kind[0][0]."))
    return (; network, kind, argument = first(indices) + 1, index = Tuple(indices[2:end] .+ 1))
end

# Where an array of Lux parameters lies in the parameter vector.
struct ArrayLayout{N}
    range::UnitRange{Int}
    size::NTuple{N, Int}
end

# Lux parameters as one vector: a tree like `ps` with an ArrayLayout per array,
# offset by `offset`, and the values in that order.
function parameter_layout(ps, offset = 0)
    values = Float64[]
    layout(x::NamedTuple) = map(layout, x)
    function layout(x::AbstractArray{<:Number})
        start = offset + length(values)
        append!(values, vec(x))
        return ArrayLayout((start + 1):(start + length(x)), size(x))
    end
    return layout(ps), values
end

rebuild_parameters(layout::ArrayLayout, p) = reshape(view(p, layout.range), layout.size)
rebuild_parameters(layout::NamedTuple, p) = map(x -> rebuild_parameters(x, p), layout)
layout_ranges(layout::ArrayLayout) = collect(layout.range)
layout_ranges(layout::NamedTuple) = reduce(vcat, map(layout_ranges, values(layout)); init = Int[])

# The arrays of a network's Lux parameters with their PEtab layer and array names.
# Lux names the weights of normalization layers `scale`.
function network_arrays(layout)
    arrays = Tuple{Symbol, Symbol, UnitRange{Int}}[]
    for (layer, leaves) in pairs(layout.layers), (name, leaf) in pairs(leaves)
        push!(arrays, (layer, name === :scale ? :weight : name, leaf.range))
    end
    return arrays
end

"""
    NetworkCall(network, state, layout, inputs, outputs)

A [`Corleone.ParameterFunction`](@ref) evaluating a network whose parameters are a
range of the parameter vector, as described by `layout` from `parameter_layout`.
Called as `f(p, x...)`, it builds each input argument from `inputs`: `(:scalars, n)`
takes the next `n` scalars of `x` as a vector, `(:argument, size)` takes the next
element of `x`, an array, and `(:parameters, range, size)` reads an array from `p`.
The network receives a single input argument as is and several as a tuple. It
returns the outputs selected by `outputs`, pairs of an output argument and an
index, as a vector.
"""
struct NetworkCall{N, S, L, I, O} <: Corleone.ParameterFunction
    network::N
    state::S
    layout::L
    inputs::I
    outputs::O
end

function Corleone.parameter_dependencies(f::NetworkCall)
    ranges = layout_ranges(f.layout)
    for input in f.inputs
        first(input) === :parameters && append!(ranges, input[2])
    end
    return ranges
end

function network_inputs(inputs, p, x)
    isempty(inputs) && return ()
    input = first(inputs)
    if first(input) === :scalars
        n = input[2]
        return (collect(x[1:n]), network_inputs(Base.tail(inputs), p, x[(n + 1):end])...)
    end
    first(input) === :argument && return (first(x), network_inputs(Base.tail(inputs), p, Base.tail(x))...)
    return (reshape(view(p, input[2]), input[3]), network_inputs(Base.tail(inputs), p, x)...)
end

function (f::NetworkCall)(p, x...)
    ps = rebuild_parameters(f.layout, p)
    arguments = network_inputs(f.inputs, p, x)
    # A single input is passed as is, as Lux layers expect.
    y, _ = f.network(length(arguments) == 1 ? only(arguments) : arguments, ps, f.state)
    outputs = y isa Tuple ? y : (y,)
    return [outputs[argument][index...] for (argument, index) in f.outputs]
end

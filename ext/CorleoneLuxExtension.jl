module CorleoneLuxExtension

using Corleone: PEtabFormat
import Lux
import NNlib
using RuntimeGeneratedFunctions: RuntimeGeneratedFunctions, @RuntimeGeneratedFunction

RuntimeGeneratedFunctions.init(@__MODULE__)

# Arrays use Julia's column-major layout, which reverses PyTorch's dimensions. Spatial
# arguments of PyTorch layers are therefore reversed, and dimension `d` of a PyTorch
# tensor with `n` dimensions is dimension `n - d` in Julia.

"""
A Lux layer built from a PEtab SciML network: named layers and a compiled forward
function `(layers, inputs, ps, st) -> (output, st)`.
"""
struct PEtabNetwork{L <: NamedTuple, F} <: Lux.AbstractLuxContainerLayer{(:layers,)}
    id::Symbol
    layers::L
    forward::F
end

function (network::PEtabNetwork)(x, ps, st)
    y, layer_states = network.forward(network.layers, x isa Tuple ? x : (x,), ps.layers, st.layers)
    return y, (; layers = layer_states)
end

function PEtabFormat.network_model(spec::AbstractDict)
    id = Symbol(spec["nn_model_id"])
    specs = spec["layers"]
    names = Tuple(Symbol(layer["layer_id"]) for layer in specs)
    allunique(names) || throw(ArgumentError("Network $id has repeated layer IDs."))
    layers = NamedTuple{names}(Tuple(network_layer(layer, id) for layer in specs))
    forward = @RuntimeGeneratedFunction(forward_function(spec["forward"], names, id))
    return PEtabNetwork(id, layers, forward)
end

# A layer argument, or its default if missing or `nothing`.
argument(args, key, default) = something(get(args, key, default), default)
dimensions(layer_type) = parse(Int, match(r"(\d)d$", layer_type).captures[1])
reversed(x::Integer, n) = ntuple(_ -> Int(x), n)
reversed(x::AbstractVector, n) = length(x) == n ? Tuple(reverse(Int.(x))) : throw(ArgumentError("Expected $n values, got $x."))
both_sides(p::Tuple) = Tuple(Iterators.flatten((v, v) for v in p))

function network_layer(spec, id)
    type, args = spec["layer_type"], something(get(spec, "args", nothing), Dict{String, Any}())
    unsupported(what) = throw(ArgumentError("Layer $(spec["layer_id"]) of network $id: $what is not supported."))
    if type == "Linear"
        return Lux.Dense(args["in_features"] => args["out_features"]; use_bias = argument(args, "bias", true))
    elseif type == "Bilinear"
        return Lux.Bilinear((args["in1_features"], args["in2_features"]) => args["out_features"]; use_bias = argument(args, "bias", true))
    elseif occursin(r"^Conv[123]d$", type) || occursin(r"^ConvTranspose[123]d$", type)
        n = dimensions(type)
        argument(args, "padding_mode", "zeros") == "zeros" || unsupported("padding mode $(args["padding_mode"])")
        padding = argument(args, "padding", 0)
        padding isa AbstractString && unsupported("padding $padding")
        options = (;
            stride = reversed(argument(args, "stride", 1), n), dilation = reversed(argument(args, "dilation", 1), n),
            groups = argument(args, "groups", 1), use_bias = argument(args, "bias", true), cross_correlation = true,
        )
        kernel, channels = reversed(args["kernel_size"], n), args["in_channels"] => args["out_channels"]
        startswith(type, "ConvTranspose") || return Lux.Conv(kernel, channels; pad = reversed(padding, n), options...)
        return Lux.ConvTranspose(
            kernel, channels; pad = both_sides(reversed(padding, n)),
            outpad = reversed(argument(args, "output_padding", 0), n), options...
        )
    elseif occursin(r"^(Max|Avg|LP)Pool[123]d$", type)
        n = dimensions(type)
        argument(args, "ceil_mode", false) && unsupported("ceil_mode")
        argument(args, "dilation", 1) in (1, fill(1, n)) || unsupported("dilation")
        kernel = reversed(args["kernel_size"], n)
        stride = reversed(argument(args, "stride", args["kernel_size"]), n)
        if startswith(type, "Max")
            return Lux.MaxPool(kernel; stride, pad = reversed(argument(args, "padding", 0), n))
        elseif startswith(type, "Avg")
            argument(args, "count_include_pad", true) || unsupported("count_include_pad = false")
            isnothing(get(args, "divisor_override", nothing)) || unsupported("divisor_override")
            return Lux.MeanPool(kernel; stride, pad = reversed(argument(args, "padding", 0), n))
        end
        return Lux.LPPool(kernel; stride, p = args["norm_type"])
    elseif occursin(r"^Adaptive(Max|Avg)Pool[123]d$", type)
        size = reversed(args["output_size"], dimensions(type))
        return startswith(type, "AdaptiveMax") ? Lux.AdaptiveMaxPool(size) : Lux.AdaptiveMeanPool(size)
    elseif type == "Flatten"
        first, last = argument(args, "start_dim", 1), argument(args, "end_dim", -1)
        return Lux.WrappedFunction(Flatten(first, last))
    elseif type in ("Dropout", "Dropout1d", "Dropout2d", "Dropout3d")
        return Lux.NoOpLayer()
    elseif occursin(r"^BatchNorm[123]d$", type)
        # Batch statistics, as PyTorch in training mode; no running statistics.
        return Lux.BatchNorm(args["num_features"]; epsilon = argument(args, "eps", 1.0e-5), affine = argument(args, "affine", true), track_stats = false)
    elseif occursin(r"^InstanceNorm[123]d$", type)
        return Lux.InstanceNorm(args["num_features"]; epsilon = argument(args, "eps", 1.0e-5), affine = argument(args, "affine", false), track_stats = false)
    elseif type == "LayerNorm"
        shape = args["normalized_shape"]
        shape = Tuple(reverse(Int.(shape isa AbstractVector ? shape : [shape])))
        argument(args, "bias", true) || unsupported("LayerNorm without bias")
        return Lux.LayerNorm(shape; epsilon = argument(args, "eps", 1.0e-5), dims = Colon(), affine = argument(args, "elementwise_affine", true))
    end
    return unsupported("the layer type $type")
end

struct Flatten <: Function
    first::Int
    last::Int
end
(f::Flatten)(x) = flatten_dimensions(x, (f.first, f.last))

# PyTorch's flatten of dimensions `first` to `last`, zero-based and negative from the end.
function flatten_dimensions(x, (first, last))
    n = ndims(x)
    first, last = first < 0 ? n + first : first, last < 0 ? n + last : last
    from, to = n - last, n - first
    dims = size(x)
    return reshape(x, dims[1:(from - 1)]..., prod(dims[from:to]), dims[(to + 1):end]...)
end
julia_dimension(x, d) = d < 0 ? -d : ndims(x) - d

# Convolutions and pooling accept inputs without a batch dimension, as in PyTorch.
spatial_dimensions(layer::Union{Lux.Conv, Lux.ConvTranspose}) = length(layer.kernel_size)
spatial_dimensions(layer::Union{Lux.MaxPool, Lux.MeanPool, Lux.LPPool}) = length(layer.layer.mode.kernel_size)
spatial_dimensions(layer::Union{Lux.AdaptiveMaxPool, Lux.AdaptiveMeanPool}) = length(layer.layer.mode.out_size)
spatial_dimensions(layer) = nothing

function call_layer(layer, x, ps, st)
    n = spatial_dimensions(layer)
    if !isnothing(n) && x isa AbstractArray && ndims(x) == n + 1
        y, st = layer(reshape(x, size(x)..., 1), ps, st)
        return dropdims(y; dims = ndims(y)), st
    end
    return layer(x, ps, st)
end

softplus(x, beta, threshold) = beta * x > threshold ? x : log1p(exp(beta * x)) / beta

# PyTorch functions and tensor methods of the forward graph.
apply(::Val{:relu}, x) = NNlib.relu.(x)
apply(::Val{:relu6}, x) = NNlib.relu6.(x)
apply(::Val{:tanh}, x) = tanh.(x)
apply(::Val{:sigmoid}, x) = NNlib.sigmoid.(x)
apply(::Val{:hardsigmoid}, x) = NNlib.hardsigmoid.(x)
apply(::Val{:hardswish}, x) = NNlib.hardswish.(x)
apply(::Val{:hardtanh}, x; min_val = -1, max_val = 1) = clamp.(x, min_val, max_val)
apply(::Val{:leaky_relu}, x; negative_slope = 0.01) = NNlib.leakyrelu.(x, negative_slope)
apply(::Val{:selu}, x) = NNlib.selu.(x)
apply(::Val{:elu}, x; alpha = 1.0) = NNlib.elu.(x, alpha)
apply(::Val{:celu}, x; alpha = 1.0) = NNlib.celu.(x, alpha)
apply(::Val{:gelu}, x; approximate = "none") = approximate == "tanh" ? NNlib.gelu_tanh.(x) : NNlib.gelu_erf.(x)
apply(::Val{:silu}, x) = NNlib.swish.(x)
apply(::Val{:mish}, x) = NNlib.mish.(x)
apply(::Val{:softplus}, x; beta = 1, threshold = 20) = softplus.(x, beta, threshold)
apply(::Val{:softsign}, x) = NNlib.softsign.(x)
apply(::Val{:tanhshrink}, x) = NNlib.tanhshrink.(x)
apply(::Val{:log_sigmoid}, x) = NNlib.logsigmoid.(x)
apply(::Val{:logsigmoid}, x) = NNlib.logsigmoid.(x)
apply(::Val{:softmax}, x, dim = 0; dim_keyword = dim) = NNlib.softmax(x; dims = julia_dimension(x, dim_keyword))
apply(::Val{:log_softmax}, x, dim = 0; dim_keyword = dim) = NNlib.logsoftmax(x; dims = julia_dimension(x, dim_keyword))
apply(::Val{:cat}, xs, dim = 0; dim_keyword = dim) = cat(xs...; dims = julia_dimension(first(xs), dim_keyword))
apply(::Val{:flatten}, x, first = 0, last = -1) = flatten_dimensions(x, (first, last))

const FUNCTIONS = (
    :relu, :relu6, :tanh, :sigmoid, :hardsigmoid, :hardswish, :hardtanh, :leaky_relu, :selu, :elu,
    :celu, :gelu, :silu, :mish, :softplus, :softsign, :tanhshrink, :log_sigmoid, :logsigmoid,
    :softmax, :log_softmax, :cat, :flatten,
)

# The forward graph as `(layers, inputs, ps, st) -> (output, st)`.
function forward_function(nodes, names, id)
    values = Dict{String, Symbol}()
    variable(name) = get!(values, string(name), Symbol(:value_, length(values) + 1))
    called = Dict{Symbol, Symbol}()
    function operand(x)
        x isa AbstractString && haskey(values, x) && return values[x]
        x isa AbstractVector && return Expr(:tuple, map(operand, x)...)
        x isa Union{Real, Nothing, AbstractString} && return x
        throw(ArgumentError("Network $id has an unsupported forward argument $x."))
    end
    body, inputs, output = Expr[], 0, nothing
    for node in nodes
        op, target = node["op"], string(node["target"])
        args = map(operand, get(node, "args", Any[]))
        kwargs = Dict(Symbol(k) => operand(v) for (k, v) in something(get(node, "kwargs", nothing), Dict()))
        if op == "placeholder"
            inputs += 1
            push!(body, :($(variable(node["name"])) = inputs[$inputs]))
        elseif op == "call_module"
            layer = Symbol(target)
            layer in names || throw(ArgumentError("Network $id calls the unknown layer $layer."))
            isempty(kwargs) || throw(ArgumentError("Network $id passes keywords to layer $layer, which is not supported."))
            x = length(args) == 1 ? only(args) : Expr(:tuple, args...)
            state = called[layer] = Symbol(:state_, layer)
            push!(body, :(($(variable(node["name"])), $state) = $(GlobalRef(@__MODULE__, :call_layer))(layers.$layer, $x, ps.$layer, st.$layer)))
        elseif op in ("call_function", "call_method")
            name = Symbol(target)
            name in FUNCTIONS || throw(ArgumentError("Network $id uses the function $target, which is not supported."))
            # `dim` is positional in PyTorch; as a keyword it is renamed to keep one method.
            # PyTorch's bookkeeping keywords do not change the result.
            isnothing(get(kwargs, :dtype, nothing)) || throw(ArgumentError("Network $id sets a dtype in $target, which is not supported."))
            filter!(kw -> !(first(kw) in (:inplace, :_stacklevel, :dtype)), kwargs)
            keywords = [Expr(:kw, k === :dim && name in (:softmax, :log_softmax, :cat) ? :dim_keyword : k, v) for (k, v) in kwargs]
            push!(body, :($(variable(node["name"])) = $(GlobalRef(@__MODULE__, :apply))(Val{$(QuoteNode(name))}(), $(args...); $(keywords...))))
        elseif op == "output"
            output = length(args) == 1 ? only(args) : Expr(:tuple, args...)
        else
            throw(ArgumentError("Network $id has an unsupported forward operation $op."))
        end
    end
    isnothing(output) && throw(ArgumentError("Network $id has no output."))
    states = Expr(:tuple, (Expr(:(=), name, get(called, name, :(st.$name))) for name in names)...)
    return :(
        function (layers, inputs, ps, st)
            $(body...)
            return $output, $states
        end
    )
end

function PEtabFormat.network_parameters(network::PEtabNetwork, arrays::AbstractDict, ps; pytorch = true)
    layers = map(keys(ps.layers)) do name
        haskey(arrays, string(name)) || return getfield(ps.layers, name)
        layer_parameters(getfield(network.layers, name), arrays[string(name)], getfield(ps.layers, name), pytorch, name, network.id)
    end
    return (; layers = NamedTuple{keys(ps.layers)}(layers))
end

function layer_parameters(layer, arrays, ps, pytorch, name, id)
    for key in keys(arrays)
        Symbol(key) in keys(ps) || (key == "weight" && :scale in keys(ps)) ||
            throw(ArgumentError("Layer $name of network $id has no parameter $key."))
    end
    values = map(keys(ps)) do key
        # Lux names normalization weights `scale`.
        file_key = key === :scale ? "weight" : string(key)
        haskey(arrays, file_key) || return getfield(ps, key)
        array = arrays[file_key]
        if pytorch && key === :weight && layer isa Lux.Dense
            array = permutedims(array)
        elseif pytorch && key === :weight && layer isa Lux.Bilinear
            array = permutedims(array, (3, 2, 1))
        elseif layer isa Lux.LayerNorm
            array = reshape(array, size(getfield(ps, key)))
        elseif ndims(getfield(ps, key)) != ndims(array)
            array = reshape(array, size(getfield(ps, key)))
        end
        size(array) == size(getfield(ps, key)) ||
            throw(DimensionMismatch("Parameter $key of layer $name in network $id has size $(size(array)), expected $(size(getfield(ps, key)))."))
        convert(typeof(getfield(ps, key)), array)
    end
    return NamedTuple{keys(ps)}(values)
end

end

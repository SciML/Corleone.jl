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

module CorleoneHDF5Extension

using Corleone: PEtabFormat
import HDF5

function PEtabFormat.read_arrays(path::AbstractString)
    return HDF5.h5open(path, "r") do file
        pytorch_format = haskey(file, "metadata") && haskey(file["metadata"], "pytorch_format") ?
            Bool(read(file["metadata"]["pytorch_format"])) : true
        arrays = Dict{String, Any}(key => read_group(file[key]) for key in keys(file) if key != "metadata")
        (; pytorch_format, arrays)
    end
end

read_group(group::HDF5.Group) = Dict{String, Any}(key => read_group(group[key]) for key in keys(group))
read_group(dataset::HDF5.Dataset) = read(dataset)

end

module CorleonePEtabFilesExtension

using Corleone: PEtabFormat
using Corleone.PEtabFormat: PEtabMath, PEtabModelFile, PEtabNetworkModel, PEtabProblem, PEtabSciML, read_conditions,
    read_experiments, read_hybridization, read_mapping, read_measurements, read_observables, read_parameters
import CSV
import Tables
import YAML

const REQUIRED_KEYS = ("format_version", "parameter_files", "model_files", "observable_files", "measurement_files")
const OPTIONAL_KEYS = ("id", "condition_files", "experiment_files", "mapping_files", "extensions")

problem_error(path, message) = throw(ArgumentError("PEtab problem $path: $message"))

function local_file(path, directory, location)
    location isa AbstractString && !isempty(location) || problem_error(path, "file locations must be nonempty strings, got `$location`.")
    occursin("://", location) && problem_error(path, "remote file $location is not supported; download it first.")
    return isabspath(location) ? location : normpath(joinpath(directory, location))
end

function file_list(config, key, path, directory)
    haskey(config, key) || return String[]
    files = config[key]
    files isa AbstractVector || problem_error(path, "`$key` must be a list of files.")
    return [local_file(path, directory, file) for file in files]
end

# Cells are read as text; PEtab readers parse numbers, IDs, and formulas themselves.
read_table(file) = Tables.columntable(CSV.File(file; delim = '\t', types = String, strict = true))

function check_version(path, version)
    text = string(version)
    first(split(text, '.')) == "2" ||
        problem_error(path, "format_version $text is not supported; Corleone reads PEtab v2 problems.")
    return text
end

function model_files(path, directory, models)
    models isa AbstractDict || problem_error(path, "`model_files` must map model IDs to a location and a language.")
    return Dict{Symbol, PEtabModelFile}(
        map(collect(models)) do (id, model)
            model isa AbstractDict && Set(keys(model)) == Set(("location", "language")) ||
                problem_error(path, "model $id needs exactly `location` and `language`.")
            PEtabFormat.petab_id(id) => PEtabModelFile(local_file(path, directory, model["location"]), string(model["language"]))
        end
    )
end

# The PEtab SciML extension, under its specification's name or the test suite's.
const SCIML_EXTENSIONS = ("petab_sciml", "sciml")

function extensions(path, entries)
    entries isa AbstractDict || problem_error(path, "`extensions` must map extension names to settings.")
    for (name, settings) in entries
        settings isa AbstractDict && haskey(settings, "required") ||
            problem_error(path, "extension $name needs `version` and `required`.")
        settings["required"] === true && !(name in SCIML_EXTENSIONS) &&
            problem_error(path, "the problem requires the unsupported extension $name.")
    end
    count(in(SCIML_EXTENSIONS), keys(entries)) <= 1 || problem_error(path, "the PEtab SciML extension is given twice.")
    return Dict{String, Any}(entries)
end

function sciml_networks(path, directory, entries)
    entries isa AbstractDict && !isempty(entries) || problem_error(path, "`neural_networks` must map network IDs to settings.")
    return Dict{Symbol, PEtabNetworkModel}(
        map(collect(entries)) do (id, settings)
            settings isa AbstractDict && haskey(settings, "location") && haskey(settings, "pre_initialization") ||
                problem_error(path, "network $id needs `location` and `pre_initialization`.")
            format = lowercase(string(get(settings, "format", "yaml")))
            format == "yaml" || problem_error(path, "network $id has the unsupported format $format; Corleone reads YAML networks.")
            pre_initialization = settings["pre_initialization"]
            pre_initialization isa Bool || problem_error(path, "`pre_initialization` of network $id must be true or false.")
            spec = YAML.load_file(local_file(path, directory, settings["location"]))
            spec isa AbstractDict && string(get(spec, "nn_model_id", "")) == string(id) ||
                problem_error(path, "the file of network $id must define a network with `nn_model_id: $id`.")
            network = PEtabFormat.petab_id(id)
            network => PEtabNetworkModel(network, Dict{String, Any}(spec), pre_initialization)
        end
    )
end

function sciml_extension(path, directory, settings; parser, time)
    haskey(settings, "neural_networks") || problem_error(path, "the PEtab SciML extension needs `neural_networks`.")
    networks = sciml_networks(path, directory, settings["neural_networks"])
    files(key) = file_list(settings, key, path, directory)
    hybridization = mapreduce(file -> read_hybridization(read_table(file); parser, time), vcat, files("hybridization_files"); init = Pair{Symbol, Any}[])
    inputs = Dict{Symbol, Dict{String, Array{Float64}}}()
    parameters = Dict{Symbol, Any}()
    for file in files("array_files")
        content = PEtabFormat.read_arrays(file)
        for (id, datasets) in get(content.arrays, "inputs", Dict())
            entries = get!(inputs, PEtabFormat.petab_id(id), Dict{String, Array{Float64}}())
            for (name, values) in datasets
                haskey(entries, name) && problem_error(path, "array input $id has the dataset $name twice.")
                entries[name] = Float64.(values)
            end
        end
        for (network, layers) in get(content.arrays, "parameters", Dict())
            id = Symbol(network)
            haskey(parameters, id) && problem_error(path, "the parameters of network $network are given twice.")
            parameters[id] = (; arrays = layers, pytorch = content.pytorch_format)
        end
    end
    return PEtabSciML(; networks, hybridization, inputs, parameters)
end

function sciml_problem(path, directory, entries; parser, time)
    for name in SCIML_EXTENSIONS
        haskey(entries, name) && return sciml_extension(path, directory, entries[name]; parser, time)
    end
    return nothing
end

function PEtabFormat.read_problem(path::AbstractString; parser = PEtabMath(), time::Symbol = :t)
    config = YAML.load_file(path)
    config isa AbstractDict || problem_error(path, "the problem file must hold a mapping.")
    for key in REQUIRED_KEYS
        haskey(config, key) || problem_error(path, "the key `$key` is missing.")
    end
    for key in keys(config)
        key in REQUIRED_KEYS || key in OPTIONAL_KEYS || problem_error(path, "the key `$key` is not part of PEtab v2.")
    end
    directory = dirname(abspath(path))
    files(key) = file_list(config, key, path, directory)
    read_all(reader, key, init; kwargs...) = mapreduce(file -> reader(read_table(file); kwargs...), vcat, files(key); init)
    return PEtabProblem(;
        id = haskey(config, "id") ? PEtabFormat.petab_id(config["id"]) : nothing,
        format_version = check_version(path, config["format_version"]),
        models = model_files(path, directory, config["model_files"]),
        parameters = read_all(read_parameters, "parameter_files", PEtabFormat.PEtabParameter[]),
        observables = read_all(read_observables, "observable_files", PEtabFormat.PEtabObservable[]; parser, time),
        measurements = read_all(read_measurements, "measurement_files", PEtabFormat.PEtabMeasurement[]),
        conditions = read_all(read_conditions, "condition_files", PEtabFormat.PEtabCondition[]; parser, time),
        experiments = read_all(read_experiments, "experiment_files", PEtabFormat.PEtabExperiment[]),
        mapping = mapreduce(file -> read_mapping(read_table(file)), merge, files("mapping_files"); init = Dict{Symbol, String}()),
        extensions = haskey(config, "extensions") ? extensions(path, config["extensions"]) : Dict{String, Any}(),
        sciml = sciml_problem(path, directory, get(config, "extensions", Dict()); parser, time),
    )
end

end

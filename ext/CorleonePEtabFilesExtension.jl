module CorleonePEtabFilesExtension

using Corleone: PEtabFormat
using Corleone.PEtabFormat: PEtabMath, PEtabModelFile, PEtabProblem, read_conditions, read_experiments, read_mapping,
    read_measurements, read_observables, read_parameters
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

function extensions(path, entries)
    entries isa AbstractDict || problem_error(path, "`extensions` must map extension names to settings.")
    for (name, settings) in entries
        settings isa AbstractDict && haskey(settings, "required") ||
            problem_error(path, "extension $name needs `version` and `required`.")
        settings["required"] === true &&
            problem_error(path, "the problem requires the unsupported extension $name.")
    end
    return Dict{String, Any}(entries)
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
    )
end

end

# Executed tutorials are stored outside the documentation build, keyed by the
# content of everything that can change their output. This module only uses the
# standard library, so the examples workflow can plan a run without instantiating
# the documentation environment.
module TutorialCache

using Dates: UTC, now
using SHA: sha256
using TOML

export load_tutorials, tutorial_keys, stale_tutorials
export valid_entry, read_entry, save_entry!, restore_entry!, prune_store!, fetch_store!

# Bump to invalidate every stored tutorial, e.g. after changing the output format.
const CACHE_VERSION = 1

# Files outside example directories whose changes alter every rendered tutorial.
const SHARED_INPUTS = ("docs/examples/Project.toml", "docs/process_tutorials.jl", "docs/tutorial_cache.jl")

file_digest(path) = bytes2hex(open(sha256, path))

function input_files(path)
    isfile(path) && return [abspath(path)]
    isdir(path) || throw(ArgumentError("Missing tutorial input: $path"))
    files = String[]
    for (directory, subdirectories, filenames) in walkdir(path)
        filter!(name -> name ∉ (".git", ".cache"), subdirectories)
        for name in filenames
            name in ("Manifest.toml", ".DS_Store") && continue
            any(suffix -> endswith(name, suffix), (".cov", ".mem")) && continue
            push!(files, abspath(joinpath(directory, name)))
        end
    end
    return sort!(files)
end

function fingerprint(files, root; context = "")
    io = IOBuffer()
    println(io, context)
    for path in sort!(unique(files))
        # Length-prefixed names avoid ambiguous concatenations. Hashing contents
        # rather than mtimes keeps keys stable across checkouts.
        name = replace(relpath(path, root), '\\' => '/')
        println(io, ncodeunits(name), ":", name, ":", file_digest(path))
    end
    return bytes2hex(sha256(take!(io)))
end

"Packages developed in this repository, by name, with their directories."
function local_packages(root)
    packages = Dict{String, String}()
    directories = [root]
    library_root = joinpath(root, "lib")
    isdir(library_root) && append!(directories, filter(isdir, readdir(library_root; join = true)))
    for directory in directories
        project = joinpath(directory, "Project.toml")
        isfile(project) || continue
        name = get(TOML.parsefile(project), "name", nothing)
        isnothing(name) || (packages[name] = directory)
    end
    return packages
end

"Local packages named in `using`/`import` statements of `files`."
function imported_packages(files, packages)
    found = Set{String}()
    for file in files
        endswith(file, ".jl") || continue
        for line in eachline(file)
            m = match(r"^\s*(?:using|import)\s+(.*)$", line)
            isnothing(m) && continue
            for token in eachmatch(r"[A-Za-z_][A-Za-z0-9_]*", m.captures[1])
                haskey(packages, token.match) && push!(found, token.match)
            end
        end
    end
    return found
end

"Close `names` over the local packages' `[deps]`."
function package_closure(names, packages)
    closure = Set{String}()
    queue = collect(names)
    while !isempty(queue)
        name = pop!(queue)
        name in closure && continue
        push!(closure, name)
        deps = get(TOML.parsefile(joinpath(packages[name], "Project.toml")), "deps", Dict())
        append!(queue, filter(dep -> haskey(packages, dep), collect(keys(deps))))
    end
    return closure
end

"""
    load_tutorials(root)

Read `docs/tutorials.toml`. Each entry has a repository-relative `source`, an output
`name`, optionally `dependencies`: further repository-relative files or directories
the tutorial reads, e.g. through `include`, and optionally `page = true` for a
manual page rendered outside the gallery.
"""
function load_tutorials(root)
    entries = TOML.parsefile(joinpath(root, "docs", "tutorials.toml"))["tutorials"]
    names = String[]
    for entry in entries
        name = entry["name"]
        occursin(r"^[A-Za-z0-9_-]+$", name) || throw(ArgumentError("Invalid tutorial name: $name"))
        name in names && throw(ArgumentError("Duplicate tutorial name: $name"))
        push!(names, name)
        dependencies = get(entry, "dependencies", String[])
        dependencies isa AbstractVector && all(path -> path isa AbstractString, dependencies) ||
            throw(ArgumentError("dependencies of $name must be a list of repository-relative paths."))
        get(entry, "page", false) isa Bool || throw(ArgumentError("page of $name must be true or false."))
    end
    return entries
end

"""
    tutorial_keys(root, entry)

Return `(source = ..., full = ...)`. The source key covers the tutorial's example
directory and declared dependencies. The full key also covers the local packages the
tutorial imports, their local dependencies, the examples environment, the shared
rendering code, and the Julia minor version. Resolved third-party versions are
deliberately excluded: the examples manifest is not committed, so they would change
with every upstream release. The scheduled examples run refreshes them instead.
"""
function tutorial_keys(root, entry; packages = local_packages(root))
    source = joinpath(root, entry["source"])
    files = input_files(dirname(source))
    for dependency in get(entry, "dependencies", String[])
        append!(files, input_files(joinpath(root, dependency)))
    end
    identity = string(entry["name"], ":", entry["source"])
    source_key = fingerprint(files, root; context = "v$CACHE_VERSION:$identity")

    full_files = copy(files)
    for name in sort!(collect(package_closure(imported_packages(files, packages), packages)))
        directory = packages[name]
        push!(full_files, joinpath(directory, "Project.toml"))
        for part in ("src", "ext")
            path = joinpath(directory, part)
            isdir(path) && append!(full_files, input_files(path))
        end
    end
    for path in SHARED_INPUTS
        file = joinpath(root, path)
        isfile(file) && push!(full_files, file)
    end
    julia = "$(VERSION.major).$(VERSION.minor)"
    full_key = fingerprint(full_files, root; context = "v$CACHE_VERSION:julia-$julia:$identity")
    return (source = source_key, full = full_key)
end

entry_path(store, name) = joinpath(store, name)

function artifact_name(file, name)
    basename(file) == file || return false
    file in ("$name.md", "$name.jl") && return true
    startswith(file, "$name-") || return false
    return occursin(r"^-(?:figure-)?[0-9]+\.[A-Za-z0-9]+$", file[(ncodeunits(name) + 1):end])
end

"Return the stored metadata of `name` if the entry is complete and intact, else `nothing`."
function read_entry(store, name)
    marker = joinpath(entry_path(store, name), "entry.toml")
    isfile(marker) || return nothing
    try
        metadata = TOML.parsefile(marker)
        get(metadata, "version", nothing) == CACHE_VERSION || return nothing
        files = metadata["files"]
        haskey(files, "$name.md") && haskey(files, "$name.jl") || return nothing
        for (file, digest) in files
            artifact_name(file, name) || return nothing
            path = joinpath(entry_path(store, name), file)
            isfile(path) && !islink(path) || return nothing
            file_digest(path) == digest || return nothing
        end
        return metadata
    catch exception
        exception isa InterruptException && rethrow()
        @warn "Ignoring unreadable stored tutorial" tutorial = name exception
        return nothing
    end
end

"""
    valid_entry(store, name, keys; policy = :full)

Whether the stored output of `name` can stand in for executing it. `:full` requires
the full key to match. `:source` only requires the tutorial's own files to match, so
changes to package code reuse the stored output. `:any` accepts any intact entry.
"""
function valid_entry(store, name, keys; policy = :full)
    metadata = read_entry(store, name)
    isnothing(metadata) && return false
    policy === :any && return true
    policy === :source && return get(metadata, "source_key", nothing) == keys.source
    policy === :full && return get(metadata, "key", nothing) == keys.full
    throw(ArgumentError("Unknown tutorial cache policy: $policy"))
end

"Names of tutorials in `entries` whose stored output is missing or out of date."
function stale_tutorials(root, store, entries; policy = :full, packages = local_packages(root))
    return [
        entry["name"] for entry in entries
            if !valid_entry(store, entry["name"], tutorial_keys(root, entry; packages); policy)
    ]
end

function save_entry!(store, name, keys, output)
    destination = entry_path(store, name)
    mkpath(store)
    temporary = mktempdir(store; prefix = ".writing-")
    try
        files = Dict{String, String}()
        for file in readdir(output)
            artifact_name(file, name) || continue
            path = joinpath(output, file)
            isfile(path) && !islink(path) || continue
            cp(path, joinpath(temporary, file))
            files[file] = file_digest(path)
        end
        haskey(files, "$name.md") && haskey(files, "$name.jl") ||
            error("Incomplete tutorial outputs for $name; refusing to store them.")
        metadata = Dict(
            "version" => CACHE_VERSION, "key" => keys.full, "source_key" => keys.source,
            "files" => files, "julia" => string(VERSION), "built" => string(now(UTC)),
            "commit" => get(ENV, "GITHUB_SHA", ""),
        )
        open(io -> TOML.print(io, metadata; sorted = true), joinpath(temporary, "entry.toml"), "w")
        # Replace the entry only once it is complete.
        mv(temporary, destination; force = true)
    finally
        isdir(temporary) && rm(temporary; recursive = true)
    end
    return destination
end

"Copy the stored output of `name` into `output`. Returns whether it was intact."
function restore_entry!(store, name, output)
    metadata = read_entry(store, name)
    isnothing(metadata) && return false
    mkpath(output)
    for file in keys(metadata["files"])
        cp(joinpath(entry_path(store, name), file), joinpath(output, file); force = true)
    end
    return true
end

"Remove stored tutorials that are no longer registered."
function prune_store!(store, names)
    isdir(store) || return String[]
    removed = String[]
    for entry in readdir(store)
        startswith(entry, ".") && continue
        entry in names && continue
        rm(joinpath(store, entry); recursive = true)
        push!(removed, entry)
    end
    return removed
end

"""
    fetch_store!(store; remote, branch)

Replace `store` with the contents of `branch` on `remote`. A missing branch or an
unreachable remote leaves an empty store, so every tutorial counts as stale.
"""
function fetch_store!(store; remote, branch = "docs-examples")
    rm(store; recursive = true, force = true)
    mkpath(dirname(store))
    command = `git clone --quiet --depth=1 --single-branch --branch $branch $remote $store`
    if success(pipeline(command; stderr = devnull))
        rm(joinpath(store, ".git"); recursive = true, force = true)
        return true
    end
    @warn "Could not fetch stored tutorials; treating every tutorial as stale" remote branch
    rm(store; recursive = true, force = true)
    mkpath(store)
    return false
end

end

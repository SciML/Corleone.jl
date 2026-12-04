# List the tutorials the examples workflow has to execute. Only uses the standard
# library, so it runs before the documentation environment is instantiated:
#
#     julia --startup-file=no docs/plan_examples.jl [all|name,name,...]
#
# The optional argument forces those tutorials to run regardless of stored output.
# Fetches the store into docs/.cache/tutorials unless DOCS_TUTORIAL_STORE=local,
# prints one name per line, and writes `tutorials=<comma-separated names>` to
# $GITHUB_OUTPUT when set. DOCS_TUTORIAL_ONLY (comma-separated names) restricts the
# run to a subset of the registered tutorials.
include("tutorial_cache.jl")
using .TutorialCache

const ROOT = normpath(joinpath(@__DIR__, ".."))
const STORE = joinpath(@__DIR__, ".cache", "tutorials")

split_names(value) = filter(!isempty, strip.(split(value, ',')))

function plan(arguments; env = ENV)
    entries = load_tutorials(ROOT)
    names = [entry["name"] for entry in entries]
    only = split_names(get(env, "DOCS_TUTORIAL_ONLY", ""))
    unknown = setdiff(only, names)
    isempty(unknown) || error("Unknown tutorials in DOCS_TUTORIAL_ONLY: $(join(unknown, ", "))")
    isempty(only) || filter!(entry -> entry["name"] in only, entries)

    if get(env, "DOCS_TUTORIAL_STORE", "remote") != "local"
        repository = get(env, "GITHUB_REPOSITORY", "SciML/Corleone.jl")
        remote = get(env, "DOCS_TUTORIAL_REMOTE", "https://github.com/$repository.git")
        fetch_store!(STORE; remote, branch = get(env, "DOCS_TUTORIAL_BRANCH", "docs-examples"))
    end

    requested = isempty(arguments) ? "" : strip(arguments[1])
    selected = if requested == "all"
        [entry["name"] for entry in entries]
    else
        forced = split_names(requested)
        unknown = setdiff(forced, names)
        isempty(unknown) || error("Unknown tutorials requested: $(join(unknown, ", "))")
        stale = stale_tutorials(ROOT, STORE, entries; policy = :full)
        [entry["name"] for entry in entries if entry["name"] in stale || entry["name"] in forced]
    end
    return selected
end

# Package images are only reused on compatible CPUs; log what this runner has.
@info "Runner" cpu = Sys.cpu_info()[1].model threads = Sys.CPU_THREADS cpu_target = get(ENV, "JULIA_CPU_TARGET", "native")
selected = plan(ARGS)
foreach(println, selected)
if haskey(ENV, "GITHUB_OUTPUT")
    open(ENV["GITHUB_OUTPUT"], "a") do io
        println(io, "tutorials=", join(selected, ","))
    end
end

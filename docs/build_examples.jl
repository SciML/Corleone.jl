# Execute tutorials and manual pages and store their rendered output in
# docs/.cache/tutorials:
#
#     julia --project=docs/examples docs/build_examples.jl name,name,...
#
# Run docs/plan_examples.jl first; it fetches the store and lists stale tutorials.
# The documentation build also runs this script, in a separate process, for
# tutorials without usable stored output.
# Each tutorial runs separately, so one failure does not discard the others. The
# store keeps only registered tutorials. Exits with an error if any tutorial failed.
using DemoCards
using Literate
using YAML

include("process_tutorials.jl")

function build_examples(names)
    entries = Dict(entry["name"] => entry for entry in load_tutorials(REPOSITORY_ROOT))
    unknown = setdiff(names, keys(entries))
    isempty(unknown) || error("Unknown tutorials: $(join(unknown, ", "))")
    packages = TutorialCache.local_packages(REPOSITORY_ROOT)
    failed = String[]
    for name in names
        entry = entries[name]
        @info "Executing tutorial" name
        try
            elapsed = @elapsed (metadata = only(render_tutorials([entry]; execute = _ -> true)))
            page = read(joinpath(metadata["output"], "$name.md"), String)
            for block in large_outputs(page)
                @warn "Large output on a tutorial page; end the block with `;` or show a summary" name block
            end
            save_entry!(TUTORIAL_STORE, name, tutorial_keys(REPOSITORY_ROOT, entry; packages), metadata["output"])
            @info "Stored tutorial" name seconds = round(elapsed; digits = 1)
        catch exception
            exception isa InterruptException && rethrow()
            @error "Tutorial failed" name exception = (exception, catch_backtrace())
            push!(failed, name)
        end
    end
    removed = prune_store!(TUTORIAL_STORE, collect(keys(entries)))
    isempty(removed) || @info "Removed unregistered tutorials from the store" removed
    isempty(failed) || error("Tutorials failed: $(join(failed, ", "))")
    return nothing
end

build_examples(filter(!isempty, strip.(split(join(ARGS, ","), ','))))

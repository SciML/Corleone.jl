using Base64: base64decode
include("tutorial_cache.jl")
using .TutorialCache

const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, ".."))
const TUTORIAL_SECTIONS = (
    ("optimal_control", "Optimal control"),
    ("parameter_estimation", "Parameter estimation"),
    ("experimental_design", "Optimal experimental design"),
)
# Explicit output names keep published tutorial URLs stable when titles change.
const EXAMPLE_OUTPUT = joinpath(@__DIR__, "src", "examples")
# Registry entries with `page = true` are manual pages, rendered to docs/src/<name>.md.
const PAGE_OUTPUT = joinpath(@__DIR__, "src")
# Tutorials and pages execute in their own environment, never in the documentation
# build's process, which therefore does not load their packages.
const EXAMPLES_PROJECT = joinpath(@__DIR__, "examples")
const DEMO_SOURCE = joinpath(@__DIR__, ".democards", "gallery")
const GALLERY_OUTPUT = joinpath(@__DIR__, "src", "gallery")
# Executed tutorials, stored on a separate branch by the examples workflow.
const TUTORIAL_STORE = joinpath(@__DIR__, ".cache", "tutorials")

function extract_metadata(file_path)
    content = read(file_path, String)
    # Read DemoCards' native commented YAML frontmatter.
    m = match(r"\A# ---(?:\r?\n)((?:# .*\r?\n)*)# ---", content)

    if m !== nothing
        # Remove the comment prefix to obtain YAML.
        yaml_text = replace(m.captures[1], r"^# "m => "")
        return YAML.load(yaml_text)
    end
    # Try to get the first header for the title
    return nothing
end

# Keep plot data out of HTML pages and Documenter's text search index.
function tutorial_figures(content, title, outpath, name)
    index = 0
    content = replace(
        content, r"```@raw html\n<img [^\n]+>\n```" => block -> begin
            image = match(r"src=\"data:image/png;base64,\s*([^\"]+)\"", block)
            isnothing(image) && return block
            index += 1
            filename = "$name-figure-$index.png"
            write(joinpath(outpath, filename), base64decode(image.captures[1]))
            "![Trajectory plot for $title]($filename)"
        end
    )
    return replace(content, "![](" => "![Trajectory plot for $title](")
end

function preprocess_script(content)
    content = replace(
        content,
        "[`OptimizationLBFGSB.LBFGSB`](@extref)" =>
            "[`OptimizationLBFGSB.LBFGSB`](https://docs.sciml.ai/Optimization/stable/optimization_packages/lbfgsb/)",
        # Tutorial anchors referenced here live in the sublibrary's own tutorial tree,
        # which the root site does not build; degrade the links to plain text.
        "[OED-controlled example](@ref corleone_pe_lotka_oed_control)" => "the OED-controlled example"
    )
    content *= """
            # ## Appendix
            # ```@raw html
            # <details><summary>This example was built using these direct dependencies,</summary>
            # ```
            using Pkg
            Pkg.status()
            # ```@raw html
            # </details>
            # ```
            # ```@raw html
            # <details><summary>and using this machine and Julia version.</summary>
            # ```
            using InteractiveUtils
            InteractiveUtils.versioninfo()
            # ```@raw html
            # </details>
            # ```
            # ```@raw html
            # <details><summary>A more complete overview of all dependencies and their versions is also provided.</summary>
            # ```
            using Pkg
            Pkg.status(; mode = PKGMODE_MANIFEST)
            # ```@raw html
            # </details>
            # ```
    """
    return content
end


"""
    strip_hidden(script)

Remove the lines of a Literate script that end in `#hide`. Tutorials mark checks
of their own results this way: the documentation build executes them, so a
failing check fails the build, but readers see them neither on the page nor in
the downloaded script and notebook.
"""
strip_hidden(script) = replace(script, r"^[^\n]*#hide(?:\r?\n|\z)"m => "")

"""
    large_outputs(page; max_lines = 30, max_bytes = 5_000)

First lines of the code blocks whose output on a rendered tutorial page exceeds
`max_lines` lines or `max_bytes` bytes, before the appendix. End such a block with
`;` to suppress its output, or show a summary instead, e.g. `first(table, 5)`.
"""
function large_outputs(page; max_lines = 30, max_bytes = 5_000)
    content = first(split(page, "# Appendix"; limit = 2))
    output = r"````julia\n(.*?)\n````\n\n?(?:````\n(.*?)\n````|```@raw html\n(.*?)\n```)"s
    return [
        String(first(split(m.captures[1], '\n'))) for m in eachmatch(output, content)
            if (text = something(m.captures[2], m.captures[3]); count('\n', text) >= max_lines || ncodeunits(text) > max_bytes)
    ]
end

const SOURCE_BADGE = "https://img.shields.io/badge/download-julia-brightgreen.svg"
const NOTEBOOK_BADGE = "https://img.shields.io/badge/download-notebook-orange.svg"

"""
    tutorial_notebook(staged, title, name)

Write `docs/src/examples/<name>.ipynb` from the staged tutorial script, without
executing it: readers run notebooks themselves, and execution would double the
tutorial's cost. The DemoCards frontmatter is replaced by the title, and hidden
lines are removed.
"""
function tutorial_notebook(staged, title, name)
    script = replace(strip_hidden(read(staged, String)), r"\A# ---\r?\n(?:# .*\r?\n)*# ---\r?\n" => "# # $title\n"; count = 1)
    mktempdir() do directory
        source = joinpath(directory, "$name.jl")
        write(source, script)
        Literate.notebook(source, EXAMPLE_OUTPUT; name, execute = false, credit = false)
    end
    return "$name.ipynb"
end

html_attribute(value) = replace(value, "&" => "&amp;", "\"" => "&quot;", "<" => "&lt;", ">" => "&gt;")
html_image(alt, source) = "<img src=\"$(html_attribute(source))\" alt=\"$(html_attribute(alt))\">"
html_link(content, href; download = nothing) = string(
    "<a href=\"", html_attribute(href), "\"",
    isnothing(download) ? "" : " download=\"$(html_attribute(download))\"", ">", content, "</a>"
)

"""
    add_downloads!(metadata)

Write the tutorial's script and notebook next to its page and replace the page's
badge line with badges downloading them. Runs after stored pages are restored, so
changing the downloads never requires executing tutorials again.

The script is the tutorial source of the built commit, with its Literate comments
but without hidden lines (see `strip_hidden`); DemoCards' copy only keeps the
code. GitHub Pages serves both files as text, which browsers display; only an HTML link with a `download` attribute saves them, and only
for files of the same site. Documenter escapes inline HTML, so the whole badge line
becomes a raw HTML block. With pretty URLs the page lives in `examples/<name>/`,
next to which both files are copied.
"""
function add_downloads!(metadata)
    get(metadata, "page", false) && return nothing
    name = metadata["name"]
    script = "$name.jl"
    write(joinpath(EXAMPLE_OUTPUT, script), strip_hidden(read(metadata["source"], String)))
    notebook = tutorial_notebook(metadata["staged"], metadata["title"], name)
    path = joinpath(EXAMPLE_OUTPUT, "$name.md")
    lines = split(read(path, String), '\n')
    index = findfirst(line -> startswith(line, "[![Source code]"), lines)
    isnothing(index) && error("Missing source badge in the page of $name")
    # Keep other badges, e.g. the Julia version; pages stored by earlier versions of
    # this file may also carry a notebook badge.
    others = filter(m -> m.captures[1] ∉ ("Source code", "Notebook"), collect(eachmatch(r"!\[([^\]]*)\]\(([^)\s]+)\)", lines[index])))
    badges = [
        html_link(html_image("Source code", SOURCE_BADGE), "../$script"; download = script),
        html_link(html_image("Notebook", NOTEBOOK_BADGE), "../$notebook"; download = notebook),
        (html_image(m.captures[1], m.captures[2]) for m in others)...,
    ]
    lines[index] = "```@raw html\n<p>" * join(badges, " ") * "</p>\n```"
    return write(path, join(lines, '\n'))
end

function stage_tutorial(entry; execute)
    path = joinpath(REPOSITORY_ROOT, entry["source"])
    isfile(path) || error("Missing tutorial source: $path")
    name = entry["name"]
    metadata = something(extract_metadata(path), Dict("title" => name))
    category = get(
        metadata, "category",
        occursin("CorleoneOED", path) ? "experimental_design" : "optimal_control"
    )
    content = preprocess_script(read(path, String))
    # Each tutorial disables cover/notebook execution in its native frontmatter;
    # only Literate execution of the page itself is switched here.
    content = replace(content, "# ---\n" => "# ---\n# execute: $execute\n"; count = 1)
    staged = joinpath(DEMO_SOURCE, category, "$name.jl")
    write(staged, content)
    metadata["staged"] = staged
    metadata["name"] = name
    metadata["output"] = EXAMPLE_OUTPUT
    metadata["source"] = path
    metadata["link"] = joinpath(".", "examples", name)
    metadata["executed"] = execute
    return metadata
end

is_page(entry) = get(entry, "page", false)

function finalize_tutorial!(metadata)
    name = metadata["name"]
    output = metadata["output"]
    path = joinpath(output, "$name.md")
    edit_url = "https://github.com/SciML/Corleone.jl/blob/main/" * replace(relpath(metadata["source"], REPOSITORY_ROOT), '\\' => '/')
    content = tutorial_figures(read(path, String), metadata["title"], output, name)
    content = replace(content, r"```@meta\n.*?```\n"s => ""; count = 1)
    return write(path, "```@meta\nEditURL = \"$edit_url\"\n```\n\n" * content)
end

"""
    render_page(entry; execute)

Render a manual page from a Literate script to `docs/src/<name>.md`. Without
execution, code is shown in plain Julia blocks, so that Documenter does not run it
either: the page is replaced by its stored output.
"""
function render_page(entry; execute)
    name = entry["name"]
    path = joinpath(REPOSITORY_ROOT, entry["source"])
    isfile(path) || error("Missing page source: $path")
    title = match(r"^# # (?:\[([^\]]+)\]\(@id [^)]+\)|(.+))$"m, read(path, String))
    isnothing(title) && error("$path must start with a `# # Title` heading")
    for file in readdir(PAGE_OUTPUT)
        TutorialCache.artifact_name(file, name) && rm(joinpath(PAGE_OUTPUT, file))
    end
    options = execute ? (; execute = true) : (; codefence = "````julia" => "````")
    Literate.markdown(path, PAGE_OUTPUT; name, credit = false, options...)
    cp(path, joinpath(PAGE_OUTPUT, "$name.jl"); force = true)
    metadata = Dict(
        "name" => name, "title" => something(title.captures...), "source" => path,
        "output" => PAGE_OUTPUT, "page" => true, "executed" => execute,
    )
    finalize_tutorial!(metadata)
    return metadata
end

"""
    render_tutorials(entries; execute)

Generate the gallery, the tutorial pages, and the manual pages of `entries` into
`docs/src`. `execute(entry)` decides whether an entry runs; the others are rendered
without output, to be replaced by stored output. Returns the metadata of each entry.
"""
function render_tutorials(entries; execute)
    pages = [render_page(entry; execute = execute(entry)) for entry in entries if is_page(entry)]
    gallery = filter(!is_page, entries)
    isempty(gallery) && return pages
    return vcat(render_gallery(gallery; execute), pages)
end

function render_gallery(entries; execute)
    for path in (EXAMPLE_OUTPUT, DEMO_SOURCE, GALLERY_OUTPUT)
        isdir(path) && rm(path; recursive = true)
    end
    mkpath(EXAMPLE_OUTPUT)
    for (folder, title) in TUTORIAL_SECTIONS
        mkpath(joinpath(DEMO_SOURCE, folder))
        write(joinpath(DEMO_SOURCE, folder, "config.json"), "{\"title\":\"$title\"}")
    end
    tutorials = [stage_tutorial(entry; execute = execute(entry)) for entry in entries]

    sections = [
        folder for (folder, _) in TUTORIAL_SECTIONS
            if any(file -> endswith(file, ".jl"), readdir(joinpath(DEMO_SOURCE, folder)))
    ]
    for (folder, _) in TUTORIAL_SECTIONS
        folder in sections || rm(joinpath(DEMO_SOURCE, folder); recursive = true)
    end
    order = join(["\"$folder\"" for folder in sections], ",")
    write(joinpath(DEMO_SOURCE, "config.json"), "{\"title\":\"Tutorials\",\"theme\":\"bokehlist\",\"order\":[$order]}")

    # DemoCards owns Julia/Literate generation; retain published tutorial URLs.
    DemoCards.makedemos(
        DEMO_SOURCE; root = @__DIR__, credit = false, throw_error = true,
        edit_branch = "main",
    )
    for folder in sections
        for file in readdir(joinpath(GALLERY_OUTPUT, folder); join = true)
            mv(file, joinpath(EXAMPLE_OUTPUT, basename(file)); force = true)
        end
    end
    foreach(finalize_tutorial!, tutorials)
    return tutorials
end

# Reuse executed trajectory figures rather than running examples for covers.
function trajectory_covers(tutorials; draft = false)
    gallery_path = joinpath(GALLERY_OUTPUT, "index.md")
    gallery = read(gallery_path, String)
    for metadata in tutorials
        get(metadata, "page", false) && continue
        name = metadata["name"]
        figure = get(metadata, "cover_figure", 1)
        # `cover_figure: false` keeps the default cover for tutorials without plots.
        figure === false && continue
        image = joinpath(EXAMPLE_OUTPUT, "$name-figure-$figure.png")
        if !isfile(image)
            draft && continue
            error("Missing trajectory cover for $name: $image")
        end
        id = metadata["id"]
        cp(image, joinpath(GALLERY_OUTPUT, "covers", "$name.png"); force = true)
        gallery = replace(
            gallery,
            "![bokeh-list-card-cover-image](covers/democards_logo.svg)](@ref $id)" =>
                "![Trajectory plot for $(metadata["title"])](covers/$name.png)](@ref $id)"
        )
    end
    return write(gallery_path, gallery)
end

"""
    tutorial_policy(; draft, env = ENV)

How stored tutorial output may stand in for execution:

- `:any`: draft builds execute nothing and show any stored output.
- `:source`: pull requests execute only tutorials whose own files changed, so a
  package change does not rerun every tutorial.
- `:full`: `main`, tags, and local builds execute every tutorial whose inputs
  changed, so the published site never shows stale output.

`DOCS_TUTORIAL_POLICY` (`any`, `source`, `full`) overrides the choice.
"""
function tutorial_policy(; draft, env = ENV)
    if haskey(env, "DOCS_TUTORIAL_POLICY")
        policy = env["DOCS_TUTORIAL_POLICY"]
        policy in ("any", "source", "full") ||
            throw(ArgumentError("DOCS_TUTORIAL_POLICY must be any, source, or full; got $(repr(policy))"))
        return Symbol(policy)
    end
    draft && return :any
    get(env, "GITHUB_EVENT_NAME", "") == "pull_request" && return :source
    return :full
end

"""
    tutorial_store!(; env = ENV)

Fetch the stored tutorials. `DOCS_TUTORIAL_STORE=local` keeps `docs/.cache/tutorials`
as it is (e.g. after running `docs/build_examples.jl`), `false` ignores stored output.
"""
function tutorial_store!(; env = ENV)
    mode = get(env, "DOCS_TUTORIAL_STORE", "remote")
    mode == "false" && return nothing
    if mode == "remote"
        repository = get(env, "GITHUB_REPOSITORY", "SciML/Corleone.jl")
        remote = get(env, "DOCS_TUTORIAL_REMOTE", "https://github.com/$repository.git")
        fetch_store!(TUTORIAL_STORE; remote, branch = get(env, "DOCS_TUTORIAL_BRANCH", "docs-examples"))
    elseif mode != "local"
        throw(ArgumentError("DOCS_TUTORIAL_STORE must be remote, local, or false; got $mode"))
    end
    return TUTORIAL_STORE
end

"""
    execute_tutorials(names)

Execute `names` in the examples environment and store their output in
`docs/.cache/tutorials`, in a separate process running `docs/build_examples.jl`.
"""
function execute_tutorials(names)
    julia = Base.julia_cmd()
    project = "--project=$EXAMPLES_PROJECT"
    run(`$julia $project --startup-file=no -e "using Pkg; Pkg.instantiate()"`)
    run(`$julia $project --startup-file=no $(joinpath(@__DIR__, "build_examples.jl")) $(join(names, ","))`)
    return TUTORIAL_STORE
end

"Render all registered tutorials and pages for the documentation from stored output."
function prepare_tutorials(; draft)
    entries = load_tutorials(REPOSITORY_ROOT)
    store = tutorial_store!()
    policy = tutorial_policy(; draft)
    packages = TutorialCache.local_packages(REPOSITORY_ROOT)
    usable = Dict(
        entry["name"] => !isnothing(store) &&
            valid_entry(store, entry["name"], tutorial_keys(REPOSITORY_ROOT, entry; packages); policy)
            for entry in entries
    )
    stale = draft ? String[] : [entry["name"] for entry in entries if !usable[entry["name"]]]
    for entry in entries
        name = entry["name"]
        status = usable[name] ? "stored" : (draft ? "not executed" : "executed")
        @info "Tutorial" name status policy
    end
    isempty(stale) || (store = execute_tutorials(stale))
    tutorials = render_tutorials(entries; execute = _ -> false)
    for metadata in tutorials
        name = metadata["name"]
        usable[name] || name in stale || continue
        restore_entry!(store, name, metadata["output"]) ||
            error("Stored tutorial $name is missing or changed during the build; rerun with DOCS_TUTORIAL_STORE=false.")
    end
    foreach(add_downloads!, tutorials)
    trajectory_covers(tutorials; draft = draft || policy === :any)
    return tutorials
end

# Keep the OED, Inverse and MCP pages authoritative in their sublibraries; generate root-site pages
# with local cross-references and edit links pointing back to those source files.
function copy_sublibrary_pages()
    oed_output = joinpath(@__DIR__, "src", "oed")
    isdir(oed_output) && rm(oed_output; recursive = true)
    mkpath(oed_output)
    for page in ("index", "formulation", "designs", "numerics", "api", "references")
        source = joinpath(REPOSITORY_ROOT, "lib", "CorleoneOED", "docs", "src", "$page.md")
        content = read(source, String)
        for guide in ("shooting", "initialization", "trajectories", "optimization_contracts", "automatic_differentiation")
            content = replace(
                content,
                "https://github.com/SciML/Corleone.jl/blob/main/docs/src/$guide.md" => "../$guide.md"
            )
        end
        edit_url = replace(relpath(source, oed_output), '\\' => '/')
        write(
            joinpath(oed_output, "$page.md"),
            "```@meta\nCurrentModule = CorleoneOED\nEditURL = \"$edit_url\"\n```\n\n" * content
        )
    end

    inverse_output = joinpath(@__DIR__, "src", "inverse")
    isdir(inverse_output) && rm(inverse_output; recursive = true)
    mkpath(inverse_output)
    for page in ("index", "observations", "experiments", "api")
        source = joinpath(REPOSITORY_ROOT, "lib", "CorleoneInverse", "docs", "src", "$page.md")
        edit_url = replace(relpath(source, inverse_output), '\\' => '/')
        write(
            joinpath(inverse_output, "$page.md"),
            "```@meta\nCurrentModule = CorleoneInverse\nEditURL = \"$edit_url\"\n```\n\n" * read(source, String)
        )
    end

    mcp_output = joinpath(@__DIR__, "src", "mcp")
    isdir(mcp_output) && rm(mcp_output; recursive = true)
    mkpath(mcp_output)
    for page in ("index", "lotka_volterra")
        source = joinpath(REPOSITORY_ROOT, "lib", "CorleoneMCP", "docs", "src", "$page.md")
        edit_url = replace(relpath(source, mcp_output), '\\' => '/')
        write(joinpath(mcp_output, "$page.md"), "```@meta\nEditURL = \"$edit_url\"\n```\n\n" * read(source, String))
    end
    return nothing
end

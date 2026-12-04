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


const NOTEBOOK_BADGE = "https://img.shields.io/badge/download-notebook-orange.svg"

# DemoCards generates the page heading and anchor from native frontmatter.
# Keep that heading, and point the source badge at the authoritative script.
function normalize_demo_output(content)
    edit_url = match(r"EditURL = \"([^\"]+)\"", content).captures[1]
    source_url = replace(replace(edit_url, "github.com" => "raw.githubusercontent.com"), "/blob/" => "/")
    badge_link = r"(\[!\[Source code\]\([^\n)]*\)\]\()[^)]+(\))"
    return replace(
        content, badge_link => m -> begin
            captures = match(badge_link, m).captures
            captures[1] * source_url * captures[2]
        end; count = 1
    )
end

"""
    tutorial_notebook(staged, title, name)

Write `docs/src/examples/<name>.ipynb` from the staged tutorial script, without
executing it: readers run notebooks themselves, and execution would double the
tutorial's cost. The DemoCards frontmatter is replaced by the title.
"""
function tutorial_notebook(staged, title, name)
    script = replace(read(staged, String), r"\A# ---\r?\n(?:# .*\r?\n)*# ---\r?\n" => "# # $title\n"; count = 1)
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

# Markdown badges as HTML: `[![alt](image)](link)` and `![alt](image)`.
function badges_html(line)
    badges = String[]
    for m in eachmatch(r"\[!\[([^\]]*)\]\(([^)\s]+)\)\]\(([^)\s]+)\)|!\[([^\]]*)\]\(([^)\s]+)\)", line)
        push!(
            badges, isnothing(m.captures[1]) ? html_image(m.captures[4], m.captures[5]) :
                html_link(html_image(m.captures[1], m.captures[2]), m.captures[3])
        )
    end
    return badges
end

"""
    add_notebook!(metadata)

Generate the tutorial's notebook and add a badge downloading it after the source
badge of its page. Runs after stored pages are restored, so stored pages never
contain the badge and changing how notebooks are linked does not require executing
tutorials again.

GitHub Pages serves notebooks as JSON, which browsers display; only an HTML link
with a `download` attribute saves them. Documenter escapes inline HTML, so the
whole badge line becomes a raw HTML block. With pretty URLs the page lives in
`examples/<name>/`, next to which the notebook is copied.
"""
function add_notebook!(metadata)
    name = basename(metadata["link"])
    notebook = tutorial_notebook(metadata["staged"], metadata["title"], name)
    path = joinpath(EXAMPLE_OUTPUT, "$name.md")
    lines = split(read(path, String), '\n')
    index = findfirst(line -> startswith(line, "[![Source code]"), lines)
    isnothing(index) && error("Missing source badge in the page of $name")
    # Drop a notebook badge stored in pages by earlier versions of this file.
    line = replace(lines[index], r"\s*\[!\[Notebook\]\([^)]*\)\]\([^)]*\)" => "")
    badges = badges_html(line)
    notebook_badge = html_link(html_image("Notebook", NOTEBOOK_BADGE), "../$notebook"; download = notebook)
    insert!(badges, 2, notebook_badge)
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
    metadata["source"] = path
    metadata["link"] = joinpath(".", "examples", name)
    metadata["executed"] = execute
    return metadata
end

function finalize_tutorial!(metadata)
    name = basename(metadata["link"])
    path = joinpath(EXAMPLE_OUTPUT, "$name.md")
    edit_url = "https://github.com/SciML/Corleone.jl/blob/main/" * replace(relpath(metadata["source"], REPOSITORY_ROOT), '\\' => '/')
    content = tutorial_figures(read(path, String), metadata["title"], EXAMPLE_OUTPUT, name)
    content = replace(content, r"```@meta\n.*?```\n"s => ""; count = 1)
    return write(path, normalize_demo_output("```@meta\nEditURL = \"$edit_url\"\n```\n\n" * content))
end

"""
    render_tutorials(entries; execute)

Generate the gallery and the pages of `entries` into `docs/src`. `execute(entry)`
decides whether a tutorial runs; the others are rendered without output, to be
replaced by stored output. Returns the metadata of each tutorial.
"""
function render_tutorials(entries; execute)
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
        name = basename(metadata["link"])
        figure = get(metadata, "cover_figure", 1)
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
    haskey(env, "DOCS_TUTORIAL_POLICY") && return Symbol(env["DOCS_TUTORIAL_POLICY"])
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

"Render all registered tutorials for the documentation, reusing stored output."
function prepare_tutorials(; draft)
    entries = load_tutorials(REPOSITORY_ROOT)
    store = tutorial_store!()
    policy = tutorial_policy(; draft)
    packages = TutorialCache.local_packages(REPOSITORY_ROOT)
    reuse = Dict(
        entry["name"] => !isnothing(store) &&
            valid_entry(store, entry["name"], tutorial_keys(REPOSITORY_ROOT, entry; packages); policy)
            for entry in entries
    )
    for entry in entries
        status = reuse[entry["name"]] ? "stored" : (draft ? "not executed" : "executed")
        @info "Tutorial" name = entry["name"] status policy
    end
    tutorials = render_tutorials(entries; execute = entry -> !draft && !reuse[entry["name"]])
    for metadata in tutorials
        name = basename(metadata["link"])
        reuse[name] || continue
        restore_entry!(store, name, EXAMPLE_OUTPUT) ||
            error("Stored tutorial $name changed during the build; rerun with DOCS_TUTORIAL_STORE=false.")
    end
    foreach(add_notebook!, tutorials)
    trajectory_covers(tutorials; draft = draft || policy === :any)
    return tutorials
end

# Keep the OED guide/API authoritative in the sublibrary; generate root-site pages
# with local cross-references and edit links pointing back to those source files.
function copy_sublibrary_pages()
    # Remove pages generated by older documentation builds.
    benchmark_output = joinpath(@__DIR__, "src", "benchmarks")
    isdir(benchmark_output) && rm(benchmark_output; recursive = true)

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
    return nothing
end

using Markdown
using TOML

# Literate inserts results that can show as `text/markdown` verbatim, so Documenter
# processes them like the rest of the page (anchors, `@ref` links, math). A
# `Markdown.MD` would be inserted as HTML instead, which Literate prefers.
struct MarkdownOutput
    text::String
end
Base.show(io::IO, ::MIME"text/markdown", output::MarkdownOutput) = print(io, output.text)

"""
    extension_docstrings(packages...)

Markdown documenting every docstring defined in the loaded package extensions of
`packages`: a section per package that has any, and a subsection per docstring,
ordered by extension, name, and source line. Extensions whose trigger packages are
not loaded are skipped.
"""
function extension_docstrings(packages::Module...)
    sections = String[]
    for package in packages
        docstrings = package_docstrings(package)
        isempty(docstrings) && continue
        push!(sections, "## $package\n", docstrings...)
    end
    isempty(sections) && error("No extension docstrings found; are the trigger packages loaded?")
    return MarkdownOutput(join(sections, "\n"))
end

function package_docstrings(package::Module)
    project = TOML.parsefile(joinpath(pkgdir(package), "Project.toml"))
    sections = String[]
    for extension in sort!(collect(keys(get(project, "extensions", Dict()))))
        mod = Base.get_extension(package, Symbol(extension))
        isnothing(mod) && continue
        entries = [
            (string(binding.var), docstr) for (binding, multidoc) in Base.Docs.meta(mod)
                for docstr in values(multidoc.docs)
        ]
        sort!(entries; by = ((name, docstr),) -> (name, get(docstr.data, :linenumber, 0)))
        seen = Dict{String, Int}()
        for (name, docstr) in entries
            # Stable anchors: numbered only when a name has several docstrings.
            count = seen[name] = get(seen, name, 0) + 1
            id = lowercase("ext_$(extension)_$(name)" * (count > 1 ? "_$count" : ""))
            text = sprint(show, MIME("text/markdown"), Base.Docs.parsedoc(docstr))
            push!(
                sections,
                "### [`$name`](@id $id)\n\n*Defined in `$extension`, loaded with " *
                    "$(join(("`$trigger`" for trigger in triggers(project, extension)), " and ")).*\n\n$text\n"
            )
        end
    end
    return sections
end

function triggers(project, extension)
    trigger = project["extensions"][extension]
    return trigger isa AbstractString ? [trigger] : trigger
end

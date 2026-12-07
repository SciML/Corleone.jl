# Links from package names in the documentation prose to the packages' own
# documentation, listed in docs/packages.toml. Standard library only, so the
# documentation tests can load it without the documentation environment.
module PackageLinks

using TOML

export load_packages, documentation_pages, package_mentions, unlinked_first_mentions, link_first_mentions

const DOCS = @__DIR__
const ROOT = normpath(joinpath(DOCS, ".."))

load_packages(path = joinpath(DOCS, "packages.toml")) = TOML.parsefile(path)["packages"]::Dict{String, Any}

# Pages generated from Literate scripts in docs/manual, and bibliographies, whose
# titles contain ordinary words such as "Optimization".
const SKIPPED_PAGES = ("docs/src/modelingtoolkit.md", "docs/src/extensions.md", "docs/src/references.md", "lib/CorleoneOED/docs/src/references.md")

"""
    documentation_pages(root = ROOT)

Repository-relative paths of the handwritten documentation sources: tutorials and
manual scripts registered in `docs/tutorials.toml`, the handwritten pages of
`docs/src`, and the CorleoneOED and CorleoneInverse manuals.
"""
function documentation_pages(root = ROOT)
    registry = TOML.parsefile(joinpath(root, "docs", "tutorials.toml"))
    pages = String[entry["source"] for entry in registry["tutorials"]]
    for directory in ("docs/src", "lib/CorleoneOED/docs/src", "lib/CorleoneInverse/docs/src")
        for file in sort!(readdir(joinpath(root, directory)))
            endswith(file, ".md") && push!(pages, "$directory/$file")
        end
    end
    return filter(page -> page ∉ SKIPPED_PAGES, pages)
end

"""
    prose_lines(text, literate)

Indices and text ranges of the prose lines of a Markdown page or, if `literate`,
of the comments of a Literate script. Code blocks, frontmatter, headings,
admonition titles, tables, and raw HTML are skipped.
"""
function prose_lines(text, literate)
    lines = split(text, '\n')
    result = Tuple{Int, UnitRange{Int}}[]
    code = false
    frontmatter = literate && !isempty(lines) && lines[1] == "# ---"
    for (index, line) in enumerate(lines)
        if frontmatter
            index > 1 && line == "# ---" && (frontmatter = false)
            continue
        end
        offset = 0
        if literate
            startswith(line, "# ") || continue
            offset = 2
        end
        body = lstrip(line[(offset + 1):end])
        if startswith(body, "```")
            code = !code
            continue
        end
        code && continue
        any(prefix -> startswith(body, prefix), ("#", "!!!", "<", "|")) && continue
        push!(result, (index, (offset + 1):lastindex(line)))
    end
    return result
end

# Code spans, link or image texts with their targets, and link targets.
function masked_regions(line)
    regions = Tuple{UnitRange{Int}, Union{Nothing, String}}[]
    for m in eachmatch(r"(`+).*?\1", line)
        push!(regions, (m.offset:(m.offset + ncodeunits(m.match) - 1), nothing))
    end
    for m in eachmatch(r"!?\[([^\]]*)\]\(([^)]*)\)", line)
        text_end = m.offsets[1] + ncodeunits(m.captures[1])
        push!(regions, (m.offset:text_end, String(m.captures[2])))
        push!(regions, ((text_end + 1):(m.offset + ncodeunits(m.match) - 1), nothing))
    end
    return regions
end

# A link to the package's documentation, directly or through DocumenterInterLinks.
function links_to(target, package, url)
    isnothing(target) && return false
    startswith(target, url) && return true
    return target == "@extref $package" || startswith(target, "@extref $package ")
end

"""
    package_mentions(text, packages; literate)

Mentions of `packages` (names to URLs) in the prose of `text`, in order, as named
tuples `(; package, line, range, linked)`. `linked` is `true` for the text of a
link to the package's documentation, by URL or `@extref`; mentions in code, in
link targets, or in the text of other links are not returned.
"""
function package_mentions(text, packages; literate)
    lines = split(text, '\n')
    names = sort!(collect(keys(packages)); by = length, rev = true)
    pattern = Regex("(?<![\\w./-])(" * join(names, "|") * ")(?:\\.jl)?(?![\\w-])")
    mentions = @NamedTuple{package::String, line::Int, range::UnitRange{Int}, linked::Bool}[]
    for (index, span) in prose_lines(text, literate)
        line = lines[index]
        regions = masked_regions(line)
        for m in eachmatch(pattern, line)
            m.offset in span || continue
            range = m.offset:(m.offset + ncodeunits(m.match) - 1)
            package = String(m.captures[1])
            region = findfirst(r -> first(range) in first(r), regions)
            if isnothing(region)
                push!(mentions, (; package, line = index, range, linked = false))
            elseif links_to(last(regions[region]), package, packages[package])
                push!(mentions, (; package, line = index, range, linked = true))
            end
        end
    end
    return mentions
end

"""
    unlinked_first_mentions(text, packages; literate)

The first mention of each package that is not a link to its documentation.
"""
function unlinked_first_mentions(text, packages; literate)
    seen = Set{String}()
    result = eltype(package_mentions(text, packages; literate))[]
    for mention in package_mentions(text, packages; literate)
        mention.package in seen && continue
        push!(seen, mention.package)
        mention.linked || push!(result, mention)
    end
    return result
end

"""
    link_first_mentions(text, packages; literate)

`text` with the first mention of each package linked to its documentation.
"""
function link_first_mentions(text, packages; literate)
    lines = split(text, '\n')
    for mention in reverse(unlinked_first_mentions(text, packages; literate))
        line = lines[mention.line]
        name = line[mention.range]
        lines[mention.line] = string(
            line[1:prevind(line, first(mention.range))], "[", name, "](", packages[mention.package], ")",
            line[nextind(line, last(mention.range)):end]
        )
    end
    return join(lines, '\n')
end

end

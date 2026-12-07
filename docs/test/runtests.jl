# Tests of the tutorial store. Standard library only:
#
#     julia --startup-file=no docs/test/runtests.jl
using Test, TOML
include("../tutorial_cache.jl")
using .TutorialCache
include("../package_links.jl")
using .PackageLinks
using .TutorialCache: local_packages, package_closure, imported_packages

const DOCS = dirname(@__DIR__)

# Rendering needs the documentation environment; choosing the policy does not.
module Rendering
    include(joinpath(dirname(@__DIR__), "process_tutorials.jl"))
end

function package(root, directory, name; deps = String[])
    mkpath(joinpath(root, directory, "src"))
    lines = ["name = \"$name\"", "[deps]"]
    append!(lines, ["$dep = \"00000000-0000-0000-0000-000000000000\"" for dep in deps])
    write(joinpath(root, directory, "Project.toml"), join(lines, "\n") * "\n")
    write(joinpath(root, directory, "src", "$name.jl"), "module $name end\n")
    return nothing
end

function fixture(root)
    package(root, ".", "Core")
    package(root, "lib/Inverse", "Inverse"; deps = ["Core", "Unrelated"])
    package(root, "lib/Design", "Design"; deps = ["Core"])
    mkpath(joinpath(root, "docs"))
    for file in ("process_tutorials.jl", "tutorial_cache.jl")
        cp(joinpath(DOCS, file), joinpath(root, "docs", file))
    end
    write(joinpath(root, "docs", "Project.toml"), "[deps]\n")
    for (directory, source) in (
            "examples/plain" => "using Core\n",
            "lib/Inverse/examples/fit" => "using Inverse, Random\n",
            "lib/Inverse/examples/designed" => "import Inverse\ninclude(\"../shared/design.jl\")\n",
            "lib/Inverse/examples/shared" => "using Design\n",
        )
        mkpath(joinpath(root, directory))
        write(joinpath(root, directory, endswith(directory, "shared") ? "design.jl" : "main.jl"), source)
    end
    write(
        joinpath(root, "docs", "tutorials.toml"), """
        [[tutorials]]
        source = "examples/plain/main.jl"
        name = "plain"

        [[tutorials]]
        source = "lib/Inverse/examples/fit/main.jl"
        name = "fit"

        [[tutorials]]
        source = "lib/Inverse/examples/designed/main.jl"
        name = "designed"
        dependencies = ["lib/Inverse/examples/shared/design.jl"]
        """
    )
    return root
end

touch_file(root, path) = open(io -> println(io, "# changed"), joinpath(root, path), "a")
keys_of(root) = Dict(entry["name"] => tutorial_keys(root, entry) for entry in load_tutorials(root))

function changed(f, root)
    before = keys_of(root)
    f()
    after = keys_of(root)
    return (
        source = Set(name for name in keys(before) if before[name].source != after[name].source),
        full = Set(name for name in keys(before) if before[name].full != after[name].full),
    )
end

function outputs(directory, name; figure = "png")
    mkpath(directory)
    write(joinpath(directory, "$name.md"), "# $name\n")
    write(joinpath(directory, "$name.jl"), "x = 1\n")
    write(joinpath(directory, "$name-figure-1.png"), figure)
    write(joinpath(directory, "unrelated.md"), "not stored")
    return directory
end

# Merges can combine identical TOML keys without a conflict; Pkg then refuses
# to load the environment, even if no test group uses it.
@testset "Project files parse" begin
    root = dirname(DOCS)
    projects = String[]
    for (dir, dirs, files) in walkdir(root)
        filter!(d -> !startswith(d, "."), dirs)
        "Project.toml" in files && push!(projects, joinpath(dir, "Project.toml"))
    end
    @test joinpath(root, "lib", "CorleoneInverse", "examples", "Project.toml") in projects
    for project in projects
        @test TOML.tryparsefile(project) isa Dict
    end
end

@testset "Profile tutorial imports SciMLBase from its owner" begin
    source = joinpath(dirname(DOCS), "lib", "CorleoneInverse", "examples", "likelihood_profile", "main.jl")
    @test any(startswith("using SciMLBase: successful_retcode"), readlines(source))
    project = TOML.parsefile(joinpath(DOCS, "examples", "Project.toml"))
    @test haskey(project["deps"], "SciMLBase")
    @test project["compat"]["SciMLBase"] == "3"
end

@testset "Hidden tutorial lines" begin
    script = "# Fit\nfit = solve(problem)\n@assert successful_retcode(fit) #hide\nfit #hide\nfit\n"
    @test Rendering.strip_hidden(script) == "# Fit\nfit = solve(problem)\nfit\n"
    @test Rendering.strip_hidden("x = 1\ncheck(x) #hide") == "x = 1\n"
    @test Rendering.strip_hidden("show(\"#hide\") # not hidden\n") == "show(\"#hide\") # not hidden\n"
end

@testset "Large tutorial outputs" begin
    block(code, output) = "````julia\n$code\n````\n\n````\n$output\n````\n"
    page = block("x = 1", "1") * block("layer = ShootingLayer(\n    problem\n)", join(1:40, '\n')) *
        block("table", repeat("a", 6_000)) * "## Appendix\n" * block("Pkg.status()", join(1:500, '\n'))
    @test Rendering.large_outputs(page) == ["layer = ShootingLayer(", "table"]
end

@testset "Package links" begin
    packages = load_packages()
    @testset "$page" for page in documentation_pages()
        text = read(joinpath(dirname(DOCS), page), String)
        unlinked = unlinked_first_mentions(text, packages; literate = endswith(page, ".jl"))
        @test isempty([(mention.package, mention.line) for mention in unlinked])
    end

    urls = Dict("Lux" => "https://lux.example/", "Optimization" => "https://opt.example/")
    text = """
    Lux layers and `Lux` code. Optimization.jl solves them, and Lux again.
    [Optimization](https://opt.example/guide) is already linked.
    """
    @test [(m.package, m.linked) for m in package_mentions(text, urls; literate = false)] ==
        [("Lux", false), ("Optimization", false), ("Lux", false), ("Optimization", true)]
    @test startswith(
        link_first_mentions(text, urls; literate = false),
        "[Lux](https://lux.example/) layers and `Lux` code. [Optimization.jl](https://opt.example/) solves them, and Lux again."
    )
    script = "# ---\n# title: Lux\n# ---\n\n# ## Lux\n# A Lux model, see [`Lux`](@extref Lux).\nLux = 1\n"
    @test [m.line for m in package_mentions(script, urls; literate = true)] == [6]
    @test !isempty(unlinked_first_mentions("[the model](@extref Lux :std:doc:`index`) uses Lux.", urls; literate = false))
    @test isempty(unlinked_first_mentions("[Lux](@extref Lux :std:doc:`index`) and Lux.", urls; literate = false))
end

@testset "Tutorial store" begin
    @testset "Dependencies" begin
        mktempdir() do root
            fixture(root)
            packages = local_packages(root)
            @test sort!(collect(keys(packages))) == ["Core", "Design", "Inverse"]
            @test package_closure(["Inverse"], packages) == Set(["Inverse", "Core"])
            files = [joinpath(root, "lib/Inverse/examples/fit/main.jl")]
            @test imported_packages(files, packages) == Set(["Inverse"])
        end
    end

    @testset "Keys follow each tutorial's inputs" begin
        mktempdir() do root
            fixture(root)
            @test keys_of(root) == keys_of(root)

            # The tutorial's own directory changes both keys of that tutorial only.
            @test changed(() -> touch_file(root, "lib/Inverse/examples/fit/main.jl"), root) ==
                (source = Set(["fit"]), full = Set(["fit"]))
            # Declared dependencies count as the tutorial's own files.
            @test changed(() -> touch_file(root, "lib/Inverse/examples/shared/design.jl"), root) ==
                (source = Set(["designed"]), full = Set(["designed"]))
            # Package code invalidates only the full keys of tutorials importing it,
            # directly, through a dependency file, or through another local package.
            @test changed(() -> touch_file(root, "lib/Inverse/src/Inverse.jl"), root) ==
                (source = Set(), full = Set(["fit", "designed"]))
            @test changed(() -> touch_file(root, "lib/Design/src/Design.jl"), root) ==
                (source = Set(), full = Set(["designed"]))
            @test changed(() -> touch_file(root, "src/Core.jl"), root) ==
                (source = Set(), full = Set(["plain", "fit", "designed"]))
            # Rendering code affects every tutorial.
            @test changed(() -> touch_file(root, "docs/process_tutorials.jl"), root) ==
                (source = Set(), full = Set(["plain", "fit", "designed"]))
            # Unrelated files and manifests affect nothing.
            @test changed(() -> write(joinpath(root, "docs", "Manifest.toml"), "x = 1\n"), root) ==
                (source = Set(), full = Set())
            @test changed(() -> write(joinpath(root, "README.md"), "x\n"), root) ==
                (source = Set(), full = Set())
        end
    end

    @testset "Registry validation" begin
        mktempdir() do root
            fixture(root)
            path = joinpath(root, "docs", "tutorials.toml")
            registry = read(path, String)
            write(path, registry * "\n[[tutorials]]\nsource = \"examples/plain/main.jl\"\nname = \"plain\"\n")
            @test_throws ArgumentError load_tutorials(root)
            write(path, "[[tutorials]]\nsource = \"examples/plain/main.jl\"\nname = \"../escape\"\n")
            @test_throws ArgumentError load_tutorials(root)
        end
    end

    @testset "Entries" begin
        mktempdir() do root
            fixture(root)
            store = joinpath(root, "store")
            output = outputs(joinpath(root, "output"), "fit")
            entry = only(filter(entry -> entry["name"] == "fit", load_tutorials(root)))
            keys = tutorial_keys(root, entry)
            entries = load_tutorials(root)

            @test !valid_entry(store, "fit", keys)
            @test sort!(stale_tutorials(root, store, entries)) == ["designed", "fit", "plain"]
            save_entry!(store, "fit", keys, output)
            @test sort!(readdir(joinpath(store, "fit"))) == ["entry.toml", "fit-figure-1.png", "fit.jl", "fit.md"]
            @test valid_entry(store, "fit", keys)
            @test sort!(stale_tutorials(root, store, entries)) == ["designed", "plain"]

            # Package changes: stale for `main`, still reusable on pull requests.
            touch_file(root, "lib/Inverse/src/Inverse.jl")
            changed_keys = tutorial_keys(root, entry)
            @test !valid_entry(store, "fit", changed_keys; policy = :full)
            @test valid_entry(store, "fit", changed_keys; policy = :source)
            @test valid_entry(store, "fit", changed_keys; policy = :any)
            @test_throws ArgumentError valid_entry(store, "fit", changed_keys; policy = :other)
            # Own changes: stale everywhere but in drafts.
            touch_file(root, "lib/Inverse/examples/fit/main.jl")
            changed_keys = tutorial_keys(root, entry)
            @test !valid_entry(store, "fit", changed_keys; policy = :source)
            @test valid_entry(store, "fit", changed_keys; policy = :any)

            restored = joinpath(root, "restored")
            @test restore_entry!(store, "fit", restored)
            @test read(joinpath(restored, "fit-figure-1.png"), String) == "png"
            @test !isfile(joinpath(restored, "unrelated.md"))
            @test !restore_entry!(store, "plain", restored)

            # Corrupted or incomplete entries are never used.
            write(joinpath(store, "fit", "fit-figure-1.png"), "tampered")
            @test isnothing(read_entry(store, "fit"))
            @test !restore_entry!(store, "fit", restored)
            rm(joinpath(output, "fit.jl"))
            @test_throws ErrorException save_entry!(store, "fit", keys, output)

            save_entry!(store, "plain", keys, outputs(joinpath(root, "plain"), "plain"))
            mkpath(joinpath(store, ".writing-leftover"))
            @test prune_store!(store, ["plain"]) == ["fit"]
            @test sort!(readdir(store)) == [".writing-leftover", "plain"]
        end
    end

    @testset "Policy" begin
        policy(env; draft = false) = Rendering.tutorial_policy(; draft, env)
        @test policy(Dict{String, String}()) === :full
        @test policy(Dict{String, String}(); draft = true) === :any
        @test policy(Dict("GITHUB_EVENT_NAME" => "pull_request")) === :source
        @test policy(Dict("DOCS_TUTORIAL_POLICY" => "full", "GITHUB_EVENT_NAME" => "pull_request")) === :full
        @test_throws ArgumentError policy(Dict("DOCS_TUTORIAL_POLICY" => "strict"))
    end

    @testset "Fetching" begin
        mktempdir() do root
            remote = joinpath(root, "remote")
            mkpath(joinpath(remote, "plain"))
            write(joinpath(remote, "plain", "entry.toml"), "version = 1\n")
            git(args...) = run(pipeline(`git -C $remote $args`; stdout = devnull, stderr = devnull))
            git("init", "--quiet", "--initial-branch=docs-examples")
            git("-c", "user.name=t", "-c", "user.email=t@t", "add", "--all")
            git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "--quiet", "-m", "store")

            store = joinpath(root, "store")
            mkpath(joinpath(store, "stale"))
            @test fetch_store!(store; remote)
            @test readdir(store) == ["plain"]
            @test (@test_logs (:warn,) fetch_store!(store; remote, branch = "missing")) == false
            @test isdir(store) && isempty(readdir(store))
        end
    end
end

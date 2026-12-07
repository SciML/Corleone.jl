# Building the documentation

The manual documents the checked-out Corleone, CorleoneOED, and CorleoneInverse
packages. All commands run from the repository root.

## Setup

There are two environments, both using the checked-out packages through their
`[sources]`:

- `docs/` builds the site: Documenter and the packages used by the manual's own
  `@example` blocks.
- `docs/examples/` executes the tutorials and the manual pages generated from
  `docs/manual/` (see [Stored tutorials](#stored-tutorials)). The documentation
  build only starts it, in a separate process, when a tutorial has to run.

Instantiate them once:

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs/examples -e 'using Pkg; Pkg.instantiate()'
```

`make.jl` uses `docs/` as is and never resolves packages itself. If a manifest from
an older checkout fails to load, delete it and instantiate again.

## Building

```sh
julia --project=docs docs/make.jl
```

A full build executes every tutorial and `@example` block, runs the doctests,
checks that all exported names are documented, and resolves cross-references.
Useful environment variables:

| Variable | Effect |
|---|---|
| `DOCS_DRAFT=true` | Draft build: skips all code execution, so tutorials have no output or plots. Much faster for checking prose and links. |
| `DOCS_LINKCHECK=true` | Also checks external URLs. |
| `CI=false` | Never deploy. Deployment only runs when `CI=true`. |

| `DOCS_TUTORIAL_STORE` | `remote` (default) fetches stored tutorials, `local` uses `docs/.cache/tutorials` as is, `false` ignores stored output. |
| `DOCS_TUTORIAL_POLICY` | Overrides when stored output replaces execution: `full`, `source`, or `any` (see below). |

On GitHub pull requests, the build is a draft unless the PR changes `examples/`,
`lib/CorleoneOED/examples/`, `lib/CorleoneInverse/examples/`,
`docs/process_tutorials.jl`, `docs/tutorial_cache.jl`, `docs/tutorials.toml`,
`docs/examples/`, or `docs/manual/`.
Builds on `main`, tags, and local builds execute everything unless `DOCS_DRAFT` is
set. Tutorials are an exception: see the next section.

## Stored tutorials

Executing the tutorials takes most of a full build, so they run in a separate
workflow, `.github/workflows/Examples.yml`. It executes the tutorials whose inputs
changed and stores their rendered pages and figures on the `docs-examples` branch.
The documentation build fetches that branch and only executes tutorials without
usable stored output, through `docs/build_examples.jl` in the `docs/examples`
environment.

Manual pages whose code needs packages the rest of the manual doesn't, such as the
ModelingToolkit guide, are handled the same way: write them as Literate scripts
under `docs/manual/<name>/main.jl` and register them in `docs/tutorials.toml` with
`page = true`. They are rendered to `docs/src/<name>.md` outside the gallery, without
notebooks or download badges.

Each stored tutorial carries two keys:

- the **source key** covers its example directory and the `dependencies` listed in
  `docs/tutorials.toml`;
- the **full key** also covers the local packages it imports (found from its
  `using`/`import` lines, plus their local dependencies), `docs/examples/Project.toml`, the
  rendering code, and the Julia minor version.

Third-party package versions are not part of either key, as the examples
manifest is not committed. A weekly scheduled run of the examples workflow
re-executes every tutorial instead.

| Build | Policy | Executes a tutorial when |
|---|---|---|
| `main`, tags, local | `full` | its full key changed |
| Pull request | `source` | its own files changed |
| Draft | `any` | never; shows any stored output |

On `main`, the examples workflow is the only trigger of the documentation workflow:
each push runs it, it executes stale tutorials (if any), pushes the store, and then
starts the documentation build with `workflow_dispatch`. So every push deploys once,
from up-to-date tutorials. To re-execute tutorials by hand, run the Examples
workflow with `rebuild` set to comma-separated names or `all`.

Locally, the same steps are:

```sh
julia --startup-file=no docs/plan_examples.jl            # fetch the store, list stale tutorials
julia --project=docs/examples docs/build_examples.jl name,name  # execute them into docs/.cache/tutorials
DOCS_TUTORIAL_STORE=local julia --project=docs docs/make.jl
```

Tests of the store run with `julia --startup-file=no docs/test/runtests.jl`.

## Previewing

Serve the generated site so that directory-style links resolve:

```sh
julia --project=docs -e 'using LiveServer; serve(dir="docs/build", host="127.0.0.1", port=8000)'
```

and open <http://127.0.0.1:8000/>. To rebuild on changes, watch the authoritative
sources and skip the generated copies:

```sh
julia --project=docs -e '
using LiveServer
servedocs(
    skip_dirs = ["docs/src/examples", "docs/src/oed", "docs/src/inverse"],
    include_dirs = ["examples", "lib/CorleoneOED/examples", "lib/CorleoneInverse/examples",
        "lib/CorleoneOED/docs/src", "lib/CorleoneInverse/docs/src"],
)
'
```

## Where the sources live

Several directories under `docs/src` are generated during the build and ignored by
Git. Edit the sources instead:

| Generated | Source |
|---|---|
| `docs/src/examples/`, `docs/src/gallery/` | `examples/*/main.jl`, `lib/CorleoneInverse/examples/*/main.jl`, `lib/CorleoneOED/examples/*/main.jl` |
| `docs/src/oed/` | `lib/CorleoneOED/docs/src/` (also used by CorleoneOED's own manual) |
| `docs/src/inverse/` | `lib/CorleoneInverse/docs/src/` |
| `docs/src/modelingtoolkit.md` | `docs/manual/modelingtoolkit/main.jl` |

All other pages in `docs/src` are handwritten. When copying the OED pages, the build
rewrites their GitHub links to Corleone guides into local links.

## Writing tutorials

Tutorials are [Literate](https://github.com/fredrikekre/Literate.jl) scripts that
[DemoCards](https://github.com/JuliaDocs/DemoCards.jl) arranges into the gallery.
To add one:

1. Create `main.jl` in the example folder, starting with DemoCards frontmatter:

   ```julia
   # ---
   # title: Short title in sentence case
   # description: One sentence for the gallery card
   # id: unique_anchor
   # julia: "1.10"
   # notebook: false
   # generate_cover: false
   # ---
   ```

   `id` is the anchor for `@ref` links. Keep `notebook: false` and
   `generate_cover: false` so each tutorial executes only once. Optional keys:
   `category` (`optimal_control`, `parameter_estimation`, or
   `experimental_design`; the default depends on the folder) and `cover_figure`
   (which plot to use as the gallery cover, default 1; `false` keeps the default
   cover for tutorials without plots).
2. Add the script and its output name to `docs/tutorials.toml`. The output name
   fixes the page URL, so don't change it once published. List files the tutorial
   reads outside its own directory under `dependencies`.
3. Add the page to the navigation in `docs/make.jl`.

Check a tutorial's results, such as solver return codes or expected values, in
lines ending with `#hide`:

```julia
fit = solve(problem, LevenbergMarquardt())
@assert SciMLBase.successful_retcode(fit) #hide
estimate = ParameterEstimate(model, fit.u)
```

The documentation build executes hidden lines, so a failing check fails the build,
but they appear neither on the page nor in the downloaded script and notebook.
Hide every line of a multi-line check, and the imports only checks use. Show a
value readers should see as the last line of a block instead of asserting it.

Each tutorial runs once through Literate, and its plots are saved as PNG files
next to the page. Badges at the top of each page download the tutorial's script
and an unexecuted Jupyter notebook generated from it. Every build writes both, so
they are not stored. A new tutorial runs in the documentation build of its pull
request, and in the examples workflow once merged. The build appends a dependency
and system summary to every tutorial. Add packages a tutorial needs to
`docs/examples/Project.toml`, not `docs/Project.toml`.

## Package links

The first mention of a package in the prose of each page links to its
documentation, as listed in `docs/packages.toml`. `docs/test/runtests.jl` checks
the tutorials, the manual pages, and the CorleoneOED and CorleoneInverse manuals.
When a page mentions a new package, add it to `docs/packages.toml`; to link the
first mentions on all pages, run

```sh
julia --startup-file=no -e '
include("docs/package_links.jl"); using .PackageLinks
packages = load_packages()
for page in documentation_pages()
    text = read(page, String)
    write(page, link_first_mentions(text, packages; literate = endswith(page, ".jl")))
end'
```

An [`@extref`](https://github.com/JuliaDocs/DocumenterInterLinks.jl) link to the
package also counts.

## Other configuration

- External `@extref` links use DocumenterInterLinks; inventories are configured in
  `docs/interlinks.jl`. Optimization's inventory also covers its solver packages,
  for example ``[`OptimizationLBFGSB.LBFGSB`](@extref Optimization)``.
- The home page uses DocumenterLandingPage: its hero and feature cards are YAML
  frontmatter in a `@raw html` block in `index.md`.
- The site uses Documenter's HTML theme. `material_citations.jl` and
  `material_images.jl` adapt citations and figure paths for MaterialDocs, which is
  currently disabled in `make.jl`.

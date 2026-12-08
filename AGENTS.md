# Repository instructions

- When bumping the version of the root package or a sublibrary, update its matching compat entries in test group environments and dependent sibling sublibrary projects in the same change. Run the affected root and sublibrary test groups to verify that each checked-out package resolves at its new version.
- Add a CHANGELOG.md entry for every release, in the existing style: short bullets with user-visible changes only.
- Format Julia files with Runic 1 (`runic --inplace <paths>`, or `julia -m Runic --inplace <paths>` with Runic installed); CI checks all `.jl` files through SciML's Runic workflow (`.github/workflows/FormatCheck.yml`). Spelling is checked with typos, configured in `.typos.toml`.
- Run a root test group from the repository root as `GROUP=<Name> julia --project=. -e 'using Pkg; Pkg.test()'`, with group names from `test/test_groups.toml` (see `test/README.md`). Run sublibrary groups the same way from `lib/<Name>`, with names from its `test/test_groups.toml`.
- The QA groups check imports with ExplicitImports: import every name used from a dependency explicitly, as in `using Foo: Foo, name`.

# Sublibraries

Corleone's core package builds and optimizes shooting problems. Four sublibraries
under `lib/` build on it: [CorleoneInverse](@ref inverse_index) for parameter
estimation, [CorleoneOED](@ref oed_overview) for optimal experimental design,
CorleoneGame for dynamic games, and OptimalControlBenchmarks for
[ModelingToolkit](https://docs.sciml.ai/ModelingToolkit/stable/) optimal-control
benchmarks. This manual documents CorleoneInverse and CorleoneOED; the other two
sublibraries carry their own documentation under `lib/`.

## CorleoneInverse

[CorleoneInverse](@ref inverse_index) fits model parameters to measurements. It
handles several experiments with shared and experiment-specific values, priors and
positivity transforms, and reports covariances and confidence intervals. Start with
the [first fit](@ref inverse_index) or the
[Lotka–Volterra tutorial](@ref inverse_lotka_plain).

## CorleoneOED

[CorleoneOED](@ref oed_overview) designs experiments for local parameter
estimation. It optimizes controls and measurement schedules to maximize the Fisher
information of chosen parameters. Start with the [overview](@ref oed_overview) or the
[Lotka–Volterra design tutorial](@ref lotka_oed).

## CorleoneGame

CorleoneGame computes approximate open-loop Nash equilibria of N-player dynamic
games by damped sequential best responses, and includes a benchmark library of
biological dynamic games. See its
[README](https://github.com/SciML/Corleone.jl/tree/main/lib/CorleoneGame) for usage
and examples.

## OptimalControlBenchmarks

OptimalControlBenchmarks provides a catalog of 31 ModelingToolkit optimal-control
problems and a Corleone driver for preparing, solving, timing, and plotting them.
See its
[README](https://github.com/SciML/Corleone.jl/tree/main/lib/OptimalControlBenchmarks)
for usage.

## Running the sublibrary examples

CorleoneInverse and CorleoneOED keep their example scripts in
`lib/<Name>/examples`. These are the tutorials of this manual.

CorleoneInverse's examples have their own environment, which uses the checked-out
packages through its `[sources]` entries. From a repository checkout, instantiate
it once and run a script:

```sh
julia --project=lib/CorleoneInverse/examples -e 'using Pkg; Pkg.instantiate()'
julia --project=lib/CorleoneInverse/examples lib/CorleoneInverse/examples/lotka_plain/main.jl
```

CorleoneOED's examples run in the documentation's tutorial environment,
`docs/examples`:

```sh
julia --project=docs/examples -e 'using Pkg; Pkg.instantiate()'
julia --project=docs/examples lib/CorleoneOED/examples/lotka_oed/main.jl
```

Julia 1.10 ignores `[sources]`; there, develop the checked-out packages into the
environment first, as described in `lib/CorleoneInverse/examples/README.md`.

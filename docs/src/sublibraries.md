# Sublibraries

Corleone's core package builds and optimizes shooting problems. Two sublibraries
build on it for the two most common follow-up questions: *which parameters explain
my data?* and *which experiment should I run next?*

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

## Research and benchmark companions

Two further packages in `lib/` are not registered and are not covered by this
manual:

- [OptimalControlBenchmarks](https://github.com/SciML/Corleone.jl/tree/main/lib/OptimalControlBenchmarks)
  collects [ModelingToolkit](https://docs.sciml.ai/ModelingToolkit/stable/)
  optimal-control benchmark problems with a driver that solves them with Corleone.
- [CorleoneGame](https://github.com/SciML/Corleone.jl/tree/main/lib/CorleoneGame)
  computes open-loop Nash equilibria of N-player dynamic games and contains a
  library of biological dynamic games.

Each is used from its own project environment; see its README.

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

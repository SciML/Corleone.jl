# Initialization, threaded forwards, and serial gradients — 8 December 2026

Re-run of the initialization, threaded-forward, and AD tables of the 28 October
2026 rewrite validation, on Corleone 2.3.0 (`b4a9b1c`) with the unchanged
`benchmark/initialization_latency.jl`, `benchmark/shooting_parallel.jl`, and
`benchmark/shooting_ad.jl`. That file's test counts, precompile-workload timing,
and comparison against the pre-rewrite `main` were a one-off validation and are
kept in git history only. It also replaces the 28 October shared-grid AD audit.

## Measurement setup

AMD Ryzen 7 8700F; Julia 1.12.7; one Julia thread and one BLAS thread unless noted.
Timing workloads ran one at a time, with no other Julia process. Forward-solve and
AD timings exclude package loading and construction of their shooting layers.

Versions: SciMLBase 3.58.0, SciMLStructures 1.10.6, LuxCore 1.5.5,
OrdinaryDiffEqTsit5 2.1.5, ComponentArrays 0.15.51, BenchmarkTools 1.8.0,
DifferentiationInterface 0.7.22, ForwardDiff 1.5.0, ReverseDiff 1.18.11,
Zygote 0.7.22, SciMLSensitivity 7.119.14, Mooncake 0.5.74, and FiniteDiff 2.33.0.

To separate code changes from dependency and machine changes, some workloads were
also run, alternating, against a source snapshot of `652f913c` (12 November 2026)
in the same environment. Those runs are labelled "12 November source". Except for
Zygote (see below), the rows come from a development environment with the
checkout developed. Every workload here was repeated once with a clean source
snapshot of `b4a9b1c`. Apart from Zygote, warmed results agreed within about
10%, except Mooncake (92.4 ms and 93.9 ms, up to 19% slower; its first controls
gradient took 310 s instead of 190 s).

### First use of core components

`benchmark/initialization_latency.jl` ran in three fresh processes after
precompiling. These are component initialization/reset/lookup operations, not a
full ShootingLayer solve. The warmed measurement is one additional call per
process; the table reports medians of those three calls.

| Source | First call (s) | Warm call (µs) | Warm allocated bytes |
|---|---:|---:|---:|
| 2.3.0 | 1.1498 | 394.5 | 58,616 |
| 12 November source (two runs) | 0.988–1.018 | 387.2–392.2 | 58,216 |
| 28 October record | 0.9038 | 246.8 | 50,712 |

The 1.1498 s first call above came from a noisier run. A re-check on an idle machine
ran the 28 October recording commit `c81906b0` and 2.3.0 three times each, alternating
in the same environment:

| Source | First call (s) | Warm call (µs) | Warm allocated bytes |
|---|---:|---:|---:|
| 2.3.0 | 1.012–1.024 | 371–387 | 58,616 |
| 28 October source `c81906b0` | 0.902–0.904 | 252–264 | 50,712 |

The 28 October source reproduces its record, so this is a Corleone regression:
the first call is about 12% slower and the warm call about 45% slower, with 16% more
warm bytes. The warm cost already matched today's value at the 12 November source,
so the change lies between those two commits. Package loading is excluded;
first-call timing includes JIT work.

## Threaded forward solve

`benchmark/shooting_parallel.jl` uses four Julia threads, 120 integration segments,
and 12 independent full-state blocks. The expensive right-hand side adds 256 sine
terms. Serial and threaded trajectories and residuals are checked for agreement
before measurement. Medians use up to 500 samples, one evaluation per sample.

| Workload | Mode | Median (ms) | Bytes | Allocations |
|---|---|---:|---:|---:|
| Cheap RHS | serial | 0.293218 | 651,848 | 12,315 |
| Cheap RHS | threads | 0.121689 | 707,360 | 12,851 |
| Expensive RHS | serial | 6.358706 | 651,848 | 12,315 |
| Expensive RHS | threads | 1.736668 | 707,360 | 12,851 |

Four-thread speedups: **2.41×** (cheap RHS), **3.66×** (expensive RHS). These are
model-specific measurements. The cheap workload is 14% (serial) and 16% (threads)
slower than on 28 October and allocates 3% more; the expensive workload is within
5%. Two alternating pairs against the 12 November source gave the same timings
(cheap serial 286.8–287.4 µs versus 287.9–288.6 µs for 2.3.0; cheap threads
104–112 µs for both), so this shift is not from later commits.

## Serial gradient compatibility

`benchmark/shooting_ad.jl` uses eight control values, or 16 values after lifting
three states at two reset times and splitting crossing parameter intervals. It
uses the public `layer(nothing, ps, st)` call. The tolerance, loss, and model are
described in `benchmark/README.md`.

Each backend ran in a fresh process. Successful prepared gradients were checked at
two inputs against central differences, with preparation reused and input vectors
checked for mutation. Maximum discrepancies were below `3.5e-10`. FiniteDiff is a
numerical reference, not an AD backend.

| Configuration | Controls | Joint states/parameters |
|---|---|---|
| ForwardDiff | Pass | Pass |
| ForwardDiff, shared grids | Pass | Pass |
| ReverseDiff (pass-through) | Pass | Pass |
| Zygote | Pass | Pass |
| Mooncake reverse | Pass | Pass |
| FiniteDiff | Pass | Pass |
| ReverseDiff (default) | Fail | Fail |

ReverseDiff pass-through and Mooncake use `FullSpecialize` and
`SensitivityADPassThrough()`. ForwardDiff, Zygote, and FiniteDiff use the default
solver sensitivity setting; Zygote has SciMLSensitivity loaded. These are serial
checks, not validation of compiled ReverseDiff tapes or parallel Mooncake.

Default ReverseDiff still fails: the solve returns a `ReverseDiff.TrackedArray`,
which has no `retcode` field required for the subsequent segment. Enzyme was not
installed in this environment and was not re-run; on 28 October Enzyme forward
failed with LuxCore's rejection of non-Const layer annotations.

The shared-grid rows use `CORLEONE_AD_SHARED_GRIDS=true`: two tunable controls and
one fixed control share a grid (16 inputs for controls, 26 for the joint case).

### Warmed gradients

Timings measure prepared, in-place `gradient!` calls, up to 100 samples with one
evaluation per sample and a ten-second sampling budget. Solver sensitivity
strategies differ between backends, so this is a comparison of the listed
configurations, not a universal ranking of differentiation libraries.

| Backend | Case | Median (ms) | Allocated MB | Allocations |
|---|---|---:|---:|---:|
| ForwardDiff | Controls | 0.063484 | 0.086 | 912 |
| ForwardDiff | Joint | 0.135645 | 0.225 | 2,336 |
| ForwardDiff, shared grids | Controls | 0.129784 | 0.169 | 1,730 |
| ForwardDiff, shared grids | Joint | 0.203129 | 0.356 | 3,330 |
| ReverseDiff (pass-through) | Controls | 11.557315 | 9.866 | 265,316 |
| ReverseDiff (pass-through) | Joint | 10.455333 | 8.941 | 240,174 |
| Zygote | Controls | 2.466626 | 1.880 | 16,067 |
| Zygote | Joint | 2.729014 | 2.356 | 20,142 |
| Mooncake reverse | Controls | 82.258311 | 254.913 | 1,052,187 |
| Mooncake reverse | Joint | 79.033099 | 230.675 | 953,994 |
| FiniteDiff | Controls | 0.515125 | 0.658 | 12,176 |
| FiniteDiff | Joint | 1.086161 | 1.693 | 31,392 |

Changes since 28 October:

- Zygote joint gradients are 39% faster (4.503 ms to 2.729 ms) with 10% fewer
  bytes; controls are 5% faster. A second clean process gave 2.979 ms (controls) and 3.358 ms (joint).
  The Zygote rows come from an environment with a clean source snapshot of
  `b4a9b1c`. In the development environment used for the other rows, the same
  source repeatedly gave 6.0–7.6 ms for the joint case, while snapshots of
  `652f913c` through `cdd994cc` gave 2.7–3.1 ms. The joint-case slowdown there is
  an environment artifact, not a code change.
- Mooncake is 22% (controls) and 19% (joint) slower, with 16% more bytes. The
  12 November source gave 75.8 ms and 80.0 ms, and a second 2.3.0 process
  92.4 ms and 93.9 ms, so this is noisy and not attributable to later commits.
- ForwardDiff is 9% (controls) and 5% (joint) slower with 9% and 8% more
  allocations. ReverseDiff controls are 10% slower; its joint case is 2% faster,
  and both allocate fewer bytes than before. FiniteDiff is within 6%.

### First calls

First-gradient times include preparation and one gradient, after the forward
benchmark. They exclude package loading, model construction, and the separately
reported first forward call. Controls run before joint shooting in each process;
joint first-call times reuse common compilation and are incremental costs.
First forward/gradient calls use inference barriers to keep specialization inside
the timer. The table includes only successful gradient configurations.

| Backend | Case | First forward (s) | First gradient preparation + evaluation (s) |
|---|---|---:|---:|
| ForwardDiff | Controls | 2.4373 | 3.6539 |
| ForwardDiff | Joint | 0.6921 | 3.5787 |
| ForwardDiff, shared grids | Controls | 2.4282 | 3.7224 |
| ForwardDiff, shared grids | Joint | 0.7564 | 3.7303 |
| ReverseDiff (pass-through) | Controls | 2.0263 | 6.8859 |
| ReverseDiff (pass-through) | Joint | 0.6977 | 0.9664 |
| Zygote | Controls | 1.9924 | 45.9360 |
| Zygote | Joint | 0.6199 | 14.2524 |
| Mooncake reverse | Controls | 2.1262 | 190.1135 |
| Mooncake reverse | Joint | 0.7252 | 38.1373 |
| FiniteDiff | Controls | 2.1639 | 0.1718 |
| FiniteDiff | Joint | 0.6433 | 0.0586 |

First forward calls are up to 28% slower than on 28 October (Zygote controls
are 14% faster). The incremental first Zygote joint gradient is 59% slower;
ReverseDiff controls are 17% slower.

### Forward loss in each backend configuration

These forward calls include parameter reconstruction, solve, trajectory assembly,
and constraint evaluation. Differences in loaded extensions and solver
specialization affect the forward path too. Failed gradient configurations still
have valid ordinary forward evaluations.

| Configuration | Case | Median (ms) | Bytes | Allocations |
|---|---|---:|---:|---:|
| ForwardDiff | Controls | 0.031685 | 41,136 | 761 |
| ForwardDiff | Joint | 0.033780 | 52,912 | 981 |
| ForwardDiff, shared grids | Controls | 0.031295 | 41,344 | 762 |
| ForwardDiff, shared grids | Joint | 0.033455 | 53,200 | 983 |
| ReverseDiff (pass-through) | Controls | 0.025215 | 38,192 | 674 |
| ReverseDiff (pass-through) | Joint | 0.027140 | 49,312 | 872 |
| Zygote | Controls | 0.031480 | 42,480 | 763 |
| Zygote | Joint | 0.033210 | 54,512 | 983 |
| Mooncake reverse | Controls | 0.025315 | 38,192 | 674 |
| Mooncake reverse | Joint | 0.027130 | 49,312 | 872 |
| FiniteDiff | Controls | 0.031295 | 41,136 | 761 |
| FiniteDiff | Joint | 0.033495 | 52,912 | 981 |
| ReverseDiff (default) | Controls | 0.031380 | 42,480 | 763 |
| ReverseDiff (default) | Joint | 0.033460 | 54,512 | 983 |

Forward losses are within 5% of 28 October and allocate up to 5% more bytes.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 julia --project=<bench-env> --threads=1 benchmark/initialization_latency.jl
OPENBLAS_NUM_THREADS=1 julia --project=<bench-env> --threads=4 benchmark/shooting_parallel.jl
OPENBLAS_NUM_THREADS=1 julia --project=<bench-env> --threads=1 benchmark/shooting_ad.jl <backend>
CORLEONE_AD_SHARED_GRIDS=true OPENBLAS_NUM_THREADS=1 julia --project=<bench-env> --threads=1 benchmark/shooting_ad.jl forwarddiff
```

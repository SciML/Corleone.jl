# Shared-grid scalar collections — 8 December 2026

Re-run of the 28 October 2026 measurement on Corleone 2.3.0 (`b4a9b1c`), with the
unchanged `benchmark/shared_grids.jl`. The 28 October file compared the
shared-lookup design with the per-variable lookups of commit `c81906b` (1.76× and
2.15× faster forwards) and listed its validation; see git history for it.

The workload has 24 states and 24 parameters, 19 common switching/reset times,
and 20 serial integration segments. Every variable retains a scalar-valued
parameter vector, and variables on one grid share one lookup. The script solves a
constant-derivative ODE and asserts the terminal state; packed and native
trajectories are also compared.

Julia 1.12.7, AMD Ryzen 7 8700F, two Julia threads, one BLAS thread. Medians use
1,000 samples for layer applications and 300 for complete forward calls,
`evals=1`. Construction, packing, package loading, and compilation are excluded.
Each run used a fresh process with no other Julia process running. Dependencies:
LuxCore 1.5.5, OrdinaryDiffEqTsit5 2.1.5, SciMLBase 3.58.0, ComponentArrays
0.15.51, and BenchmarkTools 1.8.0. Ranges cover four 2.3.0 processes.

To separate code changes from dependency and machine changes, a source snapshot of
`652f913c` (12 November 2026) ran alternately with 2.3.0 in the same environment.

| Operation | 28 October record | 12 November source | 2.3.0 | 2.3.0 bytes / allocations | 28 October bytes / allocations |
|---|---:|---:|---:|---:|---:|
| Initial conditions | 0.240 µs | 0.280–0.290 µs | 0.250–0.300 µs | 1,024 / 9 | 1,024 / 9 |
| Parameters | 0.200 µs | 0.200 µs | 0.190–0.200 µs | 512 / 4 | 512 / 4 |
| Forward, native Lux parameters | 65.944 µs | 83.329–85.644 µs | 85.530–91.255 µs | 544,760 / 4,666 | 540,968 / 4,664 |
| Forward, ComponentArray parameters | 67.309 µs | 84.485–90.449 µs | 86.784–93.514 µs | 544,760 / 4,666 | 540,968 / 4,664 |

**Complete forwards are 29–39% slower than recorded on 28 October** (and than the
63.6–67.7 µs measured on 10 November). Lookups are unchanged. The 12 November
source, the merge that added the 10 November results, now takes about as long
(its ranges combine two-thread and one-thread runs and exclude one outlying
128.2 µs native forward). So most of the slowdown is not from
later commits, but from dependency or machine changes that this run cannot
separate. Since 12 November, forwards allocate 2,832 more bytes and two more
allocations (541,928 / 4,664 at that source), and the 2.3.0 native forward is
about 5% slower in paired runs, which is similar to the run-to-run spread.

Re-check: the 28 October recording commit `73d5bb76`, run today in alternation with
2.3.0 in the same environment on an idle machine, took 80.7–85.1 µs (native) and
84.0–88.7 µs (packed) against 82.5–83.1 µs and 84.4–85.1 µs for 2.3.0. The same
source no longer reproduces its recorded 65.9 µs, so the difference to the 28 October
record is environment drift, not a Corleone change.

These measurements favor many variables sharing a grid and a cheap right-hand
side. They are not a general solver speedup or a measurement of compilation
latency.

Reproduce with:

```sh
OPENBLAS_NUM_THREADS=1 julia --project=<bench-env> --threads=2 benchmark/shared_grids.jl
```

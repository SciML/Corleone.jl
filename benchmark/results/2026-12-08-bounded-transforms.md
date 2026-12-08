# Bounded identity transforms — 8 December 2026

Re-run of the 10 November 2026 measurement on Corleone 2.3.0 (`b4a9b1c`). Corleone
stores bounds inside `BoundedTransform`, which implements identity forward/inverse
maps and a zero log-Jacobian. Explicit TransformVariables maps remain separate
objects and report unbounded optimizer coordinates.

`benchmark/bounded_transforms.jl` now calls `log_prior(layer, ps, st)`; the
two-argument form it used before no longer exists, so the script failed at the
prior cases. The 10 November columns below are that file's "updated" ranges. To
separate code changes from dependency and machine changes, a source snapshot of
`652f913c` (12 November 2026, the merge that recorded those numbers) also ran
twice in the same environment.

## Method

Julia 1.12.7, AMD Ryzen 7 8700F, one Julia thread and one BLAS thread. Each source
version ran twice in fresh processes, with no other Julia process running.
Tables report the range of the two process medians, not confidence intervals.
Package loading, precompilation, and first-use compilation are excluded.
Dependencies: LuxCore 1.5.5, OrdinaryDiffEqTsit5 2.1.5, SciMLBase 3.58.0,
TransformVariables 0.8.28, Distributions 0.25.136, and BenchmarkTools 1.8.0.

`benchmark/bounded_transforms.jl` uses BenchmarkTools with 500 samples and a
0.6-second sampling budget per case. It checks identity/transformed lookup outputs,
identity-buffer sharing, and the expected terminal state before measuring. The
single-state ODE is `u′ = -p*u`, with `p=2`, `u(0)=1`, and `t ∈ [0,2]`. Both
parameterizations produce the same trajectory. Captured inputs are reused during
annotation-construction microbenchmarks, so compiler constant folding is possible.

## Small workloads

| Operation | 10 November median range (µs) | 2.3.0 median range (µs) | 10 November bytes / allocations | 2.3.0 bytes / allocations |
|---|---:|---:|---:|---:|
| Identity layer construction | 12.729–13.155 | 13.930–14.085 | 12,288 / 249 | 12,736 / 253 |
| Identity Lux setup | 1.288–1.371 | 1.338–1.482 | 1,920 / 49 | 1,744 / 49 |
| Identity bounds query | 7.470–9.002 | 7.655–8.626 | 7,008 / 191 | 7,328 / 195 |
| Identity log prior | 1.067–1.114 | 0.019 | 1,776 / 29 | 0 / 0 |
| Identity ODE forward | 10.610–10.945 | 11.360–11.445 | 48,368 / 1466 | 48,656 / 1468 |
| Transformed layer construction | 16.565–16.640 | 14.765–14.900 | 11,552 / 241 | 10,336 / 211 |
| Transformed Lux setup | 1.946–1.958 | 1.424–1.504 | 1,888 / 51 | 1,728 / 51 |
| Transformed bounds query | 6.852–6.878 | 9.479–9.511 | 6,432 / 177 | 6,752 / 183 |
| Transformed log prior | 1.073–1.673 | 0.024 | 1,488 / 29 | 0 / 0 |
| Transformed ODE forward | 10.680–11.034 | 11.100–11.180 | 48,336 / 1465 | 48,608 / 1467 |

| Microbenchmark | 10 November median range (ns) | 2.3.0 median range (ns) | 10 November bytes / allocations | 2.3.0 bytes / allocations |
|---|---:|---:|---:|---:|
| Identity lookup | 1.980 | 1.790–1.990 | 0 / 0 | 0 / 0 |
| Transformed lookup | 3.670–3.680 | 3.670–3.680 | 0 / 0 | 0 / 0 |
| 100-value identity array setup | 1.590–1.780 | 1.780–2.000 | 0 / 0 | 0 / 0 |
| Scalar annotation construction | 0.990 | 0.990–1.000 | 0 / 0 | 0 / 0 |
| Two-variable identity annotation | 1.790–1.980 | 1.790–1.990 | 0 / 0 | 0 / 0 |
| Two-variable mixed annotation | 38.429–38.846 | 41.782–43.177 | 240 / 6 | 240 / 6 |

Changes since 10 November:

- Log priors no longer allocate and take about 20 ns instead of about 1.1 µs.
- Transformed bounds queries measured 9.49 µs against the recorded 6.85 µs, with 5%
  more bytes. This is not a Corleone regression: the 10 November recording commit
  `2581fa85`, re-run today in alternation with 2.3.0, gave 9.1–9.3 µs for this query,
  while 2.3.0 gave 7.1–7.4 µs in the same runs (the identity query moved the other
  way, 7.5–7.9 µs against 9.5–9.7 µs). Medians at this size shift by about ±25% with
  run order and garbage-collection state. The bytes and allocation increase since
  12 November (6,432 / 177 to 6,752 / 183) is real.
- Identity layer construction is about 8% slower with 4% more bytes (12,256 bytes /
  248 allocations at the 12 November source). Small ODE forwards are 4–8% slower
  and allocate 0.6% more. The 12 November source gave 11.25–11.28 µs.
- Transformed layer construction and setup are faster and allocate less. Identity
  setup allocates less at a similar time.

The identity layer's deep storage size is now 2,160 bytes (2,112 on 10 November);
the transformed layer is 1,808 bytes (2,096).

The shared-grid workload previously reported in this file is now in
[2026-12-08-shared-grids.md](2026-12-08-shared-grids.md).

Reproduce with the checkout developed in a benchmark environment:

```sh
OPENBLAS_NUM_THREADS=1 julia --project=<bench-env> --threads=1 benchmark/bounded_transforms.jl
```

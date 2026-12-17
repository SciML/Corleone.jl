# Structural constraint sparsity — 8 December 2026

Re-run of the 30 October 2026 measurement on Corleone 2.3.0 (`b4a9b1c`), with the
unchanged `benchmark/shooting_sparse.jl`.

Root Corleone, Julia 1.12.7 on Linux (AMD Ryzen 7 8700F), four Julia threads and
one BLAS thread. Dependencies: SciMLBase 3.58.0, OrdinaryDiffEqTsit5 2.1.5,
ForwardDiff 1.5.0, DifferentiationInterface 0.7.22, SparseMatrixColorings 0.4.30,
ComponentArrays 0.15.51, Optimization 5.9.1, OptimizationBase 5.10.2,
OptimizationMOI 1.6.2, and Ipopt 1.17.1.

The numerical model is the multiple-shooting Lotka fishing tutorial, with Tsit5,
`abstol=reltol=1e-9`, three interior full-state resets, 48 original control
intervals and two inserted intervals. There are 59 tunable values and 11 matching
constraints. Ipopt uses `tol=1e-6`, `max_iter=1000`, and limited-memory Hessians.

`constraint_jacobian_sparsity` generates 154 entries in an 11 × 59 matrix, with
19 column colors, as before. No numerical derivative threshold is used to generate
the pattern. Sparse Jacobians were compared with dense ForwardDiff at four
parameter inputs and at the optimized solutions. Matching residuals were below
`1e-6`.

| Measurement | Dense | Sparse constraints |
|---|---:|---:|
| Warm Jacobian median | 0.983536 ms | 0.375676 ms |
| Warm Jacobian allocated bytes | 8,979,368 | 3,371,376 |
| Warm solve median | 0.884936 s | 0.538459 s |
| Warm solve allocated bytes | 3,764,016,560 | 2,683,389,096 |
| Objective | 1.3456313301 | 1.3456313299 |
| Solver status | Success | Success |

Changes since 30 October: both warm solves are faster (dense 1.142 s to 0.885 s,
sparse 0.641 s to 0.538 s) and allocate less (dense 5.80 GB to 3.76 GB, sparse
3.08 GB to 2.68 GB). The sparse Jacobian is faster (0.445 ms to 0.376 ms); the dense
Jacobian is unchanged within noise. Both configurations now reach the same
objective to 1e-9. Jacobian allocations are 0.4% (dense) and 0.3% (sparse) higher.

Jacobian medians use 30 warmed in-place evaluations. Solve medians use three calls
after an initial solve per configuration (initial solves: 18.56 s dense, 9.58 s
sparse, in that order in one process). These are small local samples, not a
universal speedup claim. Package loading, model construction, and sparse
preparation are excluded from warmed solve times. Both configurations start from
the same parameter values.

The objective retains dense ForwardDiff. Only the constraint Jacobian uses DI's
`AutoSparse`, a known structural pattern, and SparseMatrixColorings. This avoids
both tracing through adaptive integration and requesting Hessian sparsity from a
Jacobian-only detector. The prepared Jacobian is passed through `cons_j` with a
sparse `cons_jac_prototype`.

Reproduce using `benchmark/shooting_sparse.jl` in a separate prepared benchmark
environment; see `benchmark/README.md`:

```sh
OPENBLAS_NUM_THREADS=1 julia --project=<bench-env> --threads=4 benchmark/shooting_sparse.jl
```

It validates derivatives, reports warmed Jacobian timings and allocations, and
repeats the dense and sparse optimizations. The benchmark excludes plots and the
tutorial's separate single-shooting solve.

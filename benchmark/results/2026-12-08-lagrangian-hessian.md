# Lotka multiple-shooting Hessians — 8 December 2026

Re-run of the 2 November 2026 measurement on Corleone 2.3.0 (`b4a9b1c`), with the
unchanged `benchmark/shooting_sparse_hessian.jl`.

Measured on Julia 1.12.7 (AMD Ryzen 7 8700F) with four Julia threads and one
OpenBLAS thread. The problem has 59 optimization variables and 11 matching
constraints, with control intervals of length 0.25 and shooting resets at 3.4,
6.1, and 9.75. All optimization modes use the same sparse constraint Jacobian and
Ipopt tolerance of `1e-6`.

## Warm optimization results

Times are medians of three solves after an initial solve. Allocations are
cumulative allocated bytes per warmed solve, expressed in decimal GB; they
are not peak memory usage.

| Hessian mode | Solve time | Allocated | Iterations |
|:--|--:|--:|--:|
| Limited-memory | 0.601 s | 2.683 GB | 197 |
| Dense exact | 7.038 s | 38.120 GB | 48 |
| Sparse exact | 1.348 s | 7.148 GB | 51 |

Sparse exact Hessians make the exact-Hessian solve **5.22 times faster** and
reduce allocations by about 81%. Limited-memory remains about **2.24 times
faster** than sparse exact on this example. Exact curvature reduces iteration
count, but its derivative cost outweighs that reduction here.

Changes since 2 November: limited-memory now takes 197 instead of 229 iterations
and is faster (0.657 s to 0.601 s) with 13% fewer bytes. Sparse exact takes 51
instead of 48 iterations; its solve is 8% slower (1.249 s to 1.348 s) and
allocates 6% more. Dense exact is 7% slower (6.605 s to 7.038 s) with unchanged
allocations.

All solves succeeded. Final objectives were 1.34563133 for limited-memory,
1.34563316 for dense exact, and 1.34563322 for sparse exact. Maximum absolute
constraint residuals were `6.96e-10`, `1.70e-7`, and `2.44e-7`, respectively.

The sparse implementation evaluates objective and constraints from one shared
trajectory. The standard dense exact path uses OptimizationBase's generated
callbacks, so the full solve comparison includes this implementation difference
in addition to coloring.

## Hessian evaluation alone

Both microbenchmarks differentiate the same Lagrangian with one shared
trajectory, objective weight one, and constraint multipliers all one. Reported
times are medians of five warmed evaluations; results were checked against a
dense ForwardDiff reference.

| Backend | Hessian time | Allocated per evaluation |
|:--|--:|--:|
| Dense ForwardDiff | 120.526 ms | 390.377 MB |
| Colored ForwardDiff | 22.693 ms | 125.855 MB |

Coloring gives a **5.31 times** speedup in this comparison. The conservative
Hessian pattern has 889 stored entries out of 3,481 matrix entries and uses
18 colors. The dense Hessian is 12% slower than on 2 November (107.476 ms); the
colored Hessian is unchanged within noise (22.497 ms).

Preparation took 0.139 s for dense differentiation and 0.775 s for sparse
differentiation. Initial solves took 18.272 s, 19.621 s, and 18.137 s for
limited-memory, dense exact, and sparse exact. These timings are incremental
measurements in one process, in that order, with shared compilation caches;
they are **not independent cold-start or compilation comparisons**.

## Reproduction

Run in an environment containing the checkout and the dependencies listed in
`benchmark/README.md`:

```sh
OPENBLAS_NUM_THREADS=1 julia --project=<bench-env> --threads=4 benchmark/shooting_sparse_hessian.jl
```

Dependency versions: Optimization 5.9.1, OptimizationBase 5.10.2,
OptimizationMOI 1.6.2, DifferentiationInterface 0.7.22,
SparseMatrixColorings 0.4.30, ForwardDiff 1.5.0, Ipopt 1.17.1, and
SciMLBase 3.58.0.

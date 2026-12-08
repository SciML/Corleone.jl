# Shooting benchmarks

Use a separate Julia environment with this checkout developed as `Corleone`.
Benchmarks do not install dependencies or change the package environment.

- `experiment_layers.jl`: preassembled direct versus ShootingLayer/Experiments execution,
  native/ComponentArray execution, and Lux setup for one and 24 local variables/controls.
  Requires BenchmarkTools, Corleone, LuxCore, Random, ComponentArrays,
  OrdinaryDiffEqTsit5, and LinearAlgebra. See [results](results/2026-11-10-generated-experiments.md).
- `bounded_transforms.jl`: warmed identity/transformed lookups, array setup,
  annotation/layer construction, Lux setup, bounds, priors, and a small ODE solve.
  Reports median nanoseconds, allocated bytes, and allocation counts over 500
  samples, plus layer storage sizes on stderr. Requires BenchmarkTools, LuxCore,
  Random, LinearAlgebra, OrdinaryDiffEqTsit5, TransformVariables, and Distributions.
  See [results](results/2026-12-08-bounded-transforms.md).
- `shared_grids.jl`: warmed reset, parameter lookup, and native/ComponentArray
  forward timings for 24 variables sharing 19 switching/reset times. Run against
  each checkout with BenchmarkTools, ComponentArrays, LuxCore, Random, SciMLBase,
  and OrdinaryDiffEqTsit5. See [results](results/2026-12-08-shared-grids.md).
- `benchmarks.jl`: BenchmarkTools suite for construction, setup, control lookup,
  single/multiple-shooting forward calls, a structural constraint Jacobian pattern,
  and a two-stage `Stages` problem (construction, setup, forward, objective).
  AirspeedVelocity runs the pull request's copy of this script against both the
  pull request and `main`, so it must only use API available on `main`. Requires
  BenchmarkTools, OrdinaryDiffEqTsit5, StableRNGs, and LuxCore, the packages the
  benchmark workflow installs. If ForwardDiff can also be loaded, the suite adds a
  prepared ForwardDiff gradient of a multiple-shooting loss.
- `forward_comparison.jl`: first-call and warmed forward measurements using the
  same single/multiple-shooting models as `benchmarks.jl`, including endpoint output
  for comparison across checkouts. Requires the same dependencies as that suite.
  It skips the suite's extended cases, which solve ODEs during setup.
- `initialization_latency.jl`: a fresh-process first-use measurement of annotation,
  setup, reset, and lookup operations. Run after precompiling each checkout;
  package loading is excluded. A second call reports the warmed cost. Requires
  SciMLBase, LuxCore, and Random alongside Corleone.
  See [results](results/2026-12-08-shooting-ad-parallel.md).
- `shooting_parallel.jl`: warmed serial/threaded comparisons for cheap and expensive
  ODE right-hand sides. Requires BenchmarkTools, LuxCore, OrdinaryDiffEqTsit5, and
  Random alongside Corleone. See [results](results/2026-12-08-shooting-ad-parallel.md).
- `sparsity_preparation.jl`: warmed structural-pattern preparation for shared grids,
  selected/all parameter reads, and a trajectory with 10,001 saving times. Requires
  Corleone, ComponentArrays, OrdinaryDiffEqTsit5, and Statistics.
  Reports median time and allocated bytes over 20 calls after two warmups; model
  construction and compilation are excluded. Use one Julia thread and one BLAS thread.
  See [results](results/2026-11-02-sparsity-review.md).
- `shooting_sparse_hessian.jl`: dense versus colored exact Lagrangian Hessians,
  plus Ipopt solves using limited-memory, dense exact, and sparse exact Hessians.
  Uses the same Lotka model and dependencies as `shooting_sparse.jl`. Checks
  Hessians against ForwardDiff and verifies solver success and constraint residuals.
  Reports preparation costs, five warmed Hessian calls, first solves, and the
  median of three subsequent solves. Run with four Julia threads and one BLAS thread.
  See [results](results/2026-12-08-lagrangian-hessian.md).
- `shooting_sparse.jl`: dense versus structural sparse constraint Jacobians and
  Ipopt solves for the multiple-shooting Lotka tutorial. Requires ComponentArrays,
  LuxCore, OrdinaryDiffEqTsit5, Optimization, OptimizationMOI, Ipopt, ForwardDiff,
  ADTypes, DifferentiationInterface, SparseMatrixColorings, SparseArrays, Statistics,
  and Random. Checks derivatives at four inputs and the optimized solutions.
  Jacobian timings use 30 warmed calls; solve timings report the first call and
  the median of three subsequent solves. Preparation and package loading are excluded
  from warmed timings. Run with four Julia threads and one BLAS thread.
  See [results](results/2026-12-08-constraint-sparsity.md).
- `shooting_ad.jl`: forward loss and prepared gradient timings for a Lotka ODE,
  using controls alone or joint state/parameter shooting variables. Requires
  BenchmarkTools, LuxCore, OrdinaryDiffEqTsit5, ComponentArrays,
  DifferentiationInterface, ADTypes, Random, and the selected backend.
  See [results](results/2026-12-08-shooting-ad-parallel.md).

Run timing workloads separately from tests and other benchmarks. Set
`OPENBLAS_NUM_THREADS=1`; use one Julia thread for backend comparisons and several
for the parallel workload. For example:

```sh
OPENBLAS_NUM_THREADS=1 julia --project=<bench-env> --threads=4 benchmark/shooting_parallel.jl
OPENBLAS_NUM_THREADS=1 julia --project=<bench-env> --threads=1 benchmark/shooting_ad.jl forwarddiff
```

Run each AD backend in a fresh process. Supported script arguments are
`forwarddiff`, `reversediff`, `reversediff_default`, `zygote`, `mooncake`,
`enzyme`, and `finitediff`. Zygote, ReverseDiff, Mooncake, and Enzyme also require
SciMLSensitivity. The default ReverseDiff route and Enzyme are diagnostic cases;
being selectable does not establish compatibility. Errors are reported as `FAIL`
rows with full traces in the system temporary directory.

The AD workload uses Tsit5, three states, a time span of `[0, 4]`, eight control
intervals, and absolute/relative tolerances of `1e-10`. The joint case adds full
state resets at `1.25` and `2.75` and splits crossing parameter intervals. The loss
is the terminal quadrature plus `0.1 * sum(abs2, shooting_constraints(trajectory))`.
Each successful gradient is checked at two inputs against central differences,
including reuse of its preparation and checks that inputs remain unchanged.

`FORWARD` rows report first loss-call seconds, warmed median milliseconds, bytes,
and allocations. `RESULT` rows report first gradient preparation plus evaluation
seconds, warmed median prepared `gradient!` milliseconds, bytes, allocations, and
maximum gradient error. Warmed trials use up to 100 samples, one evaluation per
sample, and a ten-second sampling budget. Package loading and layer construction
are excluded. Gradient preparation follows the forward measurement. The joint
case runs after the controls case, so its first timings reuse compilation from
that case; they are incremental first-call costs, not isolated cold starts.
Forward loss timings include parameter reconstruction and trajectory/constraint
construction. They are not just the internal solver time.

Dated measurements and validation results are kept in [`results/`](results/).

First forward and gradient calls use `Base.invokelatest` as an inference barrier
so specialization occurs inside the timer. Warmed trials call the functions directly.

To exercise multiple tunable controls and a fixed control sharing a lookup, run
`CORLEONE_AD_SHARED_GRIDS=true julia --project=<env> benchmark/shooting_ad.jl <backend>`.
Both the controls-only and joint shooting cases check gradients at two inputs
against central finite differences, including inserted-interval continuity terms.

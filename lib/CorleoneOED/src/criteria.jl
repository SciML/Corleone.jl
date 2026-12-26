"""
$(TYPEDEF)

Interface for an optimal-design criterion.

Calling a criterion on an `AbstractMatrix` wraps it in `Symmetric`. Supply symmetric
information; criteria do not regularize it or check positive definiteness.
For a statistical covariance interpretation, positive-definite information is the
relevant case. Inverse criteria require invertibility. See [criteria](@ref oed_criteria)
for the exact definitions, which use neither logarithms nor dimension normalization.

Concrete criteria must implement `(::MyCriterion)(F::Symmetric)` and return a scalar
objective from a Fisher information matrix. The generic layer method calls
`fisher_information(layer, x, ps, st)` and returns `(value, st)` while preserving the
updated layer state. Criteria are pure with respect to the matrix input and must not
mutate the layer state.

# Example
```julia
using CorleoneOED, LinearAlgebra
struct TraceCriterion <: AbstractCriterion end
(::TraceCriterion)(F::Symmetric) = tr(F)
```
"""
abstract type AbstractCriterion end

"""
$(TYPEDEF)
Minimizes ``\\operatorname{tr}(F^{-1})``. This is an A-optimality criterion and is
defined for a nonsingular symmetric Fisher information matrix.
"""
struct ACriterion <: AbstractCriterion end
"""
$(TYPEDEF)
Minimizes ``\\det(F^{-1})`` for a nonsingular symmetric Fisher information matrix.
"""
struct DCriterion <: AbstractCriterion end
"""
$(TYPEDEF)
Minimizes the largest eigenvalue of ``F^{-1}`` for a symmetric Fisher information
matrix. It requires nonsingular information; repeated extreme eigenvalues can
make the objective nondifferentiable.
"""
struct ECriterion <: AbstractCriterion end
"""
$(TYPEDEF)
Minimizes the weighted or integrated prediction variance ``\\operatorname{tr}(M F^{-1})``
for a nonsingular symmetric Fisher information matrix ``F`` and a symmetric positive
semidefinite prediction information matrix ``M``.

For target outputs ``y_i`` with sensitivities ``J_i = \\partial y_i / \\partial \\theta``
and weights ``w_i \\ge 0``,

```math
\\sum_i w_i \\operatorname{tr}\\!\\left(J_i F^{-1} J_i^\\top\\right)
= \\operatorname{tr}\\!\\left(M F^{-1}\\right),
\\qquad M = \\sum_i w_i J_i^\\top J_i,
```

with the analogous identity for time integrals ``\\int w(t) J(t)^\\top J(t)\\,dt``.
When ``M = I``, this reduces to [`ACriterion`](@ref); for a single scalar prediction
sensitivity vector ``g``, ``M = g g^\\top`` gives ``g^\\top F^{-1} g``.

`M` must use the same estimated-parameter ordering and basis coordinates as the
design's Fisher information matrix ``F``.

# Constructors
- `ICriterion(M::AbstractMatrix)` wraps a square matrix `M` in `Symmetric`.
- `ICriterion(target::DesignLayer, ps, st)` evaluates
  `fisher_information(target, nothing, ps, st; add_initial = false)` once at
  construction time, so separate target experiment(s) are not re-solved during
  design optimization.
- `ICriterion(target::Union{OEDLayer, StaticOEDLayer}, trajectory)` uses a saved
  target trajectory without another solve.

# Fields
$(FIELDS)
"""
struct ICriterion{M <: Symmetric} <: AbstractCriterion
    "Symmetric prediction information matrix ``M``."
    M::M
end

function ICriterion(M::AbstractMatrix)
    size(M, 1) == size(M, 2) || throw(
        ArgumentError(lazy"Prediction matrix M must be square; got size $(size(M))."),
    )
    return ICriterion(Symmetric(M))
end

function ICriterion(target::Union{OEDLayer, StaticOEDLayer}, trajectory)
    return ICriterion(fisher_information(target, trajectory; add_initial = false))
end

function ICriterion(target::DesignLayer, ps, st)
    M, _ = fisher_information(target, nothing, ps, st; add_initial = false)
    return ICriterion(M)
end
"""
$(TYPEDEF)
Maximizes ``\\operatorname{tr}(F)`` by minimizing its negative.
"""
struct FisherACriterion <: AbstractCriterion end
"""
$(TYPEDEF)
Maximizes ``\\det(F)`` by minimizing its negative.
"""
struct FisherDCriterion <: AbstractCriterion end
"""
$(TYPEDEF)
Maximizes the smallest eigenvalue of `F` by minimizing its negative. Repeated
smallest eigenvalues can make the objective nondifferentiable.
"""
struct FisherECriterion <: AbstractCriterion end

function (crit::AbstractCriterion)(layer::DesignLayer, x, ps, st::NamedTuple)
    F, st = fisher_information(layer, x, ps, st)
    return crit(F), st
end

function (crit::AbstractCriterion)(F::AbstractMatrix)
    return crit(Symmetric(F))
end

function (crit::ACriterion)(F::Symmetric)
    return tr(inv(F))
end

function (crit::DCriterion)(F::Symmetric)
    return inv(det(F))
end

function (crit::ECriterion)(F::Symmetric)
    return maximum(eigvals(inv(F)))
end

function (crit::ICriterion)(F::Symmetric)
    size(crit.M) == size(F) || throw(
        DimensionMismatch(
            lazy"Prediction matrix size $(size(crit.M)) does not match Fisher information size $(size(F)).",
        ),
    )
    return tr(F \ crit.M)
end

function (crit::FisherACriterion)(F::Symmetric)
    return -tr(F)
end

function (crit::FisherDCriterion)(F::Symmetric)
    return -det(F)
end

function (crit::FisherECriterion)(F::Symmetric)
    return -minimum(eigvals(F))
end

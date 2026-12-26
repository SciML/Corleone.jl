module CorleoneInverseLikelihoodProfilerExtension

import CorleoneInverse
using LikelihoodProfiler: LikelihoodProfiler, CICOProfiler, IntegrationProfiler,
    OptimizationProfiler, ParameterTarget, ProfileLikelihoodProblem,
    QuadraticApproxProfiler, endpoints, solve

# The documented LikelihoodProfiler methods.
const ProfilerMethod = Union{
    OptimizationProfiler, IntegrationProfiler, CICOProfiler, QuadraticApproxProfiler,
}

# Pass bounds already aligned with `idxs` through an explicit target. The keyword
# constructor reindexes bound vectors of full packed length, which permutes
# selection-ordered bounds when every parameter is selected in a different order.
# LikelihoodProfiler stores the threshold as `Float64`.
function CorleoneInverse.profile_backend(
        method::ProfilerMethod, problem, x, idxs, lower, upper, threshold; kwargs...
    )
    target = ParameterTarget(; idxs, profile_lower = lower, profile_upper = upper)
    profile_problem = ProfileLikelihoodProblem(problem, x, target; threshold = Float64(threshold))
    return profile_results(solve(profile_problem, method; kwargs...))
end

const Endpoint{T} = @NamedTuple{left::Union{Nothing, T}, right::Union{Nothing, T}}

# Function barrier: `solve` is not inferred upstream. The endpoints keep the
# precision of the profile curves, and the declared endpoint type does not depend
# on whether each crossing was found.
function profile_results(solution)
    T = mapreduce(c -> eltype(c.x), promote_type, solution.profiles)
    # Construct via typed comprehension: `Endpoint{T}[]` followed by `push!`
    # hangs Julia 1.14.0-rc1 type inference in `collect_slot_refinements`.
    intervals = Endpoint{T}[(; left = e.left, right = e.right) for e in endpoints(solution)]
    curves = [(; x = c.x, objective = c.obj, parameters = c.pars) for c in solution.profiles]
    return intervals, curves, solution
end

end

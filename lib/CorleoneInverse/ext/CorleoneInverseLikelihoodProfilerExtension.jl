module CorleoneInverseLikelihoodProfilerExtension

import CorleoneInverse
using LikelihoodProfiler: LikelihoodProfiler, AbstractProfilerMethod, ParameterTarget,
    ProfileLikelihoodProblem, endpoints, solve

# Pass bounds already aligned with `idxs` through an explicit target. The keyword
# constructor reindexes bound vectors of full packed length, which permutes
# selection-ordered bounds when every parameter is selected in a different order.
function CorleoneInverse.profile_backend(
        method::AbstractProfilerMethod, problem, x, idxs, lower, upper, threshold; kwargs...
    )
    target = ParameterTarget(; idxs, profile_lower = lower, profile_upper = upper)
    solution = solve(ProfileLikelihoodProblem(problem, x, target; threshold), method; kwargs...)
    return profile_results(solution, eltype(target.profile_lower))
end

const Endpoint{T} = @NamedTuple{left::Union{Nothing, T}, right::Union{Nothing, T}}

# Function barrier: `solve` is not inferred upstream. A declared endpoint type
# keeps the result type independent of whether each crossing was found.
function profile_results(solution, ::Type{T}) where {T}
    intervals = Endpoint{T}[]
    for e in endpoints(solution)
        push!(intervals, (; left = e.left, right = e.right))
    end
    curves = [(; x = c.x, objective = c.obj, parameters = c.pars) for c in solution.profiles]
    return intervals, curves, solution
end

end

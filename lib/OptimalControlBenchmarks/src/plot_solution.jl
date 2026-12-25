"""
$(SIGNATURES)

Plot states, controls, and quadratures using the trajectory's symbolic metadata.
Controls are parameter histories, not appended state indices. Requires a Makie
backend, such as `CairoMakie`, to be loaded.
"""
function plot_oc_problem(trajectory)
    if !isnothing(Base.get_extension(@__MODULE__, :OptimalControlBenchmarksMakieExt))
        throw(MethodError(plot_oc_problem, (trajectory,)))
    end
    throw(
        ArgumentError(
            lazy"plot_oc_problem requires a Makie backend to be loaded (e.g. `using CairoMakie`)."
        )
    )
end

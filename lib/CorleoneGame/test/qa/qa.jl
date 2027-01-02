using SciMLTesting
using CorleoneGame
using Test

run_qa(
    CorleoneGame;
    ei_kwargs = (;
        # Ipopt and UnoSolver expose the MOI optimizer as `Optimizer` without
        # declaring it public. Neither package has a public constructor for it.
        all_qualified_accesses_are_public = (; ignore = (:Optimizer,)),
        # SII timeseries dispatch hook, not declared public upstream.
        all_explicit_imports_are_public = (; ignore = (:parameter_values_at_time,)),
    ),
    api_docs_kwargs = (; docs_src = joinpath(@__DIR__, "..", "..", "docs", "src")),
)

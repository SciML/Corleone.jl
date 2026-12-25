using SciMLTesting
using OptimalControlBenchmarks
using Test

run_qa(
    OptimalControlBenchmarks;
    api_docs_kwargs = (; docs_src = joinpath(@__DIR__, "..", "..", "docs", "src")),
)

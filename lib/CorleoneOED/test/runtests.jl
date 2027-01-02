using CorleoneOED
using SafeTestsets
using SciMLTesting

# Centralized sublibrary CI sets CORLEONE_TEST_GROUP to the bare package name
# (-> "Core") or "<pkg>_<grp>" (-> "<grp>"). Fall back to GROUP, then "All", so
# local `Pkg.test()` runs (which set neither) run everything. Map the value to
# the standard Core/QA section names this file dispatches on.
const _G = get(ENV, "CORLEONE_TEST_GROUP", get(ENV, "GROUP", "All"))
const _SUB = "CorleoneOED"
const GROUP = _G == _SUB ? "Core" : (startswith(_G, _SUB * "_") ? _G[(length(_SUB) + 2):end] : _G)

withenv("GROUP" => GROUP) do
    run_tests(;
        core = function ()
            @safetestset "Corleone compat requires 2.4 names" begin
                include("core/corleone_compat.jl")
            end
            @safetestset "Shared optimization bridge" begin
                include("core/optimization_bridge.jl")
            end
            @safetestset "Measurements, sensitivities, and DAEs" begin
                include("core/measurements.jl")
            end
            @safetestset "1D Example" begin
                include("core/1d_oed.jl")
            end
            @safetestset "Lotka Volterra" begin
                include("core/lotka_oed.jl")
            end
            @safetestset "Generic criterion interface" begin
                include("core/interface_contracts.jl")
            end
            @safetestset "I-optimal design" begin
                include("core/i_optimal.jl")
            end
            @safetestset "Lotka Volterra SVD" begin
                include("core/lotka_oed_svd.jl")
            end
            return @safetestset "Static models" begin
                include("core/static_oed.jl")
            end
        end,
        qa = (; env = joinpath(@__DIR__, "qa"), body = joinpath(@__DIR__, "qa", "qa.jl")),
    )
end

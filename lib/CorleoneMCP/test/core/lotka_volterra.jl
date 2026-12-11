# Runs every tool call of the Lotka–Volterra example in docs/src/lotka_volterra.md and checks
# the numbers the page reports (to the digits shown), so the page and the server stay in step.
using CorleoneMCP
using CorleoneMCP: Server, handle_line
using JSON
using Test

page = read(joinpath(pkgdir(CorleoneMCP), "docs", "src", "lotka_volterra.md"), String)
calls = filter(
    block -> block isa AbstractDict && haskey(block, "name") && haskey(block, "arguments"),
    [JSON.parse(m[1]) for m in eachmatch(r"```json\n(.*?)\n```"s, page)],
)
@test [c["name"] for c in calls] == ["validate_model", "simulate", "estimate_parameters", "design_experiment", "optimal_control"]

function run_call(c)
    message = (; jsonrpc = "2.0", id = 1, method = "tools/call", params = c)
    result = JSON.parse(handle_line(Server(), JSON.json(message)))["result"]
    @test !result["isError"]
    return result["structuredContent"]
end
validated, simulated, fitted, design, fishing = map(run_call, calls)

# Values the page shows with two digits.
shown(values, page_values) = all(abs.(values .- page_values) .<= 0.006)

@testset "Simulate" begin
    @test validated["derivatives_at_t0"]["prey"] ≈ 0.07
    @test validated["derivatives_at_t0"]["predators"] ≈ -0.525
    @test shown(simulated["states"]["prey"], [0.5, 0.68, 1.09, 1.83, 2.73, 2.11, 0.76, 0.49, 0.57, 0.87, 1.46, 2.37, 2.72])
    @test shown(simulated["states"]["predators"], [0.7, 0.35, 0.23, 0.25, 0.6, 1.94, 1.92, 0.98, 0.47, 0.27, 0.22, 0.37, 1.25])
end

@testset "Estimate" begin
    @test fitted["success"]
    reported = Dict("a" => (0.996, 0.025), "b" => (1.006, 0.027), "c" => (1.024, 0.034), "d" => (1.005, 0.035))
    for (name, (value, std_error)) in reported
        @test fitted["estimates"][name]["value"] ≈ value atol = 1.0e-3
        @test fitted["estimates"][name]["std_error"] ≈ std_error atol = 1.0e-3
    end
    @test fitted["degrees_of_freedom"] == 22
    @test fitted["residual_sum_of_squares"] ≈ 22.5 atol = 0.05
    @test count(w -> occursin("strongly correlated", w), fitted["warnings"]) == 3
    # The design in the page starts from the fitted rates, rounded to three digits.
    model = calls[4]["arguments"]["model"]
    @test all(round(fitted["estimates"][n]["value"]; digits = 3) ≈ model["parameters"][n] for n in ("a", "b", "c", "d"))
end

@testset "Design" begin
    @test design["success"]
    prey, predators = design["measurements"]
    @test prey["recommended_times"] == [2.5, 3.5, 4.0, 9.0, 10.0, 10.5]
    @test predators["recommended_times"] == [3.5, 4.5, 10.5, 11.5]
    @test prey["samples_used"] ≈ 6 atol = 1.0e-3
    @test predators["samples_used"] ≈ 4 atol = 1.0e-3
    designed = design["optimized_design"]["predicted_std_errors"]
    baseline = design["baseline_design"]["predicted_std_errors"]
    for (name, a, b) in (("a", 0.029, 0.018), ("b", 0.029, 0.019), ("c", 0.039, 0.024), ("d", 0.039, 0.024))
        @test designed[name] ≈ a atol = 1.0e-3
        @test baseline[name] ≈ b atol = 1.0e-3
    end
end

@testset "Fishing" begin
    @test fishing["success"]
    @test fishing["objective"] ≈ 1.348 atol = 1.0e-3
    u = fishing["controls"]["u"]["values"]
    @test shown(u[1:12], [0, 0, 0, 0, 0.03, 1, 1, 1, 0.53, 0.24, 0.18, 0.11])
    @test all(<(0.07), u[13:end])
    @test shown(fishing["states"]["prey"][[1, 2, 3, 4, 5, 6, 7, 9, 11, 13]], [0.5, 0.77, 1.32, 1.58, 1.2, 1.07, 1.03, 1.0, 1.0, 1.0])
    @test shown(fishing["states"]["predators"][[1, 2, 3, 4, 5, 6, 7, 9, 11, 13]], [0.7, 0.48, 0.49, 0.77, 0.93, 0.98, 0.99, 1.0, 1.0, 1.0])
end

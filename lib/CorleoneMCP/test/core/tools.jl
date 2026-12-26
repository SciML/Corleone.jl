using CorleoneMCP
using CorleoneMCP: Server, handle_line
using JSON
using ForwardDiff
using Test

function call(name, arguments)
    message = (; jsonrpc = "2.0", id = 1, method = "tools/call", params = (; name, arguments))
    result = JSON.parse(handle_line(Server(), JSON.json(message)))["result"]
    result["isError"] && error(only(result["content"])["text"])
    return result["structuredContent"]
end

function call_error(name, arguments)
    message = (; jsonrpc = "2.0", id = 1, method = "tools/call", params = (; name, arguments))
    result = JSON.parse(handle_line(Server(), JSON.json(message)))["result"]
    @test result["isError"]
    return only(result["content"])["text"]
end

decay = Dict(
    "states" => Dict("x" => 1.0), "parameters" => Dict("k" => 1.3),
    "equations" => Dict("x" => "-k*x"), "tspan" => [0, 2],
)

@testset "validate_model" begin
    result = call("validate_model", (; model = decay))
    @test result["derivatives_at_t0"]["x"] ≈ -1.3
    @test result["final_states"]["x"] ≈ exp(-2.6) rtol = 1.0e-5
    @test occursin("Rodas5P", call("validate_model", (; model = merge(decay, Dict("solver" => "stiff"))))["solver"])
end

@testset "simulate" begin
    times = [0.0, 0.5, 1.0, 2.0]
    result = call("simulate", (; model = decay, output_times = times, outputs = (; half = "x/2", rate = "-k*x")))
    @test result["times"] == times
    @test result["states"]["x"] ≈ exp.(-1.3 .* times) rtol = 1.0e-5
    @test result["outputs"]["half"] ≈ result["states"]["x"] ./ 2
    # Overrides and a piecewise-constant parameter profile.
    feed = Dict("states" => Dict("x" => 0.0), "parameters" => Dict("u" => 0.0), "equations" => Dict("x" => "u"), "tspan" => [0, 2])
    result = call("simulate", (; model = feed, initial_conditions = (; x = 1.0), controls = (; u = (; switch_times = [1.0], values = [0.25, 0.75])), output_times = [0.0, 1.0, 1.5, 2.0], outputs = (; u = "u")))
    @test result["states"]["x"] ≈ [1.0, 1.25, 1.625, 2.0] rtol = 1.0e-6
    @test result["outputs"]["u"] == [0.25, 0.75, 0.75, 0.75]
    @test length(call("simulate", (; model = decay, n_points = 11))["times"]) == 11
    @test occursin("2 intervals", call_error("simulate", (; model = feed, controls = (; u = (; switch_times = [1.0], values = [1, 2, 3])))))
    @test occursin("not a parameter", call_error("simulate", (; model = feed, controls = (; v = (; values = 1.0)))))
end

@testset "optimal_control" begin
    # Corleone's getting-started problem: hit 0.5 at t = 1 and 1.5 at t = 2.
    feed = Dict("states" => Dict("x" => 0.0), "parameters" => Dict("u" => 0.5), "equations" => Dict("x" => "u"), "tspan" => [0, 2])
    result = call(
        "optimal_control", (;
            model = feed, controls = (; u = (; intervals = 2, lower = 0, upper = 1)),
            objective = "(x(1.0) - 0.5)^2 + (x(tf) - 1.5)^2", tolerance = 1.0e-10,
        )
    )
    @test result["success"]
    @test result["controls"]["u"]["values"] ≈ [0.5, 1.0] atol = 1.0e-4
    @test result["objective"] ≈ 0 atol = 1.0e-8

    # Bring a double integrator to rest with an integral cost, a terminal constraint,
    # a path constraint and multiple shooting.
    cart = Dict(
        "states" => Dict("x" => 1.0, "v" => 0.0), "parameters" => Dict("u" => 0.0),
        "equations" => Dict("x" => "v", "v" => "u"), "tspan" => [0, 5],
    )
    result = call(
        "optimal_control", (;
            model = cart, controls = (; u = (; intervals = 10, lower = -1, upper = 1)),
            running_cost = "x^2 + 0.1*u^2",
            constraints = [(; expression = "x(tf)", lower = 0, upper = 0), (; expression = "v(tf)", lower = 0, upper = 0)],
            path_constraints = [(; expression = "v", lower = -0.5)],
            shooting_intervals = 5, n_points = 6,
        )
    )
    @test result["success"]
    @test result["max_constraint_violation"] < 1.0e-6
    @test abs(result["states"]["x"][end]) < 1.0e-6
    @test result["running_cost"] ≈ result["objective"]
    @test all(-1 - 1.0e-8 .<= result["controls"]["u"]["values"] .<= 1 + 1.0e-8)

    # Maximize the intermediate of A -> B -> C over a temperature profile; the free
    # initial state hits its upper bound.
    reactor = Dict(
        "states" => Dict("A" => 1.0, "B" => 0.0), "parameters" => Dict("T" => 330.0),
        "definitions" => Dict("k1" => "4000*exp(-2500/T)", "k2" => "620000*exp(-5000/T)"),
        "equations" => Dict("A" => "-k1*A^2", "B" => "k1*A^2 - k2*B"), "tspan" => [0, 1],
    )
    result = call(
        "optimal_control", (;
            model = reactor, controls = (; T = (; intervals = 5, lower = 298, upper = 398)),
            free_initial_states = (; A = (; lower = 0.5, upper = 1.2)),
            objective = "B(tf)", sense = "maximize", outputs = (; k1 = "k1"), n_points = 3,
        )
    )
    @test result["success"]
    @test result["initial_states"]["A"] ≈ 1.2 atol = 1.0e-6
    @test result["objective"] ≈ result["states"]["B"][end] rtol = 1.0e-6
    @test result["objective"] > 0.6
    @test haskey(result["outputs"], "k1")

    definitions = JSON.Object()
    definitions["d1"] = "x+x"
    for i in 2:12
        definitions["d$(i)"] = "d$(i - 1)+d$(i - 1)"
    end
    nested = Dict(
        "states" => Dict("x" => 0.0), "parameters" => Dict("u" => 0.5),
        "definitions" => definitions, "equations" => Dict("x" => "u"), "tspan" => [0, 1],
    )
    result = call(
        "optimal_control", (;
            model = nested, controls = (; u = (; intervals = 1, lower = 0, upper = 1)),
            objective = "(d12(tf)/4096 - 1)^2", outputs = (; doubled = "d12"), tolerance = 1.0e-9,
        )
    )
    @test result["success"]
    @test result["objective"] ≈ 0 atol = 1.0e-7
    @test result["controls"]["u"]["values"][1] ≈ 1 atol = 1.0e-4
    @test result["outputs"]["doubled"][end] ≈ 4096 * result["states"]["x"][end] rtol = 1.0e-6

    @test occursin("nothing to optimize", call_error("optimal_control", (; model = feed, objective = "x(tf)")))
    @test occursin("without a time", call_error("optimal_control", (; model = feed, controls = (; u = (;)), objective = "x")))
end

@testset "estimate_parameters" begin
    times = collect(0.2:0.2:2.0)
    data = exp.(-1.3 .* times) .+ 0.005 .* sin.(11 .* times)
    experiment = (; observations = [(; observable = "x", times, values = data, sigma = 0.005)])
    result = call("estimate_parameters", (; model = merge(decay, Dict("parameters" => Dict("k" => 0.4))), estimate = (; k = (; lower = 0)), experiments = [experiment]))
    @test result["success"]
    estimate = result["estimates"]["k"]
    @test estimate["value"] ≈ 1.3 atol = 0.02
    @test estimate["confidence_interval"][1] < estimate["value"] < estimate["confidence_interval"][2]
    @test estimate["std_error"] > 0
    @test result["degrees_of_freedom"] == length(times) - 1
    fit = only(only(result["fit"])["observations"])
    @test fit["predicted"] ≈ exp.(-estimate["value"] .* times) rtol = 1.0e-4

    # An initial state and a rate from an expression observable, without sigma.
    result = call(
        "estimate_parameters", (;
            model = decay, estimate = (; k = (; lower = 0, initial = 1.0), x = (; lower = 0, upper = 5, initial = 1.0)),
            experiments = [(; observations = [(; observable = "2*x", times, values = 2 .* 3 .* exp.(-1.3 .* times))])],
        )
    )
    @test result["estimates"]["k"]["value"] ≈ 1.3 rtol = 1.0e-4
    @test result["estimates"]["x(t0)"]["value"] ≈ 3.0 rtol = 1.0e-4
    @test occursin("estimated from the residuals", result["noise_model"])

    # Two experiments with different initial conditions share k.
    experiments = [
        (; name = "low", initial_conditions = (; x = 1.0), observations = [(; observable = "x", times, values = exp.(-1.3 .* times))]),
        (; name = "high", initial_conditions = (; x = 2.0), observations = [(; observable = "x", times, values = 2 .* exp.(-1.3 .* times))]),
    ]
    result = call("estimate_parameters", (; model = decay, estimate = (; k = (; lower = 0, initial = 0.5)), experiments))
    @test result["estimates"]["k"]["value"] ≈ 1.3 rtol = 1.0e-5
    @test [fit["experiment"] for fit in result["fit"]] == ["low", "high"]

    # Only the product of two rates is identifiable here.
    product = Dict(
        "states" => Dict("x" => 1.0), "parameters" => Dict("a" => 1.0, "b" => 1.0),
        "equations" => Dict("x" => "-a*b*x"), "tspan" => [0, 2],
    )
    result = call("estimate_parameters", (; model = product, estimate = (; a = (; lower = 0.1, upper = 10), b = (; lower = 0.1, upper = 10)), experiments = [experiment]))
    @test !isempty(result["warnings"])
    # A parameter without effect makes the Gauss-Newton matrix exactly singular.
    unused = merge(decay, Dict("parameters" => Dict("k" => 1.0, "unused" => 1.0)))
    result = call("estimate_parameters", (; model = unused, estimate = (; k = (; lower = 0), unused = (; lower = 0)), experiments = [experiment]))
    @test result["estimates"]["k"]["value"] ≈ 1.3 rtol = 1.0e-2
    @test isnothing(result["estimates"]["unused"]["std_error"])
    @test occursin("do not determine all of k, unused together", only(result["warnings"]))

    @test occursin(
        "for every observation or for none", call_error(
            "estimate_parameters", (;
                model = decay, estimate = (; k = (;)),
                experiments = [(; observations = [(; observable = "x", times, values = data, sigma = 0.1), (; observable = "x", times, values = data)])],
            )
        )
    )
end

@testset "design_experiment" begin
    chain = Dict(
        "states" => Dict("A" => 1.0, "B" => 0.0), "parameters" => Dict("k1" => 0.8, "k2" => 0.3, "u" => 0.0),
        "equations" => Dict("A" => "-k1*A + u", "B" => "k1*A - k2*B"), "tspan" => [0, 10],
    )
    candidates = collect(1.0:1.0:10.0)
    result = call(
        "design_experiment", (;
            model = chain, estimate = ["k1", "k2"],
            measurements = [(; name = "B_sample", observable = "B", candidate_times = candidates, sigma = 0.01, max_samples = 3)],
        )
    )
    @test result["success"]
    measurement = only(result["measurements"])
    @test all(0 .<= measurement["weights"] .<= 1)
    @test measurement["samples_used"] <= 3 + 1.0e-6
    @test length(measurement["recommended_times"]) == 3
    @test all(isfinite, values(result["optimized_design"]["predicted_std_errors"]))
    # Fewer samples cannot beat measuring at every candidate time.
    @test result["optimized_design"]["log10_det"] < result["baseline_design"]["log10_det"]

    result = call(
        "design_experiment", (;
            model = chain, estimate = ["k1", "k2"], criterion = "A",
            controls = (; u = (; intervals = 2, lower = 0, upper = 0.5)),
            measurements = [(; observable = "A + B", candidate_times = candidates, sigma = 0.01, max_samples = 3)],
        )
    )
    @test result["success"]
    @test length(result["controls"]["u"]["values"]) == 2
    @test all(0 .<= result["controls"]["u"]["values"] .<= 0.5)

    @test occursin(
        "both estimated and controlled", call_error(
            "design_experiment", (; model = chain, estimate = ["k1"], controls = (; k1 = (;)), measurements = [(; observable = "B", candidate_times = candidates)])
        )
    )
    @test occursin(
        "already used", call_error(
            "design_experiment", (; model = chain, estimate = ["k1"], measurements = [(; name = "B", observable = "B", candidate_times = candidates)])
        )
    )
end

@testset "integration and sampling regressions" begin
    divergent = Dict(
        "states" => Dict("x" => 1.0), "parameters" => Dict("k" => 1.0),
        "equations" => Dict("x" => "k*x^2"), "tspan" => [0, 2],
    )
    call_error("validate_model", (; model = divergent))
    call_error("simulate", (; model = divergent, output_times = [0.0, 0.5, 1.5, 2.0]))
    parsed = CorleoneMCP.parse_model(divergent)
    experiment = only(CorleoneMCP.parse_experiments(parsed, [Dict("observations" => [Dict("observable" => "x", "times" => [1.5], "values" => [1.0])])]))
    @test_throws CorleoneMCP.ExpressionError CorleoneMCP.experiment_fit((parsed, Dict{Int, Float64}()), experiment)
    switched = merge(divergent, Dict("tspan" => [0, 3]))
    call_error("simulate", (; model = switched, controls = (; k = (; switch_times = [1.0], values = [0.0, 1.0]))))

end

@testset "parameterless model" begin
    f = CorleoneMCP.DynamicFunction((u, p, t) -> [isempty(p) ? 2 : p[1] * u[1]])
    @test eltype(f([1.0], Any[], 0.0)) == Float64
    @test ForwardDiff.derivative(k -> only(f([2.0], [k], 0.0)), 1.0) ≈ 2.0
    parameterless = Dict("states" => Dict("x" => 1.0), "equations" => Dict("x" => "2"), "tspan" => [0, 2])
    @test call("validate_model", (; model = parameterless))["final_states"]["x"] ≈ 5.0
    @test call("simulate", (; model = parameterless, output_times = [2.0]))["states"]["x"][1] ≈ 5.0

end

@testset "distinct sample times" begin
    t0 = 1.7e9
    times = t0 .+ [0.5, 0.501]
    clock = Dict("states" => Dict("x" => 0.0), "parameters" => Dict("k" => 1000.0), "equations" => Dict("x" => "k"), "tspan" => [t0, t0 + 2])
    result = call("simulate", (; model = clock, output_times = times))
    @test result["states"]["x"] ≈ 1000 .* (times .- t0) atol = 1.0e-3
    model = CorleoneMCP.parse_model(clock)
    annotations = CorleoneMCP.fixed_annotations(model, Set{Symbol}())
    layer = CorleoneMCP.ShootingLayer(CorleoneMCP.ode_problem(model), CorleoneMCP.solver(model), annotations...)
    ps, st = CorleoneMCP.LuxCore.setup(CorleoneMCP.Xoshiro(0), layer)
    states, _, _ = CorleoneMCP.sample_trajectory(layer, ps, st, times, 1)
    @test states[:, 1] ≈ 1000 .* (times .- t0) atol = 1.0e-3
end

@testset "optimal control endpoint and initial bounds" begin
    feed = Dict("states" => Dict("x" => 0.0), "parameters" => Dict("u" => 0.5), "equations" => Dict("x" => "u"), "tspan" => [0, 2])
    result = call("optimal_control", (; model = feed, controls = (; u = (; intervals = 1)), objective = "(u(t0)-0.5)^2", running_cost = "1", output_times = [0.5, 1.0]))
    @test result["success"]
    @test result["times"] == [0.5, 1.0]
    @test result["initial_states"]["x"] ≈ 0.0 atol = 1.0e-8
    @test result["running_cost"] ≈ 2.0 atol = 1.0e-6

end

@testset "initial bounds on multiple shooting" begin
    model = Dict("states" => Dict("x" => 0.0), "parameters" => Dict("k" => 0.5), "equations" => Dict("x" => "k"), "tspan" => [0, 2])
    result = call("optimal_control", (; model, free_initial_states = (; x = (; lower = 0.0, upper = 0.25, initial = 0.0)), objective = "x(tf)", sense = "maximize", shooting_intervals = 2, output_times = [0.0, 1.0, 2.0]))
    @test result["success"]
    @test result["states"]["x"] ≈ [0.25, 0.75, 1.25] atol = 1.0e-5
end

@testset "unaligned control grids" begin
    feed = Dict(
        "states" => Dict("x" => 0.0), "parameters" => Dict("u1" => 0.0, "u2" => 0.0),
        "equations" => Dict("x" => "u1 + u2"), "tspan" => [0, 4],
    )
    controls = (;
        u1 = (; switch_times = [2.0], lower = 0, upper = 1),
        u2 = (; switch_times = [1.0, 3.0], lower = 0, upper = 2),
    )
    times = collect(0.0:1.0:4.0)
    result = call(
        "optimal_control", (;
            model = feed, controls, objective = "(x(tf) - 3)^2", outputs = (; u1 = "u1", u2 = "u2"),
            output_times = times, tolerance = 1.0e-8,
        )
    )
    @test result["success"]
    @test length(result["controls"]["u1"]["values"]) == 2
    @test length(result["controls"]["u2"]["values"]) == 3
    simulation = call(
        "simulate", (;
            model = feed, controls = result["controls"], output_times = times,
            outputs = (; u1 = "u1", u2 = "u2"),
        )
    )
    @test simulation["states"]["x"] ≈ result["states"]["x"] rtol = 1.0e-6
    @test simulation["outputs"]["u1"] ≈ result["outputs"]["u1"] rtol = 1.0e-6
    @test simulation["outputs"]["u2"] ≈ result["outputs"]["u2"] rtol = 1.0e-6
end

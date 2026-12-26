using CorleoneMCP
using CorleoneMCP: ExpressionError, ExpressionScope, at_time, check_dynamic, check_name,
    count_nodes, parse_expression, parse_model, point_expression
using Test

scope = ExpressionScope([:x, :y], [:k], [:r => :(k * x)], (0.0, 10.0))
dynamic(source) = check_dynamic(parse_expression(source, "test"), scope, "test")
point(source) = point_expression(source, scope, "test")

function evaluate_point(expression, values)
    evaluator = first(expression.args)
    arguments = [values[name] for (name, time) in evaluator.inputs]
    return evaluator(arguments...)
end

function nested_scope(depth)
    definitions = Pair{Symbol, Any}[:d1 => :(x + x)]
    for i in 2:depth
        previous = Symbol("d", i - 1)
        push!(definitions, Symbol("d", i) => :($(previous) + $(previous)))
    end
    return ExpressionScope([:x], Symbol[], definitions, (0.0, 1.0))
end

@testset "Dynamic expressions" begin
    @test isnothing(dynamic("k*x*exp(-y/(2*pi)) + ifelse(x > 1, r, 0.0) + t + tf"))
    @test isnothing(dynamic("max(x, 0)^2 - sqrt(abs(y))"))
    @test parse_expression(2, "test") === 2.0
    # Anything but arithmetic over model names is rejected before compilation.
    for source in [
            "run(`ls`)", "Base.exit()", "x; y", "eval(:x)", "x = 1", "[x, y]", "x[1]",
            "z + 1", "0 < x < 1", "x > 0 && y > 0", "\"text\"", "begin x end", "Main.k",
            "x.field", "true", "x |> exp", "(() -> 1)()",
        ]
        @test_throws ExpressionError dynamic(source)
    end
    @test_throws ExpressionError parse_expression("x +", "test")
    @test_throws ExpressionError parse_expression("", "test")
    @test_throws ExpressionError parse_expression(true, "test")
end

@testset "Point expressions" begin
    values = Dict(:x => 3.0, :y => 2.0, :k => 4.0)
    @test evaluate_point(point("(x(tf) - 1)^2"), values) == 4.0
    @test evaluate_point(point("10^-1 * x(tf)"), values) ≈ 0.3
    xy = point("x(tf/2) + k(0)")
    @test evaluate_point(xy, values) == 7.0
    @test (:x, 5.0) in first(xy.args).inputs
    @test (:k, 0.0) in first(xy.args).inputs
    @test evaluate_point(point("r(2.5)"), values) == 12.0
    @test evaluate_point(point("pi * y(t0)"), values) ≈ 2π
    @test_throws ExpressionError point("x")
    @test_throws ExpressionError point("x(11)")
    @test_throws ExpressionError point("x(k)")
    @test_throws ExpressionError point("x(1, 2)")
    @test_throws ExpressionError point("t")
    @test_throws ExpressionError point("exit(x(1))")
end

@testset "Path expressions" begin
    values = Dict(:x => 3.0, :y => 2.0, :k => 4.0)
    @test evaluate_point(at_time(:(r + y * t), 2.0, scope), values) == 16.0
end

@testset "Nested definitions stay shared" begin
    shallow = point_expression("d4(tf)", nested_scope(4), "test")
    deep = point_expression("d12(tf)", nested_scope(12), "test")
    @test evaluate_point(deep, Dict(:x => 1.5)) == 2^12 * 1.5
    @test count_nodes(deep) < 4 * count_nodes(shallow)
    shallow_evaluator = first(shallow.args)
    deep_evaluator = first(deep.args)
    shallow_arguments = fill(1.5, length(shallow_evaluator.inputs))
    deep_arguments = fill(1.5, length(deep_evaluator.inputs))
    shallow_evaluator(shallow_arguments...)
    deep_evaluator(deep_arguments...)
    shallow_allocations = @allocated shallow_evaluator(shallow_arguments...)
    deep_allocations = @allocated deep_evaluator(deep_arguments...)
    @test deep_allocations <= max(4 * shallow_allocations, 256)
end

@testset "Names" begin
    @test check_name("k_1", "parameter") === :k_1
    @test check_name("Cₐ", "state") === :Cₐ
    for name in ["t", "tf", "exp", "pi", "running_cost", "_x", "1x", "a b", "end"]
        @test_throws ExpressionError check_name(name, "state")
    end
    @test_throws ExpressionError check_name(1, "state")
end

@testset "Models" begin
    base() = Dict{String, Any}(
        "states" => Dict("x" => 1.0), "parameters" => Dict("k" => 0.5),
        "equations" => Dict("x" => "-k*x"), "tspan" => [0, 1],
    )
    model = parse_model(base())
    @test model.states == [:x] && model.parameters == [:k] && model.tspan == (0.0, 1.0)
    for (key, value) in [
            "equations" => Dict("x" => "-k*x", "y" => "1"),
            "equations" => Dict{String, Any}(),
            "tspan" => [1, 0],
            "tspan" => [0],
            "parameters" => Dict("x" => 1.0),
            "solver" => "fast",
            "abstol" => -1,
            "states" => Dict("x" => "one"),
            "definitions" => Dict("k" => "x"),
        ]
        spec = base()
        spec[key] = value
        @test_throws ExpressionError parse_model(spec)
    end
    spec = base()
    delete!(spec, "states")
    @test_throws ExpressionError parse_model(spec)
    @test_throws ExpressionError parse_model([1, 2])
end

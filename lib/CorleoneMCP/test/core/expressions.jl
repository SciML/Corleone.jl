using CorleoneMCP
using CorleoneMCP: ExpressionError, ExpressionScope, at_time, check_dynamic, check_name,
    parse_expression, parse_model, point_expression
using Test

scope = ExpressionScope([:x, :y], [:k], [:r => :(k * x)], (0.0, 10.0))
dynamic(source) = check_dynamic(parse_expression(source, "test"), scope, "test")
point(source) = point_expression(source, scope, "test")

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
    @test point("(x(tf) - 1)^2") == :((x(10.0) - 1)^2)
    @test point("10^-1 * x(tf)") == :(10^-1 * x(10.0))
    @test point("x(tf/2) + k(0)") == :(x(5.0) + k(0.0))
    # Definitions are read at a time by substituting the time into each name.
    @test point("r(2.5)") == :(k(2.5) * x(2.5))
    @test point("pi * y(t0)") == :(3.141592653589793 * y(0.0))
    @test_throws ExpressionError point("x")
    @test_throws ExpressionError point("x(11)")
    @test_throws ExpressionError point("x(k)")
    @test_throws ExpressionError point("x(1, 2)")
    @test_throws ExpressionError point("t")
    @test_throws ExpressionError point("exit(x(1))")
end

@testset "Path expressions" begin
    @test at_time(:(r + y * t), 2.0, scope) == :(k(2.0) * x(2.0) + y(2.0) * 2.0)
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

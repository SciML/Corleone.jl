using Test, Corleone, LuxCore, OrdinaryDiffEqTsit5, StableRNGs
using SymbolicIndexingInterface: SymbolCache
using Distributions: Laplace, LogNormal, Normal, logpdf
using Corleone.PEtabFormat: PEtabFormat, JuliaMath, PEtabMath, is_petab_id, noise_model, observable_formula,
    parse_expression, parse_formula, parse_list, parse_parameter_values, petab_id

closed(x) = Expr(:call, GlobalRef(Corleone, :closed_formula), x)

# Evaluate a PEtab formula at x = 2, y = 3, t = 0.5.
value(formula; x = 2.0, y = 3.0, t = 0.5) = eval(
    :(
        let x = $x, y = $y, t = $t
            $(parse_expression(formula))
        end
    )
)

@testset "Numbers and literals" begin
    for (text, expected) in (
            "1" => 1.0, "1.0" => 1.0, ".5" => 0.5, "1.0e-3" => 1.0e-3, "1e+3" => 1000.0, "2E2" => 200.0,
            "inf" => Inf, "-inf" => -Inf, "true" => 1.0, "false" => 0.0, "  7 " => 7.0,
        )
        @test parse_expression(text) === expected
    end
    @test parse_expression(3) === 3.0
    @test parse_expression("x") === :x
    @test parse_expression("time") === :t
    @test parse_expression("time"; time = :τ) === :τ
end

@testset "Operator precedence and associativity" begin
    for (text, expected) in (
            "-2^2" => -4.0, "2^3^2" => 512.0, "2^-1" => 0.5, "(-2)^2" => 4.0, "-x^2" => -4.0,
            "1 - 2 - 3" => -4.0, "8 / 4 / 2" => 1.0, "1 + 2 * 3" => 7.0, "(1 + 2) * 3" => 9.0,
            "x * y ^ 2" => 18.0, "--x" => 2.0, "+x" => 2.0, "2 * -x" => -4.0,
            "1 + 2 < 4" => 1.0, "x < y && y < x" => 0.0, "x < y || y < x" => 1.0,
            "true && false || true" => 1.0, "!(x > y)" => 1.0, "1 < 2 == true" => 1.0,
            "1 + true" => 2.0, "1 && true" => 1.0, "!0" => 1.0, "!x" => 0.0,
            "time * 4" => 2.0,
        )
        @test value(text) ≈ expected
    end
    # Bool-valued formulas become numbers.
    @test value("x < y") === 1.0
end

@testset "Functions" begin
    for (text, expected) in (
            "pow(x, y)" => 8.0, "exp(0)" => 1.0, "sqrt(4)" => 2.0, "log(8, 2)" => 3.0,
            "log(exp(2))" => 2.0, "ln(exp(3))" => 3.0, "log2(8)" => 3.0, "log10(1000)" => 3.0,
            "abs(-x)" => 2.0, "sign(-3)" => -1.0, "sign(0)" => 0.0, "min(x, y)" => 2.0, "max(x, y)" => 3.0,
            "sin(0)" => 0.0, "cos(0)" => 1.0, "tan(0)" => 0.0, "cot(1)" => cot(1), "sec(1)" => sec(1),
            "csc(1)" => csc(1), "arcsin(1)" => asin(1), "arccos(0)" => acos(0), "arctan(1)" => atan(1),
            "arccot(1)" => acot(1), "arcsec(2)" => asec(2), "arccsc(2)" => acsc(2),
            "sinh(1)" => sinh(1), "cosh(1)" => cosh(1), "tanh(1)" => tanh(1), "coth(1)" => coth(1),
            "sech(1)" => sech(1), "csch(1)" => csch(1), "arcsinh(1)" => asinh(1), "arccosh(2)" => acosh(2),
            "arctanh(0.5)" => atanh(0.5), "arccoth(2)" => acoth(2), "arcsech(0.5)" => asech(0.5),
            "arccsch(2)" => acsch(2),
            "piecewise(1, x > y, 2, x < y, 3)" => 2.0, "piecewise(1, false, 3)" => 3.0,
            "piecewise(true, x > y, false)" => 0.0, "piecewise(x, 1, y)" => 2.0,
        )
        @test value(text) ≈ expected
    end
    # Only the selected piecewise branch is evaluated.
    @test value("piecewise(log(-1), x > y, 0)") == 0.0
end

@testset "Invalid expressions" begin
    for text in (
            "", "   ", "a b", "2x", "1.", "1.2.3", "2e", "x +", "(x", "x)", "f(x)", "nan", "NaN",
            "True", "Time", "INF", "exp", "exp(1, 2)", "log(1, 2, 3)", "pow(1)", "piecewise(1, true)",
            "piecewise(1)", "x \$ y", "x = 1", "x ** 2", "u₁", "x,y",
        )
        @test_throws ArgumentError parse_expression(text)
    end
    error = try
        parse_expression("1 + * 2")
    catch e
        e
    end
    @test occursin("at character 5", error.msg)
end

@testset "Identifiers and lists" begin
    @test all(is_petab_id, ("x", "_x1", "k_on", :Abc))
    @test !any(is_petab_id, ("1x", "x-y", "", "time", "TRUE", "exp", "Log", "u₁", 1))
    @test petab_id("k_on") === :k_on
    @test_throws ArgumentError petab_id("time")
    @test parse_list(missing) == parse_list("") == parse_list(nothing) == String[]
    @test parse_list("a; b ;c") == ["a", "b", "c"]
    @test parse_list(0.5) == ["0.5"]
    @test_throws ArgumentError parse_list("a;;b")
    @test parse_parameter_values("sd;0.5; inf;-inf;1e-3") == [:sd, 0.5, Inf, -Inf, 1.0e-3]
    @test parse_parameter_values(2) == [2.0]
    @test_throws ArgumentError parse_parameter_values("2x")
end

@testset "Observable and noise formulas" begin
    plus, times = GlobalRef(Base, :+), GlobalRef(Base, :*)
    @test observable_formula("scale * x + offset", "scale;offset", "2;k") == closed(Expr(:call, plus, Expr(:call, times, 2.0, :x), :k))
    @test observable_formula("x") == closed(:x)
    @test observable_formula(1.5) === 1.5
    @test_throws ArgumentError observable_formula("scale * x", "scale", "")
    @test_throws ArgumentError observable_formula("x", "", "1")
    @test noise_model("0.5", missing, "obs") === 0.5
    @test noise_model("sd", "normal", "obs", ["sd"], [0.2]) === 0.2
    @test noise_model(0.5, "log-normal", "obs") == Expr(:->, :obs, closed(Expr(:call, GlobalRef(Corleone, :CorleoneNormal), :obs, 0.5, true)))
    @test noise_model("b", "laplace", :obs, "b", "0.3") == Expr(:->, :obs, closed(Expr(:call, GlobalRef(Corleone, :CorleoneLaplace), :obs, 0.3, false)))
    @test_throws ArgumentError noise_model("1", "poisson", "obs")
    @test_throws ArgumentError noise_model("1", "normal", "time")
end

@testset "Julia formulas" begin
    julia(text) = parse_formula(JuliaMath(), text)
    evaluate(text) = eval(
        :(
            let x = 2.0, y = 3.0
                $(julia(text))
            end
        )
    )
    for (text, expected) in (
            "2x + log(y)" => 4 + log(3), "x < y ? 1 : 2" => 1, "1 < x < 3" => true, "1 < x < y < 2" => false,
            "pi * x" => 2pi, "hypot(3, 4)" => 5.0, "-x^2" => -4.0, "x > 1 && false || true" => true,
            "ifelse(x > y, x, y)" => 3.0, "Inf" => Inf, "!(x == y)" => true,
        )
        @test evaluate(text) == expected
    end
    @test julia("log(x)") == Expr(:call, GlobalRef(Base, :log), :x)
    for text in (
            "", "x +", "a b", "using Base", "import Base", "run(`ls`)", "rm(\"file\")", "Base.log(x)", "x.y",
            "@show x", "\$x", "x = 1", "f(x)", "log(x; base = 2)", "max(x...)", "(x -> x)(1)", "[x, y]",
            "\"text\"", "ccall(:f, Int, ())", "eval(:x)", "getfield(Main, :x)", "var\"##corleone_samples\"",
            "begin x end", "if x; 1 else 2 end", "x'", "x .+ y", "log", "x; y", "let x = 1; x end",
            "1 + :x", "x::Float64", "x |> log",
        )
        @test_throws ArgumentError julia(text)
    end
    @test parse_formula(JuliaMath(; functions = (:+, :sqrt)), "sqrt(x) + 1") isa Expr
    @test_throws ArgumentError parse_formula(JuliaMath(; functions = (:+,)), "sqrt(x)")
    @test_throws ArgumentError JuliaMath(; functions = (:not_in_base,))
    @test_throws ArgumentError JuliaMath(; functions = ("log",))
    # Any callable is a parser; its functions must be qualified.
    custom = text -> Expr(:call, GlobalRef(Base, :*), 2.0, Symbol(text))
    @test observable_formula("x"; parser = custom) == closed(Expr(:call, GlobalRef(Base, :*), 2.0, :x))
    @test parse_formula(PEtabMath(), "ln(x)") == parse_expression("ln(x)")
end

# x(t) = 1 + k t with k = 2, and the observable is scale * x.
cache = ControlSymbolCache(SymbolCache([:x], [:k], :t))
problem = ODEProblem(ODEFunction((u, p, t) -> [p[1]]; sys = cache), [1.0], (0.0, 2.0), [2.0])
layer = ShootingLayer(problem, Tsit5())
ps, st = LuxCore.setup(StableRNG(1), layer)
times = [0.5, 1.0, 2.0]
y = [4.3, 5.7, 10.4]
prediction = 2 .* (1 .+ 2 .* times)

@testset "Formulas as Corleone observations" begin
    observable = observable_formula("scale * x + 0 * time", "scale", "2")
    nll(σ) = negative_log_likelihood(Experiment(observable => (times, y, σ)), predict(observable, σ))
    function predict(observable, σ)
        experiment = Experiment(observable => (times, y, σ))
        trajectory, _ = layer(experiment, ps, experiment_state(layer, experiment, st))
        return trajectory
    end
    cases = (
        ("sd_abs + sd_rel * obs", "normal", "0.1;0.05", (μ, σ) -> Normal(μ, σ), m -> 0.1 + 0.05m),
        ("sd", "log-normal", "0.1", (μ, σ) -> LogNormal(log(μ), σ), m -> 0.1),
        ("b * k", "laplace", "0.2", (μ, σ) -> Laplace(μ, σ), m -> 0.4),
    )
    for (formula, distribution, values, density, scale) in cases
        placeholders = distribution == "normal" ? "sd_abs;sd_rel" : distribution == "laplace" ? "b" : "sd"
        σ = noise_model(formula, distribution, "obs", placeholders, values)
        expected = -sum(logpdf(density(m, scale(m)), yi) for (m, yi) in zip(prediction, y))
        @test nll(σ) ≈ expected
    end
    traj = predict(observable, 0.5)
    @test residual(Experiment(observable => (times, y, noise_model("0.5", "", "obs"))), traj) ≈ (y .- prediction) ./ 0.5
    @test residual(Experiment(observable_formula("2x + 0 * k"; parser = JuliaMath()) => (times, y, 0.5)), traj) ≈ (y .- prediction) ./ 0.5
end

@testset "Parsed formulas only read model names" begin
    traj, _ = layer(nothing, ps, merge(st, (; saveat = times)))
    # `scale` is no model name, and `secret` exists only as a global here.
    global secret = 2.0
    for formula in ("scale * x", "secret * x")
        experiment = Experiment(observable_formula(formula) => (times, y, 0.5))
        @test_throws ArgumentError residual(experiment, traj; eval_module = @__MODULE__)
    end
    @test residual(Experiment(:(secret * x) => (times, y, 0.5)), traj; eval_module = @__MODULE__) ≈ (y .- prediction) ./ 0.5
    unknown_noise = Experiment(observable_formula("2 * x") => (times, y, noise_model("secret", "laplace", "obs")))
    @test_throws ArgumentError negative_log_likelihood(unknown_noise, traj; eval_module = @__MODULE__)
    # Unqualified functions from a custom parser are rejected too.
    unqualified = Experiment(observable_formula("x"; parser = text -> :(exp(x))) => (times, y, 0.5))
    @test_throws ArgumentError residual(unqualified, traj)
end

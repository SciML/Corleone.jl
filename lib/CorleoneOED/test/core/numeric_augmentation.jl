using CorleoneOED, OrdinaryDiffEqTsit5, OrdinaryDiffEqBDF, ComponentArrays, LuxCore
using Test, ForwardDiff, LinearAlgebra, Random, StableRNGs
using SymbolicIndexingInterface: parameter_values_at_time
using Zygote, SciMLSensitivity

# Shared Lotka-Volterra problem (same setup as the symbolic-path tests).
include("lotka_setup.jl")

# Numeric augmentation path (`numeric = true`): no symbolic tracing; the RHS stays
# plain Julia and the forward sensitivity system is built from directional
# derivatives at runtime. Validate against the symbolic path (identical layer
# construction) and analytic references.

@testset "Numeric augmentation" begin
    @testset "Analytic ODE, continuous + discrete measurements" begin
        problem = ODEProblem((u, p, t) -> p[1] .* u, [1.0], (0.0, 1.0), [-2.0]; abstol = 1.0e-10, reltol = 1.0e-10)
        measurements = (
            ContinuousMeasurement(:wc, [0.0, 0.5], (u, p, t) -> [u[1], 2u[1]]),
            DiscreteMeasurement(:wd, [0.0, 0.5, 1.0], (u, p, t) -> [u[1], 2u[1]]),
        )
        numeric = OEDLayer(problem, Tsit5(); params = [1], measurements, numeric = true)
        symbolic = OEDLayer(problem, Tsit5(); params = [1], measurements)
        # F block present: 1 state + 1 sensitivity + 1 F entry (ns = 1)
        @test length(numeric.augmented_prob.u0) == 3
        ps, st = LuxCore.setup(Xoshiro(1), numeric)
        traj, _ = numeric(nothing, ps, st)
        reference = 5 * ((2 - 26exp(-4)) / 64 + 0.25exp(-2) + exp(-4))
        @test only(fisher_information(numeric, traj)) ≈ reference rtol = 1.0e-6
        @test only(fisher_information(numeric, traj)) ≈ only(fisher_information(symbolic, first(symbolic(nothing, LuxCore.setup(Xoshiro(1), symbolic)[1], LuxCore.initialstates(Xoshiro(1), symbolic))))[1]) atol = 1.0e-12
        res = zeros(2)
        sampling_sums!(res, numeric, nothing, ps, st)
        @test res ≈ [1.0, 3.0]
        q, unpack = pack(default_vectorizer(), ps)
        loss(q) = only(first(fisher_information(numeric, nothing, unpack(q), st)))
        gradient = ForwardDiff.gradient(loss, q)
        @test all(isfinite, gradient)
        @test dot(gradient, q) ≈ loss(q) rtol = 1.0e-7
    end

    @testset "Analytic DAE, discrete measurement" begin
        residual(du, u, p, t) = [p[1] * u[1] - du[1], u[2] - u[1]]
        problem = DAEProblem(
            residual, [-2.0, -2.0], [1.0, 1.0], (0.0, 1.0), [-2.0];
            differential_vars = [true, false], abstol = 1.0e-9, reltol = 1.0e-9
        )
        measurement = (DiscreteMeasurement(:w, [1.0], (u, p, t) -> u[2]),)
        numeric = OEDLayer(problem, DFBDF(); params = [1], measurements = measurement, numeric = true)
        symbolic = OEDLayer(problem, DFBDF(); params = [1], measurements = measurement)
        # no F block: 2 states + 2 sensitivities
        @test length(numeric.augmented_prob.u0) == 4
        @test numeric.augmented_prob.differential_vars == [true, false, true, true]
        ps, st = LuxCore.setup(Xoshiro(1), numeric)
        @test only(first(fisher_information(numeric, nothing, ps, st))) ≈ exp(-4) rtol = 1.0e-5
        sps, sst = LuxCore.setup(Xoshiro(1), symbolic)
        @test first(fisher_information(numeric, nothing, ps, st)) ≈
            first(fisher_information(symbolic, nothing, sps, sst)) rtol = 1.0e-6
    end

    @testset "In-place ODE, discrete measurements only" begin
        # Regression: without continuous measurements there is no F block, and the
        # in-place right-hand side must not write one.
        rhs!(du, u, p, t) = (du[1] = p[1] * u[1]; nothing)
        problem = ODEProblem(rhs!, [1.0], (0.0, 1.0), [-2.0]; abstol = 1.0e-10, reltol = 1.0e-10)
        measurement = (DiscreteMeasurement(:w, [1.0], (u, p, t) -> [u[1]]),)
        numeric = OEDLayer(problem, Tsit5(); params = [1], measurements = measurement, numeric = true)
        symbolic = OEDLayer(problem, Tsit5(); params = [1], measurements = measurement)
        @test length(numeric.augmented_prob.u0) == 2
        ps, st = LuxCore.setup(Xoshiro(1), numeric)
        F = first(fisher_information(numeric, nothing, ps, st))
        @test only(F) ≈ exp(-4) rtol = 1.0e-8
        sps, sst = LuxCore.setup(Xoshiro(1), symbolic)
        @test F ≈ first(fisher_information(symbolic, nothing, sps, sst)) rtol = 1.0e-8
    end

    @testset "Zygote design gradients" begin
        # Reverse mode through the numeric sensitivity system (default SciMLSensitivity
        # path) must match forward mode, for in-place and out-of-place dynamics and the
        # SVD-reduced basis.
        function linear!(du, u, p, t)
            du[1] = -p[1] * u[1] + p[2] * u[2] + p[4]
            du[2] = p[3] * u[1] - u[2]
            return nothing
        end
        linear(u, p, t) = [-p[1] * u[1] + p[2] * u[2] + p[4], p[3] * u[1] - u[2]]
        cases = (
            ("in-place", linear!, false, DCriterion()),
            ("out-of-place", linear, false, ACriterion()),
            ("in-place, SVD basis", linear!, true, DCriterion()),
        )
        for (label, rhs, svd, criterion) in cases
            problem = ODEProblem(rhs, [1.0, 0.5], (0.0, 4.0), [0.8, 0.3, 0.6, 0.0]; abstol = 1.0e-10, reltol = 1.0e-10)
            control = Tunable(4; default = 0.2, lowerbound = 0.0, upperbound = 1.0) => [1.0, 2.0, 3.0]
            measurements = (DiscreteMeasurement(:w, collect(0.5:0.5:4.0), (u, p, t) -> [u[1], u[2]]),)
            layer = OEDLayer(
                problem, Tsit5(), control; params = [1, 2, 3], measurements, controls = [4],
                numeric = true, svd
            )
            ps, st = LuxCore.setup(Xoshiro(1), layer)
            q, unpack = pack(default_vectorizer(), ps)
            loss(q) = criterion(Symmetric(first(fisher_information(layer, nothing, unpack(q), st))))
            forward = ForwardDiff.gradient(loss, q)
            reverse = only(Zygote.gradient(loss, q))
            @test all(isfinite, forward)
            @test collect(reverse) ≈ forward rtol = 1.0e-5
        end
    end

    @testset "Lotka-Volterra: numeric vs symbolic, both measurement kinds" begin
        rng = StableRNG(1)
        for discrete in (false, true), svd in (false, true)
            numeric = lotka_layer(; discrete, svd, numeric = true)
            symbolic = lotka_layer(; discrete, svd)
            @test length(numeric.augmented_prob.u0) ==
                (
                discrete ? length(symbolic.augmented_prob.u0) - 3 :
                    length(symbolic.augmented_prob.u0)
            )
            ps, st = LuxCore.setup(rng, numeric)
            traj, _ = numeric(nothing, ps, st)
            F_n = fisher_information(numeric, traj)
            sps, sst = LuxCore.setup(rng, symbolic)
            st_s = merge(sst, (; F_init = zero(st.F_init)))
            traj_s, _ = symbolic(nothing, sps, st_s)
            F_s = fisher_information(symbolic, traj_s; add_initial = false)
            @test F_n ≈ F_s rtol = 1.0e-6
            sens_n = sensitivities(numeric, traj)
            sens_s = sensitivities(symbolic, traj_s)
            @test all(map((a, b) -> isapprox(a, b; rtol = 1.0e-6), sens_n, sens_s))
        end
        # gradient directional check against central differences
        numeric = lotka_layer(; discrete = true)
        ps, st = LuxCore.setup(StableRNG(1), numeric)
        q0, unpack = pack(default_vectorizer(), ps)
        loss(q) = ACriterion()(fisher_information(numeric, first(numeric(nothing, unpack(q), st))))
        gradient = ForwardDiff.gradient(loss, q0)
        for direction in (eachrow(Matrix(I, length(q0), length(q0)))[1], collect(1.0:length(q0)))
            h = 1.0e-6
            fd = (loss(q0 .+ h .* direction) - loss(q0 .- h .* direction)) / (2h)
            @test fd ≈ dot(gradient, direction) rtol = 1.0e-3
        end
    end

    @testset "Mass matrix" begin
        massprob = ODEProblem(
            ODEFunction((u, p, t) -> p[1] .* u; mass_matrix = reshape([2.0], 1, 1)),
            [1.0], (0.0, 1.0), [-2.0]; abstol = 1.0e-10, reltol = 1.0e-10
        )
        layer = OEDLayer(
            massprob, FBDF(); params = [1],
            measurements = (DiscreteMeasurement(:w, [1.0], (u, p, t) -> u[1]),), numeric = true
        )
        ps, st = LuxCore.setup(Xoshiro(1), layer)
        @test only(first(fisher_information(layer, nothing, ps, st))) ≈ 0.25exp(-2) rtol = 1.0e-5
    end

    @testset "Input errors" begin
        problem = ODEProblem((u, p, t) -> p[1] .* u, [1.0], (0.0, 1.0), [-2.0])
        @test_throws ArgumentError OEDLayer(problem, Tsit5(); numeric = true)
        # unsupported problem types surface the numeric-path guard
        @test_throws ArgumentError OEDLayer(
            SDEProblem((u, p, t) -> p[1] .* u, (u, p, t) -> 0.1 * u[1], [1.0], (0.0, 1.0), [-2.0]),
            Tsit5(); params = [1],
            measurements = (DiscreteMeasurement(:w, [1.0], (u, p, t) -> u[1]),), numeric = true
        )
    end
end

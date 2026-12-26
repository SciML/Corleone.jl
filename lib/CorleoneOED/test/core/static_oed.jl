using CorleoneOED, LuxCore, StableRNGs, LinearAlgebra, ForwardDiff, Zygote
using ComponentArrays, Optimization, OptimizationMOI, Ipopt
using Test

# Michaelis–Menten: y = Vmax s / (Km + s), design input s, estimated (Vmax, Km).
michaelis_menten(x, p) = p[1] * x[1] / (p[2] + x[1])
mm_problem() = StaticProblem(
    michaelis_menten, [1.0], [2.0, 1.5]; xnames = [:s], pnames = [:Vmax, :Km], bounds = Dict(:s => (0.0, 10.0)),
)
mm_information(s, w = ones(length(s))) = sum(zip(s, w)) do (si, wi)
    J = [si / (1.5 + si), -2.0 * si / (1.5 + si)^2]
    wi * (J * J')
end

@testset "StaticProblem and layer construction" begin
    problem = mm_problem()
    @test problem isa CorleoneOED.SciMLBase.AbstractSciMLProblem
    cache = ControlSymbolCache(problem)
    @test Corleone.get_bounds(cache, :s) == (0.0, 10.0)
    @test CorleoneOED.SymbolicIndexingInterface.parameter_index(problem, :Km) == 2
    layer = StaticOEDLayer(problem, 5; params = [:Km])
    @test layer.params == [2]
    @test_throws ArgumentError StaticOEDLayer(problem, 5; params = [3])
    @test_throws ArgumentError StaticOEDLayer(problem, 0)
    # One scalar output cannot identify two parameters, however it is designed;
    # two outputs per experiment (or two experiments) can.
    @test_throws ArgumentError StaticOEDLayer(problem, 1)
    @test StaticOEDLayer(problem, 2) isa StaticOEDLayer
    two_outputs = StaticProblem((x, p) -> [p[1] * x[1], p[2] * x[1]], [1.0], [1.0, 2.0])
    @test StaticOEDLayer(two_outputs, 1) isa StaticOEDLayer
    @test StaticOEDLayer(problem, 1; params = [:Km]) isa StaticOEDLayer
    @test_throws ArgumentError StaticProblem(michaelis_menten, [1.0], [2.0, 1.5]; xnames = [:p₁])  # clashing names
    ps, st = LuxCore.setup(StableRNG(1), layer)
    @test size(ps.design) == (1, 5) && all(0 .<= ps.design .<= 10)
    @test length(unique(ps.design)) == 5            # distinct starting points
    @test LuxCore.parameterlength(layer) == 5 + 5
    lb, ub = Corleone.get_bounds(layer, ps, st)
    @test all(iszero, lb.weights) && all(isone, ub.weights) && all(==(10.0), ub.design)
    @test all(==(3.0), Corleone.get_upper_bound(StaticOEDLayer(problem, 5; max_replicates = 3), ps, st).weights)
end

@testset "information, types and inference" begin
    layer = StaticOEDLayer(mm_problem(), 6)
    ps, st = LuxCore.setup(StableRNG(1), layer)
    trajectory, _ = layer(nothing, ps, st)
    s = vec(ps.design)

    @testset "analytic information" begin
        @test fisher_information(layer, trajectory) ≈ mm_information(s) rtol = 1.0e-12
        F, next_st = fisher_information(layer, nothing, ps, st)
        @test F ≈ mm_information(s)
        # The prior enters once, and add_initial = false excludes it.
        prior = [1.0 0.2; 0.2 3.0]
        primed = merge(st, (; F_init = prior))
        @test first(fisher_information(layer, nothing, ps, primed)) ≈ mm_information(s) + prior
        @test first(fisher_information(layer, nothing, ps, primed; add_initial = false)) ≈ mm_information(s)
        # A subset of estimated parameters selects the matching block.
        km_layer = StaticOEDLayer(mm_problem(), 6; params = [:Km])
        km_ps, km_st = LuxCore.setup(StableRNG(1), km_layer)
        @test only(first(fisher_information(km_layer, nothing, km_ps, km_st))) ≈ mm_information(s)[2, 2]
        # Weights are linear in the information; budgets sum the weights.
        weighted = merge(ps, (; weights = fill(0.5, 6)))
        @test first(fisher_information(layer, nothing, weighted, st)) ≈ 0.5 * mm_information(s)
        @test sampling_sums(layer, nothing, weighted, st) ≈ [3.0]
        @test sampling_sums(layer, trajectory) ≈ [6.0]
    end

    @testset "vector outputs and array inputs" begin
        model(x, p) = [p[1] * exp(-p[2] * sum(abs2, x)), p[3] * sum(x)]
        problem = StaticProblem(model, zeros(3), [1.0, 0.5, 2.0]; bounds = Dict(:x₁ => (0.0, 1.0), :x₂ => (0.0, 1.0), :x₃ => (0.0, 1.0)))
        array_layer = StaticOEDLayer(problem, 4)
        array_ps, array_st = LuxCore.setup(StableRNG(2), array_layer)
        @test size(array_ps.design) == (3, 4)
        F = first(fisher_information(array_layer, nothing, array_ps, array_st))
        reference = sum(1:4) do i
            x = array_ps.design[:, i]
            J = ForwardDiff.jacobian(p -> model(x, p), [1.0, 0.5, 2.0])
            J' * J
        end
        @test F ≈ reference
    end

    @testset "inference and type stability" begin
        # Primal evaluation, information, budgets, and every criterion are inferred.
        @test_nowarn @inferred layer(nothing, ps, st)
        @test_nowarn @inferred fisher_information(layer, trajectory)
        @test_nowarn @inferred fisher_information(layer, nothing, ps, st)
        @test_nowarn @inferred sampling_sums(layer, trajectory)
        @test_nowarn @inferred sampling_sums(layer, nothing, ps, st)
        F = fisher_information(layer, trajectory)
        for criterion in (ACriterion(), DCriterion(), ECriterion(), FisherACriterion(), FisherDCriterion(), FisherECriterion())
            @test_nowarn @inferred criterion(layer, nothing, ps, st)
            @test_nowarn @inferred criterion(F)
        end
        @test eltype(F) === Float64
        # Duals (forward-mode design gradients) propagate with a concrete type.
        q, unpack = pack(default_vectorizer(), ps)
        loss(q) = DCriterion()(first(fisher_information(layer, nothing, unpack(q), st)))
        tag = ForwardDiff.Tag(loss, Float64)
        dual_q = [ForwardDiff.Dual{typeof(tag)}(value, one(value)) for value in q]
        @test_nowarn @inferred loss(dual_q)
        @test_nowarn @inferred loss(q)
        # The prepared optimization callbacks are inferred as well.
        problem = CorleoneDynamicOptProblem(layer, DCriterion(); ps, st, M = [2.0])
        @test_nowarn @inferred Corleone.optimization_objective(problem, ps, st)
        @test_nowarn @inferred Corleone.optimization_constraints(problem, ps, st)
    end
end

@testset "design gradients" begin
    layer = StaticOEDLayer(mm_problem(), 6)
    ps, st = LuxCore.setup(StableRNG(1), layer)
    q, unpack = pack(default_vectorizer(), ps)
    for criterion in (ACriterion(), DCriterion(), FisherDCriterion(), ECriterion())
        loss(q) = criterion(first(fisher_information(layer, nothing, unpack(q), st)))
        forward = ForwardDiff.gradient(loss, q)
        @test all(isfinite, forward)
        @test Zygote.gradient(loss, q)[1] ≈ forward rtol = 1.0e-8
        # Against a central finite difference of the input component.
        h = 1.0e-6
        e = zeros(length(q)); e[2] = h
        @test forward[2] ≈ (loss(q + e) - loss(q - e)) / 2h rtol = 1.0e-5
    end
    # Vector outputs and array inputs through reverse mode.
    model(x, p) = [p[1] * exp(-p[2] * sum(abs2, x)), p[3] * sum(x)]
    array_layer = StaticOEDLayer(
        StaticProblem(model, zeros(3), [1.0, 0.5, 2.0]; bounds = Dict(:x₁ => (0.0, 1.0), :x₂ => (0.0, 1.0), :x₃ => (0.0, 1.0))), 5,
    )
    array_ps, array_st = LuxCore.setup(StableRNG(3), array_layer)
    aq, aunpack = pack(default_vectorizer(), array_ps)
    aloss(q) = DCriterion()(first(fisher_information(array_layer, nothing, aunpack(q), array_st)))
    @test Zygote.gradient(aloss, aq)[1] ≈ ForwardDiff.gradient(aloss, aq) rtol = 1.0e-8
end

@testset "D-optimal Michaelis–Menten design" begin
    layer = StaticOEDLayer(mm_problem(), 6)
    ps, st = LuxCore.setup(StableRNG(1), layer)
    problem = OptimizationProblem(layer, FisherDCriterion(); M = [2.0], ps, st)
    @test length(problem.lcons) == 1 && problem.lb[end] == 0.0 && problem.ub[end] == 1.0
    solution = solve(
        problem, Ipopt.Optimizer(); tol = 1.0e-9, hessian_approximation = "limited-memory",
        max_iter = 500, print_level = 0,
    )
    optimum = ComponentArray(solution.u, getaxes(ComponentArray(ps)))
    # Known D-optimal two-point design: s = s_max and s = Km s_max / (2 Km + s_max).
    support = findall(>(0.1), optimum.weights)
    @test sort(round.(vec(optimum.design)[support]; digits = 3)) ≈ [1.5 * 10 / (2 * 1.5 + 10), 10.0] atol = 1.0e-2
    @test sum(optimum.weights) ≈ 2.0 atol = 1.0e-6
    @test det(first(fisher_information(layer, nothing, optimum, st))) ≈
        det(mm_information([1.5 * 10 / (2 * 1.5 + 10), 10.0])) rtol = 1.0e-6
    # Integer weights give an exact design.
    integer_problem = OptimizationProblem(layer, FisherDCriterion(); M = [2.0], ps, st, integer_weights = true)
    @test count(integer_problem.int) == 6
end

@testset "Starting designs without a two-sided box" begin
    # Candidates must not coincide: identical points give a singular information matrix.
    function check(problem; ncand = 6)
        layer = StaticOEDLayer(problem, ncand)
        ps, st = LuxCore.setup(StableRNG(1), layer)
        F = first(fisher_information(layer, nothing, ps, st))
        @test length(unique(ps.design)) == ncand
        @test rank(F) == 2
        @test isfinite(ACriterion()(F)) && isfinite(DCriterion()(F))
        return ps, layer, st
    end
    # No bounds at all (the `StaticProblem` default).
    problem = StaticProblem(michaelis_menten, [1.0], [2.0, 1.5]; xnames = [:s], pnames = [:Vmax, :Km])
    _, layer, st = check(problem)
    # The optimization problem prepares with the default criterion at the starting design.
    ps0, _ = LuxCore.setup(StableRNG(1), layer)
    @test CorleoneDynamicOptProblem(layer, ACriterion(); ps = ps0, st, M = [3.0]) isa CorleoneDynamicOptProblem
    # One-sided bounds, with the nominal input outside them: the start stays feasible.
    lower_only = StaticProblem(michaelis_menten, [1.0], [2.0, 1.5]; xnames = [:s], pnames = [:Vmax, :Km], bounds = Dict(:s => (2.0, Inf)))
    ps, _ = check(lower_only)
    @test all(≥(2.0), ps.design)
    upper_only = StaticProblem(michaelis_menten, [1.0], [2.0, 1.5]; xnames = [:s], pnames = [:Vmax, :Km], bounds = Dict(:s => (-Inf, 0.5)))
    ps, _ = check(upper_only)
    @test all(≤(0.5), ps.design)
    # A box keeps the uniform draw inside it.
    ps, _ = check(mm_problem())
    @test all(0 .<= ps.design .<= 10)
end

@testset "StaticProblem interface" begin
    problem = mm_problem()
    # The nominal input is the state: symbolic indexing and `state_values` work.
    @test problem[:s] == 1.0
    @test CorleoneOED.SymbolicIndexingInterface.getsym(problem, :s)(problem) == 1.0
    @test CorleoneOED.SymbolicIndexingInterface.state_values(problem) == [1.0]
    # `remake` moves the nominal parameters and keeps names and bounds.
    moved = CorleoneOED.SciMLBase.remake(problem; p = [2.5, 1.0])
    @test moved isa StaticProblem && moved.p == [2.5, 1.0] && moved.x0 == problem.x0
    @test moved[:s] == 1.0
    @test CorleoneOED.SymbolicIndexingInterface.getp(moved, :Km)(moved) == 1.0
    @test Corleone.get_bounds(ControlSymbolCache(moved), :s) == (0.0, 10.0)
    @test CorleoneOED.SciMLBase.remake(problem; x0 = [3.0]).x0 == [3.0]
    @test_throws ArgumentError CorleoneOED.SciMLBase.remake(problem; p = [1.0])
    # The remade problem drives a layer with the new nominal parameters.
    layer = StaticOEDLayer(moved, 6)
    ps, st = LuxCore.setup(StableRNG(1), layer)
    s = vec(ps.design)
    J(si) = [si / (1.0 + si), -2.5 * si / (1.0 + si)^2]
    @test first(fisher_information(layer, nothing, ps, st)) ≈ sum(si -> J(si) * J(si)', s) rtol = 1.0e-10
end

@testset "In-place user constraints on a static design" begin
    layer = StaticOEDLayer(mm_problem(), 6)
    ps, st = LuxCore.setup(StableRNG(1), layer)
    budget! = (res, traj) -> (res[1] = sum(traj.weights); res)
    problem = CorleoneDynamicOptProblem(layer, DCriterion(), budget!; ps, st, lcons = [0.0], ucons = [3.0])
    @test Corleone.optimization_constraints(problem, ps, st) ≈ [6.0]
    # The same constraint out of place gives the same values.
    oop = CorleoneDynamicOptProblem(layer, DCriterion(), traj -> [sum(traj.weights)]; ps, st, lcons = [0.0], ucons = [3.0])
    @test Corleone.optimization_constraints(oop, ps, st) ≈ [6.0]
    # AD values pass through the buffer.
    q, unpack = pack(Val(:ComponentArrays), ps)
    g = ForwardDiff.gradient(q -> only(Corleone.optimization_constraints(problem, unpack(q), st)), q)
    @test g ≈ [zeros(length(ps.design)); ones(6)]
end

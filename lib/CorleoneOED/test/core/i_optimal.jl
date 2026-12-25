using ComponentArrays
using CorleoneOED
using ForwardDiff
using Ipopt
using LinearAlgebra
using LuxCore
using Optimization
using OptimizationMOI
using OrdinaryDiffEqTsit5
using StableRNGs
using Test
using Zygote

@testset "Matrix ICriterion properties and validation" begin
    F = [2.5 0.4; 0.4 3.0]
    cov_θ = inv(F)

    # M = I reduces identically to ACriterion.
    @test ICriterion(Matrix{Float64}(I, 2, 2))(F) ≈ ACriterion()(F) rtol = 1.0e-12
    @test ICriterion(Diagonal(ones(2)))(F) ≈ ACriterion()(F) rtol = 1.0e-12

    # Single prediction sensitivity g gives g' * Cov(θ) * g.
    g = [1.5, -0.7]
    @test ICriterion(g * g')(F) ≈ dot(g, cov_θ * g) rtol = 1.0e-12

    # Weighted sum of prediction variances equals tr(M * inv(F)).
    J_list = [[1.0 -0.5; 0.2 0.8], [0.3 1.2]]
    weights = [0.25, 2.0]
    direct_var = sum(zip(weights, J_list)) do (w, J)
        w * sum(row -> dot(row, cov_θ * row), eachrow(J))
    end
    M = sum(w * (J' * J) for (w, J) in zip(weights, J_list))
    crit = ICriterion(M)
    @test crit(F) ≈ direct_var rtol = 1.0e-12
    @test ICriterion(3.5 * M)(F) ≈ 3.5 * crit(F) rtol = 1.0e-12

    # Generic element types are preserved.
    F32 = Float32.(F)
    M32 = Float32.(M)
    @test ICriterion(M32)(F32) isa Float32
    @test ICriterion(M32)(F32) ≈ Float32(direct_var) rtol = 1.0e-5
    @test ICriterion(BigFloat.(M))(BigFloat.(F)) isa BigFloat

    # Type inference.
    @test_nowarn @inferred ICriterion(M)
    @test_nowarn @inferred crit(F)
    @test_nowarn @inferred crit(Symmetric(F))

    # Validation errors.
    @test_throws ArgumentError ICriterion(zeros(2, 3))
    @test_throws DimensionMismatch crit(Matrix{Float64}(I, 3, 3))
    @test_throws SingularException crit(zeros(2, 2))
end

@testset "Dynamic target ODE experiments" begin
    # Linear 2-parameter ODE: u' = -(p[1] + p[2] * u_ctrl) * u, analytic solution:
    # u(t) = u0 * exp(-(p[1] + p[2] * u_ctrl) * t)
    # Sensitivities: du/dp1 = -t * u, du/dp2 = -u_ctrl * t * u
    function controlled_decay(u, p, t)
        return [-(p[1] + p[2] * p[3]) * u[1]]
    end

    p_nom = [0.5, 0.8, 1.0]
    u0_design = [1.0]
    tspan_design = (0.0, 2.0)
    design_prob = ODEProblem(
        controlled_decay, u0_design, tspan_design, p_nom;
        abstol = 1.0e-11, reltol = 1.0e-11,
    )
    # Piecewise-constant control with one interior switch makes (p[1], p[2]) identifiable.
    design = OEDLayer(
        design_prob, Tsit5(),
        Tunable(3; default = 1.0, lowerbound = 0.0, upperbound = 2.0) => [1.0];
        params = [1, 2],
        measurements = (DiscreteMeasurement(:meas, [0.5, 1.0, 1.5, 2.0], (u, p, t) -> u[1]),),
    )
    d_ps, d_st = LuxCore.setup(StableRNG(1), design)
    d_ps.parameter.parameters.p₃.parameter.ps .= [0.2, 1.8]
    F_d, _ = fisher_information(design, nothing, d_ps, d_st)
    cov_d = inv(F_d)

    # Separate target experiment with different initial condition, control, and time span.
    u0_target = [2.0]
    u_target = 1.75
    t_target = [0.5, 1.5, 3.0]
    w_target = [0.2, 0.5, 1.3]
    target_prob = ODEProblem(
        controlled_decay, u0_target, (0.0, 3.0), [p_nom[1], p_nom[2], u_target];
        abstol = 1.0e-11, reltol = 1.0e-11,
    )
    target = OEDLayer(
        target_prob, Tsit5();
        params = [1, 2],
        measurements = (
            DiscreteMeasurement(:t_pts, t_target, (u, p, t) -> u[1]),
            ContinuousMeasurement(:t_int, Float64[], (u, p, t) -> u[1]),
        ),
    )
    t_ps, t_st = LuxCore.setup(StableRNG(2), target)
    t_ps.parameter.parameters.t_pts.parameter.ps .= w_target
    t_ps.parameter.parameters.t_int.parameter.ps .= 0.4
    # Target prior must be excluded from the prediction information matrix.
    t_st_prior = merge(t_st, (; F_init = [100.0 0.0; 0.0 100.0]))

    crit = ICriterion(target, t_ps, t_st_prior)
    t_traj, _ = target(nothing, t_ps, t_st_prior)
    crit_traj = ICriterion(target, t_traj)

    # Independent analytic prediction variance calculation.
    rate = p_nom[1] + p_nom[2] * u_target
    pred_grad(t) = [-t * u0_target[1] * exp(-rate * t), -u_target * t * u0_target[1] * exp(-rate * t)]
    discrete_var = sum(zip(w_target, t_target)) do (w, t)
        g = pred_grad(t)
        w * dot(g, cov_d * g)
    end
    # Integral of t^2 * exp(-2*rate*t) from 0 to T
    T = 3.0
    a = 2 * rate
    int_t2_exp = (2 - exp(-a * T) * (a^2 * T^2 + 2 * a * T + 2)) / a^3
    cont_var = 0.4 * u0_target[1]^2 * int_t2_exp * dot([1.0, u_target], cov_d * [1.0, u_target])
    expected_var = discrete_var + cont_var

    val, next_st = crit(design, nothing, d_ps, d_st)
    @test val ≈ expected_var rtol = 1.0e-7
    @test crit_traj(F_d) ≈ expected_var rtol = 1.0e-7
    @test next_st isa NamedTuple
    @test_nowarn @inferred crit(design, nothing, d_ps, d_st)

    # Mutating target parameters after constructing ICriterion does not alter crit.M.
    t_ps.parameter.parameters.t_pts.parameter.ps .= 0.0
    t_ps.parameter.parameters.t_int.parameter.ps .= 0.0
    @test crit(F_d) ≈ expected_var rtol = 1.0e-7

    # Multi-experiment target layer aggregates prediction matrices and excludes prior.
    target_prob2 = ODEProblem(
        controlled_decay, [0.5], (0.0, 2.0), [p_nom[1], p_nom[2], 0.25];
        abstol = 1.0e-11, reltol = 1.0e-11,
    )
    target2 = OEDLayer(
        target_prob2, Tsit5();
        params = [1, 2],
        measurements = (DiscreteMeasurement(:t_pts2, [1.0, 2.0], (u, p, t) -> u[1]),),
    )
    multi_target = MultiExperimentLayer((target, target2))
    mt_ps, mt_st = LuxCore.setup(StableRNG(3), multi_target)
    mt_ps.experiments.experiment_1.parameter.parameters.t_pts.parameter.ps .= w_target
    mt_ps.experiments.experiment_1.parameter.parameters.t_int.parameter.ps .= 0.4
    mt_st_prior = merge(mt_st, (; F_init = [50.0 0.0; 0.0 50.0]))
    multi_crit = ICriterion(multi_target, mt_ps, mt_st_prior)

    rate2 = p_nom[1] + p_nom[2] * 0.25
    target2_var = sum([1.0, 2.0]) do t
        g = [-t * 0.5 * exp(-rate2 * t), -0.25 * t * 0.5 * exp(-rate2 * t)]
        dot(g, cov_d * g)
    end
    @test multi_crit(F_d) ≈ expected_var + target2_var rtol = 1.0e-7

    # Optimization bridge: I-optimal design minimizes target prediction variance
    # and strictly beats A-optimal design on the target experiment.
    opt_i = OptimizationProblem(design, crit; ps = d_ps, st = d_st, M = [2.0])
    sol_i = solve(
        opt_i, Ipopt.Optimizer();
        tol = 1.0e-9, hessian_approximation = "limited-memory",
        max_iter = 300, print_level = 0,
    )
    @test SciMLBase.successful_retcode(sol_i)
    ps_i = ComponentArray(sol_i.u, getaxes(ComponentArray(d_ps)))
    var_i, _ = crit(design, nothing, ps_i, d_st)

    opt_a = OptimizationProblem(design, ACriterion(); ps = d_ps, st = d_st, M = [2.0])
    sol_a = solve(
        opt_a, Ipopt.Optimizer();
        tol = 1.0e-9, hessian_approximation = "limited-memory",
        max_iter = 300, print_level = 0,
    )
    @test SciMLBase.successful_retcode(sol_a)
    ps_a = ComponentArray(sol_a.u, getaxes(ComponentArray(d_ps)))
    var_a, _ = crit(design, nothing, ps_a, d_st)

    @test var_i < var_a
    # ForwardDiff gradient through the optimization callback matches finite differences.
    q, unpack = pack(default_vectorizer(), d_ps)
    loss(q) = crit(first(fisher_information(design, nothing, unpack(q), d_st)))
    grad = ForwardDiff.gradient(loss, q)
    @test all(isfinite, grad)
    h = 1.0e-6
    for i in eachindex(q)
        e = zeros(length(q))
        e[i] = h
        @test grad[i] ≈ (loss(q + e) - loss(q - e)) / 2h rtol = 1.0e-5
    end
end

@testset "Static target and AD compatibility" begin
    michaelis_menten(x, p) = p[1] * x[1] / (p[2] + x[1])
    prob = StaticProblem(
        michaelis_menten, [1.0], [2.0, 1.5];
        xnames = [:s], pnames = [:Vmax, :Km], bounds = Dict(:s => (0.0, 10.0)),
    )
    design = StaticOEDLayer(prob, 6)
    d_ps, d_st = LuxCore.setup(StableRNG(1), design)
    target = StaticOEDLayer(prob, 4)
    t_ps, t_st = LuxCore.setup(StableRNG(2), target)
    t_ps.design .= [0.5 2.0 5.0 9.0]
    t_ps.weights .= [0.1, 0.2, 0.3, 0.4]
    crit = ICriterion(target, t_ps, t_st)

    F_d, _ = fisher_information(design, nothing, d_ps, d_st)
    expected = sum(zip(vec(t_ps.weights), vec(t_ps.design))) do (w, s)
        g = [s / (1.5 + s), -2.0 * s / (1.5 + s)^2]
        w * dot(g, inv(F_d) * g)
    end
    @test crit(F_d) ≈ expected rtol = 1.0e-12
    @test_nowarn @inferred crit(design, nothing, d_ps, d_st)

    q, unpack = pack(default_vectorizer(), d_ps)
    loss(q) = crit(first(fisher_information(design, nothing, unpack(q), d_st)))
    fd_grad = ForwardDiff.gradient(loss, q)
    zy_grad = Zygote.gradient(loss, q)[1]
    @test all(isfinite, fd_grad)
    @test zy_grad ≈ fd_grad rtol = 1.0e-8
end

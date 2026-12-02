using Corleone, LuxCore, OrdinaryDiffEqTsit5, Random, Test, ComponentArrays

@testset "Constraint layout indexes the packed residuals" begin
    ode = ODEProblem((u, p, t) -> [p[1], 2.0], [1.0, 0.0], (0.0, 3.0), [2.0])
    layer = ShootingLayer(ode, Tsit5(),
        Tunable(1; kind = Val(:variable)) => [0.0, 0.5, 1.0, 2.0, 3.0],
        Tunable(2; kind = Val(:variable)) => [1.0, 2.0],
        Tunable(1; kind = Val(:parameter)) => nothing)
    ps, st = LuxCore.setup(MersenneTwister(1), layer)
    ps, st = add_parameter_segments!(layer, ps, st)
    ps.parameter.parameters.p₁.parameter.ps .= [2.0, 5.0, 9.0]
    ev = EvaluationLayer(layer, :gain, :gain, traj -> last(traj.u); gain = 3.0)
    eps, est = LuxCore.setup(MersenneTwister(1), ev)
    eps, est = merge(eps, (; shooting = ps)), merge(est, (; shooting = st))
    prob = CorleoneDynamicOptProblem(ev; ps = eps, st = est,
        lcons = (0.0, [-Inf, -Inf]), ucons = (Inf, [Inf, Inf]))
    layout, state = Corleone.get_constraint_layout(prob)
    @test state === est
    @test layout == (; user = 1:3, state = (;
        interval_1 = (; u0 = 4:3, interior = 4:4),
        interval_2 = (; u0 = 5:6, interior = 7:6),
        interval_3 = (; u0 = 7:8, interior = 9:8)), parameter = 9:10)
    @test first(Corleone.get_constraint_layout(prob.layer, eps, est)) == layout
    @test first(Corleone.get_constraint_layout(ev, eps, est; nuser = 3)) == layout
    @test first(Corleone.get_constraint_layout(layer, ps, st; nuser = 3)) == layout
    traj, _ = layer(nothing, ps, st)
    rows = optimization_constraints(prob)
    @test rows[layout.user] ≈ vcat(3.0, last(traj.u))
    @test rows[layout.state.interval_1.interior] ≈ traj.residuals[2]
    @test rows[layout.state.interval_2.u0] ≈ traj.residuals[3]
    @test rows[layout.state.interval_3.u0] ≈ traj.residuals[4]
    @test rows[layout.parameter] ≈ [3.0, 4.0]

    plain = ShootingLayer(ode, Tsit5())
    params, state = LuxCore.setup(MersenneTwister(1), plain)
    empty_layout, _ = Corleone.get_constraint_layout(plain, params, state)
    @test empty_layout == (; user = 1:0, state = (; interval_1 = (; u0 = 1:0, interior = 1:0)), parameter = 1:0)
end

@testset "Shooting layout follows matching-row order" begin
    ode = ODEProblem((u, p, t) -> zero(u), ones(4), (0.0, 3.0), [2.0, 1.0])
    layer = ShootingLayer(ode, Tsit5(),
        Tunable([1, 4]; kind = Val(:variable)) => [1.0, 2.0],
        Constant(3; kind = Val(:variable)) => [1.0, 2.0],
        Tunable(2; kind = Val(:variable)) => [0.0, 0.5, 1.0, 2.0],
        Tunable(1; kind = Val(:parameter)) => [0.75, 1.0, 2.0],
        Constant(2; kind = Val(:parameter)) => [0.75, 1.0, 2.0])
    ps, st = LuxCore.setup(MersenneTwister(1), layer)
    packed = ComponentArray(ps)
    layout, _ = Corleone.get_shooting_layout(layer, ps, st)

    # States 1, 3 and 4 share one lookup group. State 3 is fixed, and state 2
    # must come before state 4 in matching order even though it is packed later.
    @test layer.initialcondition.indices == ([1, 3, 4], [2])
    @test layout == (;
        interval_1 = (; u0 = [5], p = [9, 6, 10]),
        interval_2 = (; u0 = [1, 7, 3], p = [11]),
        interval_3 = (; u0 = [2, 8, 4], p = [12]),
    )
    columns = reduce(vcat, (vcat(interval.u0, interval.p) for interval in values(layout)))
    @test sort(columns) == eachindex(packed)

    # Perturb one assigned state at a time and inspect the associated matching
    # rows. Their response must be the identity in the reported column order.
    constraints, _ = Corleone.get_constraint_layout(layer, ps, st)
    trajectory, _ = layer(nothing, packed, st)
    baseline = shooting_constraints(trajectory)
    for interval in (:interval_2, :interval_3)
        rows = constraints.state[interval].u0
        for (i, column) in enumerate(layout[interval].u0)
            changed = copy(packed)
            changed[column] += 1
            trajectory, _ = layer(nothing, changed, st)
            @test (shooting_constraints(trajectory) - baseline)[rows] ≈ [j == i for j in eachindex(rows)]
        end
    end

    collections, _ = Corleone.get_collection_layout(layer, ps, st)
    @test collections == (;
        initialcondition = (; u₁ = [1, 2], u₄ = [3, 4], u₂ = [5, 6, 7, 8]),
        parameter = (; p₁ = [9, 10, 11, 12]),
    )

    empty_ode = ODEProblem((u, p, t) -> zero(u), ones(1), (0.0, 1.0), Float64[])
    empty_layer = ShootingLayer(empty_ode, Tsit5())
    empty_ps, empty_st = LuxCore.setup(MersenneTwister(1), empty_layer)
    empty_layout, _ = Corleone.get_shooting_layout(empty_layer, empty_ps, empty_st)
    @test empty_layout == (; interval_1 = (; u0 = Int[], p = Int[]))
    @test empty_layout.interval_1.p isa Vector{Int}
end

@testset "Structured ranges preserve packed offsets" begin
    start = Ref(Int32(4))
    groups = (; state = zeros(2), empty = (;), parameter = (; fixed = Float64[], control = zeros(3)))
    layout = Corleone.structured_unitrange(groups, start)
    @test layout == (; state = 4:5, empty = (;), parameter = (; fixed = 6:5, control = 6:8))
    @test layout.parameter.control isa UnitRange{Int32}
    @test start[] == 9
end

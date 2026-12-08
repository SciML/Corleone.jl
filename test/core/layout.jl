using Corleone, LuxCore, OrdinaryDiffEqTsit5, Random, Test, ComponentArrays

@testset "Constraint layout indexes the packed residuals" begin
    ode = ODEProblem((u, p, t) -> [p[1], 2.0], [1.0, 0.0], (0.0, 3.0), [2.0])
    layer = ShootingLayer(
        ode, Tsit5(),
        Tunable(1; kind = Val(:variable)) => [0.0, 0.5, 1.0, 2.0, 3.0],
        Tunable(2; kind = Val(:variable)) => [1.0, 2.0],
        Tunable(1; kind = Val(:parameter)) => nothing
    )
    unsplit_ps, unsplit_st = LuxCore.setup(MersenneTwister(1), layer)
    ps, st = add_parameter_segments!(layer, unsplit_ps, unsplit_st)
    ps.parameter.parameters.p₁.parameter.ps .= [2.0, 5.0, 9.0]
    ev = EvaluationLayer(layer, :gain, :gain, traj -> last(traj.u); gain = 3.0)
    eps, est = LuxCore.setup(MersenneTwister(1), ev)
    eps, est = merge(eps, (; shooting = ps)), merge(est, (; shooting = st))
    @test isnothing(Corleone.get_hessian_pattern(ev))
    prob = CorleoneDynamicOptProblem(
        ev; ps = eps, st = est,
        lcons = (0.0, [-Inf, -Inf]), ucons = (Inf, [Inf, Inf])
    )
    prepared_layer, _, _ = Corleone.get_layout_inputs(prob)
    pattern = Corleone.get_hessian_pattern(prepared_layer)
    @test !isnothing(pattern)
    @test Corleone.get_hessian_pattern(prob) === pattern
    reordered = (; eps.evaluation, eps.shooting)
    variables = Corleone.get_variable_layout(ev, reordered, est)
    @test variables.evaluation == [1]
    @test variables.nvariables == length(ComponentArray(reordered))
    layout, state = Corleone.get_constraint_layout(prob)
    @test state === est
    @test layout == (;
        user = 1:3, state = (;
            interval_1 = (; u0 = 4:3, interior = 4:4),
            interval_2 = (; u0 = 5:6, interior = 7:6),
            interval_3 = (; u0 = 7:8, interior = 9:8),
        ), parameter = 9:10,
    )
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

    original_ps = merge(eps, (; shooting = unsplit_ps))
    original_st = merge(est, (; shooting = unsplit_st))
    original_prob = CorleoneDynamicOptProblem(
        ev; ps = original_ps, st = original_st,
        lcons = (0.0, [-Inf, -Inf]), ucons = (Inf, [Inf, Inf])
    )
    original_layer, _, _ = Corleone.get_layout_inputs(original_prob)
    @test first(get_constraint_layout(original_layer, original_ps, original_st)).user == 1:3

    # Splitting parameters keeps the existing shooting stops and adds matching rows.
    @test unsplit_st.timestops == st.timestops
    @test_throws ArgumentError get_constraint_layout(original_layer, eps, est)
    @test first(get_constraint_layout(original_layer, eps, est; nuser = 3)) == layout

    # A new control switch changes the stops without adding matching rows.
    adapted_ps, adapted_st = adapt_timegrid!(layer, unsplit_ps, unsplit_st, 1 => [0.75])
    @test get_number_of_shooting_constraints(layer, adapted_ps, adapted_st) ==
        get_number_of_shooting_constraints(layer, unsplit_ps, unsplit_st)
    @test_throws ArgumentError get_constraint_layout(
        original_layer, merge(eps, (; shooting = adapted_ps)), merge(est, (; shooting = adapted_st))
    )

    plain = ShootingLayer(ode, Tsit5())
    params, state = LuxCore.setup(MersenneTwister(1), plain)
    empty_layout, _ = Corleone.get_constraint_layout(plain, params, state)
    @test empty_layout == (; user = 1:0, state = (; interval_1 = (; u0 = 1:0, interior = 1:0)), parameter = 1:0)
end

@testset "Shooting layout follows matching-row order" begin
    ode = ODEProblem((u, p, t) -> zero(u), ones(4), (0.0, 3.0), [2.0, 1.0])
    layer = ShootingLayer(
        ode, Tsit5(),
        Tunable([1, 4]; kind = Val(:variable)) => [1.0, 2.0],
        Constant(3; kind = Val(:variable)) => [1.0, 2.0],
        Tunable(2; kind = Val(:variable)) => [0.0, 0.5, 1.0, 2.0],
        Tunable(1; kind = Val(:parameter)) => [0.75, 1.0, 2.0],
        Constant(2; kind = Val(:parameter)) => [0.75, 1.0, 2.0]
    )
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
    @test Corleone.get_collection_layout(layer, packed, st) == (collections, st)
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
    @test get_collection_layout(empty_layer, ComponentArray(empty_ps), empty_st) ==
        ((; initialcondition = (;), parameter = (;)), empty_st)
end

@testset "Structured ranges preserve packed offsets" begin
    start = Ref(Int32(4))
    groups = (; state = zeros(2), empty = (;), parameter = (; fixed = Float64[], control = zeros(3)))
    layout = Corleone.structured_unitrange(groups, start)
    @test layout == (; state = 4:5, empty = (;), parameter = (; fixed = 6:5, control = 6:8))
    @test layout.parameter.control isa UnitRange{Int32}
    @test start[] == 9
end

@testset "Multistage layouts merge phases at StageTransition" begin
    ode = ODEProblem((u, p, _) -> [p[1]], [1.0], (0.0, 2.0), [2.0])
    shooting = ShootingLayer(
        ode, Tsit5(),
        Tunable(1; kind = Val(:variable)) => [1.0],
        Tunable(1; kind = Val(:parameter)) => [1.0]
    )
    single = ShootingLayer(ode, Tsit5())
    transition = StageTransition((traj, p) -> last(traj.u) .+ only(p); p = [0.5])
    linkage = StageLinkage((xf, θ) -> xf .* θ; u0 = [1.0], θ = [1.0])
    stages = Stages(shooting, transition, shooting, linkage, single)
    prob = CorleoneDynamicOptProblem(
        stages, :u₁,
        (:u₁, 2) => (; t = [2.0], bounds = (0.0, Inf));
        parameter_constraints = (ps -> ps.stage_4.θ) => (; lb = [0.0], ub = [2.0])
    )
    vars, _ = get_shooting_layout(stages, prob.ps, prob.st)
    @test vars == (;
        stage_1 = (;
            interval_1 = (; u0 = Int[], p = [2]),
            interval_2 = (; u0 = [1], p = [3, 4, 6]),
            interval_3 = (; u0 = [5], p = [7, 9]),
        ),
        stage_2 = (; interval_1 = (; u0 = [8], p = [10])),
    )
    @test first(get_shooting_layout(stages, ComponentArray(prob.ps), prob.st)) == vars
    collections = (;
        stage_1 = (; initialcondition = (; u₁ = [1]), parameter = (; p₁ = [2, 3])),
        stage_2 = (; initialcondition = (;), parameter = (; p = [4])),
        stage_3 = (; initialcondition = (; u₁ = [5]), parameter = (; p₁ = [6, 7])),
        stage_4 = (; initialcondition = (;), parameter = (; θ = [9])),
        stage_5 = (; initialcondition = (; u₁ = [8]), parameter = (; p₁ = [10])),
    )
    @test get_collection_layout(stages, prob.ps, prob.st) == (collections, prob.st)
    @test get_collection_layout(stages, ComponentArray(prob.ps), prob.st) == (collections, prob.st)
    rows, _ = get_constraint_layout(prob)
    @test keys(rows.state) == keys(vars)
    @test keys(rows.state.stage_1) == keys(vars.stage_1)
    @test rows.state.stage_1.interval_2.u0 == 2:2
    @test rows.state.stage_1.interval_3.u0 == 3:3
    @test rows.linkage == (; stage_1 = 4:3, stage_2 = 4:4)
    @test rows.user == 1:1
    @test rows.parameter == 5:5
    @test first(get_constraint_layout(stages, prob.ps, prob.st; nuser = 1, nparameter = 1)) == rows
    residuals = optimization_constraints(prob)
    trajs, links = Corleone._multistage_forward(stages, prob.ps, prob.st)
    @test residuals[rows.state.stage_1.interval_2.u0] ≈ shooting_constraints(trajs[1])
    @test residuals[rows.state.stage_1.interval_3.u0] ≈ shooting_constraints(trajs[2])
    @test residuals[rows.linkage.stage_2] ≈ only(links)
end

@testset "Merged interval retains interior resets and parameter matches" begin
    ode = ODEProblem((u, p, _) -> [p[1], 0.0], [1.0, 1.0], (0.0, 2.0), [2.0])
    shooting = ShootingLayer(
        ode, Tsit5(),
        Tunable(1; kind = Val(:variable)) => [0.5, 1.0, 1.5],
        Tunable(2; kind = Val(:variable)) => [1.0]
    )
    stages = Stages(shooting, StageTransition((traj, _) -> last(traj.u)), shooting)
    ps, st = LuxCore.setup(MersenneTwister(1), stages)
    phase_ps, phase_st = add_parameter_segments!(shooting, ps.stage_1, st.stage_1)
    ps = merge(ps, (; stage_1 = phase_ps))
    st = merge(st, (; stage_1 = phase_st))
    layout, _ = get_constraint_layout(stages, ps, st)
    @test layout.state.stage_1.interval_2.interior == [4, 6]
    @test layout.parameter_matches.stage_1 == [5]
    @test layout.state.stage_1.interval_3.u0 == 7:8
end


@testset "Linkage states extend the following shooting collections" begin
    first_ode = ODEProblem((u, p, _) -> copy(p), [1.0], (0.0, 2.0), [2.0])
    first_phase = ShootingLayer(first_ode, Tsit5())
    second_ode = ODEProblem((u, p, _) -> fill(p[1], 3), ones(3), (0.0, 2.0), [2.0])
    second_phase = ShootingLayer(
        second_ode, Tsit5(),
        Tunable([1, 3]; kind = Val(:variable)) => [1.0],
        Constant(2; kind = Val(:variable)) => [1.0]
    )
    jump(x, θ) = [only(x), only(θ), 1.0]
    linkage = StageLinkage(jump; u0 = [1.0, 2.0, 3.0], θ = [2.0])
    stages = Stages(first_phase, linkage, second_phase)
    ps, st = LuxCore.setup(MersenneTwister(1), stages)
    collections, _ = get_collection_layout(stages, ps, st)
    @test collections == (;
        stage_1 = (; initialcondition = (;), parameter = (; p₁ = [1])),
        stage_2 = (; initialcondition = (;), parameter = (; θ = [5])),
        stage_3 = (; initialcondition = (; u₁ = [2, 6], u₂ = [3], u₃ = [4, 7]), parameter = (; p₁ = [8])),
    )
    @test get_collection_layout(stages, ComponentArray(ps), st) == (collections, st)

    reordered = (; ps.stage_3, stage_2 = (; ps.stage_2.θ, ps.stage_2.u0), ps.stage_1)
    reordered_collections, _ = get_collection_layout(stages, reordered, st)
    @test reordered_collections == (;
        stage_1 = (; initialcondition = (;), parameter = (; p₁ = [8])),
        stage_2 = (; initialcondition = (;), parameter = (; θ = [4])),
        stage_3 = (; initialcondition = (; u₁ = [5, 1], u₂ = [6], u₃ = [7, 2]), parameter = (; p₁ = [3])),
    )

    invalid = Stages(first_phase, StageLinkage(ones(2)), second_phase)
    invalid_ps, invalid_st = LuxCore.setup(MersenneTwister(1), invalid)
    @test_throws DimensionMismatch get_collection_layout(invalid, invalid_ps, invalid_st)
end

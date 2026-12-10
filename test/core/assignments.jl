using Test, Corleone, LuxCore, OrdinaryDiffEqTsit5, StableRNGs, ForwardDiff, ComponentArrays
using SymbolicIndexingInterface: SymbolCache, parameter_values_at_time

# dA/dt = feed - k A, where a0 sets A(0), offset follows scale, the feed starts at
# t = 1, and A jumps by a0 at t = 1.5.
cache = ControlSymbolCache(SymbolCache([:A], [:k, :feed, :a0, :scale, :offset], :t))
ode = ODEProblem(ODEFunction((u, p, t) -> [p[2] - p[1] * u[1]]; sys = cache), [10.0], (0.0, 2.0), [0.5, 0.0, 4.0, 3.0, 0.0])
schedule = (
    0.0 => (:A => :a0, :offset => :(2 * scale)),
    1.0 => (:feed => :(a0 / 2),),
    1.5 => (:A => :(A + a0),),
)
# The closed-form state for k = 0.5 and a given a0.
function state(t, a0 = 4.0)
    t < 1 && return a0 * exp(-t / 2)
    steady = a0
    A1 = steady + (a0 * exp(-1 / 2) - steady) * exp(-(t - 1) / 2)
    t < 1.5 && return A1
    jumped = steady + (a0 * exp(-1 / 2) - steady) * exp(-1 / 4) + a0
    return steady + (jumped - steady) * exp(-(t - 1.5) / 2)
end

@testset "Shooting with assignments" begin
    layer = ShootingLayer(ode, Tsit5(), Tunable(:a0; kind = Val(:parameter)) => nothing; assignments = schedule)
    ps, st = LuxCore.setup(StableRNG(1), layer)
    @test st.timestops == [0.0, 1.0, 1.5, 2.0]
    trajectory, _ = layer(nothing, ps, st)
    # Both sides of the state assignment are kept.
    @test trajectory.t == [0.0, 1.0, 1.5, 1.5, 2.0]
    @test first.(trajectory.u) ≈ [state(0.0), state(1.0), state(1.5 - eps()), state(1.5), state(2.0)] rtol = 1.0e-5
    # Assigned parameters are reported with their assigned values.
    @test parameter_values_at_time(trajectory, trajectory, 0.5) ≈ [0.5, 0.0, 4.0, 3.0, 6.0]
    @test parameter_values_at_time(trajectory, trajectory, 1.2) ≈ [0.5, 2.0, 4.0, 3.0, 6.0]
end

@testset "Experiments with assignments" begin
    observations = Experiment(:A => ([0.5, 2.0], [1.0, 1.0], 0.1))
    batch = Experiments(
        ode, Tunable(:a0; kind = Val(:parameter)) => nothing, Constant(:k; kind = Val(:parameter)) => nothing,
        Constant(:feed; kind = Val(:parameter)) => nothing, Constant(:scale; kind = Val(:parameter)) => nothing,
        Constant(:offset; kind = Val(:parameter)) => nothing;
        experiments = (assigned = (; observations, assignments = schedule), plain = (; observations)),
    )
    shooting = ShootingLayer(ode, Tsit5())
    ps, st = LuxCore.setup(StableRNG(1), batch)
    trajectories, _ = shooting(batch, ps, st)
    @test last(trajectories[1].u)[1] ≈ state(2.0) rtol = 1.0e-5
    @test last(trajectories[2].u)[1] ≈ 10exp(-1) rtol = 1.0e-5
    # The final state depends on a0 through the initial value, feed, and jump.
    final(x) = last(first(first(shooting(batch, x, st))).u)[1]
    parameters = ComponentArray(ps)
    @test only(ForwardDiff.gradient(final, parameters)) ≈ ForwardDiff.derivative(a0 -> state(2.0, a0), 4.0) rtol = 1.0e-4
end

@testset "Invalid assignments" begin
    build(schedule) = ShootingLayer(ode, Tsit5(); assignments = schedule)
    @test_throws ArgumentError build((0.0 => (:B => 1.0),))
    @test_throws ArgumentError build((0.0 => (:A => :(b + 1)),))
    # Parameter assignments hold over periods and cannot read states.
    @test_throws ArgumentError build((0.0 => (:feed => :(A / 2)),))
    @test_throws ArgumentError build((3.0 => (:A => 1.0),))
    @test_throws ArgumentError build((0.0 => (:A => 1.0, :A => 2.0),))
    @test_throws ArgumentError build((0.0 => (:feed => 1.0,), 0.0 => (:feed => 2.0,)))
end

using Corleone, LuxCore, OrdinaryDiffEqTsit5, Random, Test
using SciMLBase, SciMLSensitivity, ForwardDiff, ReverseDiff, Zygote
using DiffEqBase: SensitivityADPassThrough
using SymbolicIndexingInterface: SymbolCache

# dA/dt = feed - k A, where a0 sets A(0), the feed starts at t = 1 with a0 / 2,
# and A jumps by a0 at t = 1.5.
schedules = (
    both = (0.0 => (:A => :a0,), 1.0 => (:feed => :(a0 / 2),), 1.5 => (:A => :(A + a0),)),
    parameters = (1.0 => (:feed => :(a0 / 2),),),
    states = (0.0 => (:A => :a0,), 1.5 => (:A => :(A + a0),)),
    equilibrated = (-Inf => (:feed => :(a0 / 2),), 1.5 => (:A => :(A + a0),)),
)
function assignment_loss(pass_through, schedule)
    cache = ControlSymbolCache(SymbolCache([:A], [:k, :feed, :a0], :t))
    # ReverseDiff passes through the solver, which needs a type-stable in-place function.
    kwargs = pass_through ? (; sensealg = SensitivityADPassThrough()) : (;)
    f = pass_through ? ODEFunction{true, SciMLBase.FullSpecialize}((du, u, p, t) -> (du[1] = p[2] - p[1] * u[1]); sys = cache) :
        ODEFunction((u, p, t) -> [p[2] - p[1] * u[1]]; sys = cache)
    ode = ODEProblem(f, [10.0], (0.0, 2.0), [0.5, 0.0, 4.0]; abstol = 1.0e-10, reltol = 1.0e-10, kwargs...)
    batch = Experiments(
        ode, Tunable(:a0; kind = Val(:parameter)) => nothing, Tunable(:k; kind = Val(:parameter)) => nothing,
        Constant(:feed; kind = Val(:parameter)) => nothing;
        experiments = (assigned = (; observations = Experiment(:A => ([0.5, 2.0], [1.0, 1.0], 0.1)), assignments = schedule),),
    )
    shooting = ShootingLayer(ode, Tsit5())
    ps, st = LuxCore.setup(Xoshiro(1), batch)
    q, reconstruct = pack(default_vectorizer(), ps)
    return q, q -> sum(abs2, last(first(first(shooting(batch, reconstruct(q), st))).u))
end

@testset "Gradients through $name assignments" for (name, schedule) in pairs(schedules)
    # ForwardDiff's error control includes the partials, so its pre-equilibration
    # stops at a slightly different time; results agree to the steady-state tolerance.
    rtol = name === :equilibrated ? 1.0e-5 : 1.0e-6
    q, loss = assignment_loss(false, schedule)
    expected = ForwardDiff.gradient(loss, q)
    @test only(Zygote.gradient(loss, q)) ≈ expected rtol = rtol
    q, loss = assignment_loss(true, schedule)
    @test ReverseDiff.gradient(loss, q) ≈ expected rtol = rtol
end

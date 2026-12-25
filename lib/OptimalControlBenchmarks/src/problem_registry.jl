# Include problem definitions explicitly so static QA tools can analyze them.
include("problems/batch_reactor.jl")
include("problems/bryson_denham.jl")
include("problems/cart_pendulum.jl")
include("problems/catalyst_mixing.jl")
include("problems/cushioned_oscillation.jl")
include("problems/denbigh.jl")
include("problems/dielectrophoretic_particle.jl")
include("problems/double_oscillator.jl")
include("problems/ducted_fan.jl")
include("problems/egerstedt.jl")
include("problems/electric_car.jl")
include("problems/f8.jl")
include("problems/fuller.jl")
include("problems/goddarts_rocket.jl")
include("problems/hang_glider.jl")
include("problems/hanging_chain.jl")
include("problems/jackson.jl")
include("problems/lotka_competitive.jl")
include("problems/lotka_shared.jl")
include("problems/lotka_volterra.jl")
include("problems/lqr.jl")
include("problems/moon_landing.jl")
include("problems/mountain_car.jl")
include("problems/ocean.jl")
include("problems/particle_steering.jl")
include("problems/quadrotor.jl")
include("problems/rao_mease.jl")
include("problems/robbins.jl")
include("problems/three_tank.jl")
include("problems/tubular_reactor.jl")
include("problems/van_der_pol.jl")

const BENCHMARK_CONSTRUCTORS = Function[
    batch_reactor,
    bryson_denham,
    cart_pendulum,
    catalyst_mixing,
    cushioned_oscillation,
    denbigh,
    dielectrophoretic_particle,
    double_oscillator,
    ducted_fan,
    egerstedt,
    electric_car,
    f8,
    fuller,
    goddarts_rocket,
    hang_glider,
    hanging_chain,
    jackson,
    lotka_competitive,
    lotka_shared,
    lotka_volterra,
    lqr,
    moon_landing,
    mountain_car,
    ocean,
    particle_steering,
    quadrotor,
    rao_mease,
    robbins,
    three_tank,
    tubular_reactor,
    van_der_pol,
]

"""
$(SIGNATURES)

Return the benchmark constructor functions in alphabetical order. Definitions are
loaded once with the package; repeated calls do not redefine methods. Each
constructor accepts [`BenchmarkGrids`](@ref) and returns a system, independent
scaled grids, declared state/control counts, time span, and descriptive name.
"""
load_benchmarks() = copy(BENCHMARK_CONSTRUCTORS)

# Exercise layer construction (symbolic and numeric augmentation, discrete and
# continuous measurements, in-place and out-of-place right-hand sides), Lux setup and
# the criteria without adding a solver dependency. Solving, and the user's own
# right-hand side and measurement functions, compile in the downstream application.
struct PrecompileAlgorithm <: SciMLBase.AbstractODEAlgorithm end

@setup_workload begin
    oop(u, p, t) = [-p[1] * u[1] + p[2] * u[1] * u[2], p[1] * u[1] - p[2] * u[2]]
    function iip(du, u, p, t)
        du[1] = -p[1] * u[1] + p[2] * u[1] * u[2]
        du[2] = p[1] * u[1] - p[2] * u[2]
        return nothing
    end
    problems = (
        ODEProblem{false}(oop, [1.0, 0.5], (0.0, 2.0), [0.5, 1.0, 0.1]),
        ODEProblem{true}(iip, [1.0, 0.5], (0.0, 2.0), [0.5, 1.0, 0.1]),
    )
    rng = Random.MersenneTwister(1)
    information = Symmetric([2.0 0.5; 0.5 1.0])
    @compile_workload begin
        for problem in problems, numeric in (false, true)
            measurements = (
                DiscreteMeasurement(:w₁, [0.5, 1.0, 1.5], (u, p, t) -> u[1]),
                ContinuousMeasurement(:w₂, [0.0, 1.0], (u, p, t) -> u[2]),
            )
            layer = OEDLayer(problem, PrecompileAlgorithm(); params = [1, 2], measurements, numeric)
            LuxCore.setup(rng, layer)
        end
        for criterion in (ACriterion(), DCriterion(), ECriterion())
            criterion(information)
        end
    end
end

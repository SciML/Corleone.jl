using Pkg
using SafeTestsets, Test
using SciMLTesting

const GROUP = current_group()
const LIB_DIR = joinpath(dirname(@__DIR__), "lib")

# Centralized sublibrary CI (SciML/.github sublibrary-project-tests.yml@v1) tests
# each lib/<name> via the project model and never routes through this file. This
# dispatcher only matters when the root suite is invoked with a GROUP that names
# a sublibrary (e.g. local `GROUP=CorleoneOED julia test/runtests.jl`): the bare
# sublibrary name selects that sublibrary's "Core" group and "<sublibrary>_<grp>"
# selects a named group. We then activate the sublibrary's own test environment
# and hand off to its runtests.jl via CORLEONE_TEST_GROUP. Otherwise the main-package
# suite below runs via run_tests: GROUP="All"/"Core" run the light
# Core group; the other named groups use their own test environments.
base_group, test_group = detect_sublibrary_group(GROUP, LIB_DIR)

if !isempty(base_group) && isdir(joinpath(LIB_DIR, base_group))
    sublib_path = joinpath(LIB_DIR, base_group)
    Pkg.activate(sublib_path)
    withenv("CORLEONE_TEST_GROUP" => test_group) do
        Pkg.test(base_group; allow_reresolve = true)
    end
else
    run_tests(;
        # Core: light tests that resolve in the main test target's environment.
        core = function ()
            @safetestset "Generated experiment differentiation" begin
                include("core/experiment_generated_ad.jl")
            end
            @safetestset "Experiment inference" begin
                include("core/experiment_inference.jl")
            end
            @safetestset "Experiment layers" begin
                include("core/experiment_layers.jl")
            end
            @safetestset "Annotations" begin
                include("core/annotations.jl")
            end
            @safetestset "Annotation initialization" begin
                include("core/annotation_initialization.jl")
            end
            @safetestset "Parameter transforms and priors" begin
                include("core/transforms_priors.jl")
            end
            @safetestset "Shared-grid collections" begin
                include("core/shared_grid_collections.jl")
            end
            @safetestset "Parameter blocks" begin
                include("core/parameter_blocks.jl")
            end
            @safetestset "Parameter functions" begin
                include("core/parameter_functions.jl")
            end
            @safetestset "Symbolic bookkeeping" begin
                include("core/symbolic_metadata.jl")
            end
            @safetestset "Per-variable initial conditions" begin
                include("core/initial_conditions.jl")
            end
            @safetestset "Initial-condition differentiation" begin
                include("core/initial_conditions_ad.jl")
            end
            @safetestset "Pass-through blocks" begin
                include("core/passthrough_blocks.jl")
            end
            @safetestset "Automatic fixed blocks" begin
                include("core/fixed_blocks.jl")
            end
            @safetestset "Optimization contracts" begin
                include("core/optimization_contracts.jl")
            end
            @safetestset "Optimization contract differentiation" begin
                include("core/optimization_contracts_ad.jl")
            end
            @safetestset "Optimization facade" begin
                include("core/optimization_facade.jl")
            end
            @safetestset "Optimization facade differentiation" begin
                include("core/optimization_facade_ad.jl")
            end
            @safetestset "Lagrangian Hessian sparsity" begin
                include("core/lagrangian_sparsity.jl")
            end
            @safetestset "Constraint sparsity" begin
                include("core/constraint_sparsity.jl")
            end
            @safetestset "Parameter packing" begin
                include("core/parameter_packing.jl")
            end
            @safetestset "Parameter shooting segments" begin
                include("core/parameter_segments.jl")
            end
            @safetestset "Adapted control time grids" begin
                include("core/adapt_timegrid.jl")
            end
            @safetestset "Parameter segment differentiation" begin
                include("core/parameter_segments_ad.jl")
            end
            @safetestset "Cached shooting timestops" begin
                include("core/shooting_timestops.jl")
            end
            @safetestset "Parallel shooting" begin
                include("core/shooting_parallel.jl")
            end
            @safetestset "Parallel shooting differentiation" begin
                include("core/shooting_parallel_ad.jl")
            end
            @safetestset "Legacy single-shooting constructor" begin
                include("core/legacy_single_shooting.jl")
            end
            @safetestset "Experiments" begin
                include("core/experiments.jl")
            end
            @safetestset "Assignments" begin
                include("core/assignments.jl")
            end
            @safetestset "Noise models" begin
                include("core/noise_models.jl")
            end
            @safetestset "PEtab format" begin
                include("core/petab_format.jl")
            end
            @safetestset "PEtab tables" begin
                include("core/petab_tables.jl")
            end
            @safetestset "PEtab assembly" begin
                include("core/petab_assemble.jl")
            end
            @safetestset "Trajectory" begin
                include("core/trajectory.jl")
            end
            @safetestset "Native Lux interface" begin
                include("core/interface_contracts.jl")
            end
            @safetestset "Multistage state and validation" begin
                include("core/multistage.jl")
            end
            @safetestset "State handoff" begin
                include("core/state_handoff.jl")
            end
            @safetestset "Shooting initialization" begin
                include("core/shooting_initialization.jl")
            end
            return @safetestset "Trajectory differentiation" begin
                include("core/trajectory_ad.jl")
            end

        end,
        groups = Dict(
            "DataFrames" => (;
                env = joinpath(@__DIR__, "dataframes"),
                body = function ()
                    return @safetestset "PEtab-style DataFrames" include("dataframes/dataframes.jl")
                end,
            ),
            "Tables" => (;
                env = joinpath(@__DIR__, "tables"),
                body = function ()
                    return @safetestset "PEtab-style Tables" include("tables/tables.jl")
                end,
            ),
            "PEtab" => (;
                env = joinpath(@__DIR__, "petab"),
                body = function ()
                    @safetestset "PEtab problem files" include("petab/petab.jl")
                    return @safetestset "PEtab SBML models" include("petab/sbml.jl")
                end,
            ),
            "PEtabSuite" => (;
                env = joinpath(@__DIR__, "petabsuite"),
                body = function ()
                    return @safetestset "PEtab test suite" include("petabsuite/suite.jl")
                end,
            ),
            "PEtabSciML" => (;
                env = joinpath(@__DIR__, "petabsciml"),
                body = function ()
                    @safetestset "PEtab SciML networks" include("petabsciml/networks.jl")
                    return @safetestset "PEtab SciML problems" include("petabsciml/problems.jl")
                end,
            ),
            "Distributed" => (;
                env = joinpath(@__DIR__, "distributed"),
                body = function ()
                    return @safetestset "Distributed shooting and differentiation" include("core/shooting_distributed.jl")
                end,
            ),
            "Differentiation" => (;
                env = joinpath(@__DIR__, "differentiation"),
                body = function ()
                    @safetestset "Full-solver AD backends" include("differentiation/backends.jl")
                    @safetestset "Assignment differentiation" include("differentiation/assignments.jl")
                    @safetestset "Failed-segment pad differentiation" include("differentiation/pad.jl")
                    return @safetestset "Adjoint sensealgs through shooting" include("differentiation/adjoint_saveat.jl")
                end,
            ),
            "Plotting" => (;
                env = joinpath(@__DIR__, "plotting"),
                body = function ()
                    return @safetestset "Makie plotting" include("plotting/makie.jl")
                end,
            ),
            # Examples: the optimal-control example scripts pull in the heavy
            # MTK + Ipopt/MOI + SciMLSensitivity stack, isolated in test/examples
            # so those deps never enter the light main test target's resolve.
            "Examples" => (;
                env = joinpath(@__DIR__, "examples"),
                body = function ()
                    @safetestset "Lotka" begin
                        include("examples/lotka_oc.jl")
                    end
                    @safetestset "Lotka MS" begin
                        include("examples/lotka_ms.jl")
                    end
                    @safetestset "Lagrangian Hessian coordinates" begin
                        include("examples/lagrangian_structure.jl")
                    end
                    @safetestset "Sparse constraint optimization" begin
                        include("examples/sparse_constraints.jl")
                    end
                    @safetestset "Optimization facade bridge" begin
                        include("examples/optimization_facade.jl")
                    end
                    @safetestset "Multistage linkage" begin
                        include("examples/multistage_linkage.jl")
                    end
                    @safetestset "Two-stage reactor" begin
                        include("examples/two_stage_reactor.jl")
                    end
                    return @safetestset "ModelingToolkit frontend" begin
                        include("examples/mtk.jl")
                    end
                end,
            ),
        ),
        qa = (;
            env = joinpath(@__DIR__, "qa"),
            body = function ()
                return @safetestset "Code quality (Aqua.jl)" include("qa/qa.jl")
            end,
        ),
        # The original ran only the Core group for the default GROUP="All"; the
        # dep-adding Examples and QA groups ran only when explicitly selected.
        all = ["Core"],
        sublib_env = "CORLEONE_TEST_GROUP",
        lib_dir = LIB_DIR,
    )
end

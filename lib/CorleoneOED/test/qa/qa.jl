using SciMLTesting
using CorleoneOED
using Test

# These are the deliberate `@reexport using` facade APIs. Keep this snapshot explicit:
# additions are user-facing API changes and must be reviewed with their documentation.
const CORLEONE_REEXPORTS = (
    :Corleone, :ControlParameter, :SingleShootingLayer, :MultipleShootingLayer,
    :ShootingLayer, :Trajectory, :InitialConditions, :Parameter,
    :Annotations, :Tunable, :Constant, :ControlSymbolCache,
    :control_symbols, :control_indices, :quadrature_symbols, :quadrature_indices, :default_bounds,
    :get_bounds, :get_lower_bound, :get_upper_bound, :get_number_of_shooting_constraints,
    :shooting_constraints, :shooting_constraints!, :add_parameter_segments!, :adapt_timegrid!, :get_integrality,
    :CorleoneDynamicOptProblem, :EvaluationLayer, :optimization_objective, :optimization_constraints,
    :optimization_constraints!, :pack, :default_vectorizer, :default_evaluator, :compile_evaluator,
    :constraint_jacobian_sparsity, :lagrangian_hessian_sparsity,
    :forward_initialization, :linear_initialization, :random_initialization,
    :constant_initialization, :custom_initialization, :hybrid_initialization,
    :trajectoryplot, :trajectoryplot!, :log_prior,
    :experiments_from_table, :trajectories_table, :experiments_from_dataframe, :trajectories_dataframe,
    :BoundedTransform, :Experiments, :append_experiment, :Observation, :Experiment, :experiment_state, :residual, :n_observations,
    :CorleoneNormal, :CorleoneLaplace, :negative_log_likelihood, :ParameterBlock,
    :StageLinkage, :StageTransition, :Stages, :get_number_of_linkage_constraints, :linkage_residual,
)
const SYMBOLICS_REEXPORTS = (
    Symbol("@acrule"), Symbol("@arrayop"), Symbol("@derivative_rule"), Symbol("@makearray"),
    Symbol("@register_array_symbolic"), Symbol("@register_derivative"),
    Symbol("@register_discontinuity"), Symbol("@register_inverse"),
    Symbol("@register_symbolic"), Symbol("@rule"), Symbol("@symbolic_wrap"), Symbol("@syms"),
    Symbol("@symstruct"), Symbol("@variables"), Symbol("@wrapped"), :BS, :Differential,
    # Vector calculus operators exported by Symbolics 7.49 and later; documented in docs/src/api.md.
    :Curl, :Divergence, :Grad, :Laplacian, :NormalDerivative,
    :Equation, :IRStructure, :Inequality, :Integral, :Num, :Rewriters, :RuleSet, :SafeReal,
    :SymReal, :SymStruct, :SymbolicLinearODE, :SymbolicUtils, :Symbolics,
    :SymbolicsSparsityDetector, :TreeReal, :approximation_function, :arguments,
    :build_function, :expand, :expand_derivatives, :factors, :flatten_fractions,
    :gather_factor, :get_canonical_expr, :get_reachability, :getmetadata, :groebner_basis,
    :has_inverse, :has_left_inverse, :has_right_inverse, :hasmetadata, :ifelse_branching,
    :ifelse_eager, :infimum, :inverse, :inverse_laplace, :is_derivative, :is_groebner_basis,
    :iscall, :istree, :laplace, :laplace_solve_ode, :left_continuous_function, :left_inverse,
    :limit, :majorization_function, :minorization_function, :operation,
    :parse_expr_to_symbolic, :partial_frac_decomposition, :polynomial_coeffs,
    :populate_ir!, :print_ir, :quick_cancel, :right_continuous_function, :right_inverse,
    :rootfunction, :semilinear_form, :semipolynomial_form, :semiquadratic_form, :series,
    :setmetadata, :simplify, :simplify_fractions, :solve_for, :solve_linear_ode_system,
    :solve_symbolic_IVP, :sorted_arguments, :substitute, :substitute_in_deriv,
    :substitute_in_deriv_and_depvar, :supremum, :symbolic_linear_solve, :symbolic_solve,
    :symbolic_solve_ode, :symbolics_to_sympy, :symbolics_to_sympy_pythoncall,
    :sympy_algebraic_solve, :sympy_integrate, :sympy_limit, :sympy_linear_solve,
    :sympy_ode_solve, :sympy_pythoncall_algebraic_solve, :sympy_pythoncall_integrate,
    :sympy_pythoncall_limit, :sympy_pythoncall_linear_solve, :sympy_pythoncall_ode_solve,
    :sympy_pythoncall_simplify, :sympy_pythoncall_to_symbolics, :sympy_simplify,
    :sympy_to_symbolics, :taylor, :taylor_coeff, :term, :terms, :tosymbol, :unwrap_const,
    :vartype, Symbol("≲"), Symbol("≳"),
    # SymbolicUtils-owned names re-exported via Symbolics; documented in docs/src/api.md.
    :Unknown, :scalarize, :shape, :unwrap,
)
run_qa(
    CorleoneOED;
    ei_kwargs = (;
        # Private hooks used by the augmentation and shooting-layer adapter.
        all_qualified_accesses_are_public = (;
            ignore = (
                :AbstractDEAlgorithm, :AbstractDEProblem, :AbstractAnnotation,
                :FixedLayer, :PassThrough, :Tunable, :canonicalize,
                :getdefaultval, :setdefaultval, :variables, :jacobian,
                :get_timestops, :is_tunable, :parameter_values_at_time,
                :optimization_schedule, :optimization_matching, :optimization_matching!,
                :parameter_bound_tree, :constraint_bound_entries,
                # The static layer pins ForwardDiff's chunk size (needed for inference)
                # and differentiates inputs with `gradient`; neither is declared public.
                :Chunk, :JacobianConfig, :gradient,
                # Optimization-bridge hooks specialized for the static trajectory.
                :optimization_times, :constraint_buffer,
                :VectorParameter, :block_indices,
                # The numeric augmentation tags its directional-derivative duals.
                :Dual, :Tag, :partials, :Partials,
            ),
        ),
    ),
    api_docs_kwargs = (; docs_src = joinpath(@__DIR__, "..", "..", "docs", "src")),
    reexports_allow = (CORLEONE_REEXPORTS..., SYMBOLICS_REEXPORTS...),
)

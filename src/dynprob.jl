"""
$(TYPEDEF)

Prepare `CorleoneDynamicOptProblem(layer, objective, constraints...; lcons, ucons,
ps, st, rng, eval_module)`. The objective is a scalar trajectory callback `f(prediction)` or
`f(prediction, st)`, a Julia
`Expr`, or a terminal state/parameter selector. Omitting it sums terminal quadratures.

Callback-based Lux layers may return a collection of trajectories. Timed
expressions and terminal selectors require a `ShootingLayer` or an
[`EvaluationLayer`](@ref) wrapping one.

Each constraint is a scalar/vector callback `f(traj)`, an in-place callback
`f!(res, traj)` whose return is ignored, or a numerical Julia expression. A bare
signal name such as `:u₂` is a path constraint on its full saved series,
`[u₂(t₀), u₂(t₁), …]`, equivalent to `:(identity(u₂))`. Supply
`lcons` and `ucons` with matching structure and one top-level entry per constraint:
`[0.0, [0.0, 0.0], 0.0]` declares output sizes `(1, 2, 1)`. With a single constraint,
a flat bound vector is also accepted. Bounds are flattened in declaration order;
state and parameter shooting equalities are appended automatically with zero bounds.

Timed signal calls such as `:(u₁(10.0) + p₁(5.0))` collect their timepoints during
setup. Prediction uses the union of these points and `st.timestops`. Expressions
are compiled against the actual saved grid, including internal `saveat` samples.
A timed reset query selects the post-reset state; parameters are right-continuous.
Bare signal names within expressions denote their full series on that saved grid.
Constraint comparisons are not parsed: use numerical expressions and lcons/ucons.

`eval_module` resolves ordinary expression functions and constants (default:
Corleone, including Base functions). Pass your own module for custom helpers.
Signal times must be real literals within the time span; interpolate computed times.
SymbolicUtils parsing is deferred. `evaluator = default_evaluator()` compiles
expressions with RuntimeGeneratedFunctions; pass `Val(:Eval)` to use eval instead.

Supply `ps`/`st` together to retain them by reference, including expanded parameter
intervals. Otherwise setup runs once. One initial prediction validates outputs and
prepares indices; its numerical solution is not retained. Reprepare after changing
schedules, saved layout, or output dimensions. Load ComponentArrays for the default
SciMLBase optimization bridge, or supply another packing implementation.

# Fields
$(FIELDS)
"""
mutable struct CorleoneDynamicOptProblem{L, O, C, P, S, T, G, B, V, LB, UB}
    "The Lux layer shared with forward predictions."
    const layer::L
    "The scalar objective callback, prepared expression, or measurement objective."
    const objective::O
    "Prepared constraint evaluators in declaration order."
    const constraints::C
    "Initialized numerical parameters, retained by reference."
    const ps::P
    "Initialized Lux state, retained by reference."
    const st::S
    "Requested expression times grouped by signal, and by experiment when applicable."
    const timepoints::T
    "The evaluation grid or experiment grid tree, or nothing for layer-owned grids."
    const evaluation_grid::G
    "The original cached shooting-stop tree used to detect schedule changes."
    const source_timestops::B
    "The actual saved prediction grid or grid tree, retained for layout checks."
    const times::V
    "Flattened user lower bounds followed by shooting equality bounds."
    const lcons::LB
    "Flattened user upper bounds followed by shooting equality bounds."
    const ucons::UB
    "The prepared number of state and parameter shooting equalities."
    const nshooting::Int

    function CorleoneDynamicOptProblem(
            ::Val{:Prepared}, layer::L, objective::O, constraints::C, ps::P, st::S,
            timepoints::T, evaluation_grid::G, source_timestops::B, times::V,
            lcons::LB, ucons::UB, nshooting::Int
        ) where {L, O, C, P, S, T, G, B, V, LB, UB}
        return new{L, O, C, P, S, T, G, B, V, LB, UB}(
            layer, objective, constraints, ps, st, timepoints, evaluation_grid,
            source_timestops, times, lcons, ucons, nshooting
        )
    end
end

### Displays

# The type colour of SciMLBase's problem and solution displays.
const DISPLAY_TYPE_COLOR = "\e[38;2;86;182;194m"
const DISPLAY_NO_COLOR = "\e[0m"
display_colorizers(io::IO) = get(io, :color, false) ? (DISPLAY_TYPE_COLOR, DISPLAY_NO_COLOR) : ("", "")

# Number of numerical values in a parameter tree.
display_parameter_count(x::Number) = 1
display_parameter_count(x::AbstractArray{<:Number}) = length(x)
display_parameter_count(x::Union{Tuple, NamedTuple, AbstractArray}) = sum(display_parameter_count, x; init = 0)
display_parameter_count(x) = 0

# Control symbols of a layer, in declaration order and without duplicates.
display_controls(layer::ShootingLayer) = layer.sys isa ControlSymbolCache ? collect(control_symbols(layer.sys)) : Any[]
display_controls(layer::EvaluationLayer) = display_controls(layer.shooting)
display_controls(layer) = Any[]

display_objective(::ParsedTrajectoryExpression) = "trajectory expression"
display_objective(::Function) = "trajectory callback"
display_objective(objective) = string(nameof(typeof(objective)))

function Base.summary(io::IO, prob::CorleoneDynamicOptProblem)
    type_color, no_color = display_colorizers(io)
    return print(
        io,
        type_color, nameof(typeof(prob)),
        no_color, " with layer ",
        type_color, nameof(typeof(prob.layer)),
        no_color, ". Parameters: ",
        type_color, display_parameter_count(prob.ps),
        no_color
    )
end

function Base.show(io::IO, ::MIME"text/plain", prob::CorleoneDynamicOptProblem)
    type_color, no_color = display_colorizers(io)
    summary(io, prob)
    println(io)
    print(io, "Objective: ", type_color, display_objective(prob.objective), no_color)
    println(io)
    outputs = length(prob.lcons) - prob.nshooting
    print(
        io, "Constraints: ", type_color, length(prob.constraints), no_color,
        " (", type_color, outputs, no_color, outputs == 1 ? " output)" : " outputs)"
    )
    println(io)
    print(io, "Shooting equalities: ", type_color, prob.nshooting, no_color)
    controls = display_controls(prob.layer)
    isempty(controls) && return nothing
    println(io)
    print(io, "Controls: ", type_color)
    join(io, controls, ", ")
    return print(io, no_color)
end

function Base.show(io::IO, prob::CorleoneDynamicOptProblem)
    return print(
        io, nameof(typeof(prob)), "(", nameof(typeof(prob.layer)), ", ",
        display_parameter_count(prob.ps), " parameters)"
    )
end

function terminal_optimization_sample(traj)
    t = last(current_time(traj))
    p = SymbolicIndexingInterface.parameter_values_at_time(traj, traj, t)
    return ProblemState(; u = last(state_values(traj)), p, t)
end

function trajectory_objective(layer, loss)
    if isnothing(loss) || loss isa Union{Symbol, Integer}
        throw(ArgumentError("Default objectives and terminal selectors require a ShootingLayer; supply a callback."))
    end
    return loss
end
"""
$(SIGNATURES)

Validate that an objective value is a real scalar and return it. Rejects `Bool`
values and non-real types with an `ArgumentError`.
"""
scalar_objective(x::Bool) = throw(ArgumentError("An objective must return a numerical scalar, not a comparison."))
scalar_objective(x::Real) = x
scalar_objective(x) = throw(ArgumentError("The objective must return a real scalar, got $(typeof(x))."))

constraint_vector(x::Bool) = throw(ArgumentError("Constraints must return numerical values; use lcons/ucons for bounds."))
constraint_vector(x::AbstractVector{Bool}) = throw(ArgumentError("Constraints must return numerical values; use lcons/ucons for bounds."))
constraint_vector(x::Real) = [x]
constraint_vector(x::AbstractVector{<:Real}) = x
constraint_vector(x) = throw(ArgumentError("Constraints must return a real scalar or flat vector, got $(typeof(x))."))

"""
$(TYPEDEF)

A fixed-size constraint callback with a setup-time choice of calling convention.

# Fields
$(FIELDS)
"""
struct PreparedTrajectoryConstraint{F, I}
    "The trajectory callback or compiled numerical expression."
    f::F
    "The output length defined by this constraint's bound subtree."
    n::Int
end
Base.length(c::PreparedTrajectoryConstraint) = c.n

function constraint_eltype(traj)
    T = eltype(first(state_values(traj)))
    P = eltype(parameter_values(traj))
    return P <: Real ? promote_type(T, P) : T
end
"""
$(SIGNATURES)

Allocate an output buffer of length `n` for in-place constraints evaluated on
`traj` (a trajectory, `Tuple`, or `NamedTuple` of trajectories), matching the
promoted element type of its states and parameters so AD values are supported.
Custom layer types with non-standard trajectory types specialize this hook.
"""
constraint_buffer(traj, n) = similar(first(state_values(traj)), constraint_eltype(traj), n)
function constraint_buffer(trajectories::Union{Tuple, NamedTuple}, n)
    T = promote_type(map(constraint_eltype, values(trajectories))...)
    return similar(first(state_values(first(values(trajectories)))), T, n)
end
evaluate_constraint(f, traj, evaluation) = f(traj)
evaluate_constraint(f::ParsedTrajectoryExpression, traj, evaluation) = f(traj, evaluation)

function (c::PreparedTrajectoryConstraint{F, false})(traj; evaluation = ()) where {F}
    values = constraint_vector(evaluate_constraint(c.f, traj, evaluation))
    length(values) == c.n || throw(DimensionMismatch("Constraint output length changed; reconstruct CorleoneDynamicOptProblem."))
    return values
end
function (c::PreparedTrajectoryConstraint{F, true})(traj; evaluation = ()) where {F}
    res = constraint_buffer(traj, c.n)
    c.f(res, traj)
    return res
end
function (c::PreparedTrajectoryConstraint{F, false})(res, traj; evaluation = ()) where {F}
    copyto!(res, c(traj; evaluation))
    return res
end
function (c::PreparedTrajectoryConstraint{F, true})(res, traj; evaluation = ()) where {F}
    c.f(res, traj)
    return res
end

function prepare_trajectory_constraint(f, traj, n, evaluation)
    if applicable(f, traj)
        c = PreparedTrajectoryConstraint{typeof(f), false}(f, n)
        c(traj; evaluation) # Validate the fixed output length.
        return c
    end
    buffer = constraint_buffer(traj, n)
    applicable(f, buffer, traj) || throw(ArgumentError("A constraint must support f(traj) or f!(res, traj)."))
    f(buffer, traj) # Return value is deliberately ignored.
    return PreparedTrajectoryConstraint{typeof(f), true}(f, n)
end

bound_shape(x::Real) = nothing
bound_shape(x::Union{Tuple, AbstractVector}) = map(bound_shape, Tuple(x))
bound_shape(x) = throw(ArgumentError("Constraint bounds must contain real scalars or collections of real scalars."))
flatten_constraint_bound(x::Real) = [float(x)]
flatten_constraint_bound(x::Union{Tuple, AbstractVector}) =
    isempty(x) ? Float64[] : reduce(vcat, map(flatten_constraint_bound, x))

function constraint_bound_entries(bounds, n)
    bounds isa Union{Real, Tuple, AbstractVector} || throw(ArgumentError("Constraint bounds must be real scalars or collections."))
    if n == 1
        bounds isa Real && return (bounds,)
        # A singleton nested collection explicitly wraps the only constraint.
        length(bounds) == 1 && first(bounds) isa Union{Tuple, AbstractVector} && return (first(bounds),)
        return (bounds,)
    end
    bounds isa Union{Tuple, AbstractVector} && length(bounds) == n ||
        throw(DimensionMismatch("Supply one top-level lcons/ucons entry per constraint ($n entries)."))
    return Tuple(bounds)
end
"""
$(SIGNATURES)

Validate and flatten lower and upper constraint bound structures `lcons` and
`ucons` for `n` user constraints, returning a tuple of `(lb, ub)` `Vector{Float64}`
pairs in declaration order. Throws `ArgumentError` or `DimensionMismatch` on
missing bounds, mismatched shapes, or reversed/NaN bounds.
"""
function prepare_constraint_bounds(lcons, ucons, n)
    if n == 0
        all(x -> isnothing(x) || isempty(x), (lcons, ucons)) || throw(DimensionMismatch("No user constraints were supplied."))
        return ()
    end
    (isnothing(lcons) || isnothing(ucons)) &&
        throw(ArgumentError("Supply lcons and ucons with one matching bound subtree per constraint."))
    lower, upper = constraint_bound_entries(lcons, n), constraint_bound_entries(ucons, n)
    return map(lower, upper) do lo, hi
        bound_shape(lo) == bound_shape(hi) || throw(DimensionMismatch("Each lcons subtree must match its ucons subtree."))
        lb, ub = flatten_constraint_bound(lo), flatten_constraint_bound(hi)
        all(lb .<= ub) || throw(ArgumentError("Constraint lower bounds must not exceed upper bounds or contain NaN."))
        (lb, ub)
    end
end

function CorleoneDynamicOptProblem(
        layer::LuxCore.AbstractLuxLayer, loss, constraints...;
        ps = nothing, st = nothing, rng::Random.AbstractRNG = Random.default_rng(),
        lcons = nothing, ucons = nothing, eval_module::Module = @__MODULE__,
        evaluator = default_evaluator()
    )
    isnothing(ps) == isnothing(st) || throw(ArgumentError("Supply initialized ps and st together."))
    bounds = prepare_constraint_bounds(lcons, ucons, length(constraints))
    uses_expressions = loss isa Expr || is_evaluation_parameter(layer, loss) || any(c -> c isa Union{Expr, Symbol}, constraints)
    uses_expressions && !(layer isa Union{ShootingLayer, EvaluationLayer}) && throw(ArgumentError("Timed expressions require a ShootingLayer or EvaluationLayer; use callbacks for other layers."))
    indices = uses_expressions ? expression_symbol_indices(layer) : Dict{Symbol, Int}()
    timepoints = Dict{Symbol, Vector{Real}}()
    loss isa Expr && collect_expression_times!(timepoints, loss, indices)
    for c in constraints
        c isa Union{Expr, Symbol} && collect_expression_times!(timepoints, c, indices)
    end
    foreach(times -> sort!(unique!(times)), values(timepoints))
    if isnothing(ps)
        ps, st = LuxCore.setup(rng, layer)
    end
    grid = optimization_grid(layer, st, timepoints)
    trajectory = optimization_prediction(layer, ps, st, grid)
    return prepare_dynamic_opt_problem(layer, loss, constraints, bounds, ps, st, timepoints, grid, trajectory, indices, eval_module, evaluator)
end

"""
$(SIGNATURES)

Assemble a prepared [`CorleoneDynamicOptProblem`](@ref) from an already evaluated
initial `trajectory`, validated constraint `bounds`, and resolved `indices`.
Compiles expression objectives and constraints, checks output shapes, queries
the shooting-constraint count, and retains a copy of the schedule returned by
[`optimization_schedule`](@ref Corleone.optimization_schedule).
"""
function prepare_dynamic_opt_problem(layer, loss, constraints, bounds, ps, st, timepoints, grid, trajectory, indices, eval_module, evaluator)
    objective = loss isa Expr || is_evaluation_parameter(layer, loss) ? compile_trajectory_expression(loss, indices, optimization_times(trajectory), eval_module, evaluator) : trajectory_objective(layer, loss)
    evaluation = evaluation_parameters(layer, ps, st)
    scalar_objective(evaluate_optimization_objective(objective, trajectory, ps, st, evaluation))
    prepared = map(constraints, bounds) do c, bound
        c isa Symbol && !haskey(indices, c) && throw(ArgumentError("Constraint $c is not a state or parameter name."))
        f = c isa Union{Expr, Symbol} ? compile_trajectory_expression(c, indices, optimization_times(trajectory), eval_module, evaluator) : trajectory_objective(layer, c)
        prepare_trajectory_constraint(f, trajectory, length(first(bound)), evaluation)
    end
    nshooting = get_number_of_shooting_constraints(layer, ps, optimization_state(layer, st, grid))
    lower = vcat(map(first, bounds)..., zeros(nshooting))
    upper = vcat(map(last, bounds)..., zeros(nshooting))
    prepared_layer = layer isa EvaluationLayer ? EvaluationLayer(layer) : layer
    return CorleoneDynamicOptProblem(
        Val(:Prepared), prepared_layer, objective, prepared, ps, st, timepoints, grid, deepcopy(optimization_schedule(layer, st)),
        optimization_times(trajectory), lower, upper, nshooting
    )
end
CorleoneDynamicOptProblem(layer::LuxCore.AbstractLuxLayer; loss = nothing, constraints = (), kwargs...) =
    CorleoneDynamicOptProblem(layer, loss, constraints...; kwargs...)
CorleoneDynamicOptProblem(layer::EvaluationLayer; loss = layer.objective, constraints = layer.constraints, kwargs...) =
    CorleoneDynamicOptProblem(layer, loss, constraints...; kwargs...)

function check_optimization_layout(expected, actual, expected_count, actual_count)
    expected == actual && expected_count == actual_count ||
        throw(ArgumentError("Saved times or shooting schedules changed; reconstruct CorleoneDynamicOptProblem."))
    return nothing
end
@non_differentiable check_optimization_layout(::Any, ::Any, ::Any, ::Any)
function check_optimization_schedule(expected, actual)
    expected == actual || throw(ArgumentError("Shooting schedules changed; reconstruct CorleoneDynamicOptProblem."))
    return nothing
end
@non_differentiable check_optimization_schedule(::Any, ::Any)

"""
$(SIGNATURES)

Check that the schedule in `st` matches `prob.source_timestops`, run
[`optimization_prediction`](@ref Corleone.optimization_prediction) on
`prob.evaluation_grid`, and verify that the returned times and shooting-constraint
count still match `prob`. Returns the predicted trajectory or trajectory collection.
"""
function optimization_trajectory(prob, ps, st)
    check_optimization_schedule(prob.source_timestops, optimization_schedule(prob.layer, st))
    traj = optimization_prediction(prob.layer, ps, st, prob.evaluation_grid)
    check_optimization_layout(prob.times, optimization_times(traj), prob.nshooting, get_number_of_shooting_constraints(prob.layer, ps, st))
    return traj
end

"""
$(SIGNATURES)

Solve once on the prepared evaluation grid and evaluate the scalar objective.
Parameters/state default to those retained by the model. No numerical solution
cache is shared between calls or AD contexts.
"""
function optimization_objective(prob::CorleoneDynamicOptProblem, ps = prob.ps, st = prob.st)
    trajectory = optimization_trajectory(prob, ps, st)
    return optimization_objective_value(prob, trajectory, ps, st, evaluation_parameters(prob.layer, ps, st))
end

"""
$(SIGNATURES)

Solve once and concatenate constraint outputs, followed by shooting equalities.
Out-of-place callbacks and compiled expressions support mutation-free reverse AD.
An in-place callback is evaluated into a fresh, appropriately typed buffer; its
AD support depends on the callback and backend's support for mutation.
"""
function optimization_constraints(prob::CorleoneDynamicOptProblem, ps = prob.ps, st = prob.st)
    traj = optimization_trajectory(prob, ps, st)
    return constraint_values(prob, traj, evaluation_parameters(prob.layer, ps, st))
end

# Allocating constraint outputs on a solved trajectory, followed by shooting
# equalities. Mutation-free, so reverse-mode AD can differentiate through it.
constraint_values(prob, traj, evaluation) =
    vcat(map(c -> c(traj; evaluation), prob.constraints)..., optimization_matching(prob.layer, traj))

"""
$(SIGNATURES)

Write constraints into res in declaration order, followed by shooting equalities.
Check total length before solving/writing. In-place user callbacks receive their
own output slice directly; their return values are ignored. The buffer must support
the current numerical scalar type, including AD values.
"""
function optimization_constraints!(res, prob::CorleoneDynamicOptProblem, ps = prob.ps, st = prob.st)
    length(res) == length(prob.lcons) || throw(DimensionMismatch("Expected $(length(prob.lcons)) constraint entries, got $(length(res))."))
    traj = optimization_trajectory(prob, ps, st)
    evaluation = evaluation_parameters(prob.layer, ps, st)
    # Start at 1 rather than `firstindex(res)`, and write out-of-place results element by
    # element: Zygote's mutation `Buffer` (the output OptimizationBase's Zygote backend
    # passes) supports `setindex!` but neither `firstindex` nor `view`.
    index = 1
    for c in prob.constraints
        index = write_constraint!(res, index, c, traj, evaluation)
    end
    matching = optimization_matching(prob.layer, traj)
    index - 1 + length(matching) == length(res) || throw(
        DimensionMismatch(
            "Expected $(length(res) - index + 1) shooting-constraint entries, got $(length(matching))."
        )
    )
    write_values!(res, index, matching)
    return res
end

# In-place user callbacks fill their own slice of `res`, which needs a view; every other
# constraint returns its values.
write_constraint!(res, index, c::PreparedTrajectoryConstraint{F, false}, traj, evaluation) where {F} =
    write_values!(res, index, c(traj; evaluation))
function write_constraint!(res, index, c, traj, evaluation)
    stop = index + length(c) - 1
    c(view(res, index:stop), traj; evaluation)
    return stop + 1
end

# Callback-based layers can specialize these hooks without duplicating optimizer
# construction. Shooting-specific grid handling lives alongside ShootingLayer.
"""
$(SIGNATURES)

Return the prepared evaluation grid for `layer` given Lux state `st` and the
collected expression `timepoints` dictionary, or `nothing` (the default) when
the layer owns its grid.
"""
optimization_grid(layer, st, timepoints) = nothing

"""
$(SIGNATURES)

Return the discretization schedule of `layer` in state `st`, or `nothing` (the
default) if it has none. [`CorleoneDynamicOptProblem`](@ref) stores a copy during
preparation, and every later evaluation throws an `ArgumentError` unless the
current schedule compares equal (`==`) to it. The call is not differentiated.

Layers wrapping several shooting layers should specialize this to return all of
their schedules.
"""
optimization_schedule(layer, st) = nothing

"""
$(SIGNATURES)

Return the Lux state `st` updated to reflect the prepared evaluation `grid`
(defaults to `st`). Shooting layers store `grid` in `st.timestops` so constraint
counting and structural derivative setup observe the expanded grid.
"""
optimization_state(layer, st, grid) = st

"""
$(SIGNATURES)

Evaluate `layer` with parameters `ps` and state `st` on the prepared evaluation
`grid` and return the predicted trajectory (or `Tuple`/`NamedTuple` of
trajectories). Defaults to `first(layer(nothing, ps, st))`.
"""
optimization_prediction(layer, ps, st, grid) = first(layer(nothing, ps, st))

"""
$(SIGNATURES)

Return the saved time grid of `trajectory` (or a matching tree of time grids
for a `Tuple`/`NamedTuple` of trajectories), used to compile timed expressions
and detect layout changes across evaluations. Custom trajectory types without a
time grid may return `nothing`. The call is not differentiated.
"""
optimization_times(trajectory) = current_time(trajectory)
optimization_times(trajectories::Union{Tuple, NamedTuple}) = map(optimization_times, trajectories)

"""
$(SIGNATURES)

Return the matching residuals of `layer` as a vector. `trajectory` is the output
of the layer's forward evaluation. [`CorleoneDynamicOptProblem`](@ref) appends
these equality constraints, with zero bounds, after the user constraints. The
default is `shooting_constraints(trajectory)`.

A layer specializing this must also specialize [`optimization_matching!`](@ref
Corleone.optimization_matching!) and make
`get_number_of_shooting_constraints(layer, ps, st)` return the residual length.
The output must support the AD backend used for the optimization.
"""
optimization_matching(layer, trajectory) = shooting_constraints(trajectory)

"""
$(SIGNATURES)

Write the residuals of [`optimization_matching`](@ref
Corleone.optimization_matching), in the same order, into `res`. `res` is the
trailing part of the constraint buffer, with one entry per residual. The default is
`shooting_constraints!(res, trajectory)`.
"""
optimization_matching!(res, layer, trajectory) = shooting_constraints!(res, trajectory)

# The optional state argument supports objectives such as information criteria
# with a prior supplied by OptimizationProblem.p rather than captured at setup.
"""
    evaluate_trajectory_objective(f, trajectory, st)
    evaluate_trajectory_objective(f, trajectory, ps, st)

Evaluate objective `f` on `trajectory` (with optional `ps` and `st`). Plain
callables are invoked as `f(trajectory)` when applicable, otherwise
`f(trajectory, st)`. Sublibraries add methods for custom objective types such
as measurement objectives.
"""
evaluate_trajectory_objective(f, trajectory, st) = applicable(f, trajectory) ? f(trajectory) : f(trajectory, st)
evaluate_trajectory_objective(f, trajectory, ps, st) = evaluate_trajectory_objective(f, trajectory, st)
evaluate_optimization_objective(f, trajectory, ps, st, evaluation) = evaluate_trajectory_objective(f, trajectory, ps, st)
evaluate_optimization_objective(f::ParsedTrajectoryExpression, trajectory, ps, st, evaluation) = f(trajectory, evaluation)
function optimization_objective_value(prob, trajectory, ps, st, evaluation)
    objective = scalar_objective(evaluate_optimization_objective(prob.objective, trajectory, ps, st, evaluation))
    return with_evaluation_prior(prob.layer, ps, objective)
end
@non_differentiable optimization_schedule(::Any, ::Any)
@non_differentiable optimization_times(::Any)

# Objective and constraints share one prediction during second differentiation.
function optimization_lagrangian(prob, ps, st, sigma, multipliers)
    traj = optimization_trajectory(prob, ps, st)
    evaluation = evaluation_parameters(prob.layer, ps, st)
    objective = optimization_objective_value(prob, traj, ps, st, evaluation)
    isempty(multipliers) && return sigma * objective
    return sigma * objective + LinearAlgebra.dot(multipliers, constraint_values(prob, traj, evaluation))
end

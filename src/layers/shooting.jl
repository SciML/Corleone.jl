"""
$(TYPEDEF)

A Lux layer that solves a differential equation in segments separated by parameter
switches and initial-condition resets. Calling with `(input, ps, st)` returns
`(trajectory, next_st)`, with reset residuals stored in `trajectory.residuals`.
A tunable assignment at the global problem start is a free initial value and
produces no matching residual. Active tunable interior assignments produce matching
residuals; fixed resets do not. Assignments at the final time create no outgoing segment.
A differential equation problem can be supplied as `input`; other inputs use the
stored problem. A `(problem, tstops)` tuple supplies an explicit segment grid.

Segment boundaries are computed once during setup and stored in `st.timestops`.
Forward calls reuse that vector and preserve it in the returned state. After
changing a schedule, explicitly refresh the cached grid before solving; see
[`get_timestops`](@ref). For a replacement problem with a different time span,
supply its matching grid through the `(problem, tstops)` call.

`EnsembleSerial()` solves sequentially. For ODE problems, `EnsembleThreads()` and
`EnsembleDistributed()` solve independent blocks starting at interior full-state
resets. Partial resets remain sequential within a block. Reverse-mode rules
record block solves serially; ordinary forward execution uses the ensemble map.

# Fields
$(FIELDS)
"""
@concrete struct ShootingLayer <: LuxCore.AbstractLuxContainerLayer{(:initialcondition, :parameter)}
    "The optional name of the shooting layer."
    name
    "The differential equation problem used when no replacement problem is supplied."
    problem
    "The differential equation solver algorithm for each segment."
    alg
    "The ensemble algorithm selecting serial, threaded, or distributed block execution."
    ensemblealg
    "Per-variable initial-condition layers and their reset schedules."
    initialcondition
    "Per-parameter layers supplying parameter values for each segment."
    parameter
    "The ControlSymbolCache shared with trajectories for symbolic bookkeeping."
    sys
    "State and parameter [`Assignments`](@ref) applied at segment starts, or `nothing`."
    assignments
end

# Print types without field parameters, matching `Trajectory`. Handle `Union`
# so a Union of differently parametrized shooting layers can print.
function Base.show(io::IO, T::Type{<:ShootingLayer})
    if T isa Union
        return invoke(show, Tuple{IO, Type}, io, T)
    elseif T isa UnionAll
        return print(io, "ShootingLayer")
    else
        return print(io, "ShootingLayer{}")
    end
end
function Base.show(io::IO, mime::MIME"text/plain", T::Type{<:ShootingLayer})
    if T isa Union
        return invoke(show, Tuple{IO, MIME"text/plain", Type}, io, mime, T)
    elseif T isa UnionAll
        return print(io, "ShootingLayer")
    else
        return print(io, "ShootingLayer{", join(T.parameters, ","), "}")
    end
end

# Resolve symbolic metadata once, outside the forward/AD path. Keep the existing
# positional constructors for callers that replace the problem or sublayers.
ShootingLayer(name, problem, alg, ensemblealg, initialcondition, parameter) =
    ShootingLayer(name, problem, alg, ensemblealg, initialcondition, parameter, ControlSymbolCache(problem))
ShootingLayer(name, problem, alg, ensemblealg, initialcondition, parameter, sys) =
    ShootingLayer(name, problem, alg, ensemblealg, initialcondition, parameter, sys, nothing)

SymbolicIndexingInterface.symbolic_container(layer::ShootingLayer) = layer.sys
layer_assignments(layer::ShootingLayer) = layer.assignments

# Retain effective annotation bounds, which would otherwise be discarded after
# constructing the numerical sublayers. Explicit annotations override defaults.
# Explicit transforms own their domain and leave the natural metadata unchanged.
function shooting_metadata(problem, definitions, ic_defs; controls, quadratures, bounds)
    parent = ControlSymbolCache(problem)
    cache = ControlSymbolCache(
        parent;
        controls = isnothing(controls) ? parent.controls : controls,
        quadratures = isnothing(quadratures) ? parent.quadratures : quadratures,
        bounds = isnothing(bounds) ? parent.bounds : merge(parent.bounds, bounds)
    )
    effective_bounds = nothing
    effective_integers = nothing
    for (i, definition) in enumerate(definitions)
        annotation = definition isa Pair ? first(definition) : definition
        annotation isa AbstractAnnotation || continue
        bounded = has_lowerbound(annotation) || has_upperbound(annotation)
        bounded || has_integer(annotation) || continue
        kind = i in ic_defs ? Val(:variable) : Val(:parameter)
        for scalar in scalar_annotations(annotation)
            identity = get_transform(scalar) isa BoundedTransform
            identity || has_integer(scalar) || continue
            resolved = update_annotation(set_kind(scalar, kind), cache, problem)
            sym = get_sym(resolved)
            if bounded && identity
                isnothing(effective_bounds) && (effective_bounds = Dict{Any, Any}(cache.bounds))
                effective_bounds[sym] = get_bounds(resolved)
            end
            if has_integer(scalar)
                # Explicit flags override inherited metadata in either direction.
                isnothing(effective_integers) && (effective_integers = collect(Any, cache.integers))
                filter!(!isequal(sym), effective_integers)
                if is_integer_variable(resolved)
                    identity || throw(ArgumentError("Integer annotation $sym requires the identity (bounded) transform; the optimizer sees transformed values."))
                    push!(effective_integers, sym)
                end
            end
        end
    end
    isnothing(effective_bounds) && isnothing(effective_integers) && return cache
    return ControlSymbolCache(
        cache; bounds = something(effective_bounds, cache.bounds),
        integers = something(effective_integers, cache.integers)
    )
end


"""
$(SIGNATURES)

Construct a shooting layer from a problem, solver, and `annotation => timegrid`
definitions. Variable annotations define initial-condition resets; remaining
definitions configure parameters. `fixed_parameters` selects parameters held in
Lux state.

`controls` and `quadratures` select parameter and state subsets by symbol or original
index. `bounds` maps symbols to bound pairs used as annotation defaults. Omitted
metadata inherits from the problem cache; explicit annotation bounds take precedence.
Metadata does not alter numerical state or parameter layouts. `assignments` is a
schedule of state and parameter formulas, as described by [`Assignments`](@ref).
"""
function ShootingLayer(
        problem::SciMLBase.AbstractSciMLProblem,
        alg::SciMLBase.AbstractSciMLAlgorithm,
        definitions...;
        name = nothing,
        fixed_parameters = [],
        ensemblealg = EnsembleSerial(),
        controls = nothing,
        quadratures = nothing,
        bounds = nothing,
        assignments = nothing,
    )
    # ReverseDiff treats bottom-typed empty arrays as tracked broadcast inputs.
    definitions = isempty(definitions) ? Any[] : collect(definitions)
    ic_defs = findall(definitions) do definition
        annotation = definition isa Pair ? first(definition) : definition
        annotation isa AbstractAnnotation && is_variable(annotation)
    end
    p_defs = setdiff(eachindex(definitions), ic_defs)
    sys = shooting_metadata(problem, definitions, ic_defs; controls, quadratures, bounds)
    ics = InitialConditions(problem, definitions[ic_defs]...; sys)
    params = Parameter(problem, definitions[p_defs]...; fixed = fixed_parameters, sys)
    assignments = isnothing(assignments) ? nothing : Assignments(problem, assignments; sys)
    return ShootingLayer(name, problem, alg, ensemblealg, ics, params, sys, assignments)
end

"""
$(SIGNATURES)

Return sorted, unique segment boundaries from the problem time span and the
initial-condition and parameter schedules in Lux state. Layer boundaries outside
the problem time span are excluded. The result has element type `T`. Schedules
are read exclusively from Lux state, so `ps` may be `nothing`. To refresh a layer's
cached grid after changing schedules, use
`merge(st, (; timestops = get_timestops(layer, nothing, st)))`. Forward evaluation
uses `st.timestops` directly rather than invoking this function.
"""
get_timestops(layer::ShootingLayer, ps, st, T = eltype(layer.problem.tspan)) =
    shooting_timestops(layer.initialcondition, layer.parameter, layer.problem, st, T, layer.assignments)

function shooting_timestops(initialcondition, parameter, problem, st, T, assignments = nothing)
    tstops = vcat(
        collect(T, problem.tspan),
        get_timestops(initialcondition, nothing, st.initialcondition, T),
        get_timestops(parameter, nothing, st.parameter, T),
        collect(T, assignment_times(assignments))
    )
    filter!(t -> first(problem.tspan) <= t <= last(problem.tspan), tstops)
    sort!(tstops)
    return unique!(tstops)
end

# Visit only the Lux children: the problem and symbolic cache are metadata,
# and must not participate in generic container field inference during setup.
function LuxCore.initialparameters(rng::Random.AbstractRNG, layer::ShootingLayer)
    return (;
        initialcondition = LuxCore.initialparameters(rng, layer.initialcondition),
        parameter = LuxCore.initialparameters(rng, layer.parameter),
    )
end

function LuxCore.initialstates(rng::Random.AbstractRNG, layer::ShootingLayer)
    st = (;
        initialcondition = LuxCore.initialstates(rng, layer.initialcondition),
        parameter = LuxCore.initialstates(rng, layer.parameter),
    )
    tstops = get_timestops(layer, nothing, st)
    return merge(st, (; timestops = tstops))
end

(x::ShootingLayer)(::Any, ps, st) = x(x.problem, ps, st)
# Feeding a state vector starts a stage from an explicit initial condition (used by
# multistage chains to hand off the previous stage's final state).
(x::ShootingLayer)(u0::AbstractArray, ps, st) = x(remake(x.problem; u0 = u0), ps, st)

@inline function (x::ShootingLayer)(prob::SciMLBase.AbstractSciMLProblem, ps, st::NamedTuple)
    return x((prob, st.timestops), ps, st)
end

@inline function (x::ShootingLayer)((prob, tstops)::Tuple, ps, st::NamedTuple)
    # Explicit grids become the returned state's cache, just like setup grids.
    state = merge(st, (; timestops = tstops))
    solutions, residuals, next_st = solve_problems(x.ensemblealg, x, prob, ps, state, tstops)
    # Distributed results contain serialized metadata; retain the caller's cache.
    next_st = merge(next_st, (; timestops = tstops))
    return build_trajectory(x, ps, next_st, solutions, residuals), next_st
end

solve_problems(alg, ::ShootingLayer, prob, ps, st, tstops) = throw(ArgumentError("Unsupported shooting algorithm $(alg) for $(typeof(prob)). Parallel shooting currently supports ODE problems with EnsembleThreads() or EnsembleDistributed()."))

@inline function solve_problems(::EnsembleSerial, x::ShootingLayer, prob::SciMLBase.AbstractSciMLProblem, ps, st, tstops)
    t0, tinf = tstops[1:2]
    saveat = get(st, :saveat, nothing)
    save_options = isnothing(saveat) ? (;) : (; saveat)
    (u0, variable_residuals), st_ic = x.initialcondition(
        (prob.u0, t0), ps.initialcondition, st.initialcondition;
        matching = t0 != first(prob.tspan)
    )
    p, st_p = x.parameter(t0, ps.parameter, st.parameter)
    u0, p = start_assignments(x.assignments, prob, x.alg, u0, p, t0)
    # Put the effective inputs in the problem before solve dispatch so scalar-type
    # changes (e.g. Float64 to Dual) retain an inferable solution type.
    tspan = sampling_tspan((t0, tinf), saveat)
    segment = segment_problem(prob; u0 = u0, p = p, tspan)
    sol = solve(segment, x.alg; segment_save_options(prob, save_options, tspan)...)
    sol = pad_failed_segment!(sol, t0, tinf, get(save_options, :saveat, ()))
    next_st = merge(st, (; initialcondition = st_ic, parameter = st_p))
    # Parameters can first introduce AD scalars in the solve, after the initial
    # (possibly empty) residual vector has already been constructed.
    residual_type = promote_type(eltype(variable_residuals), eltype(terminal_state(sol)))
    residuals = residual_type === eltype(variable_residuals) ? variable_residuals : residual_type.(variable_residuals)
    return buffered_solve(x, prob, sol, nothing, residuals, ps, next_st, tstops[2:end], save_options)
end

# DAEs solve through `init`/`solve!` and carry the integrator, with its final
# derivative, into the next segment (see solve_dae_segment); the algebraic initial states are
# lifted optimization variables, so the problem's own du0 seeds the first segment. That du0
# is a startup guess and need not be consistent with the initial control: with `NoInit()` the
# BDF solvers (DFBDF, DABDF2, DImplicitEuler) return bit-identical solutions for any du0.
@inline function solve_problems(::EnsembleSerial, x::ShootingLayer, prob::SciMLBase.AbstractDAEProblem, ps, st, tstops)
    t0, tinf = tstops[1:2]
    saveat = get(st, :saveat, nothing)
    save_options = isnothing(saveat) ? (;) : (; saveat)
    (u0, variable_residuals), st_ic = x.initialcondition(
        (prob.u0, t0), ps.initialcondition, st.initialcondition;
        matching = t0 != first(prob.tspan)
    )
    p, st_p = x.parameter(t0, ps.parameter, st.parameter)
    u0, p = start_assignments(x.assignments, prob, x.alg, u0, p, t0)
    tspan = sampling_tspan((t0, tinf), saveat)
    sol, carry = solve_dae_segment(nothing, prob, x.alg, u0, prob.du0, p, tspan, save_options)
    sol = pad_failed_segment!(sol, t0, tinf, get(save_options, :saveat, ()))
    next_st = merge(st, (; initialcondition = st_ic, parameter = st_p))
    residual_type = promote_type(eltype(variable_residuals), eltype(terminal_state(sol)))
    residuals = residual_type === eltype(variable_residuals) ? variable_residuals : residual_type.(variable_residuals)
    return buffered_solve(x, prob, sol, carry, residuals, ps, next_st, tstops[2:end], save_options)
end

# Solver options of one segment. Without a layer `saveat`, the problem's own `saveat`
# keyword applies to every segment. Each segment saves both endpoints.
#
# Adjoint sensitivity methods (SciMLSensitivity) evaluate their forward solution at every
# `saveat` point, also outside the segment and without `save_start`, and they interpolate
# (or, for `QuadratureAdjoint`, integrate along) that forward solution. The saved points are
# therefore restricted to the segment and include its endpoints, and `save_everystep` and
# `dense` are left to the solver: with a nonempty `saveat`, plain solves default to
# `save_everystep = false, dense = false`.
#
# A problem-level `save_everystep` or `dense` would give every segment its own step grid and
# so a trajectory whose indices depend on the parameters (and, under an adjoint, differ from
# the plain solve, since the adjoint interpolates onto `saveat`). They are removed from the
# segment problem rather than overridden with solve keywords: keywords would also reach the
# adjoint's forward solve, which needs its default dense, every-step solution.
function segment_problem(prob; kwargs...)
    return remake(prob; kwargs..., kwargs = without_step_options(NamedTuple(prob.kwargs)))
end
# Filtering the key tuple keeps the keyword `NamedTuple` (and so the problem type) inferable.
without_step_options(options::NamedTuple) =
    NamedTuple{filter(key -> key ∉ (:save_everystep, :dense), keys(options))}(options)

function segment_save_options(prob, save_options, tspan)
    saveat = get(save_options, :saveat, get(prob.kwargs, :saveat, ()))
    return (; save_start = true, save_end = true, saveat = segment_saveat(saveat, tspan))
end
segment_saveat(saveat::Number, tspan) = saveat
function segment_saveat(saveat, tspan)
    t0, t1 = tspan
    inner = [t for t in saveat if t0 < t < t1]
    return vcat(t0, inner, t1)
end
ChainRulesCore.@non_differentiable segment_saveat(saveat, tspan)

sampling_tspan(tspan, ::Nothing) = tspan
function sampling_tspan(tspan, samples)
    T = promote_type(typeof(first(tspan)), eltype(samples))
    return (convert(T, first(tspan)), convert(T, last(tspan)))
end

get_du0(::Any, ::Any) = nothing
function get_du0(prob::SciMLBase.AbstractDAEProblem, sol)
    isnothing(sol.du) || return sol.du[end]
    # DFBDF can omit derivative history. The next segment then starts from the
    # problem's du0, which only an initialization that recomputes it makes consistent.
    recomputes_du0(prob) || throw(
        ArgumentError(
            "DAE segment handoff without saved derivatives needs an initialization that recomputes du0; " *
                "set e.g. initializealg = BrownFullBasicInit() on the DAEProblem."
        )
    )
    return nothing
end
function recomputes_du0(prob)
    alg = get(prob.kwargs, :initializealg, nothing)
    alg isa Union{SciMLBase.NoInit, SciMLBase.CheckInit} && return false
    # The default only recomputes through symbolic initialization data.
    return !isnothing(alg) || SciMLBase.has_initialization_data(prob.f)
end

function internal_solve(prob::SciMLBase.AbstractSciMLProblem, alg::SciMLBase.AbstractSciMLAlgorithm, sol::SciMLBase.AbstractSciMLSolution, u0, p, tspan, save_options)
    du0 = get_du0(prob, sol)
    span = sampling_tspan(tspan, get(save_options, :saveat, nothing))
    # Set the span in the problem: adjoint sensitivity methods ignore a `tspan` keyword.
    return internal_solve_with_du0(segment_problem(prob; tspan = span), alg, u0, p, span, du0, segment_save_options(prob, save_options, span))
end

# Keep both sides of segment boundaries; reduce continuous handoffs when assembling the trajectory.
internal_solve_with_du0(prob, alg, u0, p, tspan, ::Nothing, save_options) =
    solve(prob, alg; u0, p, save_options...)
internal_solve_with_du0(prob, alg, u0, p, tspan, du0, save_options) =
    solve(prob, alg; u0, du0, p, save_options...)

# One shooting segment: solve it and return the carrier for the next segment
# (`nothing` for problems that need none).
@inline function segment_solve(prob, alg, prev_sol, carry, u0, p, tspan, save_options)
    return internal_solve(prob, alg, prev_sol, u0, p, tspan, save_options), nothing
end
@inline function segment_solve(prob::SciMLBase.AbstractDAEProblem, alg, prev_sol, carry, u0, p, tspan, save_options)
    span = sampling_tspan(tspan, get(save_options, :saveat, nothing))
    du0 = handoff_du0(prob, prev_sol, carry)
    return solve_dae_segment(carry, prob, alg, u0, du0, p, span, handoff_options(prob, save_options))
end

# The derivative handed over at a control switch is generally inconsistent with the
# new controls. Initializations that recompute du0 make it consistent again. Otherwise
# (`NoInit`, `CheckInit`, or the default without initialization data) later segments
# start from it as is, without a consistency check that would fail at every switch:
# the BDF solvers only use du0 as a starting guess.
handoff_options(prob, save_options) =
    recomputes_du0(prob) ? save_options : merge(save_options, (; initializealg = SciMLBase.NoInit()))

# The next segment's du0 is the integrator's derivative at the end of the previous
# one. Solvers that expose none fall back to the saved derivatives.
handoff_du0(prob, prev_sol, ::Nothing) = get_du0(prob, prev_sol)
# `integ.du` is overwritten in place by every later restart of the same integrator, so the
# handoff must copy it: the reverse pass reads each segment's `du0` after all segments ran.
handoff_du0(prob, prev_sol, integ) = isnothing(integ.du) ? get_du0(prob, prev_sol) : copy(integ.du)

# BDF-type DAE solvers restart at every segment (control switch) and carry no
# derivative history in the solution (sol.du === nothing), so the consistent du0
# of the next segment must come from the previous segment's integrator. Solving
# through `init`/`solve!` exposes the integrator's final derivative `integ.du`,
# which keeps the handoff consistent without a nonlinear re-initialization per
# switch. The integrator is also the carrier between segments: restarting it with
# `reinit!` skips rebuilding its caches, Newton solver and Jacobian configuration,
# about half of a segment's cost. Returns the solution and the integrator.
function solve_dae_segment(::Nothing, prob, alg, u0, du0, p, tspan, save_options)
    segment = remake(prob; u0, du0, p, tspan)
    integ = SciMLBase.init(
        segment, alg; save_everystep = false, dense = false,
        save_start = true, save_end = true, save_options...
    )
    return finish_dae_segment!(integ), integ
end
function solve_dae_segment(integ, prob, alg, u0, du0, p, tspan, save_options)
    # The integrator's caches are typed by the scalar types of the first segment.
    # A segment with other types (e.g. a first segment without AD scalars) gets a new one.
    restartable(integ, u0, p, tspan) ||
        return solve_dae_segment(nothing, prob, alg, u0, du0, p, tspan, save_options)
    integ.p = p
    # The integrator's step limits were derived from its first segment's time span and
    # `reinit!` keeps them; a fresh solve of this segment would use its own.
    integ.opts.dtmax = segment_dtmax(prob, integ, tspan)
    # `reinit!` reads `integ.du`: the solver's first step starts from it, and an
    # initialization that recomputes du0 refines it, so it is set before.
    copyto!(integ.du, du0)
    SciMLBase.reinit!(
        integ, u0; t0 = first(tspan), tf = last(tspan), erase_sol = true,
        reinit_dae = recomputes_du0(prob)
    )
    return finish_dae_segment!(integ), integ
end

# Largest step: the user's `dtmax` if given, else the segment length, as for a fresh solve.
function segment_dtmax(prob, integ, tspan)
    dtmax = get(prob.kwargs, :dtmax, abs(last(tspan) - first(tspan)))
    return convert(typeof(integ.opts.dtmax), dtmax)
end

# An out-of-place problem with immutable states (e.g. `SVector`) has an immutable
# `integ.du`, which cannot be overwritten in place; such segments get a new integrator.
restartable(integ, u0, p, tspan) =
    supports_restart(integ) && Base.ismutable(integ.du) && typeof(integ.u) === typeof(u0) && typeof(integ.p) === typeof(p) &&
    typeof(integ.t) === typeof(first(tspan)) && !isnothing(integ.du)

# Restarting needs `reinit!` with a new end time and without re-initialization, as
# OrdinaryDiffEq integrators provide. Others (e.g. Sundials' IDA) get a new integrator
# per segment, which still hands over the final derivative.
supports_restart(integ) =
    hasmethod(SciMLBase.reinit!, Tuple{typeof(integ), typeof(integ.u)}, (:t0, :tf, :erase_sol, :reinit_dae))

# A restarted integrator erases and refills its solution, so each segment keeps an
# independent copy of the saved states and times.
function finish_dae_segment!(integ)
    sol = SciMLBase.solve!(integ)
    return SciMLBase.build_solution(
        sol.prob, sol.alg, copy(sol.t), RecursiveArrayTools.recursivecopy(sol.u);
        retcode = sol.retcode, stats = sol.stats
    )
end

# Reverse mode must not trace `init`/`solve!` (it would differentiate the BDF
# stepping and its Newton Jacobian AD). The forward pass keeps the integrator
# route for the carried derivative; the pullback re-enters the ordinary `solve`
# through the caller's AD, which reaches the sensitivity rule for DAE problems.
# Those rules differentiate with respect to `u0` and `p` only. That is the
# complete dependence: the converged solution of a consistent index-1 DAE is
# fixed by (u0, p), and `du0` is just the derivative guess that starts the
# integrator. The carried integrator is therefore returned without a tangent.
function ChainRulesCore.rrule(
        config::RuleConfig{>:HasReverseMode}, ::typeof(solve_dae_segment),
        carry, prob, alg, u0, du0, p, tspan, save_options
    )
    result = solve_dae_segment(carry, prob, alg, u0, du0, p, tspan, save_options)
    pullback = segment_pullback(
        dense_pullback_route(alg, prob, u0, p), config, result, prob, alg, u0, du0, p, tspan, save_options
    )
    return result, pullback
end

# Segments with at most this many inputs (states plus parameters) are differentiated by
# a dense forward-mode Jacobian when ForwardDiff is loaded (see
# `CorleoneForwardDiffExtension`). There is no limit by default: the generic route
# cannot differentiate BDF DAE segments with more than 100 inputs, because
# SciMLSensitivity then defaults to `ReverseDiffAdjoint`, and the solver's Newton
# cache does not accept ReverseDiff-tracked values. The dense Jacobian still works
# there and only costs more forward-mode chunks.
const DENSE_SEGMENT_JACOBIAN_MAX = Ref(typemax(Int))

# The dense pullback re-solves the segment with `ForwardDiff.Dual` inputs, so it needs a
# solver that accepts dual numbers, which `SciMLBase.allows_arbitrary_number_types`
# reports. OrdinaryDiffEq's algorithms do; others (e.g. Sundials' `IDA`, which only
# integrates `Float64`) take the generic route. A solver package can override this
# trait for its algorithm type.
supports_dense_pullback(alg) = SciMLBase.allows_arbitrary_number_types(alg)

dense_pullback_route(alg, prob, u0, p) =
    supports_dense_pullback(alg) ? dense_segment_jacobian(prob, u0, p) : Val(false)

# Whether a segment's pullback is a dense Jacobian: the extension overrides this for
# plain vectors, so the default is the generic route. A `sensealg` set on the problem
# always selects the generic route, which honors it.
dense_segment_jacobian(prob, u0, p) = Val(false)

function segment_pullback(
        ::Val{false}, config, result, prob, alg, u0, du0, p, tspan, save_options
    )
    function solve_dae_segment_pullback(Δ)
        Δsol = Δ isa AbstractZero ? Δ : Δ[1]
        Δsol isa AbstractZero && return ntuple(_ -> NoTangent(), 9)
        # `du0` is not a differentiable `solve` keyword, so it travels in the problem.
        segment = remake(prob; du0, tspan)
        _, back = rrule_via_ad(config, solve_u0_p, segment, alg, u0, p, save_options)
        Δ_ = back(Δsol)
        # Arguments of `solve_u0_p`: (f, segment, alg, u0, p, save_options).
        return NoTangent(), NoTangent(), NoTangent(), NoTangent(), Δ_[4], NoTangent(), Δ_[5], NoTangent(), NoTangent()
    end
    return solve_dae_segment_pullback
end

solve_u0_p(segment, alg, u0, p, save_options) =
    solve(segment, alg; u0, p, save_everystep = false, dense = false, save_start = true, save_end = true, save_options...)

# A failed segment (e.g. DAE initialization failure) may save only its initial
# point; an integrator that exhausted its iterations still saves its last computed
# step. Fill every expected saved time the failed segment did not reach with NaN
# states, so the assembled trajectory keeps the prepared time grid (compiled
# expressions never index past the end of a short trajectory) while objectives
# turn nonfinite instead of scoring repeated states as integrated.
#
# `expected` lists additional expected saved times (e.g. experiment saveat),
# which may span multiple segments. The saved time grid must be compatible with the caller's
# prepared grid; reached values are kept verbatim, so only missing times are appended.
function pad_failed_segment!(sol, t0, t1, expected = ())
    if !SciMLBase.successful_retcode(getproperty(sol, :retcode)) && sol.t isa Vector
        for t in pad_missing_times(sol, t1, expected)
            push!(sol.t, t)
            push!(sol.u, fill!(similar(last(sol.u)), NaN))
        end
    end
    return sol
end

function pad_missing_times(sol, t1, expected)
    t_end = last(sol.t)
    missing = sort!(eltype(sol.t)[t for t in expected if t_end < t < t1])
    t_end < t1 && push!(missing, t1)
    return missing
end

# Zygote traces `push!` into the solution arrays and rejects array mutation, so
# gradient handling for the pad cannot be traced through; it needs an explicit
# rule. Padded state entries are constant NaN, so they carry no cotangent, and a
# padded time entry is the corresponding argument value. The cotangent formats follow SciMLBase: solution cotangents are
# `RecursiveArrayTools.DiffEqArray`s or `Tangent`s with `:u`/`:t` fields. The
# unknown-format fallback zeroes the failure point's contribution, keeping AD
# working.
function ChainRulesCore.rrule(::typeof(pad_failed_segment!), sol, t0, t1, expected)
    n_pre = sol.t isa Vector ? length(sol.t) : 0
    padded = pad_failed_segment!(sol, t0, t1, expected)
    n_pushed = sol.t isa Vector ? length(sol.t) - n_pre : 0
    function pad_failed_segment_pullback(Δsol)
        if n_pushed == 0 || Δsol isa AbstractZero
            # No pad applied or no information flowing in; identity or zeros.
            return ChainRulesCore.NoTangent(), Δsol, ChainRulesCore.ZeroTangent(), ChainRulesCore.ZeroTangent(), ChainRulesCore.ZeroTangent()
        end
        if Δsol isa RecursiveArrayTools.AbstractVectorOfArray
            Δu, Δt = Δsol.u, Δsol.t
            rebuild = (u, t) -> RecursiveArrayTools.DiffEqArray(u, t)
        elseif Δsol isa ChainRulesCore.Tangent
            # Partial struct cotangents: missing fields read as ZeroTangent.
            Δu, Δt = Δsol.u, Δsol.t
            # NamedTuple primals take a plain NamedTuple cotangent (constructing a
            # `Tangent` of a NamedTuple with partial fields is unsupported); other
            # structs rebuild a full `Tangent` with the missing fields zeroed.
            if sol isa NamedTuple
                rebuild = (u, t) -> (; u = u, t = t)
            else
                rebuild = (u, t) -> ChainRulesCore.Tangent{typeof(sol)}(; u = u, t = t)
            end
        else
            return ChainRulesCore.NoTangent(), ChainRulesCore.ZeroTangent(), ChainRulesCore.ZeroTangent(), ChainRulesCore.ZeroTangent(), ChainRulesCore.ZeroTangent()
        end
        # Padded states are constants, so their cotangents are dropped; time
        # cotangents of the pad belong to the padded-in argument times (t1 last),
        # while the original time cotangents pass on.
        n = length(sol.t) - n_pushed
        t1_cot = ChainRulesCore.ZeroTangent()
        t_cot = Δt
        if !(Δt isa AbstractZero)
            t1_cot = Δt[n + n_pushed]
            t_cot = collect(Δt[i] for i in 1:n)
        end
        u_cot = Δu
        if !(Δu isa AbstractZero)
            u_cot = collect(Δu[i] for i in 1:n)
        end
        return ChainRulesCore.NoTangent(), rebuild(u_cot, t_cot), ChainRulesCore.ZeroTangent(), t1_cot, ChainRulesCore.ZeroTangent()
    end
    return padded, pad_failed_segment_pullback
end


function mkbuffer(::T, vec::AbstractArray) where {T}
    buffer = similar(vec, T)
    return is_extension_loaded(Val{:Zygote}()) ? wrapbuffer(buffer) : buffer
end

function wrapbuffer end # Implemented by the Zygote extension.

unwrapbuffer(x) = x

function buffered_solve(x::ShootingLayer, prob, sol::T, carry, res::R, ps, st, tstops, save_options) where {T, R}
    solbuff = mkbuffer(sol, tstops)
    solbuff[1] = sol
    resbuff = mkbuffer(res, tstops)
    resbuff[1] = res
    return buffered_solve!(solbuff, x, prob, resbuff, carry, ps, st, tstops, save_options)
end

"""
$(SIGNATURES)

Return the final state from a time-series solution, a sequence of saved states,
or a matrix whose columns are saved states. Supports solver and AD return formats.
"""
terminal_state(sol::SciMLBase.AbstractTimeseriesSolution) = last(sol.u)
terminal_state(sol::Base.AbstractVecOrTuple) = last(sol)
terminal_state(sol::AbstractArray) = sol[:, end]

@inline function buffered_solve!(sols, x::ShootingLayer, prob, res, carry, ps, st, tstops, save_options)
    @inbounds for i in Base.OneTo(length(tstops) - 1)
        (u0, res[i + 1]), st_ic = x.initialcondition((terminal_state(sols[i]), tstops[i]), ps.initialcondition, st.initialcondition)
        p, st_p = x.parameter(tstops[i], ps.parameter, st.parameter)
        u0, p = apply_assignments(x.assignments, u0, p, tstops[i])
        tspan = (tstops[i], tstops[i + 1])
        solution, carry = segment_solve(prob, x.alg, sols[i], carry, u0, p, tspan, save_options)
        sols[i + 1] = pad_failed_segment!(solution, tspan..., get(save_options, :saveat, ()))
        st = merge(st, (; initialcondition = st_ic, parameter = st_p))
    end
    return unwrapbuffer(sols), unwrapbuffer(res), st
end

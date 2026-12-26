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

get_lower_bound(layer::ShootingLayer, ps, st = nothing) = shooting_parameter_bounds(
    get_lower_bound, (child, cache, sym) -> first(internal_bounds(collection_transform(child), get_bounds(cache, sym))), layer, ps, st
)
get_upper_bound(layer::ShootingLayer, ps, st = nothing) = shooting_parameter_bounds(
    get_upper_bound, (child, cache, sym) -> last(internal_bounds(collection_transform(child), get_bounds(cache, sym))), layer, ps, st
)
get_integrality(layer::ShootingLayer, ps, st = nothing) =
    shooting_parameter_bounds(get_integrality, shooting_integrality, layer, ps, st)

# Integer values are only meaningful when the optimizer sees natural values.
function shooting_integrality(child, cache, sym)
    is_integer_variable(cache, sym) || return false
    collection_transform(child) isa BoundedTransform ||
        throw(ArgumentError("Integer parameter $sym requires the identity (bounded) transform; the optimizer sees transformed values."))
    return true
end

# `select(child, cache, sym)` gives each scheduled value's entry for its symbol.
function shooting_parameter_bounds(operation, select, layer, ps, st)
    # Build the parameter tree through the same generic Lux recursion. Applying
    # symbolic metadata is the only ShootingLayer-specific part of this protocol.
    bounds = container_parameter_bounds(operation, layer, ps, st, (:initialcondition, :parameter))
    variable_bounds = symbolic_parameter_bounds(
        bounds.initialcondition.initialconditions,
        layer.sys, variable_symbols(layer.sys), select, layer.initialcondition.initialconditions
    )
    parameter_bounds = symbolic_parameter_bounds(
        bounds.parameter.parameters,
        layer.sys, parameter_symbols(layer.sys), select, layer.parameter.parameters
    )
    return merge(
        bounds, (;
            initialcondition = merge(bounds.initialcondition, (; initialconditions = variable_bounds)),
            parameter = merge(bounds.parameter, (; parameters = parameter_bounds)),
        )
    )
end

# Parameter blocks carry their bounds in their transform rather than in symbolic metadata.
struct BlockBounds{B}
    bounds::B
end
get_bounds(cache::BlockBounds, ::Nothing) = cache.bounds
is_integer_variable(::BlockBounds, ::Nothing) = false

function symbolic_parameter_bounds(template::NamedTuple, cache, symbols, select, layers)
    names = keys(template)
    fields = map(names) do name
        child = layers[name]
        if child isa VectorParameter
            cache = BlockBounds(get_bounds(child.parameter.transform))
            return parameter_bound_tree(template[name], select(child, cache, nothing))
        end
        is_block_layer(child) && return template[name]
        if child isa Union{InitialCondition, PiecewiseConstant} && child.parameter isa NamedTuple
            inner_names = keys(template[name].parameter)
            inner = NamedTuple{inner_names}(
                map(inner_names) do variable
                    sym = only(filter(sym -> Symbol(sym) == variable, symbols))
                    parameter_bound_tree(template[name].parameter[variable], select(child.parameter[variable], cache, sym))
                end
            )
            return merge(template[name], (; parameter = inner))
        end
        sym = only(filter(sym -> Symbol(sym) == name, symbols))
        parameter_bound_tree(template[name], select(child, cache, sym))
    end
    return NamedTuple{names}(fields)
end

"""
$(SIGNATURES)

Count scalar state and parameter matching residuals for the cached segment grid in
`st.timestops`, without running the model. Each tunable initial condition contributes
one residual at each matching segment start strictly after the global problem
start. Assignments at the global start are free initial values. Each inserted
interval of a tunable parameter adds one matching residual,
counted once regardless of other segment boundaries within that interval. Original
parameter switches, fixed assignments, and resets at the final endpoint contribute none.

The count uses scheduling metadata in Lux state; `ps` may be `nothing`. Refresh
`st.timestops` after changing schedules, then recompute this count before allocating
optimizer constraint buffers. This discrete metadata calculation is not differentiated.
"""
get_number_of_shooting_constraints(layer::ShootingLayer, ps, st) =
    shooting_constraint_count(layer.initialcondition, layer.parameter, layer.problem, st)

function shooting_constraint_count(initialcondition, parameter, problem, st)
    n = 0
    for name in keys(initialcondition.initialconditions)
        ic = initialcondition.initialconditions[name]
        ic isa InitialCondition || continue
        state = st.initialcondition.initialconditions[name]
        for i in firstindex(st.timestops):(lastindex(st.timestops) - 1)
            st.timestops[i] == first(problem.tspan) && continue
            n += resets_variable(ic, state, st.timestops[i]) * number_of_tunable_collections(ic.parameter)
        end
    end
    return n + number_of_parameter_constraints(parameter, st.parameter)
end

ChainRulesCore.@non_differentiable get_number_of_shooting_constraints(layer, ps, st)

"""
$(SIGNATURES)

Split tunable parameter intervals at interior full-state resets and return updated
`(ps, st)` for the same layer. New interval values duplicate the previously active
value. Their right-hand interval indices are recorded in `st`'s per-parameter
`lookup.inserted` vectors, for subsequent parameter matching constraints.

Existing parameter switches remain unconstrained, and fixed parameters are unchanged.
Repeated calls do not insert additional entries. The input arrays and layer are
retained unchanged; changed parameter arrays and lookup grids are newly allocated,
and affected lookup caches are cleared. Segment boundaries are read from the current
initial-condition schedules and the stored problem span; the returned state's cached
timestops are refreshed. No solve, initialization, or constraint construction occurs.

The layer's setup dimensions remain unchanged. Use the returned parameters to size
optimizer storage and query bounds; calling setup again restores the original layout.
"""
function add_parameter_segments!(layer::ShootingLayer, ps, st)
    tstops = get_timestops(layer, nothing, st)
    blocks = shooting_ranges(layer, st, tstops)
    times = [tstops[first(block)] for block in blocks[2:end]]
    isempty(times) && return ps, merge(st, (; timestops = tstops))
    parameters, state = add_parameter_segments!(layer.parameter, ps.parameter, st.parameter, times)
    next_ps = replace_parameter_fields(ps, (; parameter = parameters))
    next_st = merge(st, (; parameter = state, timestops = tstops))
    return next_ps, next_st
end

"""
    adapt_timegrid!(layer::ShootingLayer, ps, st, pairs...; interpolation = :constant, extrapolation = :constant)

Move controls to new time grids and return `(new_ps, new_st)` for the same layer.
Each pair is `parameter => grid`: the parameter as a `Symbol`, symbolic variable or
original index, and the new sorted switching times strictly inside the problem
time span (`nothing` or an empty grid gives one constant value). A grid of `n`
times stores `n + 1` values. The inputs and the layer are not modified.

Each new interval takes the old control's value at the interval midpoint:

- `interpolation = :constant` uses the value of the old interval containing the
  midpoint, so refining a grid reproduces the old control exactly.
- `interpolation = :linear` interpolates linearly between the old values placed
  at their interval midpoints. Outside the first and last old midpoints,
  `extrapolation = :constant` holds the end value and `:linear` extends the end
  slope. Results are rounded for integer parameters and clipped to the bounds of
  identity-transformed parameters. Other transforms interpolate internal values.

`extrapolation` has no effect with constant interpolation, since the old control
covers the whole time span. Parameters that share a time grid (for example all
untimed parameters) are stored together; supply the same grid for every member
of such a group. Fixed (`Constant`) parameters are resampled the same way.
Adapted groups lose their parameter matching equalities; if any were inserted by
[`add_parameter_segments!`](@ref), segments are inserted again on the new grids.
`st.timestops` is refreshed. Rebuild optimization problems afterwards.
"""
function adapt_timegrid!(
        layer::ShootingLayer, ps, st, pairs::Pair...;
        interpolation::Symbol = :constant, extrapolation::Symbol = :constant
    )
    interpolation in (:constant, :linear) || throw(ArgumentError("interpolation must be :constant or :linear, got :$interpolation."))
    extrapolation in (:constant, :linear) || throw(ArgumentError("extrapolation must be :constant or :linear, got :$extrapolation."))
    isempty(pairs) && return ps, st
    tspan = layer.problem.tspan
    parameter = layer.parameter
    names = keys(parameter.parameters)
    grids = Dict{Int, Any}()
    named = Dict{Int, Set{Int}}()
    for (key, grid) in pairs
        index = timegrid_parameter_index(layer.sys, key)
        group = findfirst(members -> index in members, parameter.indices)
        isnothing(group) && throw(ArgumentError("Parameter $key has no time grid in this layer."))
        normalized = normalize_timegrid(grid, tspan)
        haskey(grids, group) && !isequal(grids[group], normalized) &&
            throw(ArgumentError("Parameters sharing a time grid must receive the same new grid; $key differs."))
        grids[group] = normalized
        push!(get!(named, group, Set{Int}()), index)
    end
    symbols = parameter_symbols(layer.sys)
    for (group, members) in named
        missing_members = setdiff(parameter.indices[group], members)
        isempty(missing_members) || throw(
            ArgumentError(
                "Parameters $(join(map(i -> parameter_name(layer.sys, symbols, i), parameter.indices[group]), ", ")) share one time grid; " *
                    "also supply $(join(map(i -> parameter_name(layer.sys, symbols, i), missing_members), ", ")) with the same grid."
            )
        )
    end
    segmented = any(name -> !isempty(grid_lookup_state(parameter.parameters[name], st.parameter.parameters[name]).inserted), names)
    resample = (values, plan, collection, member) -> resample_control(layer.sys, symbols, values, plan, collection, member, interpolation)
    updated = map(enumerate(names)) do (group, name)
        child, child_ps, child_st = parameter.parameters[name], getproperty(ps.parameter.parameters, name), st.parameter.parameters[name]
        haskey(grids, group) || return child_ps, child_st
        plan_for = old -> timegrid_plan(old, grids[group], tspan, interpolation, extrapolation)
        return adapt_parameter_grid(child, child_ps, child_st, grids[group], plan_for, resample, name)
    end
    parameters = NamedTuple{names}(map(first, Tuple(updated)))
    states = NamedTuple{names}(map(last, Tuple(updated)))
    next_parameter_ps = replace_parameter_fields(ps.parameter, (; parameters))
    next_ps = replace_parameter_fields(ps, (; parameter = next_parameter_ps))
    next_st = merge(st, (; parameter = merge(st.parameter, (; parameters = states))))
    next_st = merge(next_st, (; timestops = get_timestops(layer, nothing, next_st)))
    segmented && return add_parameter_segments!(layer, next_ps, next_st)
    return next_ps, next_st
end

function timegrid_parameter_index(sys, key)
    key isa Integer && return Int(key)
    if is_variable(sys, key) || (key isa Symbol && any(sym -> Symbol(sym) == key, variable_symbols(sys)))
        throw(ArgumentError("$key is a state; only parameters and controls have time grids."))
    end
    index = is_parameter(sys, key) ? parameter_index(sys, key) : nothing
    if isnothing(index) && key isa Symbol
        position = findfirst(sym -> Symbol(sym) == key, parameter_symbols(sys))
        index = isnothing(position) ? nothing : parameter_index(sys, parameter_symbols(sys)[position])
    end
    index isa Integer || throw(ArgumentError("Unknown parameter $key."))
    return Int(index)
end

parameter_name(sys, symbols, index) = Symbol(only(filter(sym -> parameter_index(sys, sym) == index, symbols)))

function normalize_timegrid(grid, (t0, tf))
    (isnothing(grid) || isempty(grid)) && return nothing
    times = collect(float.(grid))
    issorted(times) && allunique(times) || throw(ArgumentError("Time grids must be sorted and contain unique times."))
    all(t -> t0 < t < tf, times) || throw(DomainError(times, "New switching times must lie strictly inside the time span ($t0, $tf)."))
    return times
end

# Intervals of a switching grid, clipped to the time span. Old grids may contain
# switching times outside the span; those intervals are never active.
function timegrid_intervals(grid, (t0, tf))
    isnothing(grid) && return [(t0, tf)]
    bounds = vcat(-Inf, grid, Inf)
    return [(clamp(bounds[k], t0, tf), clamp(bounds[k + 1], t0, tf)) for k in 1:(length(grid) + 1)]
end

function timegrid_plan(old, new, tspan, interpolation, extrapolation)
    midpoints = [(a + b) / 2 for (a, b) in timegrid_intervals(new, tspan)]
    if interpolation === :constant
        return [(k, k, 0.0) for k in (lookup!(nothing, old, m) for m in midpoints)]
    end
    intervals = timegrid_intervals(old, tspan)
    active = findall(((a, b),) -> b > a, intervals)
    nodes = [(intervals[k][1] + intervals[k][2]) / 2 for k in active]
    length(active) == 1 && return fill((only(active), only(active), 0.0), length(midpoints))
    return map(midpoints) do m
        i = clamp(searchsortedlast(nodes, m), 1, length(nodes) - 1)
        w = (m - nodes[i]) / (nodes[i + 1] - nodes[i])
        if extrapolation === :constant
            w <= 0 && return (active[i], active[i], 0.0)
            w >= 1 && return (active[i + 1], active[i + 1], 0.0)
        end
        return (active[i], active[i + 1], w)
    end
end

function resample_control(sys, symbols, values, plan, collection, member, interpolation)
    resampled = resample_values(values, plan)
    interpolation === :constant && return resampled
    sym = only(filter(sym -> Symbol(sym) == member, symbols))
    is_integer_variable(sys, sym) && (resampled = round.(resampled))
    transform = collection_transform(collection)
    transform isa BoundedTransform || return resampled
    lower, upper = internal_bounds(transform, get_bounds(sys, sym))
    return clamp.(resampled, lower, upper)
end

optimization_grid(layer::ShootingLayer, st, timepoints) = expression_evaluation_grid(layer, st, timepoints)
optimization_schedule(::ShootingLayer, st) = st.timestops
optimization_state(::ShootingLayer, st, grid) = merge(st, (; timestops = grid))
optimization_prediction(layer::ShootingLayer, ps, st, grid) = first(layer((layer.problem, grid), ps, st))

function trajectory_objective(layer::ShootingLayer, loss)
    if isnothing(loss)
        symbols = Tuple(quadrature_symbols(layer.sys))
        isempty(symbols) && throw(ArgumentError("Supply an objective or declare quadrature states."))
        return sum ∘ getsym(layer.sys, symbols) ∘ terminal_optimization_sample
    elseif loss isa Union{Symbol, Integer}
        return getsym(layer.sys, loss) ∘ terminal_optimization_sample
    end
    return loss
end

# Arbitrary dynamics may couple all states. Propagate their combined dependency
# set through each integration segment, retaining precision at scheduled resets.
# `series_times` are the saved trajectory times, with both sides of saved resets.
# When supplied, `state_samples[k]` holds per-state dependencies of saved sample k:
# a segment start reads only its outgoing (reset) values, later samples read the
# segment's combined set. It is nothing if the times do not match the schedule.
function shooting_constraint_dependencies(layer::ShootingLayer, ids, st; sample_times = nothing, series_times = nothing, hessian = false)
    layer.problem isa SciMLBase.AbstractODEProblem || throw(ArgumentError("Sparse shooting dependencies currently require an ODEProblem."))
    dependencies = [BitSet() for _ in 1:sum(length, layer.initialcondition.indices; init = 0)]
    rows = BitSet[]
    reset_rows = Vector{Union{Nothing, BitSet}}(nothing, length(dependencies))
    reset_hessian_rows = hessian ? similar(reset_rows) : nothing
    matching_hessian = BitSet[]
    states_at = Dict{Real, Vector{BitSet}}()
    # Every saved segment endpoint conservatively couples all states, so whole
    # state histories have the same union. It is only read after this walk.
    history = BitSet()
    state_series = fill(history, length(dependencies))
    state_samples = isnothing(series_times) ? nothing : Vector{Vector{BitSet}}(undef, length(series_times))
    next_sample = 1 # First saved sample not yet assigned to a segment.
    pending = 0 # A single saved sample at the previous segment end, if any.
    callback = get(layer.problem.kwargs, :callback, nothing)
    has_callbacks = callback isa SciMLBase.CallbackSet ?
        !isempty(callback.continuous_callbacks) || !isempty(callback.discrete_callbacks) : !isnothing(callback)
    f = layer.problem.f
    # Assignments can set states from parameters at any segment start.
    initializes_state = has_callbacks || !isnothing(layer.assignments) || !hasproperty(f, :initialization_data) ||
        !isnothing(f.initialization_data) || !hasproperty(f, :mass_matrix) || f.mass_matrix != LinearAlgebra.I
    for (segment, t) in enumerate(st.timestops[1:(end - 1)])
        incoming = isnothing(state_samples) ? dependencies : copy(dependencies)
        fill!(reset_rows, nothing)
        hessian && fill!(reset_hessian_rows, nothing)
        for (k, name) in enumerate(keys(layer.initialcondition.initialconditions))
            reset_dependency!(
                dependencies, reset_rows, layer.initialcondition.initialconditions[name],
                getproperty(ids.initialcondition.initialconditions, name), st.initialcondition.initialconditions[name],
                layer.initialcondition.indices[k], t, t != first(layer.problem.tspan); hessian_rows = reset_hessian_rows
            )
        end
        for i in eachindex(reset_rows)
            isnothing(reset_rows[i]) && continue
            push!(rows, reset_rows[i])
            hessian && push!(matching_hessian, reset_hessian_rows[i])
        end
        combined = active_parameter_columns(layer.parameter, ids.parameter, st.parameter, t)
        previous = nothing
        for dependency in dependencies
            if dependency !== previous
                union!(combined, dependency)
                previous = dependency
            end
        end
        query = isnothing(sample_times) ? 0 : searchsortedfirst(sample_times, t)
        saved_start = query > 0 && query <= length(sample_times) && sample_times[query] == t
        if saved_start || !isnothing(state_samples)
            # A callback initializer can mix states and parameters before the
            # first saved value. Keep that boundary conservative when present.
            outgoing = !initializes_state ?
                copy(dependencies) : fill(combined, length(dependencies))
            saved_start && (states_at[t] = outgoing)
        end
        # Published dependency sets are read-only. Resets replace vector entries,
        # so coupled states can share one set without copying its bit storage.
        dependencies = fill(combined, length(dependencies))
        stop = st.timestops[segment + 1]
        if !isnothing(state_samples)
            k = next_sample
            if k <= length(series_times) && series_times[k] == t
                # An unassigned sample at the segment start is its outgoing side.
                state_samples[k] = outgoing
                k += 1
            elseif pending > 0 && any(i -> incoming[i] !== outgoing[i], eachindex(outgoing))
                # Only one side of a reset was saved; it may be either side.
                state_samples[pending] = map(union, state_samples[pending], outgoing)
            end
            # Resets replace entries of `dependencies` in place; publish a copy.
            interior = k <= length(series_times) && t < series_times[k] <= stop ? copy(dependencies) : dependencies
            while k <= length(series_times) && t < series_times[k] <= stop
                state_samples[k] = interior
                k += 1
                series_times[k - 1] == stop && break # The next copy belongs to the next segment.
            end
            pending = k > next_sample && series_times[k - 1] == stop ? k - 1 : 0
            next_sample = k
        end
        if !isnothing(sample_times)
            first_sample = searchsortedlast(sample_times, t) + 1
            last_sample = searchsortedlast(sample_times, stop)
            if first_sample <= last_sample
                snapshot = copy(dependencies)
                for i in first_sample:last_sample
                    states_at[sample_times[i]] = snapshot
                end
            end
            # This superset includes both sides of every saved reset.
            union!(history, combined)
        end
    end
    # Saved times outside the schedule: fall back to the conservative history.
    !isnothing(state_samples) && next_sample != length(series_times) + 1 && (state_samples = nothing)
    for entry in parameter_constraint_entries(layer.parameter, ids.parameter, st.parameter)
        entry.fixed && continue
        for i in entry.inserted
            push!(rows, BitSet([Int(entry.values[i - 1]), Int(entry.values[i])]))
            hessian && push!(matching_hessian, BitSet()) # Affine parameter equality.
        end
    end
    return (; matching = rows, states_at, state_series, state_samples, matching_hessian)
end

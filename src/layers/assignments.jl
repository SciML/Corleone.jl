"""
$(TYPEDEF)

Formulas that set states and parameters from the values of other states,
parameters, and time while a [`ShootingLayer`](@ref) solves. Construct them with
`Assignments(problem, schedule)`, pass `assignments` to a [`ShootingLayer`](@ref),
or pass `assignments` to an experiment of
[`Experiments`](@ref).

A parameter assignment holds from its time until the same parameter is assigned
again. It is recomputed from the layer's parameter values at every segment start,
so its formula may read parameters and time but not states. A state assignment
applies once, at its time, after the parameter assignments of that time. State
assignments at the same time apply in the order given, and each formula reads the
values before its own group.

Assignments at time `-Inf` pre-equilibrate the layer: they apply first, and the
layer then integrates from the start of the time span under their parameter values
until the states are steady, before the assignments of the start time. Parameter
assignments at `-Inf` hold afterwards until reassigned.

# Fields
$(FIELDS)
"""
struct Assignments{B, P, C, S, E}
    "Start times of the parameter periods, sorted."
    period_times::Vector{Float64}
    "The function `(p, t) -> p` before the first period, or `nothing` without periods."
    parameter_base::B
    "One function `(p, t) -> p` per period, returning all parameters."
    periods::P
    "Times of the state assignment groups, in application order."
    state_times::Vector{Float64}
    "The function `(u, p, t) -> u` at segment starts without state groups, or `nothing` without groups."
    state_base::C
    "One function `(u, p, t) -> u` per state group, returning all states."
    states::S
    "Steady-state tolerances `(; abstol, reltol)` of the pre-equilibration, or `nothing` without one."
    equilibration::E
end

"""
    Assignments(problem, schedule; abstol = 1.0e-8, reltol = 1.0e-6)

Compile `schedule`, a collection of `time => (target => formula, ...)` pairs, for
`problem`. Targets are state or parameter symbols. A formula is a number, a symbol,
or an expression of state and parameter symbols and the independent variable;
functions are resolved in Corleone. Groups with equal times apply in the order
given. Parameter values must be a vector.

Time `-Inf`, with changes or with an empty collection, pre-equilibrates. The states
count as steady once every derivative is at most `abstol + reltol * abs(u)`, so the
problem's solver tolerances must be tighter. A pre-equilibration that does not reach
this gives `NaN` states.
"""
function Assignments(problem, schedule; sys = get_symbolic_container(problem), abstol = 1.0e-8, reltol = 1.0e-6)
    groups = [Float64(time) => collect(Pair, changes isa Pair ? (changes,) : changes) for (time, changes) in schedule]
    isempty(groups) || problem.p isa AbstractVector || throw(ArgumentError("Assignments require parameter values in a vector."))
    first_time, last_time = problem.tspan
    for (time, _) in groups
        time == -Inf || first_time <= time <= last_time ||
            throw(ArgumentError("Assignment time $time is outside the problem time span."))
    end
    equilibration = any(group -> first(group) == -Inf, groups) ? (; abstol = Float64(abstol), reltol = Float64(reltol)) : nothing
    time_symbols = Symbol.(SymbolicIndexingInterface.independent_variable_symbols(sys))
    resolve(target) = assignment_target(sys, target)
    state_groups = Pair{Float64, Vector{Pair{Int, Any}}}[]
    parameter_changes = Pair{Float64, Pair{Int, Any}}[]
    for (time, changes) in groups
        states = Pair{Int, Any}[]
        for (target, formula) in changes
            kind, index = resolve(target)
            if kind === :parameter
                any(change -> first(change) == time && first(last(change)) == index, parameter_changes) &&
                    throw(ArgumentError("Parameter $target is assigned twice at time $time."))
                push!(parameter_changes, time => (index => formula))
            else
                any(change -> first(change) == index, states) &&
                    throw(ArgumentError("State $target is assigned twice in one group at time $time."))
                push!(states, index => formula)
            end
        end
        isempty(states) || push!(state_groups, time => states)
    end
    n_states, n_parameters = length(problem.u0), length(problem.p)
    # Each period holds the latest formula of every parameter assigned so far.
    period_times = sort!(unique!(first.(parameter_changes)))
    current = Dict{Int, Any}()
    periods = map(period_times) do time
        for (t, (index, formula)) in parameter_changes
            t == time && (current[index] = formula)
        end
        body = assigned_vector(haskey(current, i) ? assignment_body(sys, current[i], time_symbols; states = false) : :(p[$i]) for i in 1:n_parameters)
        compile_assignment(:((p, t) -> $body))
    end
    states = map(state_groups) do (_, changes)
        formulas = Dict(changes)
        body = assigned_vector(haskey(formulas, i) ? assignment_body(sys, formulas[i], time_symbols; states = true) : :(u[$i]) for i in 1:n_states)
        compile_assignment(:((u, p, t) -> $body))
    end
    # Segments without an assignment pass their values through the same kind of
    # vector, so all segments share one element type.
    parameter_base = isempty(periods) ? nothing : compile_assignment(:((p, t) -> $(assigned_vector(:(p[$i]) for i in 1:n_parameters))))
    state_base = isempty(states) ? nothing : compile_assignment(:((u, p, t) -> $(assigned_vector(:(u[$i]) for i in 1:n_states))))
    return Assignments(period_times, parameter_base, Tuple(periods), first.(state_groups), state_base, Tuple(states), equilibration)
end

Assignments(problem, a::Assignments; kwargs...) = a

function assignment_target(sys, target)
    SymbolicIndexingInterface.is_variable(sys, target) && return :state, SymbolicIndexingInterface.variable_index(sys, target)
    SymbolicIndexingInterface.is_parameter(sys, target) && return :parameter, SymbolicIndexingInterface.parameter_index(sys, target)
    throw(ArgumentError("Assignment target $target is not a state or parameter."))
end

compile_assignment(expr) = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, expr)

# A vector literal of computed entries. Adding zero records every entry as a new
# scalar, so read and computed values have one type, as ReverseDiff's tracked
# scalars need; it leaves the values and other number types unchanged.
assigned_vector(entries) = Expr(:vect, (Expr(:call, GlobalRef(Base, :+), entry, 0) for entry in entries)...)

# Replace the names of a formula by indexed state and parameter values.
function assignment_body(sys, formula, time_symbols; states)
    formula isa Real && return Float64(formula)
    formula isa Expr && formula.head === :call && length(formula.args) == 2 && first(formula.args) == CLOSED_FORMULA &&
        return assignment_body(sys, last(formula.args), time_symbols; states)
    formula isa Symbol || formula isa Expr || formula isa GlobalRef ||
        throw(ArgumentError("Assignment formulas are numbers, symbols, or expressions, got $(typeof(formula))."))
    return assignment_names(sys, formula, time_symbols, states)
end
assignment_names(sys, x, time_symbols, states) = x
function assignment_names(sys, expr::Expr, time_symbols, states)
    if expr.head === :call
        head = first(expr.args)
        args = map(x -> assignment_names(sys, x, time_symbols, states), expr.args[2:end])
        head isa ParameterFunction && return parameter_function_call(head, :p, args)
        head = head isa Symbol ? GlobalRef(@__MODULE__, head) : head
        return Expr(:call, head, args...)
    end
    return Expr(expr.head, map(x -> assignment_names(sys, x, time_symbols, states), expr.args)...)
end
function assignment_names(sys, sym::Symbol, time_symbols, states)
    sym in time_symbols && return :t
    if SymbolicIndexingInterface.is_variable(sys, sym)
        states || throw(ArgumentError("Parameter assignments cannot read the state $sym."))
        return :(u[$(SymbolicIndexingInterface.variable_index(sys, sym))])
    end
    SymbolicIndexingInterface.is_parameter(sys, sym) && return :(p[$(SymbolicIndexingInterface.parameter_index(sys, sym))])
    throw(ArgumentError("Unknown name $sym in an assignment formula."))
end

# The assignments of a layer that executes them, or `nothing`.
layer_assignments(layer) = nothing
state_assignment_times(::Nothing) = ()
# Pre-equilibration (time -Inf) lies before the time span and has no segment.
state_assignment_times(a::Assignments) = filter(isfinite, a.state_times)
with_state_assignment_times(times, ::Nothing) = times
with_state_assignment_times(times, a::Assignments) = vcat(times, state_assignment_times(a))

assignment_times(::Nothing) = Float64[]
assignment_times(a::Assignments) = filter!(isfinite, sort!(unique!(vcat(a.period_times, a.state_times))))
@non_differentiable assignment_times(::Any)

# Select the function of a runtime index without widening a heterogeneous tuple.
call_assignment(fs::Tuple{}, k, args...) = throw(BoundsError(fs, k))
call_assignment(fs::Tuple, k, args...) = k == 1 ? first(fs)(args...) : call_assignment(Base.tail(fs), k - 1, args...)

assign_parameters(::Nothing, p, t) = p
function assign_parameters(a::Assignments, p, t)
    isnothing(a.parameter_base) && return p
    k = searchsortedlast(a.period_times, t)
    return k == 0 ? a.parameter_base(p, t) : call_assignment(a.periods, k, p, t)
end

assign_states(::Nothing, u, p, t) = u
function assign_states(a::Assignments, u, p, t)
    isnothing(a.state_base) && return u
    t in a.state_times || return a.state_base(u, p, t)
    return assign_state_groups(a.states, a.state_times, 1, u, p, t)
end
assign_state_groups(::Tuple{}, times, k, u, p, t) = u
function assign_state_groups(fs::Tuple, times, k, u, p, t)
    u = times[k] == t ? first(fs)(u, p, t) : u
    return assign_state_groups(Base.tail(fs), times, k + 1, u, p, t)
end

# Apply the parameter assignments active at `t`, then the state assignments at `t`.
function apply_assignments(a, u0, p, t)
    p = assign_parameters(a, p, t)
    return assign_states(a, u0, p, t), p
end

# At the start of the time span, pre-equilibrate before the start assignments.
function start_assignments(a, problem, alg, u0, p, t)
    u0 = t == first(problem.tspan) ? equilibrate(a, problem, alg, u0, p, t) : u0
    return apply_assignments(a, u0, p, t)
end

equilibrate(::Nothing, problem, alg, u0, p, t) = u0
equilibrate(a::Assignments, problem, alg, u0, p, t) = equilibrate(a.equilibration, a, problem, alg, u0, p, t)
equilibrate(::Nothing, a, problem, alg, u0, p, t) = u0
function equilibrate(tolerances::NamedTuple, a, problem, alg, u0, p, t)
    p = assign_parameters(a, p, -Inf)
    u0 = assign_states(a, u0, p, -Inf)
    steady = SciMLBase.DiscreteCallback(
        (u, _, integrator) -> is_steady(SciMLBase.get_du(integrator), u, tolerances),
        SciMLBase.terminate!; save_positions = (false, false)
    )
    callback = SciMLBase.CallbackSet(get(problem.kwargs, :callback, nothing), steady)
    sol = SciMLBase.solve(
        SciMLBase.remake(problem; u0, p, tspan = (t, oftype(t, Inf))), alg;
        callback, save_everystep = false, save_start = false, save_end = true
    )
    u = last(sol.u)
    return sol.retcode == SciMLBase.ReturnCode.Terminated ? u : u .* oftype(t, NaN)
end
function is_steady(du, u, tolerances)
    return all(abs(du[i]) <= tolerances.abstol + tolerances.reltol * abs(u[i]) for i in eachindex(u, du))
end

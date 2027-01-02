"""
$(TYPEDEF)

Measurements `y` of one observed quantity at the sorted, unique times `t`. The
`selector` is a state symbol or index, a map `(u, p, t) -> y` returning a scalar,
or a scalar Julia expression such as `:(p₁ * u₁)`. Expressions use state and
parameter values at each observation time. An unprepared residual compiles an
expression on every call and is not inferred. Prepared fits compile each
expression once and retain the compiled selector for subsequent residual evaluations.
Repeated expression residuals belong in that prepared path.
The noise `σ` is `nothing` (unweighted residuals), a standard deviation of
additive normal noise as a scalar or a vector matching `y`, or a noise map that
returns the density of each measurement: a map `(ŷ, u, p, t) -> d` of the
prediction `ŷ`, or an expression `:(ŷ -> d)` that may read states, parameters,
time, and observation parameters. Densities implement DensityInterface, such as
[`CorleoneNormal`](@ref), [`CorleoneLaplace`](@ref), or Distributions.jl
distributions. Noise maps require the [`negative_log_likelihood`](@ref).

# Fields
$(FIELDS)
"""
@concrete terse struct Observation
    "The state selector, scalar observation callback, or Julia observable expression."
    selector
    "Sorted, unique observation times."
    t
    "The measured values."
    y
    "The noise scale or noise map, or `nothing` for unweighted residuals."
    σ
end

"""
$(SIGNATURES)

Construct an [`Observation`](@ref) from `selector => (t, y)` or `selector => (t, y, σ)`,
where `σ` is a standard deviation, a vector of them, or a noise map such as
`:(ŷ -> CorleoneNormal(ŷ, sd; log = true))`.
"""
function Observation((selector, data)::Pair)
    length(data) in (2, 3) || throw(ArgumentError("Observation data must contain (t, y) or (t, y, σ)."))
    t, y, σ = length(data) == 2 ? (data..., nothing) : data
    length(t) == length(y) || throw(DimensionMismatch("Expected $(length(t)) values for $selector, got $(length(y))."))
    issorted(t) && allunique(t) || throw(ArgumentError("Observation times of $selector must be sorted and unique."))
    isnothing(σ) || check_noise(σ, y, selector)
    return Observation(selector, collect(t), collect(float.(y)), σ)
end

"""
$(TYPEDEF)

The observations of one experiment. An initial state `u0` replaces the problem's
initial values of all states that are not tunable.

# Fields
$(FIELDS)
"""
@concrete terse struct Experiment
    "The observations, one per observed quantity."
    observations
    "The initial state, or `nothing` to use the problem's initial state."
    u0
    "The sorted union of all observation times."
    t
end

"""
$(SIGNATURES)

Construct an [`Experiment`](@ref) from `selector => (t, y)` or `selector => (t, y, σ)`
pairs, e.g. `Experiment(:u₁ => (t₁, y₁), :u₂ => (t₂, y₂, 0.1); u0 = [1.0, 2.0])`.
"""
function Experiment(observations::Pair...; u0 = nothing)
    isempty(observations) && throw(ArgumentError("Supply at least one observation."))
    observations = map(Observation, observations)
    t = sort!(unique!(reduce(vcat, map(observation -> observation.t, observations))))
    return Experiment(observations, u0, t)
end

n_observations(experiment::Experiment) = sum(observation -> length(observation.y), experiment.observations)

function experiment_sample_times(problem::SciMLBase.AbstractSciMLProblem, experiment::Experiment)
    t0, tf = problem.tspan
    all(t -> t0 <= t <= tf, experiment.t) ||
        throw(ArgumentError("Observation times must lie within the problem time span."))
    isnothing(experiment.u0) || length(experiment.u0) == length(problem.u0) ||
        throw(DimensionMismatch("An experiment's u0 must match the problem's state length."))
    return experiment.t
end

"""
    get_saveat(problem, samples, schedules, existing = nothing)
    get_saveat(layer::ShootingLayer, experiment, st)

Return the sorted, unique save grid combining observation `samples`, any
`existing` saved times, and solver-configured `saveat` values across `schedules`.
"""
function get_saveat(problem::SciMLBase.AbstractSciMLProblem, samples, schedules, existing = nothing)
    times = isnothing(existing) ? copy(samples) : vcat(samples, existing)
    configured = get(problem.kwargs, :saveat, ())
    if configured isa Number
        configured = reduce(vcat, map(stops -> interval_saveat(configured, times, stops), schedules))
    end
    isempty(configured) || (times = vcat(times, collect(configured)))
    return sort!(unique!(times))
end

# A scalar solver saveat is relative to the start of each shooting segment.
function interval_saveat(interval, samples, tstops)
    step = abs(interval)
    ranges = map(1:(length(tstops) - 1)) do i
        lo, hi = sampling_tspan((tstops[i], tstops[i + 1]), samples)
        (lo + step):step:hi
    end
    return reduce(vcat, ranges)
end

get_saveat(layer::ShootingLayer, experiment::Experiment, st) =
    get_saveat(layer, (experiment,), st)

function get_saveat(layer::ShootingLayer, experiments, st)
    times = reduce(vcat, map(experiment -> experiment_sample_times(layer.problem, experiment), values(experiments)))
    return get_saveat(layer.problem, times, (st.timestops,), get(st, :saveat, nothing))
end

"""
$(SIGNATURES)

Return the Lux state `st` of `layer` with observation times merged with existing
and solver-configured sampling times in `saveat`. The shooting boundaries in
`st.timestops` are preserved.
"""
function experiment_state(layer::ShootingLayer, experiment::Experiment, st)
    return merge(st, (; saveat = get_saveat(layer, experiment, st)))
end

"""
$(SIGNATURES)

Predict `experiment` from its initial state on the shooting grid in `st`, saving
the observation times prepared by [`experiment_state`](@ref).
"""
function (layer::ShootingLayer)(experiment::Experiment, ps, st)
    return layer((experiment_problem(layer, experiment), st.timestops), ps, st)
end

experiment_problem(layer, experiment) =
    isnothing(experiment.u0) ? layer.problem : remake(layer.problem; u0 = experiment.u0)
ChainRulesCore.@non_differentiable experiment_problem(::Any, ::Any)

"""
$(SIGNATURES)

Return the observation residuals `(y - ŷ) / σ` of `experiment` for its predicted
trajectory, concatenated over its observations. At a reset time, the incoming state
is observed. For expressions, `eval_module` supplies custom functions and
constants and `evaluator` selects the compilation strategy. An `Expr` selector is
compiled on every unprepared call. Prepared fits compile each expression once
and retain the compiled selector for subsequent residual evaluations.
"""
function residual(experiment::Experiment, traj; eval_module::Module = @__MODULE__, evaluator = default_evaluator())
    return residual_from_samples(nothing, experiment, traj, (), eval_module, evaluator)
end

function residual(observation::Observation, traj; eval_module::Module = @__MODULE__, evaluator = default_evaluator())
    return residual_from_samples(nothing, observation, traj, (), eval_module, evaluator)
end

function residual_from_samples(layer, experiment::Experiment, traj, values, eval_module, evaluator)
    return reduce(
        vcat, map(experiment.observations) do observation
            residual_from_samples(layer, observation, traj, values, eval_module, evaluator)
        end
    )
end

function residual_from_samples(layer, observation::Observation, traj, values, eval_module, evaluator)
    indices = observation_sample_indices(traj, observation)
    selector = sample_selector(observation.selector, traj, layer, eval_module, evaluator)
    return observation_residual(observation, traj, indices, values, selector)
end

"""
$(SIGNATURES)

Return the saved sample indices in `traj.t` corresponding to `observation.t`.
At reset times the incoming state is selected; at state-assignment times the
post-assignment state is selected. Throws `ArgumentError` if any observation
time is missing from `traj.t`. Not differentiated.
"""
function observation_sample_indices(traj, observation)
    indices = sample_indices(traj.t, observation.t, assigned_state_times(traj))
    all(!isnothing, indices) || throw(ArgumentError("Every observation time must be saved in its trajectory."))
    return indices
end

sample_selector(selector, traj, layer, eval_module, evaluator) = selector
sample_selector(selector::Expr, traj, layer, eval_module, evaluator) =
    compile_observation_expression(selector, SymbolicIndexingInterface.symbolic_container(traj), traj.t, layer, eval_module, evaluator)

"""
$(SIGNATURES)

Evaluate the residual vector `(y - ŷ) / σ` (or `y - ŷ` when `σ === nothing`) of
`observation` on `traj` at precomputed saved sample `indices`, using optional
`values` for evaluation parameters and optional precompiled `selector`.
"""
function observation_residual(observation, traj, indices, values = (), selector = observation.selector)
    prediction = map(k -> observe(selector, traj, k, values), indices)
    return weighted(observation.σ, observation.y, prediction)
end

weighted(::Nothing, y, prediction) = y .- prediction
weighted(σ::Union{Real, AbstractArray}, y, prediction) = (y .- prediction) ./ σ
weighted(σ, y, prediction) = no_residual_form()

"""
$(SIGNATURES)

Return the negative log-likelihood of `experiment` or `observation` for its
predicted trajectory, summed over all measurements. Every observation needs a
noise scale or model; a plain scale is the standard deviation of additive normal
noise. Each measurement `y` contributes `-logdensityof(d, y)` for its density `d`.
Unlike the squared residuals, the result includes the normalization terms, so it
supports estimated noise scales and arbitrary measurement densities. Expressions in
selectors and noise maps are compiled as for [`residual`](@ref); pass the module
that defines their density constructors as `eval_module`.
"""
function negative_log_likelihood(experiment::Experiment, traj; eval_module::Module = @__MODULE__, evaluator = default_evaluator())
    return likelihood_from_samples(nothing, experiment, traj, (), eval_module, evaluator)
end

function negative_log_likelihood(observation::Observation, traj; eval_module::Module = @__MODULE__, evaluator = default_evaluator())
    return likelihood_from_samples(nothing, observation, traj, (), eval_module, evaluator)
end

"""
$(SIGNATURES)

Return the summed negative log-likelihood of `experiments` for their predicted
trajectories, matched by position.
"""
negative_log_likelihood(experiments::Union{Tuple, NamedTuple}, trajectories::Union{Tuple, NamedTuple}) =
    sum(values(map(negative_log_likelihood, experiments, trajectories)))

function likelihood_from_samples(layer, experiment::Experiment, traj, values, eval_module, evaluator)
    return sum(
        map(experiment.observations) do observation
            likelihood_from_samples(layer, observation, traj, values, eval_module, evaluator)
        end
    )
end

function likelihood_from_samples(layer, observation::Observation, traj, values, eval_module, evaluator)
    indices = observation_sample_indices(traj, observation)
    selector = sample_selector(observation.selector, traj, layer, eval_module, evaluator)
    noise = prepare_noise(
        observation.σ, SymbolicIndexingInterface.symbolic_container(traj), traj.t, layer, eval_module, evaluator
    )
    return observation_negative_log_likelihood(observation, traj, indices, values, selector, noise)
end

"""
$(SIGNATURES)

Evaluate the negative log-likelihood contribution of `observation` on `traj` at
precomputed saved sample `indices`, using optional `values` for evaluation
parameters and optional precompiled `selector` and `noise`. Throws
`ArgumentError` if `noise === nothing`.
"""
function observation_negative_log_likelihood(
        observation, traj, indices, values = (), selector = observation.selector, noise = observation.σ
    )
    isnothing(noise) && throw(ArgumentError("The negative log-likelihood requires a noise scale or model for every observation."))
    terms = map(i -> sample_likelihood_term(noise, observation.y[i], traj, indices[i], i, selector, values), eachindex(indices))
    return sum(terms)
end

observe(selector, traj, k, values) = observe(selector, traj, k)
function observe(selector, traj, k)
    t = traj.t[k]
    return selector(traj.u[k], SymbolicIndexingInterface.parameter_values_at_time(traj, traj, t), t)
end
observe(selector::Union{Symbol, Integer}, traj, k) = traj.u[k][state_index(traj, selector)]

state_index(traj, selector) = SymbolicIndexingInterface.variable_index(traj, selector)
# At a reset, observations read the incoming state; after a state assignment, they
# read the assigned state.
function sample_indices(times, t, assigned = ())
    return map(t) do ti
        index = ti in assigned ? findlast(==(ti), times) : findfirst(==(ti), times)
        isnothing(index) && throw(ArgumentError("Every observation time must be saved in its trajectory."))
        return Int(index)
    end
end
assigned_state_times(traj) = state_assignment_times(layer_assignments(traj.layer))
ChainRulesCore.@non_differentiable assigned_state_times(::Any)
ChainRulesCore.@non_differentiable state_index(::Any, ::Any)
ChainRulesCore.@non_differentiable sample_indices(::Any, ::Any)
ChainRulesCore.@non_differentiable observation_sample_indices(::Any, ::Any)

"""
$(SIGNATURES)

Return the concatenated observation residuals of `experiments` for their predicted
trajectories, e.g. `map((e, s) -> first(layer(e, ps, s)), experiments, states)`.
"""
residual(experiments::Union{Tuple, NamedTuple}, trajectories::Union{Tuple, NamedTuple}) =
    reduce(vcat, values(map(residual, experiments, trajectories)))

"""
$(SIGNATURES)

Return the total number of observations of `experiments`.
"""
n_observations(experiments::Union{Tuple, NamedTuple})::Int =
    sum(n_observations, values(experiments))

# Row indices grouped by key, with groups and rows in first-appearance order.
function grouped_rows(keys, rows = eachindex(keys))
    order = eltype(keys)[]
    groups = Dict{eltype(keys), Vector{Int}}()
    for row in rows
        key = keys[row]
        haskey(groups, key) || (push!(order, key); groups[key] = Int[])
        push!(groups[key], row)
    end
    return [key => groups[key] for key in order]
end

# Put the nth measurement at each time into lane n. Each lane has unique sorted
# times, so replicates become separate observations and all stay in the objective.
function replicate_lanes(times, rows)
    counts = Dict{eltype(times), Int}()
    lanes = Vector{Int}[]
    for row in rows[sortperm(times[rows])]
        lane = get(counts, times[row], 0) + 1
        counts[times[row]] = lane
        lane > length(lanes) && push!(lanes, Int[])
        push!(lanes[lane], row)
    end
    return lanes
end

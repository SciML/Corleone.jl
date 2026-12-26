module CorleoneDataFramesExtension

# Deprecated DataFrames API, kept until Corleone 3.0. DataFrames are Tables.jl
# tables: use `experiments_from_table` and `DataFrame(trajectories_table(...))`.

import Corleone
using Corleone: Experiment, Trajectory
import DataFrames: AbstractDataFrame, DataFrame

function Corleone.Experiment(df::AbstractDataFrame; observables = nothing, u0 = nothing)
    Base.depwarn(
        "`Experiment(df)` is deprecated and will be removed in Corleone 3.0; use `only(experiments_from_table(df; observables))` and set `u0` through `initial_states`.",
        :Experiment
    )
    experiments = Corleone.experiments_from_table(df; observables)
    length(experiments) == 1 || throw(ArgumentError("Experiment(df) requires exactly one experimentId; use experiments_from_table for multiple experiments."))
    experiment = only(values(experiments))
    return Experiment(experiment.observations, u0, experiment.t)
end

function depwarn_trajectories_dataframe()
    return Base.depwarn(
        "`trajectories_dataframe` is deprecated and will be removed in Corleone 3.0; use `DataFrame(trajectories_table(trajectories; kwargs...))`.",
        :trajectories_dataframe
    )
end

function Corleone.trajectories_dataframe(trajectory::Trajectory; experiment_id = "experiment1", observables = nothing)
    depwarn_trajectories_dataframe()
    return DataFrame(Corleone.trajectories_table(trajectory; experiment_id, observables))
end

function Corleone.trajectories_dataframe(
        trajectories::Union{AbstractVector, Tuple, NamedTuple}; experiment_ids = nothing, observables = nothing
    )
    depwarn_trajectories_dataframe()
    return DataFrame(Corleone.trajectories_table(trajectories; experiment_ids, observables))
end

function DataFrame(trajectory::Trajectory; experiment_id = "experiment1", observables = nothing)
    Base.depwarn(
        "`DataFrame(trajectory)` is deprecated and will be removed in Corleone 3.0; use `DataFrame(trajectories_table(trajectory; kwargs...))`.",
        :DataFrame
    )
    return DataFrame(Corleone.trajectories_table(trajectory; experiment_id, observables))
end

end

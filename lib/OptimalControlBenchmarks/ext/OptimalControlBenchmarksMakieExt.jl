module OptimalControlBenchmarksMakieExt

using Corleone: Trajectory, trajectoryplot
using OptimalControlBenchmarks: OptimalControlBenchmarks

function OptimalControlBenchmarks.plot_oc_problem(trajectory::Trajectory)
    return trajectoryplot(trajectory)
end

end

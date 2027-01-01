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

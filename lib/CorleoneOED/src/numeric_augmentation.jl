# Single directional derivative of a vector-valued closure g(a), carrying any
# nesting of duals in the closed-over arguments.
function _directional_derivative(g, a0::Real)
    tag = ForwardDiff.Tag(g, typeof(a0))
    d = g(ForwardDiff.Dual{typeof(tag)}(a0, one(a0)))
    return ForwardDiff.partials.(d, 1)
end

# Column-major upper-triangle index pairs of an n x n matrix.
_triu_pairs(n) = [(i, j) for j in 1:n for i in 1:j]

# Directional Jacobian J = dh/dx * G + dh/dp * B for one measurement map h(x, p, t),
# returned as (n_rows x ns), one dual sweep per direction column.
function _numeric_directional_jacobian(h, x, pp, G, Bfull, nx, t)
    reduce(hcat, (_directional_derivative(
        a -> h(x .+ a .* view(G, :, s), pp .+ a .* view(Bfull, :, s), t),
        zero(eltype(x))) for s in axes(G, 2)))
end

# Nominal FIM for the SVD basis, replicating `compute_initial_F` with numeric
# jacobians of the observation map (continuous measurements first, then discrete).
function numeric_initial_F(prob::SciMLBase.AbstractDEProblem, alg, measurements, params)
    nx = length(prob.u0)
    h_all(x, p, t) = reduce(vcat, (m.observed(x, p, t) for m in measurements); init = Float64[])
    hx(x, p, t) = ForwardDiff.jacobian(xx -> h_all(xx, p, t), x)
    hp(x, p, t) = ForwardDiff.jacobian(pp -> h_all(x, pp, t), p)

    sol = solve(prob, alg, abstol = 1.0e-10, reltol = 1.0e-8)
    pred(pp) = begin
        prob_ = remake(prob, p = pp)
        Array(solve(prob_, alg, saveat = sol.t))[:]
    end
    G = ForwardDiff.jacobian(pred, prob.p)

    return sum(
        map(enumerate(diff(sol.t))) do (i, Δt)
            G_t = G[(i * nx + 1):((i + 1) * nx), params]
            x = sol.u[i + 1]
            J = hx(x, prob.p, sol.t[i + 1]) * G_t +
                hp(x, prob.p, sol.t[i + 1])[:, params]
            Δt * (J' * J)
        end
    )
end

function numeric_svd_basis(prob, alg, measurements, params; ns = nothing,
        threshold_singular_values = 0.95, threshold_singular_vectors = 0.1)
    F = numeric_initial_F(prob, alg, measurements, params)
    svdF = svd(F)
    0 <= threshold_singular_values < 1 || throw(ArgumentError("The singular-value threshold must be in [0, 1)."))
    0 <= threshold_singular_vectors < 1 || throw(ArgumentError("The singular-vector threshold must be in [0, 1)."))
    if isnothing(ns)
        iszero(sum(abs2, svdF.S)) && throw(ArgumentError("The nominal design has no reference information for SVD reduction."))
        ns = findfirst(>=(threshold_singular_values), cumsum(abs2.(svdF.S)) / sum(abs2, svdF.S))
    end
    ns isa Integer && 1 <= ns <= length(params) || throw(ArgumentError("ns must be between 1 and the number of estimated parameters."))
    important = map(x -> any(x), eachrow(abs.(svdF.U[:, 1:ns]) .> threshold_singular_vectors))
    basis = zeros(eltype(svdF.U), length(params), ns)
    basis[important, :] = svdF.U[important, 1:ns]
    return basis, ns
end

# Out-of-place wrapper for an in-place physical RHS. `signature` selects the
# argument order: `:ode` for f(du, u, p, t) / f(u, p, t) and `:dae` for
# f(du, u, p, t) / f(du, u, p, t) with residual semantics (both take du first).
function _numeric_oop_rhs(f, nx, iip, ::Val{:ode})
    iip && return (x, p, t) -> (buf = zeros(eltype(x), nx); f(buf, x, p, t); buf)
    return f
end
function _numeric_oop_rhs(f, nx, iip, ::Val{:dae})
    iip && return (dy, x, p, t) -> (buf = zeros(eltype(x), nx); f(buf, dy, x, p, t); buf)
    return f
end

# Shared observation getters for the numeric path.
#   * `hx_G_discrete` / `local_information_gain`: J = dh/dx * G + dh/dp * B per
#     saved state; `local_information_gain` stacks continuous rows first, then
#     discrete rows (matching `measurement_expressions`).
#   * `fisher`: full symmetric information matrix reconstructed from the F block
#     (zeros when no continuous measurements are present).
#   * `sensitivities`: the n_x x ns G blocks.
function _numeric_observed_getters(disc_all, cont_all, disc_ranges, cont_ranges,
        nx, ns, Bfull, n_phys, has_f)
    fisher_of_u = if has_f
        pairs = _triu_pairs(ns)
        nf = length(pairs)
        function (u, p, t)
            Fu = view(u, (nx + nx * ns + 1):(nx + nx * ns + nf))
            F = zeros(eltype(u), ns, ns)
            for (k, (i, j)) in enumerate(pairs)
                F[i, j] = Fu[k]
                F[j, i] = Fu[k]
            end
            return F
        end
    else
        (u, p, t) -> zeros(eltype(u), ns, ns)
    end
    disc_columns(u, p, t) = begin
        x = view(u, 1:nx)
        pp = view(p, 1:n_phys)
        G = reshape(view(u, (nx + 1):(nx + nx * ns)), nx, ns)
        _numeric_directional_jacobian(disc_all, x, pp, G, Bfull, nx, t)
    end
    all_columns(u, p, t) = begin
        x = view(u, 1:nx)
        pp = view(p, 1:n_phys)
        G = reshape(view(u, (nx + 1):(nx + nx * ns)), nx, ns)
        conts = isempty(cont_all) ? Matrix{eltype(u)}(undef, 0, ns) :
            _numeric_directional_jacobian(cont_all, x, pp, G, Bfull, nx, t)
        discs = isempty(disc_all) ? Matrix{eltype(u)}(undef, 0, ns) :
            _numeric_directional_jacobian(disc_all, x, pp, G, Bfull, nx, t)
        return vcat(conts, discs)
    end
    observed = (
        fisher = ObservationGetter(fisher_of_u),
        sensitivities = ObservationGetter((u, p, t) -> reshape(u[(nx + 1):(nx + nx * ns)], nx, ns)),
        hx_G_discrete = ObservationGetter(disc_columns),
        local_information_gain = ObservationGetter(all_columns),
        observed_continuous = ObservationGetter((u, p, t) ->
            isempty(cont_all) ? Float64[] : cont_all(view(u, 1:nx), view(p, 1:n_phys), t)),
        observed_discrete = ObservationGetter((u, p, t) ->
            isempty(disc_all) ? Float64[] : disc_all(view(u, 1:nx), view(p, 1:n_phys), t)),
    )
    return observed
end

"""
    numeric_augment_system(prob, alg; params, discrete_measurements,
        continuous_measurements, svd, ns, threshold_singular_values,
        threshold_singular_vectors)

Build the augmented sensitivity system without symbolic tracing. Returns
`(problem, observed_getters, basis)` with the same contract as `augment_system`.
ODE and DAE problems are supported (ODE with constant mass matrix).
"""
function numeric_augment_system(
        prob::SciMLBase.AbstractDEProblem, alg::SciMLBase.AbstractDEAlgorithm;
        params, discrete_measurements = DiscreteMeasurement[],
        continuous_measurements = ContinuousMeasurement[],
        svd = false, kwargs...,
    )
    isempty(discrete_measurements) && isempty(continuous_measurements) &&
        throw(ArgumentError("The numeric augmentation requires at least one measurement."))
    prob isa Union{SciMLBase.ODEProblem, SciMLBase.DAEProblem} || throw(ArgumentError(
        "The numeric augmentation currently supports ODE and DAE problems only."))

    nx = length(prob.u0)
    iip = SciMLBase.isinplace(prob)
    # Out-of-place physical residual with the problem's native signature.
    foo = prob isa SciMLBase.DAEProblem ?
        _numeric_oop_rhs(prob.f.f, nx, iip, Val(:dae)) :
        _numeric_oop_rhs(prob.f.f, nx, iip, Val(:ode))

    # Direction basis: SVD-reduced or identity on the selected parameters.
    all_measurements = vcat(collect(continuous_measurements), collect(discrete_measurements))
    if svd
        basis, ns = numeric_svd_basis(prob, alg, all_measurements, params; kwargs...)
    else
        ns = length(params)
        basis = Matrix{eltype(prob.u0)}(I, ns, ns)
    end
    # Dense full-space direction vectors: column s acts on all of p, zero outside `params`.
    p_phys0, _, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), prob.p)
    Bfull = zeros(eltype(p_phys0), length(p_phys0), ns)
    Bfull[params, :] .= basis

    # Augmented state/parameter symbols, matching the symbolic path's layout
    # (weights: discrete measurement ids first, then continuous ids). Fall back
    # to the problem's derived symbol cache when no explicit SymbolCache exists.
    sys_orig = prob.f.sys
    if isnothing(sys_orig)
        sys_orig = ControlSymbolCache(prob)
    end
    state_syms = collect(SymbolicIndexingInterface.variable_symbols(sys_orig))
    sort!(state_syms, by = Base.Fix1(SymbolicIndexingInterface.variable_index, sys_orig))
    param_syms = collect(SymbolicIndexingInterface.parameter_symbols(sys_orig))
    sort!(param_syms, by = Base.Fix1(SymbolicIndexingInterface.parameter_index, sys_orig))
    has_f = !isempty(continuous_measurements)
    pairs = _triu_pairs(ns)
    nf = has_f ? length(pairs) : 0
    new_state_syms = vcat(state_syms,
        [Symbol(:dG, i, s) for s in 1:ns for i in 1:nx],
        [Symbol(:F, k) for k in 1:nf])
    w_syms = vcat([Symbol(m.id) for m in discrete_measurements],
        [Symbol(m.id) for m in continuous_measurements])
    new_param_syms = vcat(param_syms, w_syms)

    n_phys = length(prob.p)
    n_disc = length(discrete_measurements)
    u0 = vcat(Vector{eltype(prob.u0)}(prob.u0), zeros(nx * ns), zeros(nf))
    p_aug = vcat(Vector{eltype(p_phys0)}(p_phys0), ones(length(w_syms)))
    sys = SymbolicIndexingInterface.SymbolCache(new_state_syms, new_param_syms, :t)

    # Observation maps and ranges (continuous rows first, then discrete rows).
    disc_all(x, p, t) = reduce(vcat, (m.observed(x, p, t) for m in discrete_measurements); init = Float64[])
    cont_all(x, p, t) = reduce(vcat, (m.observed(x, p, t) for m in continuous_measurements); init = Float64[])
    row_lengths(m) = length(m.observed(prob.u0, prob.p, first(prob.tspan)))
    cont_lengths = row_lengths.(continuous_measurements)
    disc_lengths = row_lengths.(discrete_measurements)
    cont_stops = cumsum(cont_lengths)
    disc_stops = cumsum(disc_lengths)   # ranges are relative to discrete-only rows
    cont_ranges = Tuple((stop - len + 1):stop for (len, stop) in zip(cont_lengths, cont_stops))
    disc_ranges = Tuple((stop - len + 1):stop for (len, stop) in zip(disc_lengths, disc_stops))
    observed = _numeric_observed_getters(disc_all, cont_all, disc_ranges, cont_ranges,
        nx, ns, Bfull, n_phys, has_f)

    # Continuous-measurement information rate: sum_i w_i * J_i' * J_i with
    # J_i = dh_i/dx * G + dh_i/dp * B (one directional sweep per column).
    fisher_rate = function (u, p, t)
        x = view(u, 1:nx)
        G = reshape(view(u, (nx + 1):(nx + nx * ns)), nx, ns)
        pp = view(p, 1:n_phys)
        rate = zeros(eltype(u), nf)
        for (i, m) in enumerate(continuous_measurements)
            w = p[n_phys + n_disc + i]
            J = _numeric_directional_jacobian(m.observed, x, pp, G, Bfull, nx, t)
            contrib = w .* (J' * J)
            for (k, (a, b)) in enumerate(pairs)
                rate[k] += contrib[a, b]
            end
        end
        return rate
    end

    if prob isa SciMLBase.DAEProblem
        # Augmented residual. Layout: u = [y; vec(G); F_upper], du analog.
        # R1 = f(dy, y, p, t); R_s = dfddy * dG_s + (dfdx * G_s + dfdp * B_s);
        # R_F = dF_upper - rate.
        residual = function (dy, u, p, t)
            y = view(u, 1:nx)
            dyv = view(dy, 1:nx)
            G = reshape(view(u, (nx + 1):(nx + nx * ns)), nx, ns)
            dG = reshape(view(dy, (nx + 1):(nx + nx * ns)), nx, ns)
            pp = view(p, 1:n_phys)
            A = ForwardDiff.jacobian(dd -> foo(dd, y, pp, t), dyv)
            r1 = foo(dyv, y, pp, t)
            rs = map(1:ns) do s
                d = _directional_derivative(
                    a -> foo(dyv, y .+ a .* view(G, :, s), pp .+ a .* view(Bfull, :, s), t),
                    zero(eltype(y)))
                A * view(dG, :, s) .+ d
            end
            rf = has_f ? view(dy, (nx * ns + nx + 1):(nx * ns + nx + nf)) .- fisher_rate(u, p, t) :
                Float64[]
            return vcat(r1, rs..., rf)
        end
        # Consistent du0 (same pinv trick as the symbolic path).
        du0_aug = vcat(Vector{eltype(prob.du0)}(prob.du0), zeros(nx * ns + nf))
        R(d) = residual(d, u0, p_aug, first(prob.tspan))
        J = ForwardDiff.jacobian(R, du0_aug)
        du0_aug -= pinv(J) * R(du0_aug)
        f_aug = DAEFunction(residual; sys)
        problem = remake(prob; f = f_aug, u0, p = p_aug, du0 = du0_aug,
            differential_vars = vcat(Vector{Bool}(prob.differential_vars),
                trues(nx * ns), trues(nf)))
        return problem, merge(observed, (; discrete_ranges = disc_ranges)), basis
    end

    # ODE branch. du = [f(x, p, t); dG; rate] with dG_s = dfdx * G_s + dfdp * B_s.
    # The augmented rhs matches the original problem's in-place convention.
    if iip
        rhs! = function (du, u, p, t)
            x = view(u, 1:nx)
            G = reshape(view(u, (nx + 1):(nx + nx * ns)), nx, ns)
            pp = view(p, 1:n_phys)
            prob.f.f(view(du, 1:nx), x, pp, t)
            for s in 1:ns
                d = _directional_derivative(
                    a -> foo(x .+ a .* view(G, :, s), pp .+ a .* view(Bfull, :, s), t),
                    zero(eltype(x)))
                view(du, (nx + (s - 1) * nx + 1):(nx + s * nx)) .= d
            end
            has_f && view(du, (nx * ns + nx + 1):(nx * ns + nx + nf)) .= fisher_rate(u, p, t)
            return nothing
        end
    else
        rhs! = function (u, p, t)
            x = view(u, 1:nx)
            G = reshape(view(u, (nx + 1):(nx + nx * ns)), nx, ns)
            pp = view(p, 1:n_phys)
            return vcat(
                foo(x, pp, t),
                map(1:ns) do s
                    _directional_derivative(
                        a -> foo(x .+ a .* view(G, :, s), pp .+ a .* view(Bfull, :, s), t),
                        zero(eltype(x)))
                end...,
                has_f ? fisher_rate(u, p, t) : Float64[])
        end
    end
    M = prob.f.mass_matrix
    mass_aug = if M == I || M isa UniformScaling
        M
    else
        block = Matrix(M)
        cat(block, ntuple(_ -> block, ns)..., Matrix{eltype(block)}(I, nf, nf); dims = (1, 2))
    end
    f_aug = ODEFunction(rhs!; sys, mass_matrix = mass_aug)
    problem = remake(prob; f = f_aug, u0, p = p_aug)
    return problem, merge(observed, (; discrete_ranges = disc_ranges)), basis
end

# Initialization, the robust phase with its fallback, and the driver. `solve` is
# `initialize` followed by `run_phases`; `resume` continues from an iterate with new options.

# A bound times a scale factor, an infinite bound unchanged.
scale_bound(v, f) = isfinite(v) ? v * f : v

"""
    initialize(nlp, x0, xl, xu, gl, gu, p, opt; y0, zl0, zu0) -> (Problem, State, status)

MadNLP's initialize!: fixed variables made parameters, relaxed bounds, the pushed initial
point and slacks, gradient-based NLP scaling, the multipliers, θ_max/θ_min, μ_init and the
filter.

The multipliers. With `opt.dual_initialized` (a warm start) they are the given ones, in the
scale and sign of `TinyResult` (y0 of length M, zl0 and zu0 of length N; zero by default),
see `warm_bound_duals`. Otherwise, as in MadNLP, the bound duals are `bound_mult_init_val`
and y comes from `opt.dual_initialization`: least squares or zero. A warm start usually also
sets `mu_init` (the final μ of the previous solve, say) and a small `bound_push` and
`bound_fac`, so that the point is not pushed away from active bounds.
"""
function initialize(nlp::TinyNLP{N, M}, x0::SVector{N, T}, xl, xu, gl, gu, p, opt::Options{T};
        y0::SVector{M, T} = zero(SVector{M, T}), zl0::SVector{N, T} = zero(SVector{N, T}),
        zu0::SVector{N, T} = zero(SVector{N, T})) where {N, M, T}
    relax = opt.bound_relax_factor
    ineq = gl .!= gu
    # a fixed variable (xl == xu) starts at its value and has no bounds (see Scaled)
    fixed = (xl .== xu) .& isfinite.(xl)
    xlr = ifelse.(fixed, T(-Inf), relax_lower.(xl, relax))
    xur = ifelse.(fixed, T(Inf), relax_upper.(xu, relax))
    x = pushed_inside.(ifelse.(fixed, xl, x0), xlr, xur, opt.bound_push, opt.bound_fac)
    c0 = cons_value(nlp, x, p)
    slr = ifelse.(ineq, relax_lower.(gl, relax), T(-Inf))
    sur = ifelse.(ineq, relax_upper.(gu, relax), T(Inf))
    s = ifelse.(ineq, pushed_inside.(c0, slr, sur, opt.bound_push, opt.bound_fac), zero(T))

    # gradient-based scaling at the initial point, without the columns of fixed variables
    sf, sc = one(T), ones(SVector{M, T})
    if opt.nlp_scaling
        J0 = without_columns(jac_value(nlp, x, p), fixed)
        rowmax = SVector{M}(ntuple(i -> max(one(T), maximum(abs, SVector{N}(ntuple(j -> J0[i, j], Val(N))))), Val(M)))
        sc = min.(one(T), opt.nlp_scaling_max_gradient ./ rowmax)
        sf = min(one(T), opt.nlp_scaling_max_gradient / norm_inf(ifelse.(fixed, zero(T), grad_value(nlp, x, p))))
    end
    b = Bounds(vcat(xlr, scale_bound.(slr, sc)), vcat(xur, scale_bound.(sur, sc)),
        vcat(isfinite.(xlr), isfinite.(slr)), vcat(isfinite.(xur), isfinite.(sur)),
        ineq, ifelse.(ineq, zero(T), gl) .* sc)
    S = Scaled{N, M, T, typeof(nlp), typeof(p)}(nlp, p, sf, sc, fixed, ifelse.(fixed, xl, zero(T)))
    w = vcat(x, s .* sc)
    K = N + M
    zl = ifelse.(b.hl, opt.bound_mult_init_val, zero(T))
    zu = ifelse.(b.hu, opt.bound_mult_init_val, zero(T))
    yw = y0 .* sf ./ sc                                   # MadNLP's pack_y!
    if opt.dual_initialized
        zl, zu = warm_bound_duals(b, w, zl0 .* sf, zu0 .* sf, yw, opt.mu_init)
    end

    J = eval_jac(S, w)
    g = eval_grad(S, w)
    zeroK, zeroM = zero(SVector{K, T}), zero(SVector{M, T})
    pb = Problem(S, opt, SlackEliminated())
    d = zero(KKTVec{SVector{K, T}, SVector{M, T}})
    it = Iterate(b, w, zeroM, zl, zu, zero(T), g, zeroM, J, zeroK)
    wd = Watchdog(zeroK, zeroM, zeroK, zeroK, zeroK, zeroK, zeroM, zero(T), zero(T), zero(T), zero(T),
        (zero(T), zero(T)), (zero(T), zero(T)), d)
    st = State(it, opt.mu_init, fraction_to_boundary(opt.mu_init, opt.tau_min), Filter{FILTER_CAPACITY, T}(zero(T), zero(T)),
        Regularization{T}(), d, wd, Counters())
    count(.!ineq) > N && return pb, st, NOT_ENOUGH_DEGREES_OF_FREEDOM
    all(isfinite, J) || return pb, st, INVALID_NUMBER_JACOBIAN
    all(isfinite, g) || return pb, st, INVALID_NUMBER_GRADIENT
    it = with(it; y = opt.dual_initialized ? yw : opt.dual_initialization == DUAL_ZERO ? zeroM : least_squares_multipliers(pb, it))
    obj = eval_obj(S, w)
    isfinite(obj) || return pb, with(st; it), INVALID_NUMBER_OBJECTIVE
    c = eval_cons(S, b, w)
    all(isfinite, c) || return pb, with(st; it), INVALID_NUMBER_CONSTRAINTS
    all(isfinite, eval_hess(S, w, it.y, one(T))) || return pb, with(st; it), INVALID_NUMBER_HESSIAN_LAGRANGIAN
    th = theta(c)
    filter = Filter{FILTER_CAPACITY, T}(opt.theta_max_fact * max(one(T), th), opt.theta_min_fact * max(one(T), th))
    return pb, with(st; it = with(it; obj, c), filter), REGULAR
end

"""
    warm_bound_duals(b, w, zlx, zux, y, mu) -> (zl, zu)

Bound duals of a warm start at the initial point `w`: the given ones of the variables (in the
solver's scale), those of the slacks from the stationarity of the slacks (-y - zl + zu = 0:
zl = max(-y, 0), zu = max(y, 0)), each raised to at least its central-path value μ / d at
the distance d to its bound. A multiplier of zero (an inactive bound) would stop the dual step
at the boundary; on the central path z d = μ.
"""
@inline warm_bound_duals(b::Bounds, w, zlx, zux, y, mu) = begin
    T = eltype(w)
    zl = vcat(zlx, map(y -> max(-y, zero(T)), y))
    zu = vcat(zux, map(y -> max(y, zero(T)), y))
    map((h, z, w, l) -> ifelse(h, max(z, mu / (w - l)), zero(T)), b.hl, zl, w, b.wl),
    map((h, z, u, w) -> ifelse(h, max(z, mu / (u - w)), zero(T)), b.hu, zu, b.wu, w)
end

restoration_verdict(cnt::Counters, status) =
    (status == RESTORATION_FAILED || status == SEARCH_DIRECTION_BECOMES_TOO_SMALL) && cnt.infeasible_seen ?
    INFEASIBLE_PROBLEM_DETECTED : status

# The robust phase entered from the regular phase or the soft restoration: the watchdog ends
# (back at its reference point if it was active), and a failed restoration is followed by the
# feasibility fallback from the restoration's entry point.
function robust(pb::Problem, st::State)
    opt = pb.opt
    if opt.watchdog
        if st.cnt.watchdog_active
            it, d, cnt = restore_watchdog(pb, st.it, st.wd, st.cnt)
            st = with(st; it, d, cnt)
        end
        st = with(st; cnt = with(st.cnt; watchdog_active = false, watchdog_shortened = 0, watchdog_trials = 0))
    end
    st, status, rr = robust_phase(pb, st)
    opt.feasibility_fallback || return st, status
    status in (RESTORATION_FAILED, SEARCH_DIRECTION_BECOMES_TOO_SMALL, INFEASIBLE_PROBLEM_DETECTED) || return st, status
    status == INFEASIBLE_PROBLEM_DETECTED && (st = with(st; cnt = with(st.cnt; infeasible_seen = true)))
    st, status = feasibility_rescue(pb, st, status, true, rr.w_ref, rr.theta_ref)
    st, restoration_verdict(st.cnt, status)
end

is_phase(status::Status) = Int32(status) >= Int32(REGULAR)

# One phase (`status` REGULAR, RESTORE or ROBUST) -> (st, next status). One call site in the
# driver, so that the driver holds one state and not one per phase.
@noinline function run_phase(pb::Problem, st::State, status::Status)
    if status == REGULAR
        st, status = regular_phase(pb, st)
        if pb.opt.feasibility_fallback && (status == SEARCH_DIRECTION_BECOMES_TOO_SMALL || status == DIVERGING_ITERATES)
            return feasibility_rescue(pb, st, status, false, st.it.w, zero(st.mu))
        end
        return st, status
    elseif status == RESTORE
        return soft_restoration(pb, st)
    else
        return robust(pb, st)
    end
end

"""
    run_phases(pb, st, status) -> (st, status)

Runs the phases from `status` (as returned by `initialize` or `resume`) until the solve
terminates.
"""
function run_phases(pb::Problem, st::State, status::Status)
    while is_phase(status)
        st, status = run_phase(pb, st, status)
    end
    st, status
end

"""
    resume(pb, st, opt, mu) -> (pb, st, status)

Continues from the iterate of `st` with new options (a new tolerance, say) and barrier
parameter `mu`: the filter is emptied and the per-subproblem counters reset; the iteration
count, the scaling of the problem and the multipliers of the iterate are kept. Pass the
result to `run_phases`. A warm start from the solution of another problem (new parameters or
bounds) goes through `initialize` with `dual_initialized` and the previous multipliers.
"""
resume(pb::Problem, st::State, opt::Options, mu) =
    Problem(pb.nlp, opt, pb.kkt), with(st; mu, tau = fraction_to_boundary(mu, opt.tau_min), filter = reset_filter(st.filter),
        cnt = with(st.cnt; acceptable_cnt = 0, unsuccessful = 0, tiny_step = false, watchdog_active = false,
            watchdog_shortened = 0, watchdog_trials = 0)), REGULAR

"""
    result(pb, st, status) -> TinyResult

The solution in the unscaled problem, with the convergence values at the final point (the
Jacobian and gradient evaluated there, so they hold whichever phase ended the solve).
"""
@inline result(pb::Problem{<:Scaled{N, M, T}}, st::State, status) where {N, M, T} = begin
    S, it = pb.nlp, st.it
    b = it.b
    J = eval_jac(S, it.w)
    it = with(it; g = eval_grad(S, it.w), J, jacl = jtprod(S, b, J, it.y))
    inf_pr, inf_du, compl, _ = convergence_values(it, pb.opt.s_max)
    x, y = xpart(S, it.w), it.y .* S.sc ./ S.sf
    # bound multipliers; for a fixed variable the parts of ∇f + Jᵀy (MadNLP's update_z!)
    r = grad_value(S.nlp, x, S.p) + jac_value(S.nlp, x, S.p)' * y
    zl = ifelse.(S.fixed, max.(r, zero(T)), xpart(S, it.zl) ./ S.sf)
    zu = ifelse.(S.fixed, max.(-r, zero(T)), xpart(S, it.zu) ./ S.sf)
    c = (it.c + ifelse.(b.ineq, spart(S, it.w), b.rhs)) ./ S.sc
    TinyResult{N, M, T}(x, y, zl, zu, c, it.obj / S.sf, inf_pr, inf_du, compl, status, Int32(st.cnt.k), st.mu)
end

"""
    solve(nlp::TinyNLP{N, M}, x0, xl, xu, gl, gu, p, opt = Options{T}(); y0, zl0, zu0) -> TinyResult

Solves one instance. All inputs are SVectors (`x0, xl, xu` of length N, `gl, gu` of length M)
and `p` is passed through to the callbacks. Rows with `gl == gu` are equalities. With
`opt.dual_initialized` the solve starts from the multipliers `y0, zl0, zu0` (see
[`initialize`](@ref TinyIPM.initialize)).
"""
function solve(nlp::TinyNLP{N, M}, x0::SVector{N, T}, xl::SVector{N, T}, xu::SVector{N, T},
        gl::SVector{M, T}, gu::SVector{M, T}, p, opt::Options{T} = Options{T}();
        y0::SVector{M, T} = zero(SVector{M, T}), zl0::SVector{N, T} = zero(SVector{N, T}),
        zu0::SVector{N, T} = zero(SVector{N, T})) where {N, M, T}
    pb, st, status = initialize(nlp, x0, xl, xu, gl, gu, p, opt; y0, zl0, zu0)
    st, status = run_phases(pb, st, status)
    return result(pb, st, status)
end

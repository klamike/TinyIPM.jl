# The restoration phases: MadNLP's soft restoration (restore!) and the robust restoration
# phase (robust!), the ℓ1 feasibility problem in p/n variables with its own barrier
# parameter and filter.

# MadNLP's return_to_regular! (and the least-squares part of initialize!): multipliers from
# [I Jᵀ; J 0] with right-hand side (-∇f + zl - zu, 0), with the Jacobian last evaluated.
least_squares_multipliers(pb::Problem, it::Iterate{<:Bounds, <:SVector{K, T}, <:SVector{M}, T, <:SMatrix{M, N}}) where {K, T, M, N} = begin
    D = KKTData(zero(SMatrix{N, N, T}), it.J, it.b.ineq, it.b.hl, it.b.hu, ones(SVector{K, T}), zero(SVector{M, T}),
        zero(SVector{K, T}), zero(SVector{K, T}), ones(SVector{K, T}), ones(SVector{K, T}), zero(T), zero(T))
    F, _ = factorize(pb.kkt, D)
    rhs = KKTVec(map((g, zl, zu) -> -g + zl - zu, it.g, it.zl, it.zu), zero(SVector{M, T}), zero(SVector{K, T}), zero(SVector{K, T}))
    d, _, solved = solve_refine(F, D, rhs, pb.opt)
    ny = norm_inf(d.y)
    !solved || !isfinite(ny) || ny > pb.opt.constr_mult_init_max ? map(zero, it.y) : d.y
end
@inline return_to_regular(pb::Problem, st::State) =
    with(st; it = with(st.it; y = least_squares_multipliers(pb, st.it)), cnt = with(st.cnt; k = st.cnt.k + 1))

"""
    soft_restoration(pb, st) -> (st, status)

MadNLP's restore!: full steps along the last direction, accepted while the primal-dual error
decreases, until the filter accepts the point (`REGULAR`) or the error stops decreasing
(`ROBUST`, back at the entry point).
"""
function soft_restoration(pb::Problem, st::State)
    opt, T = pb.opt, typeof(st.mu)
    it, mu, tau, d, cnt = st.it, st.mu, st.tau, st.d, st.cnt
    w0, y0, c0 = it.w, it.y, it.c
    Fe = primal_dual_error(it.b, it.w, it.c, it.g, it.zl, it.zu, it.jacl, mu)
    cnt = with(cnt; ftype = STEP_RESTORE)
    while true
        b = it.b
        alpha = min(alpha_max(b, it.w, d.w, tau), alpha_dual(b, it.zl, it.zu, d.zl, d.zu, tau))
        w, y = stepped(it.w, alpha, d.w), stepped(it.y, alpha, d.y)
        J = eval_jac(pb.nlp, w)
        it = with(it; w, y, zl = stepped(it.zl, alpha, d.zl), zu = stepped(it.zu, alpha, d.zu), c = eval_cons(pb.nlp, b, w),
            g = eval_grad(pb.nlp, w), obj = eval_obj(pb.nlp, w), J, jacl = jtprod(pb.nlp, b, J, y))
        Ft = primal_dual_error(b, it.w, it.c, it.g, it.zl, it.zu, it.jacl, mu)
        if !(Ft <= opt.soft_resto_pderror_reduction_factor * Fe)
            return State(with(it; w = w0, y = y0, c = c0), mu, tau, st.filter, st.reg, d, st.wd, cnt), ROBUST
        end
        it = with(it; b = adjust(b, it.w, mu))
        Fe = Ft
        th, vp = theta(it.c), varphi(it.obj, it.b, it.w, mu)
        cnt = with(cnt; k = cnt.k + 1)
        filter_acceptable(st.filter, th, vp) && return State(it, mu, tau, st.filter, st.reg, d, st.wd, cnt), REGULAR
        cnt.k >= opt.max_iter && return State(it, mu, tau, st.filter, st.reg, d, st.wd, cnt), MAXIMUM_ITERATIONS_EXCEEDED
        D = regular_kkt(it, eval_hess(pb.nlp, it.w, it.y, one(T)))
        F, _ = factorize(pb.kkt, D)
        d, _, solved = solve_refine(F, D, regular_rhs(pb, it, it.c, mu), opt)
        (solved && all_finite(d)) || return State(it, mu, tau, st.filter, st.reg, d, st.wd, cnt), ROBUST
        cnt = with(cnt; ftype = STEP_F)
    end
end

# ----------------------------------------------------------------------------------------
# Robust restoration phase

"""
    Restorer

Data of the robust restoration problem min ρ Σ(p + n) + ζ/2 ‖D_R (w - w_ref)‖² s.t.
c(w) - p + n = 0, p, n ≥ 0: the reference point and its infeasibility, the proximal
weights, the barrier parameter, fraction to the boundary and ζ, the objective, p and n
with their duals, and the gradient `f` of the proximal term. Its filter is held next to it.
"""
struct Restorer{V, VM, T}
    w_ref::V
    theta_ref::T
    D_R::V
    mu::T
    tau::T
    zeta::T
    obj::T
    pp::VM
    nn::VM
    zp::VM
    zn::VM
    f::V
end

# Ipopt's closed-form n of the restoration problem for given c, μ, ρ (p = c + n).
initial_n(c, mu, rho) = (mu - rho * c) / (2rho) + sqrt(((mu - rho * c) / (2rho))^2 + mu * c / (2rho))

restoration_objective(rr::Restorer, pp, nn, w, rho) = begin
    z2 = rr.zeta / 2
    rho * (mapreduce(identity, +, pp) + mapreduce(identity, +, nn)) + mapreduce((D, w, r) -> z2 * D^2 * (w - r)^2, +, rr.D_R, w, rr.w_ref)
end
restoration_theta(c, pp, nn) = mapreduce((c, p, n) -> abs(c - p + n), +, c, pp, nn)
restoration_varphi(obj, b::Bounds, w, pp, nn, mu) =
    varphi(obj, b, w, mu) + mapreduce(p -> barrier_term(true, p, mu), +, pp) + mapreduce(n -> barrier_term(true, n, mu), +, nn)

# Scaled complementarity error of the restoration problem at barrier parameter mu.
restoration_compl(b::Bounds, w, zl, zu, rr::Restorer, mu, sc) = max(inf_compl(b, w, zl, zu, mu, one(mu)),
    mapreduce((p, z) -> abs(p * z - mu), max, rr.pp, rr.zp; init = zero(mu)), mapreduce((n, z) -> abs(n * z - mu), max, rr.nn, rr.zn; init = zero(mu))) / sc

@inline restorer(pb::Problem, it::Iterate, mu) = begin
    opt, rho, T = pb.opt, pb.opt.rho, eltype(it.w)
    mu_R = max(mu, norm_inf(it.c))
    nn = map(c -> initial_n(c, mu_R, rho), it.c)
    pp = map(+, it.c, nn)
    D_R = map(w -> min(one(T), one(T) / abs(w)), it.w)
    rr = Restorer(it.w, theta(it.c), D_R, mu_R, fraction_to_boundary(mu_R, opt.tau_min), sqrt(mu_R), zero(T), pp, nn,
        map(p -> mu_R / p, pp), map(n -> mu_R / n, nn), map(zero, it.w))
    with(rr; obj = restoration_objective(rr, pp, nn, it.w, rho))
end

"""
    restoration_line_search(pb, it, d, rr, rfilter, dpp, dnn, dzp, dzn, cnt) -> (trial, pp, nn, obj, rfilter, cnt, status)

MadNLP's filter_line_search_RR!, with the restoration problem's filter `rfilter`.
"""
function restoration_line_search(pb::Problem, it::Iterate, d::KKTVec, rr::Restorer, rfilter::Filter, dpp, dnn, dzp, dzn,
        cnt::Counters)
    opt, b, rho, T = pb.opt, it.b, pb.opt.rho, eltype(it.w)
    mu = rr.mu
    th = restoration_theta(it.c, rr.pp, rr.nn)
    vp = restoration_varphi(rr.obj, b, it.w, rr.pp, rr.nn, mu)
    vpd = varphi_d(rr.f, b, it.w, d.w, mu) + mapreduce((p, dp) -> (rho - mu / p) * dp, +, rr.pp, dpp) +
        mapreduce((n, dn) -> (rho - mu / n) * dn, +, rr.nn, dnn)
    step_to_boundary(v, dv) = mapreduce((v, dv) -> max_dual_step(true, v, dv, rr.tau), min, v, dv; init = one(T))
    amax = min(alpha_max(b, it.w, d.w, rr.tau), step_to_boundary(rr.pp, dpp), step_to_boundary(rr.nn, dnn))
    az = min(alpha_dual(b, it.zl, it.zu, d.zl, d.zu, rr.tau), step_to_boundary(rr.zp, dzp), step_to_boundary(rr.zn, dzn))
    amin = alpha_min_rule(th, vpd, rfilter.theta_min, opt)
    alpha, l = amax, 1
    small = relative_search_norm(it.w, d.w) < opt.tiny_step_factor * eps(T)
    switching = is_switching(vpd, alpha, opt.s_phi, opt.delta, th, opt.s_theta)
    armijo = false
    pt, nt, ot = rr.pp, rr.nn, rr.obj
    wt, ct = it.w, it.c
    theta_t, varphi_t = zero(T), zero(T)
    ftype = cnt.ftype
    while true
        wt = stepped(it.w, alpha, d.w)
        pt, nt = stepped(rr.pp, alpha, dpp), stepped(rr.nn, alpha, dnn)
        ot = restoration_objective(rr, pt, nt, wt, rho)
        ct = eval_cons(pb.nlp, b, wt)
        theta_t = restoration_theta(ct, pt, nt)
        varphi_t = restoration_varphi(ot, b, wt, pt, nt, mu)
        armijo = is_armijo(varphi_t, vp, opt.eta_phi, alpha, vpd)
        small && break
        ftype = step_type(rfilter, th, theta_t, vp, varphi_t, switching, armijo, opt, has_constraints(it))
        accepted_step(ftype) && break
        alpha, l = alpha / 2, l + 1
        trial = Trial(wt, ct, ot, alpha, az, l)
        if alpha < amin
            cnt = with(cnt; ftype, restoration_fails = cnt.restoration_fails + 1)
            cnt.restoration_fails >= opt.restoration_fail_max && return trial, pt, nt, ot, rfilter, cnt, RESTORATION_FAILED
            return trial, pt, nt, ot, rfilter, with(cnt; k = cnt.k + 1), REGULAR
        elseif alpha < 10 * eps(T)
            return trial, pt, nt, ot, rfilter, with(cnt; ftype),
                cnt.acceptable_cnt > 0 ? SOLVED_TO_ACCEPTABLE_LEVEL : SEARCH_DIRECTION_BECOMES_TOO_SMALL
        end
    end
    if !switching || !armijo
        rfilter = augment(rfilter, theta_t, varphi_t, opt)
    end
    Trial(wt, ct, ot, alpha, az, l), pt, nt, ot, rfilter, with(cnt; ftype), LINESEARCH_SUCCEEDED
end

"""
    robust_phase(pb, st) -> (st, status, rr)

MadNLP's robust!: Newton steps on the restoration problem with its own barrier update,
inertia correction and filter line search, until the original filter accepts a point that
reduced the infeasibility enough (`REGULAR`), the restoration problem converges (feasible:
`REGULAR` at most `max_feasible_returns` times, otherwise `INFEASIBLE_PROBLEM_DETECTED`) or
it fails. Returns the restoration data for the feasibility fallback.
"""
function robust_phase(pb::Problem, st::State)
    opt, rho, T = pb.opt, pb.opt.rho, typeof(st.mu)
    mu, reg, d, cnt, filter = st.mu, st.reg, st.d, st.cnt, st.filter
    it = st.it
    rr = restorer(pb, it, mu)
    it = with(it; y = map(zero, it.y), zl = map(z -> min(rho, z), it.zl), zu = map(z -> min(rho, z), it.zu))
    rfilter = reset_filter(filter)
    while true
        it = with(it; J = eval_jac(pb.nlp, it.w))
        it = with(it; jacl = jtprod(pb.nlp, it.b, it.J, it.y))
        b = it.b
        sd = scale_d(b, it.y, it.zl, it.zu, opt.s_max)
        sc = scale_c(b, it.zl, it.zu, opt.s_max)
        inf_pr_R = mapreduce((c, p, n) -> abs(c - p + n), max, it.c, rr.pp, rr.nn; init = zero(T))
        inf_du_R = max(mapreduce((f, zl, zu, jl) -> abs(f - zl + zu + jl), max, rr.f, it.zl, it.zu, it.jacl; init = zero(T)),
            mapreduce((y, z) -> abs(rho - y - z), max, it.y, rr.zp; init = zero(T)), mapreduce((y, z) -> abs(rho + y - z), max, it.y, rr.zn; init = zero(T))) / sd
        if max(inf_pr_R, inf_du_R, restoration_compl(b, it.w, it.zl, it.zu, rr, zero(T), sc)) <= opt.tol
            if norm_inf(it.c) <= opt.tol && cnt.feasible_returns < opt.max_feasible_returns
                cnt = with(cnt; feasible_returns = cnt.feasible_returns + 1)
                filter = reset_filter(filter)
                it = with(it; obj = eval_obj(pb.nlp, it.w), g = eval_grad(pb.nlp, it.w))
                return return_to_regular(pb, State(it, mu, st.tau, filter, reg, d, st.wd, cnt)), REGULAR, rr
            end
            return State(it, mu, st.tau, filter, reg, d, st.wd, cnt), INFEASIBLE_PROBLEM_DETECTED, rr
        end
        cnt.k >= opt.max_iter && return State(it, mu, st.tau, filter, reg, d, st.wd, cnt), MAXIMUM_ITERATIONS_EXCEEDED, rr

        # monotone barrier update of the restoration problem
        floor = mu_floor(opt)
        compl_mu = restoration_compl(b, it.w, it.zl, it.zu, rr, rr.mu, sc)
        while rr.mu >= floor && max(inf_pr_R, inf_du_R, compl_mu) <= opt.barrier_tol_factor * rr.mu
            mu_new = next_mu(rr.mu, floor, opt)
            mu_new == rr.mu && break
            rr = with(rr; mu = mu_new, tau = fraction_to_boundary(mu_new, opt.tau_min), zeta = sqrt(mu_new))
            rfilter = reset_filter(filter)
            compl_mu = restoration_compl(b, it.w, it.zl, it.zu, rr, rr.mu, sc)
        end

        # Newton step of the restoration problem with inertia correction
        H = eval_hess(pb.nlp, it.w, it.y, zero(T))
        mu_R, zeta = rr.mu, rr.zeta
        D = KKTData(H, it.J, b.ineq, b.hl, b.hu, map(D -> zeta * D^2, rr.D_R),
            map((p, zp, n, zn) -> -(p / zp + n / zn), rr.pp, rr.zp, rr.nn, rr.zn),
            it.zl, it.zu, lower_dist(b, it.w), upper_dist(b, it.w), zero(T), zero(T))
        rhs = KKTVec(map((f, zl, zu, jl) -> -f + zl - zu - jl, rr.f, it.zl, it.zu, it.jacl),
            map((c, p, n, y, zp, zn) -> -c + p - n + (mu_R - (rho - y) * p) / zp - (mu_R - (rho + y) * n) / zn, it.c, rr.pp, rr.nn, it.y, rr.zp, rr.zn),
            map((h, l, w, z) -> ifelse(h, (l - w) * z + mu_R, zero(T)), b.hl, b.wl, it.w, it.zl),
            map((h, u, w, z) -> ifelse(h, (u - w) * z - mu_R, zero(T)), b.hu, b.wu, it.w, it.zu))
        _, _, d, reg, ok = inertia_correction(pb.kkt, D, d, rhs, reg, mu, opt)
        ok || return State(it, mu, st.tau, filter, reg, d, st.wd, with(cnt; k = cnt.k + 1)), RESTORATION_FAILED, rr
        dzp = map((y, dy, z) -> rho - y - dy - z, it.y, d.y, rr.zp)
        dzn = map((y, dy, z) -> rho + y + dy - z, it.y, d.y, rr.zn)
        dpp = map((p, z, dz) -> -p + mu_R / z - (p / z) * dz, rr.pp, rr.zp, dzp)
        dnn = map((n, z, dz) -> -n + mu_R / z - (n / z) * dz, rr.nn, rr.zn, dzn)

        trial, pt, nt, ot, rfilter, cnt, status = restoration_line_search(pb, it, d, rr, rfilter, dpp, dnn, dzp, dzn, cnt)
        status == REGULAR && (filter = reset_filter(filter); it = second_chance(it))
        status == LINESEARCH_SUCCEEDED || return State(it, mu, st.tau, filter, reg, d, st.wd, cnt), status, rr
        w = trial.w
        z2 = zeta
        rr = with(rr; pp = pt, nn = nt, obj = ot, f = map((D, w, r) -> z2 * D^2 * (w - r), rr.D_R, w, rr.w_ref))
        az, a, ks = trial.alpha_z, trial.alpha, opt.kappa_sigma
        zl = map((h, z, dz, w, l) -> reset_bound_dual(h, z + az * dz, w - l, mu_R, ks), b.hl, it.zl, d.zl, w, b.wl)
        zu = map((h, z, dz, u, w) -> reset_bound_dual(h, z + az * dz, u - w, mu_R, ks), b.hu, it.zu, d.zu, b.wu, w)
        rr = with(rr; zp = map((z, dz, p) -> reset_bound_dual(true, z + az * dz, p, mu_R, ks), rr.zp, dzp, rr.pp),
            zn = map((z, dz, n) -> reset_bound_dual(true, z + az * dz, n, mu_R, ks), rr.zn, dzn, rr.nn))
        it = with(it; w, c = trial.c, y = stepped(it.y, a, d.y), zl, zu, b = adjust(b, w, mu))
        it = with(it; obj = eval_obj(pb.nlp, it.w), g = eval_grad(pb.nlp, it.w))
        th, vp = theta(it.c), varphi(it.obj, it.b, it.w, mu)
        if filter_acceptable(filter, th, vp) && th <= opt.required_infeasibility_reduction * rr.theta_ref
            return return_to_regular(pb, State(it, mu, st.tau, filter, reg, d, st.wd, cnt)), REGULAR, rr
        end
        cnt.k >= opt.max_iter && return State(it, mu, st.tau, filter, reg, d, st.wd, cnt), MAXIMUM_ITERATIONS_EXCEEDED, rr
        cnt = with(cnt; k = cnt.k + 1)
    end
end

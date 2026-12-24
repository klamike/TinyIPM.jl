# The regular phase (MadNLP's regular!): convergence test, monotone barrier update, inertia
# correction, the filter line search with second-order corrections, tiny steps and the
# watchdog, and the update of the iterate.

# The KKT data of the regular phase at the current iterate.
@inline regular_kkt(it::Iterate{<:Bounds, <:SVector{K, T}, <:SVector{M}}, H) where {K, T, M} =
    KKTData(H, it.J, it.b.ineq, it.b.hl, it.b.hu, zero(SVector{K, T}), zero(SVector{M, T}),
        it.zl, it.zu, lower_dist(it.b, it.w), upper_dist(it.b, it.w), zero(T), zero(T))

# Right-hand side of the regular phase with constraint residual `c` (MadNLP's set_aug_rhs! and
# dual_inf_perturbation!).
@inline regular_rhs(pb::Problem, it::Iterate, c, mu) = begin
    b, T = it.b, eltype(it.w)
    kd = mu * pb.opt.kappa_d
    pw = map((g, zl, zu, jl, hl, hu) -> -g + zl - zu - jl - ifelse(hl & !hu, kd, zero(T)) + ifelse(hu & !hl, kd, zero(T)), it.g, it.zl, it.zu, it.jacl, b.hl, b.hu)
    pzl = map((h, l, w, z) -> ifelse(h, (l - w) * z + mu, zero(T)), b.hl, b.wl, it.w, it.zl)
    pzu = map((h, u, w, z) -> ifelse(h, (u - w) * z - mu, zero(T)), b.hu, b.wu, it.w, it.zu)
    KKTVec(pw, map(-, c), pzl, pzu)
end

"""
    check_convergence(pb, it, cnt) -> (it, cnt, inf_pr, inf_du, status or INITIAL, sc)

Residuals and termination tests at the current iterate (`INITIAL` = continue).
"""
@inline check_convergence(pb::Problem, it::Iterate, cnt::Counters) = begin
    opt, b = pb.opt, it.b
    it = with(it; jacl = jtprod(pb.nlp, b, it.J, it.y))
    inf_pr, inf_du, compl, sc = convergence_values(it, opt.s_max)
    inf_total = max(inf_pr_orig(b, it.w, it.c, it.y), inf_du, compl)
    inf_total <= opt.tol && return it, cnt, inf_pr, inf_du, SOLVE_SUCCEEDED, sc
    if inf_total <= opt.acceptable_tol
        cnt.acceptable_cnt >= opt.acceptable_iter && return it, cnt, inf_pr, inf_du, SOLVED_TO_ACCEPTABLE_LEVEL, sc
        cnt = with(cnt; acceptable_cnt = cnt.acceptable_cnt + 1)
    else
        cnt = with(cnt; acceptable_cnt = 0)
    end
    if !(opt.watchdog && cnt.watchdog_active) && norm_inf(xpart(pb.nlp, it.w)) > opt.diverging_iterates_tol
        return it, cnt, inf_pr, inf_du, DIVERGING_ITERATES, sc
    end
    cnt.k >= opt.max_iter && return it, cnt, inf_pr, inf_du, MAXIMUM_ITERATIONS_EXCEEDED, sc
    it, cnt, inf_pr, inf_du, INITIAL, sc
end

"""
    update_barrier(pb, it, mu, tau, filter, wd, cnt, inf_pr, inf_du, sc) -> (mu, tau, filter, wd, cnt)

MadNLP's monotone update: decrease μ while the barrier subproblem is solved to κ_ε μ (once
unconditionally after a tiny step), resetting the filter each time.
"""
@inline update_barrier(pb::Problem, it::Iterate, mu, tau, filter, wd, cnt::Counters, inf_pr, inf_du, sc) = begin
    opt, b = pb.opt, it.b
    mu0 = mu
    compl_mu = inf_compl(b, it.w, it.zl, it.zu, mu, sc)
    tiny = cnt.tiny_step
    floor = mu_floor(opt)
    while mu > max(floor, opt.tol / 10) && (tiny || max(inf_pr, inf_du, compl_mu) <= opt.barrier_tol_factor * mu)
        tiny = false
        mu_new = next_mu(mu, floor, opt)
        mu_new == mu && break
        mu = mu_new
        tau = fraction_to_boundary(mu, opt.tau_min)
        compl_mu = inf_compl(b, it.w, it.zl, it.zu, mu, sc)
        filter = reset_filter(filter)
    end
    if opt.watchdog && cnt.watchdog_active && mu != mu0
        wd = with(wd; varphi = wd.varphi_affine[1] + mu * wd.varphi_affine[2],
            varphi_d = wd.varphi_d_affine[1] + mu * wd.varphi_d_affine[2])
    end
    mu, tau, filter, wd, with(cnt; tiny_step = false)
end

# x + α dx.
@inline stepped(x, alpha, dx) = map((x, dx) -> x + alpha * dx, x, dx)

# A trial point w + α dw with its objective and constraints.
@inline trial_point(pb::Problem, it::Iterate, dw, alpha) = begin
    wt = stepped(it.w, alpha, dw)
    wt, eval_obj(pb.nlp, wt), eval_cons(pb.nlp, it.b, wt)
end

"""
    filter_line_search(pb, it, d, F, D, filter, wd, cnt, mu, tau) -> (trial, filter, cnt, status)

MadNLP's filter_line_search!: backtracking from the fraction-to-boundary step with filter
acceptance, a second-order correction after a rejected full step (MadNLP's
second_order_correction: re-solve with c_soc = c(w_trial) + α_max c, accumulated; accept by
Armijo or sufficient progress; only the primal step changes), tiny steps, tentative
watchdog steps, θ_max shrinking after repeated backtracking, and the "second chance" when the
step becomes negligible (`REGULAR`: the caller resets the duals, see `second_chance`).
"""
function filter_line_search(pb::Problem, it::Iterate, d::KKTVec, F, D, filter::Filter, wd, cnt::Counters, mu, tau)
    opt, b, T = pb.opt, it.b, eltype(it.w)
    th = theta(it.c)
    vp = varphi(it.obj, b, it.w, mu)
    vpd = varphi_d(it.g, b, it.w, d.w, mu)
    amax = alpha_max(b, it.w, d.w, tau)
    alpha_z = alpha_dual(b, it.zl, it.zu, d.zl, d.zu, tau)
    small = relative_search_norm(it.w, d.w) < opt.tiny_step_factor * eps(T)
    in_wd = opt.watchdog && cnt.watchdog_active
    if in_wd
        th, vp, vpd = wd.theta, wd.varphi, wd.varphi_d
    end
    amin = alpha_min_rule(th, vpd, filter.theta_min, opt)
    l, alpha = 1, amax
    switching = is_switching(vpd, alpha, opt.s_phi, opt.delta, th, opt.s_theta)
    armijo = false
    unsuccessful = false
    theta_trial, varphi_trial = zero(T), zero(T)
    dnorm = norm2(d.w)
    wt, ot, ct = it.w, it.obj, it.c
    ftype = cnt.ftype
    while true
        wt, ot, ct = trial_point(pb, it, d.w, alpha)
        theta_trial, varphi_trial = theta(ct), varphi(ot, b, wt, mu)
        armijo = is_armijo(varphi_trial, vp, opt.eta_phi, alpha, vpd)
        if small
            cnt = with(cnt; tiny_step = true)
            in_wd && (ftype = STEP_WATCHDOG)
            break
        end
        ftype = step_type(filter, th, theta_trial, vp, varphi_trial, switching, armijo, opt, has_constraints(it))
        accepted_step(ftype) && break
        if in_wd && l == 1
            if all(isfinite, ct) && isfinite(varphi_trial) && isfinite(theta_trial)
                ftype = STEP_WATCHDOG
                break
            else
                return Trial(wt, ct, ot, alpha, alpha_z, l), filter, with(cnt; ftype), RESTORE
            end
        end
        if l == 1 && theta_trial >= th
            # second-order correction
            soc = false
            c_soc = map((ct, c) -> ct + amax * c, ct, it.c)
            theta_soc_old = theta_trial
            for _ in 1:opt.max_soc
                dsoc, _, _ = solve_refine(F, D, regular_rhs(pb, it, c_soc, mu), opt)
                alpha_soc = alpha_max(b, it.w, dsoc.w, tau)
                wt, ot, ct = trial_point(pb, it, dsoc.w, alpha_soc)
                theta_soc = theta(ct)
                varphi_soc = varphi(ot, b, wt, mu)
                filter_acceptable(filter, theta_soc, varphi_soc) || break
                if th <= filter.theta_min && switching
                    if is_armijo(varphi_soc, vp, opt.eta_phi, alpha, vpd)
                        soc, ftype, alpha = true, STEP_SOC_F, alpha_soc
                        break
                    end
                elseif is_sufficient_progress(theta_soc, th, opt.gamma_theta, varphi_soc, vp, opt.gamma_phi, has_constraints(it))
                    soc, ftype, alpha = true, STEP_SOC_H, alpha_soc
                    break
                end
                theta_soc > opt.kappa_soc * theta_soc_old && break
                theta_soc_old = theta_soc
                c_soc = map((cs, ct) -> alpha_soc * cs + ct, c_soc, ct)
            end
            soc && break
        end
        unsuccessful = true
        alpha, l = alpha / 2, l + 1
        if alpha < amin
            return Trial(wt, ct, ot, alpha, alpha_z, l), filter, with(cnt; ftype, k = cnt.k + 1), RESTORE
        elseif alpha * dnorm < 10 * eps(T)
            cnt = with(cnt; ftype, restoration_fails = cnt.restoration_fails + 1)
            trial = Trial(wt, ct, ot, alpha, alpha_z, l)
            if cnt.restoration_fails >= opt.restoration_fail_max
                return trial, filter, cnt, cnt.acceptable_cnt > 0 ? SOLVED_TO_ACCEPTABLE_LEVEL : SEARCH_DIRECTION_BECOMES_TOO_SMALL
            end
            return trial, reset_filter(filter), with(cnt; k = cnt.k + 1), REGULAR
        end
    end
    # Ipopt's heuristic (Section 3.2, case I): shrink θ_max after repeated backtracking
    if unsuccessful
        n = cnt.unsuccessful + 1
        if n >= opt.unsuccessful_iter_trigger
            if filter.theta_max / opt.theta_max_shrink > theta_trial
                filter = reset_filter(with(filter; theta_max = filter.theta_max / opt.theta_max_shrink))
            end
            n = 0
        end
        cnt = with(cnt; unsuccessful = n)
    else
        cnt = with(cnt; unsuccessful = 0)
    end
    if (!switching || !armijo) && ftype != STEP_WATCHDOG
        filter = augment(filter, theta_trial, varphi_trial, opt)
    end
    Trial(wt, ct, ot, alpha, alpha_z, l), filter, with(cnt; ftype), LINESEARCH_SUCCEEDED
end

# The duals after a "second chance" (MadNLP's filter line search, when the step became
# negligible): y = 0, bound duals 1.
@inline second_chance(it::Iterate) = begin
    T = eltype(it.w)
    with(it; y = map(zero, it.y), zl = map(h -> ifelse(h, one(T), zero(T)), it.b.hl),
        zu = map(h -> ifelse(h, one(T), zero(T)), it.b.hu))
end

@inline save_watchdog(it::Iterate, d, mu) = begin
    b, T = it.b, eltype(it.w)
    v0, v1 = varphi(it.obj, b, it.w, zero(T)), varphi(it.obj, b, it.w, one(T))
    d0, d1 = varphi_d(it.g, b, it.w, d.w, zero(T)), varphi_d(it.g, b, it.w, d.w, one(T))
    Watchdog(it.w, it.y, it.zl, it.zu, b.wl, b.wu, it.c, it.obj, theta(it.c),
        varphi(it.obj, b, it.w, mu), varphi_d(it.g, b, it.w, d.w, mu), (v0, v1 - v0), (d0, d1 - d0), d)
end

# Back to the watchdog's reference point (the Jacobian and Jᵀy are not re-evaluated, as in
# MadNLP); ends the watchdog.
@inline restore_watchdog(pb::Problem, it::Iterate, wd::Watchdog, cnt::Counters) =
    with(it; w = wd.w, y = wd.y, zl = wd.zl, zu = wd.zu, b = with(it.b; wl = wd.wl, wu = wd.wu), c = wd.c,
        obj = wd.obj, g = eval_grad(pb.nlp, wd.w)), wd.d, with(cnt; watchdog_active = false)

"""
    line_search_step(pb, it, d, F, D, filter, wd, cnt, mu, tau) -> (it, d, trial, filter, wd, cnt, status)

The watchdog around the filter line search (MadNLP's _line_search_step!).
"""
@inline line_search_step(pb::Problem, it::Iterate, d, F, D, filter, wd, cnt::Counters, mu, tau) = begin
    opt = pb.opt
    if opt.watchdog && !cnt.watchdog_active && cnt.watchdog_shortened >= opt.watchdog_shortened_iter_trigger
        wd = save_watchdog(it, d, mu)
        cnt = with(cnt; watchdog_active = true, watchdog_shortened = 0, watchdog_trials = 0)
    end
    # At most two passes: a failed or exhausted watchdog trial restores the reference point
    # (which ends the watchdog) and searches again from there. One call site of the line
    # search, so its code appears once in a GPU kernel.
    while true
        trial, filter, cnt, status = filter_line_search(pb, it, d, F, D, filter, wd, cnt, mu, tau)
        (opt.watchdog && cnt.watchdog_active) || return it, d, trial, filter, wd, cnt, status
        if status == LINESEARCH_SUCCEEDED && cnt.ftype != STEP_WATCHDOG
            return it, d, trial, filter, wd, with(cnt; watchdog_active = false), status
        elseif status == LINESEARCH_SUCCEEDED
            cnt = with(cnt; watchdog_trials = cnt.watchdog_trials + 1)
            cnt.watchdog_trials > opt.watchdog_trial_iter_max || return it, d, trial, filter, wd, cnt, status
        end
        it, d, cnt = restore_watchdog(pb, it, wd, cnt)
    end
end

"""
    reset_slacks(b, w, c, tol) -> (w, c)

MadNLP's reset_slacks!: if every equality row has |c| ≤ tol and every inequality row's
g(x) = c + s violates its bounds by at most tol, the slack of an inequality row with c > 0
and no upper bound, or c < 0 and no lower bound, moves onto g(x) (s += c, c = 0). θ then
measures the infeasibility of the rows, not how far a slack lags g(x) inside a one-sided
bound.
"""
@inline reset_slacks(b::Bounds, w, c, tol) = begin
    T = eltype(w)
    s, sl, su = spart(b, w), spart(b, b.wl), spart(b, b.wu)
    hl, hu = spart(b, b.hl), spart(b, b.hu)
    eq = mapreduce((i, c) -> ifelse(i, zero(T), abs(c)), max, b.ineq, c; init = zero(T))
    viol = mapreduce((i, c, s, l, u) -> ifelse(i, bound_violation(c + s, l, u), zero(T)), max, b.ineq, c, s, sl, su; init = zero(T))
    (eq > tol || viol > tol) && return w, c
    shift = map((i, c, l, u) -> ifelse(i & (((c > 0) & !u) | ((c < 0) & !l)), c, zero(T)), b.ineq, c, hl, hu)
    vcat(head(w, Val(length(w) - length(c))), s + shift), c - shift
end

# Accepts the trial point (MadNLP's _update_iterate!), after the slack reset if enabled.
@inline update_iterate(pb::Problem, it::Iterate, d::KKTVec, t::Trial, mu) = begin
    opt = pb.opt
    if opt.slack_reset
        ws, cs = reset_slacks(it.b, t.w, t.c, opt.slack_reset_tol)
        t = with(t; w = ws, c = cs)
    end
    b = adjust(it.b, t.w, mu)
    az, ks = t.alpha_z, opt.kappa_sigma
    zl = map((h, z, dz, w, l) -> reset_bound_dual(h, z + az * dz, w - l, mu, ks), b.hl, it.zl, d.zl, t.w, b.wl)
    zu = map((h, z, dz, u, w) -> reset_bound_dual(h, z + az * dz, u - w, mu, ks), b.hu, it.zu, d.zu, b.wu, t.w)
    with(it; b, w = t.w, c = t.c, obj = t.obj, y = stepped(it.y, t.alpha, d.y), zl, zu)
end

"""
    regular_phase(pb, st) -> (st, status)

MadNLP's regular!: iterations until termination or a switch to a restoration phase.
"""
function regular_phase(pb::Problem, st::State)
    opt, T = pb.opt, typeof(st.mu)
    it, mu, tau, filter, reg, d, wd, cnt = st.it, st.mu, st.tau, st.filter, st.reg, st.d, st.wd, st.cnt
    while true
        cnt.k != 0 && (it = with(it; J = eval_jac(pb.nlp, it.w)))
        it, cnt, inf_pr, inf_du, status, sc = check_convergence(pb, it, cnt)
        status == INITIAL || return State(it, mu, tau, filter, reg, d, wd, cnt), status
        H = eval_hess(pb.nlp, it.w, it.y, one(T))
        mu, tau, filter, wd, cnt = update_barrier(pb, it, mu, tau, filter, wd, cnt, inf_pr, inf_du, sc)
        F, D, d, reg, ok = inertia_correction(pb.kkt, regular_kkt(it, H), d, regular_rhs(pb, it, it.c, mu), reg, mu, opt)
        ok || return State(it, mu, tau, filter, reg, d, wd, with(cnt; k = cnt.k + 1)), ROBUST
        it, d, trial, filter, wd, cnt, status = line_search_step(pb, it, d, F, D, filter, wd, cnt, mu, tau)
        status == REGULAR && (it = second_chance(it))
        status == LINESEARCH_SUCCEEDED || return State(it, mu, tau, filter, reg, d, wd, cnt), status
        it = update_iterate(pb, it, d, trial, mu)
        it = with(it; g = eval_grad(pb.nlp, it.w))
        if opt.watchdog && !cnt.watchdog_active
            cnt = with(cnt; watchdog_shortened = trial.l == 1 ? 0 : cnt.watchdog_shortened + 1)
        end
        cnt = with(cnt; k = cnt.k + 1)
    end
end

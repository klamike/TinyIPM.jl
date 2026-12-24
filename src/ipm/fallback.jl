# Feasibility fallback (MadNLP's feasibility_rescue! with the projected-gradient method).

fallback_margin(l::T, u::T, rel) where {T} =
    l == u || !(isfinite(l) || isfinite(u)) ? zero(T) :
    min(rel * max(one(T), isfinite(l) ? (isfinite(u) ? min(abs(l), abs(u)) : abs(l)) : abs(u)), (u - l) / 4)
fallback_lo(l, u, rel) = l == u ? l : l + fallback_margin(l, u, rel)
fallback_hi(l, u, rel) = l == u ? u : u - fallback_margin(l, u, rel)

"""
    feasibility_fallback(pb, st, theta_ref) -> (st, back_to_regular)

Minimize ½‖c‖² over the bounds by projected gradient with Barzilai–Borwein steps and a
nonmonotone Armijo test; return to the regular phase if the filter accepts the result and θ
fell below `required_infeasibility_reduction θ_ref`.
"""
function feasibility_fallback(pb::Problem, st::State, theta_ref)
    opt, it, T = pb.opt, st.it, typeof(st.mu)
    b, rel = it.b, opt.fallback_margin
    lo = map((l, u) -> fallback_lo(l, u, rel), b.wl, b.wu)
    hi = map((l, u) -> fallback_hi(l, u, rel), b.wl, b.wu)
    w, c = it.w, it.c
    tol = max(opt.tol, opt.feasibility_fallback_reduction * norm_inf(c))
    phi = mapreduce(abs2, +, c) / 2
    hist = fill(phi, SVector{FALLBACK_HISTORY, T})
    tau = one(T)
    have_prev = false
    wp, gp = w, w
    iter = 0
    while iter < opt.feasibility_fallback_max_iter && norm_inf(c) > tol
        iter += 1
        g = jtprod(pb.nlp, b, eval_jac(pb.nlp, w), c)
        mapreduce((w, g, l, h) -> abs(w - clamp(w - g, l, h)), max, w, g, lo, hi; init = zero(T)) <=
            opt.fallback_stationarity_tol * max(one(T), norm_inf(c)) && break
        if have_prev
            sy = mapreduce((w, wp, g, gp) -> (w - wp) * (g - gp), +, w, wp, g, gp)
            tau = sy > 0 ? clamp(mapreduce((w, wp) -> abs2(w - wp), +, w, wp) / sy, opt.fallback_bb_min, opt.fallback_bb_max) : 2tau
        else
            tau = one(T) / max(norm_inf(g), one(T))
        end
        wp, gp, have_prev = w, g, true
        gx = mapreduce(*, +, g, wp)
        ref = maximum(hist)
        alpha = one(T)
        accepted = false
        wt, ct = w, c
        for _ in 1:opt.fallback_backtracks
            at = alpha * tau
            wt = map((w, g, l, h) -> clamp(w - at * g, l, h), w, g, lo, hi)
            ct = eval_cons(pb.nlp, b, wt)
            phi_t = mapreduce(abs2, +, ct) / 2
            if isfinite(phi_t) && phi_t <= ref - opt.fallback_armijo * (gx - mapreduce(*, +, g, wt))
                accepted = true
                phi = phi_t
                break
            end
            alpha /= 2
        end
        accepted || break
        w, c = wt, ct
        hist = Base.setindex(hist, phi, mod1(iter, FALLBACK_HISTORY))
    end
    obj = eval_obj(pb.nlp, w)
    th = theta(c)
    ok = filter_acceptable(st.filter, th, varphi(obj, b, w, st.mu)) && th <= opt.required_infeasibility_reduction * theta_ref
    ok || return st, false
    mu = st.mu
    it = with(it; w, c, obj, g = eval_grad(pb.nlp, w), J = eval_jac(pb.nlp, w),
        zl = map((h, w, l) -> ifelse(h, mu / (w - l), zero(T)), b.hl, w, b.wl),
        zu = map((h, u, w) -> ifelse(h, mu / (u - w), zero(T)), b.hu, b.wu, w))
    return_to_regular(pb, with(st; it)), true
end

"""
    feasibility_rescue(pb, st, status, from_entry, w_ref, theta_ref) -> (st, status)

At most `max_rescues` times per solve: run the fallback from the entry point of the failed
restoration (`from_entry`: `w_ref` with infeasibility `theta_ref`) or from the current point;
on failure restore the point of the failure exit and keep `status`.
"""
function feasibility_rescue(pb::Problem, st::State, status, from_entry::Bool, w_ref, theta_ref)
    st.cnt.rescues < pb.opt.max_rescues || return st, status
    st = with(st; cnt = with(st.cnt; rescues = st.cnt.rescues + 1))
    it = st.it
    w_last, c_last, obj_last = it.w, it.c, it.obj
    th_ref = theta(it.c)
    if from_entry
        st = with(st; it = with(it; w = w_ref, c = eval_cons(pb.nlp, it.b, w_ref)))
        th_ref = theta_ref
    end
    st, back = feasibility_fallback(pb, st, th_ref)
    back && return st, REGULAR
    with(st; it = with(st.it; w = w_last, c = c_last, obj = obj_last, J = eval_jac(pb.nlp, w_last))), status
end

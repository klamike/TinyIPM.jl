# Scalar rules of MadNLP's interior-point method, as plain functions of scalars, shared by the
# regular phase, the restoration phases and the fallback.

relax_lower(l, tol) = isfinite(l) ? l - max(one(l), abs(l)) * tol : l
relax_upper(u, tol) = isfinite(u) ? u + max(one(u), abs(u)) * tol : u

# The initial point pushed strictly inside [l, u] (MadCore.initialize_variable).
pushed_inside(x, l, u, push, fac) = begin
    hl, hu = isfinite(l), isfinite(u)
    if hl && hu
        min(u - min(push * max(one(x), abs(u)), fac * (u - l)), max(l + min(push * max(one(x), abs(l)), fac * (u - l)), x))
    elseif hl
        max(l + push * max(one(x), abs(l)), x)
    elseif hu
        min(u - push * max(one(x), abs(u)), x)
    else
        x
    end
end

# Distance to a bound, 1 where the bound is absent (so no Inf or NaN reaches arithmetic).
dist(has, d) = ifelse(has, d, one(d))

# A relaxed bound moved away from an iterate that has come within eps μ of it
# (MadCore.adjust_boundary!).
adjusted_lower(has, x, l, mu) = has && x - l < eps(x) * mu ? l - eps(x)^(oftype(x, 3) / 4) * max(one(x), abs(x)) : l
adjusted_upper(has, x, u, mu) = has && u - x < eps(x) * mu ? u + eps(x)^(oftype(x, 3) / 4) * max(one(x), abs(x)) : u

# Bound-dual safeguard: z ∈ [μ / (κΣ d), κΣ μ / d].
reset_bound_dual(has, z, d, mu, kappa_sigma) =
    has ? max(min(z, (kappa_sigma * mu) / d), (mu / kappa_sigma) / d) : zero(z)

# Largest step to the fraction τ of the boundary for one entry (both bounds).
max_step(w, l, u, dw, tau) = min(dw < 0 ? (-w + l) * tau / dw : oftype(w, Inf),
    dw > 0 ? (-w + u) * tau / dw : oftype(w, Inf))
max_dual_step(has, z, dz, tau) = has && dz < 0 ? (-z) * tau / dz : oftype(z, Inf)

# Log-barrier term of a distance d (Inf outside the domain).
barrier_term(has, d, mu) = has ? (d < 0 ? oftype(d, Inf) : -mu * log(d)) : zero(d)

# Violation of l ≤ g ≤ u by g.
bound_violation(g, l, u) = max(l - g, g - u, zero(g))

complementarity_error(has, d, z, mu) = has ? abs(d * z - mu) : zero(d)

next_mu(mu, mu_floor, opt) = max(mu_floor, min(opt.mu_linear_decrease * mu, mu^opt.mu_superlinear_power))
fraction_to_boundary(mu, tau_min) = max(tau_min, 1 - mu)

# Infinity norm, 0 for an empty vector.
norm_inf(v) = mapreduce(abs, max, v; init = zero(eltype(v)))

# Euclidean norm of a nonempty vector without overflow or underflow of the squares: the sum of
# squares when it is representable, otherwise the sum of squares of v / ‖v‖∞, scaled back
# (LinearAlgebra's generic_norm2, with the sum kept in the element type).
@inline norm2(v) = begin
    m = norm_inf(v)
    (iszero(m) || isinf(m)) && return m
    isfinite(length(v) * m * m) && !iszero(m * m) ? sqrt(mapreduce(abs2, +, v)) : m * sqrt(mapreduce(x -> abs2(x / m), +, v))
end

relative_search_norm(w, dw) = mapreduce((x, d) -> abs(d) / (one(x) + abs(x)), max, w, dw; init = zero(eltype(w)))

# ----------------------------------------------------------------------------------------
# Filter line-search tests (Wächter & Biegler 2006, as in MadNLP)

is_switching(varphi_d, alpha, s_phi, delta, theta, s_theta) =
    varphi_d < 0 && alpha * (-varphi_d)^s_phi > delta * theta^s_theta
is_armijo(varphi_trial, varphi, eta_phi, alpha, varphi_d) =
    varphi_trial <= varphi + eta_phi * alpha * varphi_d
is_sufficient_progress(theta_trial::T, theta, gamma_theta, varphi_trial, varphi, gamma_phi, has_constraints) where {T} =
    (has_constraints && theta_trial <= (1 - gamma_theta) * theta + 10 * eps(T) * abs(theta)) ||
    varphi_trial <= varphi - gamma_phi * theta + 10 * eps(T) * abs(varphi)
is_barr_obj_rapid_increase(varphi::T, varphi_trial, obj_max_inc) where {T} =
    varphi_trial >= varphi && log10(varphi_trial - varphi) > obj_max_inc + max(one(T), log10(abs(varphi)))

alpha_min_rule(theta, varphi_d, theta_min, opt) = begin
    if varphi_d < 0
        if theta <= theta_min
            opt.alpha_min_frac * min(opt.gamma_theta, opt.gamma_phi * theta / (-varphi_d),
                opt.delta * theta^opt.s_theta / (-varphi_d)^opt.s_phi)
        else
            opt.alpha_min_frac * min(opt.gamma_theta, -opt.gamma_phi * theta / varphi_d)
        end
    else
        opt.alpha_min_frac * opt.gamma_theta
    end
end

# ----------------------------------------------------------------------------------------
# Filter: a fixed-capacity list of (θ, φ); unused entries (Inf, Inf) block nothing. It also
# holds θ_max, the bound of its initial entry (θ_max, -∞), and θ_min, below which the
# switching condition and the Armijo test decide.

struct Filter{C, T}
    theta::SVector{C, T}
    varphi::SVector{C, T}
    count::Int
    theta_max::T
    theta_min::T
end
Filter{C, T}(theta_max, theta_min) where {C, T} = Filter{C, T}(
    Base.setindex(fill(T(Inf), SVector{C, T}), theta_max, 1),
    Base.setindex(fill(T(Inf), SVector{C, T}), T(-Inf), 1), 1, theta_max, theta_min)

# The filter emptied back to its initial entry.
reset_filter(F::Filter{C, T}) where {C, T} = Filter{C, T}(F.theta_max, F.theta_min)

# Only the first `count` entries can block (the rest, and holes among them, are (Inf, Inf)).
filter_acceptable(F::Filter, theta, varphi) = begin
    (isfinite(theta) && isfinite(varphi)) || return false
    for i in 1:F.count
        (theta <= @inbounds(F.theta[i]) || varphi <= @inbounds(F.varphi[i])) || return false
    end
    return true
end

"""
    augment(F, theta, varphi, opt) -> F

Adds the envelope of (θ, φ), the entry (θ', φ') = ((1 - γθ) θ, φ - γφ θ) (MadNLP's
augment_filter!). An entry (θ_i, φ_i) blocks the points with θ > θ_i and φ > φ_i, so an entry
with θ' ≤ θ_i and φ' ≤ φ_i blocks a superset of it. While the filter has room the entry is
appended, as in MadNLP. On a full filter a new entry that a stored one dominates is not
added; otherwise the entries it dominates are dropped (holes, which are reused), then, if no
slot is free, those that another stored entry dominates; only when the C entries are
mutually nondominated is the new entry merged with the stored entry j (not the initial one)
for which the merge adds the least, the rectangle |θ' - θ_j| |φ' - φ_j|. The merged entry
(min(θ', θ_j), min(φ', φ_j)) blocks both. Dropping or not adding dominated entries changes
no acceptance decision and a merge only makes the filter stricter, so while at most C
entries are nondominated the decisions are those of MadNLP's unbounded filter.
"""
augment(F::Filter{C, T}, theta, varphi, opt) where {C, T} = begin
    th, ph = (1 - opt.gamma_theta) * theta, varphi - opt.gamma_phi * theta
    if F.count < C                                           # room: append
        n = F.count + 1
        return Filter(Base.setindex(F.theta, th, n), Base.setindex(F.varphi, ph, n), n, F.theta_max, F.theta_min)
    end
    for i in 1:C                                             # full: nothing new to block
        (@inbounds(F.theta[i]) <= th && @inbounds(F.varphi[i]) <= ph) && return F
    end
    # The prunings in order, each dropping the entries one entry dominates (holes): the new
    # entry (k = 0); if no slot is then free each stored entry k = 1..C; if still none, the
    # new entry merged into the entry j that adds the least, which drops j among others. One
    # loop, so that the C-wide pruning is compiled once.
    tv, pv = F.theta, F.varphi
    k, j, merged = 0, 0, false
    while true
        a, b = k == 0 ? (th, ph) : (@inbounds(tv[k]), @inbounds(pv[k]))
        if !isinf(a)
            dom = (a .<= tv) .& (b .<= pv) .& (SVector{C, Int}(ntuple(identity, Val(C))) .!= k)
            tv, pv = ifelse.(dom, T(Inf), tv), ifelse.(dom, T(Inf), pv)
        end
        merged && break
        if k == 0 || k == C
            j = first_hole(tv)
            j != 0 && break
            if k == C                                        # C nondominated entries: merge
                j, best = 2, T(Inf)
                for i in 2:C
                    area = abs(th - @inbounds(tv[i])) * abs(ph - @inbounds(pv[i]))
                    area < best && ((j, best) = (i, area))
                end
                th, ph = min(th, @inbounds(tv[j])), min(ph, @inbounds(pv[j]))
                k, merged = 0, true
                continue
            end
        end
        k += 1
    end
    Filter(Base.setindex(tv, th, j), Base.setindex(pv, ph, j), C, F.theta_max, F.theta_min)
end

# The first hole (θ = Inf; stored entries have finite θ), 0 if none.
@inline first_hole(tv::SVector{C}) where {C} = begin
    for i in 1:C
        isinf(@inbounds(tv[i])) && return i
    end
    0
end

"""
    step_type(filter, theta, theta_trial, varphi, varphi_trial, switching, armijo, opt, has_constraints)

MadNLP's `get_ftype`: STEP_F (Armijo near feasibility), STEP_H (filter) or STEP_NONE.
"""
step_type(F::Filter, theta, theta_trial, varphi, varphi_trial, switching, armijo, opt, has_constraints) = begin
    if !filter_acceptable(F, theta_trial, varphi_trial) || is_barr_obj_rapid_increase(varphi, varphi_trial, opt.obj_max_inc)
        STEP_NONE
    elseif theta <= F.theta_min && switching
        armijo ? STEP_F : STEP_NONE
    else
        is_sufficient_progress(theta_trial, theta, opt.gamma_theta, varphi_trial, varphi, opt.gamma_phi, has_constraints) ?
            STEP_H : STEP_NONE
    end
end

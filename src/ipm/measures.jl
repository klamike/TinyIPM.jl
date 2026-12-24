# The barrier function and the measures of MadNLP's interior-point method, built from the
# scalar rules of rules.jl.

# Barrier function φ_μ and its directional derivative along dw.
varphi(obj, b::Bounds, w, mu) = obj + mapreduce((h, w, l) -> barrier_term(h, w - l, mu), +, b.hl, w, b.wl) +
    mapreduce((h, u, w) -> barrier_term(h, u - w, mu), +, b.hu, b.wu, w)
varphi_d(g, b::Bounds, w, dw, mu) = mapreduce((g, w, l, u, d) -> (g - mu / (w - l) + mu / (u - w)) * d, +, g, w, b.wl, b.wu, dw)

# Constraint violation θ = ‖c‖₁.
theta(c) = mapreduce(abs, +, c)

# Largest primal and dual steps to the fraction τ of the boundary.
alpha_max(b::Bounds, w, dw, tau) = mapreduce((w, l, u, d) -> max_step(w, l, u, d, tau), min, w, b.wl, b.wu, dw; init = one(eltype(w)))
alpha_dual(b::Bounds, zl, zu, dzl, dzu, tau) = min(mapreduce((h, z, d) -> max_dual_step(h, z, d, tau), min, b.hl, zl, dzl; init = one(eltype(zl))),
    mapreduce((h, z, d) -> max_dual_step(h, z, d, tau), min, b.hu, zu, dzu; init = one(eltype(zl))))

nlower(b::Bounds) = mapreduce(identity, +, b.hl)
nupper(b::Bounds) = mapreduce(identity, +, b.hu)
# Scalings s_d and s_c of the optimality error.
scale_d(b::Bounds, y, zl, zu, s_max) =
    max(s_max, (mapreduce(abs, +, y) + mapreduce(abs, +, zl) + mapreduce(abs, +, zu)) / max(1, length(y) + nlower(b) + nupper(b))) / s_max
scale_c(b::Bounds, zl, zu, s_max) = max(s_max, (mapreduce(abs, +, zl) + mapreduce(abs, +, zu)) / max(1, nlower(b) + nupper(b))) / s_max
inf_compl(b::Bounds, w, zl, zu, mu, sc) = max(mapreduce((h, w, l, z) -> abs(complementarity_error(h, w - l, z, mu)), max, b.hl, w, b.wl, zl; init = zero(eltype(w))),
    mapreduce((h, u, w, z) -> abs(complementarity_error(h, u - w, z, mu)), max, b.hu, b.wu, w, zu; init = zero(eltype(w)))) / sc

# MadNLP's get_inf_pr_orig: |c| on equality rows; on inequality rows the larger of the
# violation of the slack bounds by g(x) = c + s and |y| |c|.
inf_pr_orig(b::Bounds, w, c, y) = mapreduce((i, c, s, sl, su, y) -> abs(ifelse(i, max(bound_violation(c + s, sl, su), abs(y) * abs(c)), abs(c))), max, b.ineq, c, spart(b, w), spart(b, b.wl), spart(b, b.wu), y; init = zero(eltype(w)))

# MadNLP's get_F: the primal-dual error ‖·‖₁ used by the soft restoration.
primal_dual_error(b::Bounds, w, c, g, zl, zu, jacl, mu) = begin
    T = eltype(w)
    bound_error(h, d, z) = ifelse(h, ifelse((d >= 0) & (z >= 0), abs(d * z - mu), T(Inf)), zero(T))
    F3 = mapreduce((h, w, l, z) -> bound_error(h, w - l, z), +, b.hl, w, b.wl, zl)
    F4 = mapreduce((h, u, w, z) -> bound_error(h, u - w, z), +, b.hu, b.wu, w, zu)
    mapreduce(abs, +, c) + mapreduce((g, zl, zu, jl) -> abs(g - zl + zu + jl), +, g, zl, zu, jacl) + F3 + F4
end

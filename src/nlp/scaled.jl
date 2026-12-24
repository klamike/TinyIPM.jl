# The problem as the solver sees it: the callbacks scaled and written on the full primal
# vector w = (x, s), and the bounds of w.
#
# s_i is the slack of an inequality row (c_i = g_i(x) - s_i) and a placeholder fixed at 0 on
# an equality row (c_i = g_i(x) - rhs_i).

"""
    Bounds

Bounds of the full primal vector (relaxed, scaled and moved by `adjust`), their masks, the
inequality-row mask and the scaled equality right-hand sides.
"""
struct Bounds{V, VB, VM, VBM}
    wl::V
    wu::V
    hl::VB
    hu::VB
    ineq::VBM
    rhs::VM
end

# The slack part (last M entries) of a primal vector, M = the number of rows of `b`.
spart(b::Bounds{<:SVector, <:SVector, <:SVector{M}}, v::SVector) where {M} = tail(v, Val(M))

# MadNLP's adjust_boundary!: relaxed bounds move away from an iterate within eps μ of them.
@inline adjust(b::Bounds, w, mu) = with(b; wl = map((h, w, l) -> adjusted_lower(h, w, l, mu), b.hl, w, b.wl),
    wu = map((h, w, u) -> adjusted_upper(h, w, u, mu), b.hu, w, b.wu))

# Distances to the bounds (1 where a bound is absent).
@inline lower_dist(b::Bounds, w) = map((h, w, l) -> dist(h, w - l), b.hl, w, b.wl)
@inline upper_dist(b::Bounds, w) = map((h, u, w) -> dist(h, u - w), b.hu, b.wu, w)

"""
    Scaled{N, M, T, NLP, P}

The callbacks of a TinyNLP at parameter `p`, scaled by `sf` (objective) and `sc` (rows), on
the full primal vector, with the fixed variables (xl == xu, mask `fixed`, values `xfix`) made
parameters as in MadNLP's `MakeParameter` for dense callbacks: they stay in the vector at
their value and have no bounds, their gradient entry is x - xfix (zero at every iterate), their
Jacobian columns are zero and their rows and columns of the Hessian those of the identity. The
Newton step of a fixed variable is then exactly zero; its bound multiplier is ∇f + Jᵀy at
the solution (MadNLP's `update_z!`).
"""
struct Scaled{N, M, T, NLP, P}
    nlp::NLP
    p::P
    sf::T
    sc::SVector{M, T}
    fixed::SVector{N, Bool}
    xfix::SVector{N, T}
end
xpart(::Scaled{N}, w) where {N} = head(w, Val(N))
spart(::Scaled{N, M}, w) where {N, M} = tail(w, Val(M))

# J with the columns of the fixed variables set to zero. Instances without fixed variables
# (the usual case) skip the masks; the result is the same.
without_columns(J::SMatrix{M, N, T}, fixed::SVector{N, Bool}) where {M, N, T} =
    any(fixed) ? SMatrix{M, N, T}(ntuple(k -> ifelse(fixed[(k - 1) ÷ M + 1], zero(T), J[k]), Val(M * N))) : J
# H with the rows and columns of the fixed variables replaced by those of the identity.
with_unit_rows(H::SMatrix{N, N, T}, fixed::SVector{N, Bool}) where {N, T} =
    any(fixed) ? SMatrix{N, N, T}(ntuple(Val(N * N)) do k
        i, j = (k - 1) % N + 1, (k - 1) ÷ N + 1
        ifelse(fixed[i] | fixed[j], ifelse(i == j, one(T), zero(T)), H[k])
    end) : H

# The callbacks of the scaled problem at w.
eval_obj(S::Scaled, w) = S.sf * obj_value(S.nlp, xpart(S, w), S.p)
eval_grad(S::Scaled{N, M, T}, w) where {N, M, T} = begin
    x = xpart(S, w)
    g = S.sf * grad_value(S.nlp, x, S.p)
    vcat(any(S.fixed) ? ifelse.(S.fixed, x - S.xfix, g) : g, zero(SVector{M, T}))
end
eval_cons(S::Scaled, b::Bounds, w) =
    map((s, g, i, ws, r) -> s * g - ifelse(i, ws, r), S.sc, cons_value(S.nlp, xpart(S, w), S.p), b.ineq, spart(S, w), b.rhs)
eval_jac(S::Scaled, w) = without_columns(diagm(S.sc) * jac_value(S.nlp, xpart(S, w), S.p), S.fixed)
eval_hess(S::Scaled, w, y, sigma) = with_unit_rows(hess_value(S.nlp, xpart(S, w), S.sc .* y, sigma * S.sf, S.p), S.fixed)

# Jᵀy over the full primal vector (the slack columns of J are -I on inequality rows).
jtprod(::Scaled, b::Bounds{<:SVector{K, T}}, J, y) where {K, T} = vcat(J' * y, map((i, y) -> ifelse(i, -y, zero(T)), b.ineq, y))

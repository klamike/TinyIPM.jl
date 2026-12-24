# Reductions of the unreduced KKT system to the symmetric matrix that is factorized.
#
# SlackEliminated eliminates the bound duals and the slacks, which leaves the
# (N + M)-dimensional symmetric indefinite matrix
#
#   [ H + diag(pd + δw + Σ)ₓ   Jxᵀ             ]
#   [ Jx                       diag(dd − δc − Ds) ]
#
# with Σ = zl/dl + zu/du and Ds = 1 / (pd + δw + Σ)ₛ on inequality rows (0 on equality rows).
# Its pattern does not depend on which rows are inequalities.

abstract type Reduction end

"""
    SlackEliminated()

Reduction to the (x, y) system with the slacks and bound duals eliminated (the default).
"""
struct SlackEliminated <: Reduction end

"""
    StaticFactors{R, F, V}

The factorization of a reduced matrix of static size: the reduction, the Bunch–Kaufman
factors and, for `SlackEliminated`, the eliminated slack diagonal `Ds`.
"""
struct StaticFactors{R <: Reduction, F, V}
    reduction::R
    F::F
    Ds::V
end

"""
    expected_inertia(r, n, m) -> Inertia

The inertia of the reduced matrix when the unreduced one has the inertia MadNLP requires
(no zero eigenvalue, as many positive ones as primal entries); the eliminated slacks are
positive.
"""
expected_inertia(::SlackEliminated, n, m) = Inertia(n, m, 0)

# Inverse curvature of the eliminated slacks (0 on equality rows), for primal diagonal pdw + Σ.
slack_inverse(D::KKTData{<:SMatrix{N, N}, <:SMatrix{M, N}}, pdw_sig) where {N, M} = begin
    ss = tail(pdw_sig, Val(M))
    ifelse.(D.ineq, inv.(ss), zero(ss))
end

"""
    assemble(r::SlackEliminated, D) -> (A, Ds)

The reduced matrix and the eliminated slack diagonal.
"""
@inline assemble(::SlackEliminated, D::KKTData{<:SMatrix{N, N}, <:SMatrix{M, N}}) where {N, M} = begin
    pdw_sig = (D.pd .+ D.dw) + bound_sigma(D)
    Ds = slack_inverse(D, pdw_sig)
    W = D.H + diagm(head(pdw_sig, Val(N)))
    vcat(hcat(W, D.J'), hcat(D.J, diagm((D.dd .- D.dc) - Ds))), Ds
end

"""
    factorize(K, D) -> (K, Factored)

Assembles the reduced matrix of `D` and factorizes it. `K` is the reduction and the result a
`StaticFactors`.
"""
factorize(r::SlackEliminated, D::KKTData{<:SMatrix{N, N}}) where {N} = begin
    A, Ds = assemble(r, D)
    F, f = bunch_kaufman(A, Val(N))
    StaticFactors(r, F, Ds), f
end

# Primal right-hand side with the bound parts eliminated.
@inline eliminated_bw(D::KKTData{<:SMatrix, <:SMatrix, <:SVector{K, T}}, b::KKTVec) where {K, T} =
    b.w + ifelse.(D.hl, b.zl ./ D.dl, zero(T)) + ifelse.(D.hu, b.zu ./ D.du, zero(T))

"""
    reduce_rhs(K, D, b) -> rhs

The right-hand side of the reduced system for the unreduced right-hand side `b`.
"""
@inline reduce_rhs(K::StaticFactors{SlackEliminated}, D::KKTData{<:SMatrix{N, N}, <:SMatrix{M, N}}, b::KKTVec) where {N, M} = begin
    bx, bs = split_nm(eliminated_bw(D, b), Val(N), Val(M))
    vcat(bx, b.y + K.Ds .* bs)
end

"""
    recover(K, D, x, b) -> d

The unreduced solution from the solution `x` of the reduced system for right-hand side `b`.
"""
@inline recover(K::StaticFactors{SlackEliminated}, D::KKTData{<:SMatrix{N, N}, <:SMatrix{M, N}, <:SVector{L, T}}, x,
        b::KKTVec) where {N, M, L, T} = begin
    bs = tail(eliminated_bw(D, b), Val(M))
    dx, dy = split_nm(x, Val(N), Val(M))
    ds = ifelse.(D.ineq, K.Ds .* (bs + dy), zero(T))
    dw = vcat(dx, ds)
    dzl = ifelse.(D.hl, (b.zl - D.zl .* dw) ./ D.dl, zero(T))
    dzu = ifelse.(D.hu, (D.zu .* dw - b.zu) ./ D.du, zero(T))
    KKTVec(dw, dy, dzl, dzu)
end

"""
    kkt_solve(K, D, b) -> d

One direct solve of the unreduced system through the factorized reduced matrix.
"""
kkt_solve(K::StaticFactors, D::KKTData, b::KKTVec) =
    recover(K, D, bk_solve(K.F, reduce_rhs(K, D, b)), b)

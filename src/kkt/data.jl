# The KKT system of one instance, in MadNLP's unreduced form over the full primal vector
# w = (x, s) ∈ ℝᴷ (K = N + M; the slack of an equality row is a placeholder that never moves):
#
#   [ H + Pd    Jᵀ    -I_l   I_u ] [dw ]   [bw ]
#   [ J         Dd     0     0   ] [dy ] = [by ]
#   [ Zl        0      Dl    0   ] [dzl]   [bzl]
#   [ Zu        0      0    -Du  ] [dzu]   [bzu]
#
# with J = [Jx  -I_ineq], Dl = w - wl, Du = wu - w (bounded entries only), Pd = diag(pd + δw)
# and Dd = diag(dd - δc). A reduction (slack_eliminated.jl) turns it into a smaller symmetric
# matrix for the factorization; refinement (correction.jl) works on the unreduced residual.

"""
    KKTVec

A vector of the unreduced KKT space: primal `w`, constraint part `y`, bound parts `zl`, `zu`
(zero where the bound is absent).
"""
struct KKTVec{V, VM}
    w::V
    y::VM
    zl::V
    zu::V
end
Base.zero(::Type{KKTVec{V, VM}}) where {V <: SVector, VM <: SVector} = KKTVec(zero(V), zero(VM), zero(V), zero(V))
norm_inf(v::KKTVec) = max(norm_inf(v.w), norm_inf(v.y), norm_inf(v.zl), norm_inf(v.zu))
all_finite(v::KKTVec) = all(isfinite, v.w) && all(isfinite, v.y) && all(isfinite, v.zl) && all(isfinite, v.zu)

# `map` part by part.
@inline Base.map(f::F, x::KKTVec, xs::KKTVec...) where {F} =
    KKTVec(map((v...) -> map(f, v...), parts(x), map(parts, xs)...)...)
parts(d::KKTVec) = (d.w, d.y, d.zl, d.zu)

# First N and last M entries of a K-vector.
head(v::SVector, ::Val{N}) where {N} = SVector{N}(ntuple(i -> @inbounds(v[i]), Val(N)))
tail(v::SVector{K}, ::Val{M}) where {K, M} = SVector{M}(ntuple(i -> @inbounds(v[K - M + i]), Val(M)))
split_nm(v::SVector, ::Val{N}, ::Val{M}) where {N, M} = (head(v, Val(N)), tail(v, Val(M)))

"""
    KKTData

The data of the unreduced matrix: the x-block Hessian `H` and Jacobian `J`, the masks of
inequality rows (`ineq`) and of bounded entries (`hl`, `hu`), the primal and dual diagonals
of the phase (`pd`, `dd`), the bound duals (`zl`, `zu`) and the distances to the bounds
(`dl`, `du`), and the inertia-correction shifts `dw`, `dc`, which every use adds as
`pd[i] + dw` and `dd[i] - dc`.
"""
struct KKTData{HT, JT, V, VM, VB, VBM, T}
    H::HT
    J::JT
    ineq::VBM
    hl::VB
    hu::VB
    pd::V
    dd::VM
    zl::V
    zu::V
    dl::V
    du::V
    dw::T
    dc::T
end

nprimal(D::KKTData) = size(D.H, 1)
ndual(D::KKTData) = size(D.J, 1)

# Diagonal of the eliminated bound duals, Σ = zl/dl + zu/du.
bound_sigma(D::KKTData{<:SMatrix, <:SMatrix, <:SVector{K, T}}) where {K, T} =
    ifelse.(D.hl, D.zl ./ D.dl, zero(T)) + ifelse.(D.hu, D.zu ./ D.du, zero(T))

"""
    kkt_mul(D, d) -> KKTVec

Product of the unreduced matrix with `d`.
"""
kkt_mul(D::KKTData{<:SMatrix{N, N}, <:SMatrix{M, N}, <:SVector{K, T}}, d::KKTVec) where {N, M, K, T} = begin
    dx, ds = head(d.w, Val(N)), tail(d.w, Val(M))
    rw = vcat(D.H * dx + D.J' * d.y, ifelse.(D.ineq, -d.y, zero(T))) + (D.pd .+ D.dw) .* d.w -
        ifelse.(D.hl, d.zl, zero(T)) + ifelse.(D.hu, d.zu, zero(T))
    ry = D.J * dx - ifelse.(D.ineq, ds, zero(T)) + (D.dd .- D.dc) .* d.y
    rzl = ifelse.(D.hl, D.zl .* d.w + D.dl .* d.zl, zero(T))
    rzu = ifelse.(D.hu, D.zu .* d.w - D.du .* d.zu, zero(T))
    KKTVec(rw, ry, rzl, rzu)
end

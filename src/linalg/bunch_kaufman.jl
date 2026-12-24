# Dense symmetric-indefinite factorization P A Pᵀ = L D Lᵀ by Bunch–Kaufman (partial pivoting,
# 1×1 and 2×2 pivots), and the inertia of A read off D (Sylvester). One set of loops on any
# mutable matrix (`bk_factor!`, `bk_solve!`); the static front end (`bunch_kaufman`,
# `bk_solve`) runs them on MMatrix/MVector copies, which do not escape and live in registers
# or local memory, so it is allocation-free.
#
# Zero pivots. A KKT matrix [W Jᵀ; J -D] (N primal rows, then the constraint rows) with a
# rank-deficient J has a constraint pivot that cancels to rounding level. Counting only exact
# zeros makes the inertia, and with it the path of the interior-point method, depend on how
# the last bits round (CPU, compiler, GPU). A pivot therefore counts as zero when it is below
# a threshold of its original row (`zero_pivot_thresholds`), which is 0 for primal rows.

"""
    BKFactors{K, T}

`L` (unit lower, stored below the diagonal), the block diagonal `D` (diagonal in `d`,
subdiagonal of the 2×2 blocks in `e`, zero elsewhere) and the symmetric permutation `perm`.
"""
struct BKFactors{K, T, L}
    LD::SMatrix{K, K, T, L}
    e::SVector{K, T}
    perm::SVector{K, Int32}
end

# Inertia contribution of a 1×1 pivot d, counted as zero when |d| ≤ t.
pivot_inertia(d, t) = d > t ? Inertia(1, 0, 0) : d < -t ? Inertia(0, 1, 0) : Inertia(0, 0, 1)

# Inertia contribution of a 2×2 pivot [a b; b c] from its eigenvalues, each counted as zero
# when its magnitude is ≤ t. The small eigenvalue is det / λ_big, which keeps the sign of the
# determinant.
pivot_inertia(a, b, c, t) = begin
    m, r = (a + c) / 2, sqrt(((a - c) / 2)^2 + b^2)
    lbig = m >= 0 ? m + r : m - r
    lsmall = lbig == 0 ? zero(lbig) : (a * c - b * b) / lbig
    pivot_inertia(lbig, t) + pivot_inertia(lsmall, t)
end

# The constants of the zero-pivot test in Float64; for another precision T they are in the
# same units (zero_pivot_tols): the column test is a multiple of ε(T) (about 45 ε), the
# Schur test a multiple of √ε(T) (about √ε / 1.5).
const ZERO_PIVOT_COLUMN_TOL = 1e-14
const ZERO_PIVOT_SCHUR_TOL = 1e-8
# |W_jj| is floored at this fraction of max_j |W_jj| in s_o.
const ZERO_PIVOT_W_FLOOR = 1e-8

"""
    zero_pivot_tols(T) -> (column, schur)

The column and Schur tolerances of the zero-pivot test in precision T, which equal
`ZERO_PIVOT_COLUMN_TOL` and `ZERO_PIVOT_SCHUR_TOL` in Float64.

Column test. Bunch–Kaufman with bounded growth is backward stable: the computed factors are
exact for A + E with |E| ≤ c ε |A|-sized terms, c a modest multiple of K. The pivot of a row
that depends on earlier rows is zero in exact arithmetic, so the computed one is of the size
of E in its column, c ε max_i |A[i, o]|: the tolerance is a multiple of ε(T) (45 ε in
Float64, 1e-14), and keeps that multiple in any precision.

Schur test. A pivot of a dependent row lies near c ε (column size) while the pivot of a row
whose variables reach their bounds lies near its estimate s_o. τ must lie between the two
ratios to s_o, rounding level and order one; with nothing known of the problem the choice
with the same margin on both sides is the geometric middle, a multiple of √ε(T) (1e-8 in
Float64, about √ε / 1.5).
"""
@inline zero_pivot_tols(::Type{T}) where {T} =
    (T(ZERO_PIVOT_COLUMN_TOL * (eps(T) / eps(Float64))), T(ZERO_PIVOT_SCHUR_TOL * sqrt(eps(T) / eps(Float64))))

"""
    zero_pivot_threshold(A, N, o, winv) -> t

Threshold below which the pivot of original row `o` of the symmetric KKT matrix
`A = [W Jᵀ; J -D]` (W of size N, including the barrier term Σ) counts as zero: 0 for a
primal row; for a constraint row the smaller of `tc max_i |A[i, o]|` and `τ s_o`, with the
tolerances (tc, τ) of `zero_pivot_tols(T)` and

    s_o = Σ_j J_oj² / max(|W_jj|, wfloor),   wfloor = ZERO_PIVOT_W_FLOOR max_j |W_jj|.

Derivation. Eliminating the primal block leaves the Schur pivot -(J W⁻¹ Jᵀ)_oo - D_oo of row
o, and s_o is the estimate of (J W⁻¹ Jᵀ)_oo with W replaced by its diagonal. When a bound of
a variable in the row becomes active, its barrier term makes W_jj large and the pivot small,
but the pivot stays near s_o, which shrinks with it: it is not flagged. A row that depends
on earlier rows has a pivot that cancels to rounding level, far below s_o: it is flagged.
The column test alone (the first term) misreads active bounds as dependence; s_o alone
misreads rows of tiny but well-defined pivots. The floor keeps s_o finite when W_jj = 0 (a
variable without curvature or bounds); such a term then dominates s_o and the column test
decides.
"""
@inline zero_pivot_threshold(A::AbstractMatrix{T}, N, o, winv) where {T} = begin
    o <= N && return zero(T)
    K = size(A, 1)
    cmax, s = zero(T), zero(T)
    @inbounds for i in 1:K
        cmax = max(cmax, abs(A[i, o]))
    end
    @inbounds for j in 1:N
        s += A[o, j]^2 * winv[j]
    end
    tc, tau = zero_pivot_tols(T)
    min(tc * cmax, tau * s)
end

# 1 / max(|W_jj|, wfloor), the weights of s_o (computed once per matrix: N divisions).
@inline zero_pivot_weight(A::AbstractMatrix{T}, j, wfloor) where {T} = one(T) / max(abs(A[j, j]), wfloor)

# The floor of |W_jj| in s_o (positive, so that s_o has no 0/0).
@inline zero_pivot_wfloor(A::AbstractMatrix{T}, N) where {T} = begin
    wmax = zero(T)
    @inbounds for j in 1:N
        wmax = max(wmax, abs(A[j, j]))
    end
    max(T(ZERO_PIVOT_W_FLOOR) * wmax, floatmin(T))
end

"""
    zero_pivot_thresholds!(thr, A, N) -> thr

The thresholds of `zero_pivot_threshold` for every row of the unfactored `A` with N primal
rows; with N = size(A, 1) they are all zero (only exact zeros count).
"""
@inline zero_pivot_thresholds!(thr::AbstractVector, A::AbstractMatrix, N) = begin
    wfloor = zero_pivot_wfloor(A, N)
    winv = ntuple(j -> zero_pivot_weight(A, j, wfloor), N)
    @inbounds for o in eachindex(thr)
        thr[o] = zero_pivot_threshold(A, N, o, winv)
    end
    thr
end
zero_pivot_thresholds(A::SMatrix{K, K, T}, ::Val{N}) where {K, T, N} = begin
    wfloor = zero_pivot_wfloor(A, N)
    winv = ntuple(j -> zero_pivot_weight(A, j, wfloor), Val(N))
    SVector{K, T}(ntuple(o -> zero_pivot_threshold(A, N, o, winv), Val(K)))
end

# Swap rows/cols i ≠ j of the trailing block (k:K, stored full) and rows i, j of the
# computed columns of L (1:k-1).
@inline swap_sym!(A, i, j, k, K) = begin
    @inbounds for c in 1:(k - 1)
        A[i, c], A[j, c] = A[j, c], A[i, c]
    end
    @inbounds for c in k:K
        A[i, c], A[j, c] = A[j, c], A[i, c]
    end
    @inbounds for r in k:K
        A[r, i], A[r, j] = A[r, j], A[r, i]
    end
    return nothing
end

"""
    bk_factor!(A, e, perm, thr) -> Factored

Factorizes the symmetric K × K matrix `A` (both triangles read) in place: on return `A`
holds `L` below the diagonal and the diagonal of `D`, `e` the subdiagonal of the 2×2 blocks
of `D` (zero elsewhere) and `perm` the symmetric permutation. A 1×1 pivot of original row o
with |d| ≤ thr[o] counts as a zero eigenvalue, and so does an eigenvalue of a 2×2 pivot
below the larger threshold of its two rows (`zero_pivot_thresholds!`; zero thresholds count
exact zeros only). Such pivots are left in `D`; the factors are then not used for solves
(`ok == false`). `zero_tol` of the result is the largest threshold.
"""
@inline function bk_factor!(A::AbstractMatrix{T}, e::AbstractVector{T}, perm::AbstractVector{Int32},
        thr::AbstractVector{T}) where {T}
    K = size(A, 1)
    @inbounds for i in 1:K
        e[i] = zero(T)
        perm[i] = Int32(i)
    end
    alpha = bk_alpha(T)
    inertia = Inertia(0, 0, 0)
    k = 1
    @inbounds while k <= K
        akk = abs(A[k, k])
        r, colmax = k, zero(T)
        for i in (k + 1):K
            v = abs(A[i, k])
            if v > colmax
                r, colmax = i, v
            end
        end
        if max(akk, colmax) == 0
            inertia += Inertia(0, 0, 1)
            k += 1
            continue
        end
        step, kp = 1, k
        if akk < alpha * colmax
            rowmax = zero(T)
            for j in k:K
                j == r && continue
                rowmax = max(rowmax, abs(A[r, j]))
            end
            if akk * rowmax >= alpha * colmax * colmax
                kp = k
            elseif abs(A[r, r]) >= alpha * rowmax
                kp = r
            else
                step, kp = 2, r
            end
        end
        kk = k + step - 1
        if kp != kk
            swap_sym!(A, kk, kp, k, K)
            perm[kk], perm[kp] = perm[kp], perm[kk]
        end
        if step == 1
            d = A[k, k]
            inertia += pivot_inertia(d, thr[perm[k]])
            for i in (k + 1):K
                A[i, k] /= d
            end
            for j in (k + 1):K
                ljd = A[j, k] * d
                for i in (k + 1):K
                    A[i, j] -= A[i, k] * ljd
                end
            end
        else
            a, b, c = A[k, k], A[k + 1, k], A[k + 1, k + 1]
            inertia += pivot_inertia(a, b, c, max(thr[perm[k]], thr[perm[k + 1]]))
            det = a * c - b * b
            e[k] = b
            for i in (k + 2):K
                u, v = A[i, k], A[i, k + 1]               # row i of A[:, k:k+1]
                A[i, k] = (c * u - b * v) / det           # (A D⁻¹)[i, :]
                A[i, k + 1] = (a * v - b * u) / det
            end
            for j in (k + 2):K
                uj, vj = A[j, k], A[j, k + 1]             # L entries of row j
                # A[i,j] -= L[i,:] D L[j,:]ᵀ; D L[j,:]ᵀ = original A[j, k:k+1]
                wj1 = a * uj + b * vj
                wj2 = b * uj + c * vj
                for i in (k + 2):K
                    A[i, j] -= A[i, k] * wj1 + A[i, k + 1] * wj2
                end
            end
            A[k + 1, k] = zero(T)                         # L is identity inside the block
        end
        k += step
    end
    tmax = zero(T)
    @inbounds for i in 1:K
        tmax = max(tmax, thr[i])
    end
    return Factored(inertia.nzero == 0, inertia, tmax)
end

"""
    bk_solve!(x, w, LD, e, perm, b) -> x

Solves A x = b with the factors of `bk_factor!` (`LD`, `e`, `perm`); `w` is a work vector of
the same length. `x` and `w` must not alias `b` or each other.
"""
@inline function bk_solve!(x::AbstractVector{T}, w::AbstractVector{T}, LD::AbstractMatrix{T}, e::AbstractVector{T},
        perm::AbstractVector{Int32}, b::AbstractVector{T}) where {T}
    K = length(b)
    @inbounds begin
        for i in 1:K
            w[i] = b[perm[i]]
        end
        for j in 1:K, i in (j + 1):K                      # L y = P b
            w[i] -= LD[i, j] * w[j]
        end
        k = 1
        while k <= K                                      # D z = y
            if k < K && e[k] != 0
                a, b2, c = LD[k, k], e[k], LD[k + 1, k + 1]
                det = a * c - b2 * b2
                u, v = w[k], w[k + 1]
                w[k] = (c * u - b2 * v) / det
                w[k + 1] = (a * v - b2 * u) / det
                k += 2
            else
                w[k] /= LD[k, k]
                k += 1
            end
        end
        for j in K:-1:1, i in (j + 1):K                   # Lᵀ v = z
            w[j] -= LD[i, j] * w[i]
        end
        for i in 1:K                                      # x = Pᵀ v
            x[perm[i]] = w[i]
        end
    end
    return x
end

"""
    bunch_kaufman(A::SMatrix{K,K}, Val(N) = Val(K)) -> (BKFactors, Factored)

`bk_factor!` on a stack copy of the symmetric `A` whose first N rows are primal, with the
zero-pivot thresholds of the KKT matrix (`zero_pivot_threshold`). With a zero pivot
(`nzero > 0`) `bk_solve` is not meaningful.
"""
function bunch_kaufman(A0::SMatrix{K, K, T, L}, nprimal::Val = Val(K)) where {K, T, L}
    thr = zero_pivot_thresholds(A0, nprimal)
    A = MMatrix(A0)
    e = MVector{K, T}(undef)
    perm = MVector{K, Int32}(undef)
    f = bk_factor!(A, e, perm, thr)
    return BKFactors(SMatrix(A), SVector(e), SVector(perm)), f
end

"""
    bk_solve(F::BKFactors, b::SVector) -> x with A x = b
"""
bk_solve(F::BKFactors{K, T}, b::SVector{K, T}) where {K, T} =
    SVector(bk_solve!(MVector{K, T}(undef), MVector{K, T}(undef), F.LD, F.e, F.perm, b))

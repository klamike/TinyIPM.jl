# What a factorization reports to the solver: whether its factors can be used, and the
# inertia, which drives the inertia correction of the filter line search. A failed
# factorization (`ok == false`) is treated by the caller as a wrong inertia. The dense
# Bunch–Kaufman of bunch_kaufman.jl has two forms of the same loops: the in-place form on a
# mutable matrix (`bk_factor!`, `bk_solve!`), and the value form on static arrays that the
# solver uses (`bunch_kaufman`, `bk_solve`), which runs the in-place form on stack copies.

"""
    Inertia(npos, nneg, nzero)

Numbers of positive, negative and zero eigenvalues of a factorized symmetric matrix.
"""
struct Inertia
    npos::Int32
    nneg::Int32
    nzero::Int32
end
Base.:+(a::Inertia, b::Inertia) = Inertia(a.npos + b.npos, a.nneg + b.nneg, a.nzero + b.nzero)

"""
    Factored(ok, inertia, zero_tol)

Outcome of a numeric factorization: `ok` when the factors can be used for solves, the
inertia of the factorized matrix, and `zero_tol`, the largest magnitude below which a pivot
counted as a zero eigenvalue (0 when only exact zeros count). A shift meant to move a zero
pivot away from zero must exceed it (`next_shifts`).
"""
struct Factored{T}
    ok::Bool
    inertia::Inertia
    zero_tol::T
end

# Iterative refinement on the unreduced system and the inertia correction (MadNLP's
# RichardsonIterator and inertia_correction!(::InertiaBased)), written on the operations of
# the KKT layer: factorize, kkt_solve, kkt_mul.

"""
    solve_refine(K, D, b, opt) -> (d, ratio, solved)

MadNLP's Richardson iteration: up to `richardson_max_iter` solves on the residual, stopping
when ‖r‖∞ / (min(‖d‖∞, cap ‖b‖∞) + ‖b‖∞) < tol^(5/4); `solved` when below tol^(5/8).
"""
solve_refine(K, D::KKTData, b::KKTVec, opt) = begin
    T = typeof(D.dw)
    rtol = opt.tol^opt.richardson_tol_exponent
    atol = opt.tol^opt.richardson_acceptable_tol_exponent
    norm_b = norm_inf(b)
    d = map(zero, b)
    ratio = zero(T)
    if norm_b != 0
        r = b
        ir = 0
        while true
            d = map(+, d, kkt_solve(K, D, r))
            r = map(-, b, kkt_mul(D, d))
            ratio = norm_inf(r) / (min(norm_inf(d), opt.refinement_norm_cap * norm_b) + norm_b)
            ir += 1
            (ir >= opt.richardson_max_iter || ratio < rtol) && break
        end
    end
    d, ratio, ratio < atol
end

"""
    Regularization

The inertia corrector's memory across iterations: the last nonzero δw.
"""
struct Regularization{T}
    dw_last::T
end
Regularization{T}() where {T} = Regularization{T}(zero(T))

"""
    next_shifts(dw, dc, f, R, dc_value, opt) -> (dw, dc)

The shifts to try after the factorization `f` with shifts (dw, dc) was rejected (wrong
inertia, failed factorization or failed refined solve). δw starts at
`first_hessian_perturbation`, or a fraction of the last nonzero δw, and then grows; a zero
eigenvalue sets δc together with it (MadNLP's `should_regularize_dual`) to
max(`dc_value`, 2 `f.zero_tol`). A result above `max_hessian_perturbation` means giving up.

The lower bound on δc. A zero pivot comes from a constraint row that depends on others; with
δc the exact pivot of that row becomes -δc (1 + ‖α‖²), α the coefficients of the
dependence, and the computed one differs from it by at most the threshold t of the zero test
(the rounding level the threshold is derived from, `zero_pivot_tols`). The pivot is
therefore counted as nonzero, with the right sign, once δc > 2 t. A smaller δc cannot end
the correction: δw does not move the pivot either, since the row stays dependent for any
W + δw, so δw would grow to its maximum. In Float64 `dc_value` = 1e-8 μ^(1/4) is far above
t on well-scaled problems and the bound does not bind; in Float32 t is about 45 ε(Float32)
max |column| ≈ 5e-6 max |column| and it does.

There is no step with δc alone. A rank-deficient Jacobian gives zero pivots of the dual
block; Ipopt and MadNLP first try δc alone on them, but on degenerate equality problems that
path stalls, and MadNLP's LAPACK binding rarely reports a zero pivot, so in practice MadNLP
takes the joint schedule too.
"""
next_shifts(dw, dc, f::Factored, R::Regularization, dc_value, opt) = begin
    f.inertia.nzero != 0 && (dc = max(dc_value, 2 * f.zero_tol))
    if dw == 0
        dw = R.dw_last == 0 ? opt.first_hessian_perturbation : max(opt.min_hessian_perturbation, opt.perturb_dec_fact * R.dw_last)
    else
        dw *= R.dw_last == 0 ? opt.perturb_inc_fact_first : opt.perturb_inc_fact
    end
    dw, dc
end

"""
    next_regularization(R, dw) -> R

The memory after a successful correction with δw = `dw`.
"""
next_regularization(R::Regularization, dw) = Regularization(dw != 0 ? dw : R.dw_last)

"""
    inertia_correction(K, D, d, b, R, mu, opt) -> (K, D, d, R, ok)

MadNLP's `inertia_correction!(::InertiaBased)`: factorize, and while the factorization fails,
the inertia is wrong or the refined solve fails, move the shifts of `D` along
`next_shifts`. Returns the factorization and the data with the accepted shifts (for
second-order corrections), the step for the right-hand side `b`, the new memory, and
`ok = false` when δw exceeds its maximum. `d` is the previous step, returned unchanged when
no system could be solved.
"""
function inertia_correction(K, D::KKTData, d, b::KKTVec, R::Regularization, mu, opt)
    T = typeof(D.dw)
    dc_value = opt.jacobian_regularization_value * mu^opt.jacobian_regularization_exponent
    E = expected_inertia(K, nprimal(D), ndual(D))
    D = with(D; dw = zero(T), dc = zero(T))
    while true
        F, f = factorize(K, D)
        if f.ok && f.inertia == E
            d, _, solved = solve_refine(F, D, b, opt)
            solved && return F, D, d, next_regularization(R, D.dw), true
        end
        dw, dc = next_shifts(D.dw, D.dc, f, R, dc_value, opt)
        dw > opt.max_hessian_perturbation && return F, D, d, R, false
        D = with(D; dw, dc)
    end
end

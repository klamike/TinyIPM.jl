# A tiny dense NLP
#     min f(x; p)  s.t.  gl ≤ c(x; p) ≤ gu,  xl ≤ x ≤ xu,   x ∈ ℝⁿ, c ∈ ℝᵐ
# given by plain Julia functions of SVectors and a per-instance parameter `p` (any isbits
# value; in a batch, the instance's row of the parameter matrix as an SVector), so the whole callback chain compiles into the kernel. Rows with gl == gu are
# equalities; each inequality row gets a slack s with c(x) - s = 0, gl ≤ s ≤ gu.

"""
    TinyNLP{N, M, NP}(obj, grad, cons, jac, hess)

The nonlinear program

    min f(x; p)   s.t.   gl ≤ c(x; p) ≤ gu,   xl ≤ x ≤ xu,      x ∈ ℝⁿ, c(x) ∈ ℝᵐ,

with N variables, M constraints and NP parameters per instance. The sizes are part of the
type, so batch code is type-stable. The derivatives are written by hand:

- `obj(x, p)`: the objective f, a scalar;
- `grad(x, p)`: ∇f, length N;
- `cons(x, p)`: c, length M;
- `jac(x, p)`: the Jacobian of c, M × N;
- `hess(x, y, σ, p)`: the Hessian ∇²(σ f + yᵀ c), N × N, both triangles.

`x` and `y` are `SVector`s. Vector results may be `SVector`s, tuples or any vector indexable
by an integer (for example a StaticArrays `SVector`); matrix results `SMatrix`es or any
matrix indexable by `(i, j)`. They are converted to `SVector{N, T}` / `SMatrix{M, N, T}`
with `T = eltype(x)`. Matrices are column-major. `M = 0` is allowed.

In a batch, `p` is row i of the B × NP parameter matrix as an `SVector{NP, T}`; [`solve`](@ref)
passes any `p` through. On a GPU the callbacks are compiled into the kernel: they must be
type-stable and allocation-free, and may capture only isbits values (for example `SMatrix`
constants).

Conventions, for [`solve`](@ref) and [`solve_batch`](@ref):

- A row with `gl[i] == gu[i]` is an equality; an infinite bound is an absent bound. Each
  inequality row gets a slack s with c(x) - s = 0 and gl ≤ s ≤ gu.
- A variable with `xl == xu` is a parameter, as in MadNLP (`MakeParameter`): it is held at
  that value, and its `zl, zu` are the positive and negative parts of ∇f + Jᵀy.
- The multipliers satisfy ∇f + Jᵀy - zl + zu = 0, with `zl, zu ≥ 0` (MadNLP's signs), and
  are reported for the unscaled problem. See [`TinyResult`](@ref).
"""
struct TinyNLP{N, M, NP, F, G, C, J, H}
    obj::F
    grad::G
    cons::C
    jac::J
    hess::H
end
TinyNLP{N, M, NP}(obj::F, grad::G, cons::C, jac::J, hess::H) where {N, M, NP, F, G, C, J, H} =
    TinyNLP{N, M, NP, F, G, C, J, H}(obj, grad, cons, jac, hess)

nvar(::TinyNLP{N}) where {N} = N
# Callback values converted to the solver's static types.
obj_value(nlp::TinyNLP, x::SVector{N, T}, p) where {N, T} = convert(T, nlp.obj(x, p))
grad_value(nlp::TinyNLP{N}, x::SVector{N, T}, p) where {N, T} = SVector{N, T}(nlp.grad(x, p))
cons_value(nlp::TinyNLP{N, M}, x::SVector{N, T}, p) where {N, M, T} = SVector{M, T}(nlp.cons(x, p))
jac_value(nlp::TinyNLP{N, M}, x::SVector{N, T}, p) where {N, M, T} = SMatrix{M, N, T}(nlp.jac(x, p))
hess_value(nlp::TinyNLP{N}, x::SVector{N, T}, y, sigma, p) where {N, T} = SMatrix{N, N, T}(nlp.hess(x, y, sigma, p))
ncon(::TinyNLP{N, M}) where {N, M} = M
nparam(::TinyNLP{N, M, NP}) where {N, M, NP} = NP

"""
    TinyResult{N, M, T}

Per-instance output, in the scale and sign of the user's problem (as MadNLP's
`MadNLPExecutionStats`):

- `x`, the objective `obj`, the constraint values `c` = g(x);
- multipliers `y` of the constraints and `zl`, `zu` ≥ 0 of the variable bounds, with
  ∇f + Jᵀy - zl + zu = 0; a fixed variable's are the positive and negative parts of
  ∇f + Jᵀy (MadNLP's `update_z!`);
- `inf_pr`, `inf_du`, `compl`: the values of the termination test at the final point, with
  MadNLP's meaning (its `primal_feas`, `dual_feas` and the complementarity of its
  termination test). They are measured in the problem as the solver sees it, after the
  gradient-based NLP scaling (objective times s_f, row i of c times s_c,i, both ≤ 1, with
  multipliers y_s = y s_f / s_c and z_s = z s_f), not in the user's scale:
  - `inf_pr` = max_i |c_s,i(x) - s_i| (s_i the slack of an inequality row, the bound of an
    equality row): ‖c‖∞ of the scaled constraints;
  - `inf_du` = ‖∇f_s + J_sᵀ y_s - z_l,s + z_u,s‖∞ / s_d, with s_d = max(s_max,
    (‖y_s‖₁ + ‖z_s‖₁) / (m + number of finite bounds)) / s_max (`s_max` = 100);
  - `compl` = max over finite bounds of |(x - l) z_l|, |(u - x) z_u| (slacks included),
    divided by s_c = max(s_max, ‖z_s‖₁ / number of finite bounds) / s_max.
  `SOLVE_SUCCEEDED` means max(inf_pr', `inf_du`, `compl`) ≤ `tol`, where inf_pr' is
  `inf_pr` with MadNLP's rule for inequality rows (the slack-bound violation of c or
  |y| |c_i|, `inf_pr_orig`). Large multipliers (s_d > 1) relax the dual test, as in MadNLP.
- `status`, the iteration count `iter` and the final barrier parameter `mu`.
"""
struct TinyResult{N, M, T}
    x::SVector{N, T}
    y::SVector{M, T}
    zl::SVector{N, T}
    zu::SVector{N, T}
    c::SVector{M, T}
    obj::T
    inf_pr::T
    inf_du::T
    compl::T
    status::Status
    iter::Int32
    mu::T
end

# Every algorithmic constant of the solver, with MadNLP 0.12.1's default. The options travel
# into the kernel as one isbits struct, so a batch may override them at launch.

"""
    DualInitialization

Initial constraint multipliers when none are given (MadNLP's `dual_initialization_method`):
`DUAL_LEAST_SQUARES` (MadNLP's default, `DualInitializeLeastSquares`) or `DUAL_ZERO`
(`DualInitializeSetZero`).
"""
@enum DualInitialization::Int8 DUAL_LEAST_SQUARES DUAL_ZERO

"""
    Options{T}(; kwargs...)

The algorithmic constants of the solver, passed by value to every instance (argument `opt`
of [`solve`](@ref), [`solve_batch`](@ref) and [`launch!`](@ref)). The defaults are those of
MadNLP 0.12.1 with `DenseKKTSystem` and `LapackCPUSolver` (Bunch–Kaufman): monotone barrier
update, inertia-based correction, Richardson refinement. This is not MadNLP's default
configuration for a model, which uses another KKT system and linear solver and takes other
iteration counts in places. The fields are listed with a short comment each in
`src/ipm/options.jl`. Commonly changed:

- `tol`: tolerance of the termination test, on the scaled problem (default `1e-8` in
  Float64, `1e-3` in Float32, as in MadNLP).
- `max_iter` (3000), `acceptable_tol` (1e-6), `acceptable_iter` (15).
- `nlp_scaling` (true): gradient-based scaling at the initial point.
- `mu_init` (0.1), `bound_push`, `bound_fac` (1e-2): initial barrier parameter and how far
  the initial point is pushed away from its bounds.
- `dual_initialized` (false): warm start from the multipliers `y0, zl0, zu0` given to
  [`solve`](@ref) (`Y0, ZL0, ZU0` for a batch), in the scale and sign of the result. Inactive
  bound and slack multipliers are raised to `mu_init` divided by the distance to the bound.
  Use it with a small `mu_init`, `bound_push` and `bound_fac`, so that the start is not
  pushed away from active bounds.
- `dual_initialization`: without a warm start, the initial constraint multipliers are the
  least-squares estimate (`DUAL_LEAST_SQUARES`) or zero (`DUAL_ZERO`).
- `slack_reset` (false): MadNLP's `slack_reset`.

The filter of the line search has room for 64 entries (MadNLP's is unbounded); dominated
entries are dropped, which changes no decision, and a filter that is still full merges
entries, which only makes it stricter. The tolerance of the refinement and the barrier floor
are derived from `tol`.
"""
Base.@kwdef struct Options{T}
    # termination
    tol::T = default_tol(T)          # overall NLP error tolerance (scaled problem)
    acceptable_tol::T = 1e-6         # acceptable-level tolerance ...
    slack_reset::Bool = false        # move the slacks onto the constraints after an accepted step (MadNLP's slack_reset)
    slack_reset_tol::T = 1e-6        # ... when every original row holds to this
    acceptable_iter::Int = 15        # ... held for this many consecutive iterations
    diverging_iterates_tol::T = 1e20 # ‖x‖∞ above this: DIVERGING_ITERATES
    s_max::T = 100                   # dual-scaling threshold s_max of the optimality error
    max_iter::Int = 3000             # iteration limit
    # NLP scaling (gradient based)
    nlp_scaling::Bool = true
    nlp_scaling_max_gradient::T = 100
    # barrier (monotone Fiacco–McCormick update, MadNLP's default)
    mu_init::T = 1e-1                # initial barrier parameter
    mu_linear_decrease::T = 0.2      # κ_μ
    mu_superlinear_power::T = 1.5    # θ_μ
    barrier_tol_factor::T = 10       # κ_ε: subproblem solved when E_μ ≤ κ_ε μ
    mu_min_cap::T = 1e-4             # μ_min = min(mu_min_cap, tol) / (κ_ε + 1)
    tau_min::T = 0.99                # fraction-to-boundary lower limit
    kappa_sigma::T = 1e10            # bound-dual safeguard z ∈ [μ/(κΣ d), κΣ μ/d]
    # initial point
    bound_push::T = 1e-2             # κ_1
    bound_fac::T = 1e-2              # κ_2
    bound_relax_factor::T = 1e-8     # bounds relaxed by this × max(1, |bound|)
    bound_mult_init_val::T = 1       # initial bound duals
    dual_initialized::Bool = false   # start from the given multipliers (y0, zl0, zu0 of `initialize`)
    dual_initialization::DualInitialization = DUAL_LEAST_SQUARES # y otherwise: least squares or zero
    constr_mult_init_max::T = 1e3    # least-squares multipliers discarded above this
    kappa_d::T = 1e-5                # dual-infeasibility perturbation of one-sided bounds
    # inertia correction
    min_hessian_perturbation::T = 1e-20
    first_hessian_perturbation::T = 1e-4
    max_hessian_perturbation::T = 1e20
    perturb_inc_fact_first::T = 1e2
    perturb_inc_fact::T = 8
    perturb_dec_fact::T = 1 / 3
    jacobian_regularization_value::T = 1e-8
    jacobian_regularization_exponent::T = 1 / 4
    # iterative refinement (Richardson): tolerances tol^(5/4) and tol^(5/8)
    richardson_max_iter::Int = 10
    richardson_tol_exponent::T = 5 / 4
    richardson_acceptable_tol_exponent::T = 5 / 8
    refinement_norm_cap::T = 1e6     # residual ratio ‖r‖ / (min(‖x‖, cap ‖b‖) + ‖b‖)
    # filter line search
    s_theta::T = 1.1
    s_phi::T = 2.3
    eta_phi::T = 1e-4
    gamma_theta::T = 1e-5
    gamma_phi::T = 1e-5
    delta::T = 1
    alpha_min_frac::T = 0.05
    theta_max_fact::T = 1e4          # θ_max = theta_max_fact × max(1, θ(x0))
    theta_min_fact::T = 1e-4         # θ_min = theta_min_fact × max(1, θ(x0))
    obj_max_inc::T = 5               # reject trial points whose φ jumps by > 10^obj_max_inc
    max_soc::Int = 4                 # second-order corrections per iteration
    kappa_soc::T = 0.99              # SOC continues while θ_soc ≤ κ_soc θ_soc_old
    tiny_step_factor::T = 10         # tiny step: relative search norm < tiny_step_factor eps
    unsuccessful_iter_trigger::Int = 4      # backtracking iterations before θ_max shrinks
    theta_max_shrink::T = 10                # ... by this factor
    restoration_fail_max::Int = 4           # second chances before giving up
    # watchdog
    watchdog::Bool = true
    watchdog_shortened_iter_trigger::Int = 10
    watchdog_trial_iter_max::Int = 3
    # restoration
    soft_resto_pderror_reduction_factor::T = 0.9999
    required_infeasibility_reduction::T = 0.9
    rho::T = 1000                    # penalty of the robust restoration problem
    max_feasible_returns::Int = 5    # returns from a restoration converged at a feasible point
    # feasibility fallback (projected gradient with Barzilai–Borwein steps)
    feasibility_fallback::Bool = true
    feasibility_fallback_max_iter::Int = 10_000
    feasibility_fallback_reduction::T = 1e-2
    max_rescues::Int = 3
    fallback_margin::T = 1e-8        # distance kept from finite bounds (relative)
    fallback_stationarity_tol::T = 1e-12
    fallback_bb_min::T = 1e-10       # BB step clamp
    fallback_bb_max::T = 1e10
    fallback_armijo::T = 1e-4
    fallback_backtracks::Int = 30
end

# MadNLP's get_tolerance: 10^round(log10(eps(T)) / 2), 1e-8 in Float64 and 1e-3 in Float32.
default_tol(::Type{T}) where {T} = T(10.0^round(log10(eps(T)) / 2))

# Bunch–Kaufman pivot threshold (1 + √17)/8: maximizes the bound on element growth.
bk_alpha(::Type{T}) where {T} = (1 + sqrt(T(17))) / 8

# Entries of the filter kept per instance (`augment` handles a full filter). MadNLP's filter
# is unbounded; it is reset at every barrier update, and tiny problems add few entries in
# between.
const FILTER_CAPACITY = 64

# Values remembered by the nonmonotone Armijo test of the feasibility fallback.
const FALLBACK_HISTORY = 10

"""
    Status

Outcome of a solve, with the codes of MadNLP. `TinyResult.status` is a `Status`;
`BatchResult.status` holds the same codes as `Int32`, so `Status.(res.status)` converts.

| code | name | meaning |
|---|---|---|
| 1 | `SOLVE_SUCCEEDED` | the termination test holds to `tol` |
| 2 | `SOLVED_TO_ACCEPTABLE_LEVEL` | it held to `acceptable_tol` for `acceptable_iter` iterations |
| 3 | `SEARCH_DIRECTION_BECOMES_TOO_SMALL` | no further progress possible |
| 4 | `DIVERGING_ITERATES` | ‖x‖∞ above `diverging_iterates_tol` |
| 5 | `INFEASIBLE_PROBLEM_DETECTED` | restoration converged to an infeasible point |
| 6 | `MAXIMUM_ITERATIONS_EXCEEDED` | `max_iter` reached |
| -1 | `RESTORATION_FAILED` | the restoration phase failed |
| -4 | `NOT_ENOUGH_DEGREES_OF_FREEDOM` | more equality rows than variables |
| -7 to -11 | `INVALID_NUMBER_*` | a callback returned Inf or NaN at the initial point |

The other values of the enumeration are MadNLP codes that this solver does not return (it has
no time limit and no user callbacks) or states internal to it.
"""
@enum Status::Int32 begin
    SOLVE_SUCCEEDED = 1
    SOLVED_TO_ACCEPTABLE_LEVEL = 2
    SEARCH_DIRECTION_BECOMES_TOO_SMALL = 3
    DIVERGING_ITERATES = 4
    INFEASIBLE_PROBLEM_DETECTED = 5
    MAXIMUM_ITERATIONS_EXCEEDED = 6
    MAXIMUM_WALLTIME_EXCEEDED = 7          # not produced: no clock on the device
    UNBOUNDED_PROBLEM_DETECTED = 8         # not produced (as in MadNLP's regular solver)
    INITIAL = 11
    REGULAR = 12
    RESTORE = 13
    ROBUST = 14
    LINESEARCH_SUCCEEDED = 15
    RESTORATION_FAILED = -1
    INVALID_NUMBER_DETECTED = -2
    ERROR_IN_STEP_COMPUTATION = -3
    NOT_ENOUGH_DEGREES_OF_FREEDOM = -4
    USER_REQUESTED_STOP = -5               # not produced: no callbacks
    INTERNAL_ERROR = -6
    INVALID_NUMBER_OBJECTIVE = -7
    INVALID_NUMBER_GRADIENT = -8
    INVALID_NUMBER_CONSTRAINTS = -9
    INVALID_NUMBER_JACOBIAN = -10
    INVALID_NUMBER_HESSIAN_LAGRANGIAN = -11
end

# Step types of the line search (MadNLP's ftype characters).
@enum StepType::Int8 begin
    STEP_NONE        # ' '
    STEP_F           # 'f': Armijo
    STEP_H           # 'h': filter
    STEP_SOC_F       # 'F'
    STEP_SOC_H       # 'H'
    STEP_WATCHDOG    # 'w': tentative watchdog step
    STEP_RESTORE     # 'R'
end
accepted_step(t::StepType) = t == STEP_F || t == STEP_H

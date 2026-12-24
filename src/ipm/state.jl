# What the solver carries, split by owner and lifetime: the constant problem (`Problem`), the
# iterate with its evaluations (`Iterate`), the counters and flags (`Counters`), the
# watchdog's reference point (`Watchdog`), and `State`, which holds what crosses from one
# phase to the next. Within a phase these are separate local values, so updating one does
# not copy the others; the filter, the watchdog reference and the restoration phase's data
# are passed to and returned from only the functions that use or change them.
#
# Primal vector w = (x, s) ∈ ℝᴷ, K = N + M; multipliers y with ∇f + Jᵀy - zl + zu = 0
# (MadNLP's sign).

"""
    Problem

What stays constant during a solve: the scaled callbacks, the options and the place of the
KKT factorization (for static data, the reduction).
"""
struct Problem{SC, T, R}
    nlp::SC
    opt::Options{T}
    kkt::R
end

"""
    Iterate

The primal-dual point (w, y, zl, zu), its bounds (moved by `adjust`) and the evaluations at
it: objective, gradient, constraint residual, Jacobian and Jᵀy.
"""
struct Iterate{BT, V, VM, T, JT}
    b::BT
    w::V
    y::VM
    zl::V
    zu::V
    obj::T
    g::V
    c::VM
    J::JT
    jacl::V
end

has_constraints(it::Iterate) = length(it.y) > 0

"""
    convergence_values(it, s_max) -> (inf_pr, inf_du, inf_compl, sc)

MadNLP's convergence values at the iterate (with `it.jacl` = Jᵀy): ‖c‖∞, the dual
infeasibility scaled by s_d, the complementarity at μ = 0 scaled by s_c, and s_c.
"""
@inline convergence_values(it::Iterate, s_max) = begin
    b, T = it.b, eltype(it.w)
    sd = scale_d(b, it.y, it.zl, it.zu, s_max)
    sc = scale_c(b, it.zl, it.zu, s_max)
    inf_du = mapreduce((g, zl, zu, jl) -> abs(g - zl + zu + jl), max, it.g, it.zl, it.zu, it.jacl; init = zero(T)) / sd
    norm_inf(it.c), inf_du, inf_compl(b, it.w, it.zl, it.zu, zero(T), sc), sc
end

"""
    Counters

Iteration counts and flags of a solve.
"""
struct Counters
    k::Int                      # iterations
    acceptable_cnt::Int         # consecutive iterations at the acceptable level
    unsuccessful::Int           # consecutive backtracking line searches (θ_max shrinking)
    restoration_fails::Int      # "second chances" used when the step became negligible
    tiny_step::Bool             # the last step was tiny: decrease μ at the next iteration
    ftype::StepType             # kind of the last step
    watchdog_active::Bool
    watchdog_shortened::Int     # consecutive shortened steps (the watchdog's trigger)
    watchdog_trials::Int        # tentative steps taken by the active watchdog
    feasible_returns::Int       # returns from a restoration converged at a feasible point
    rescues::Int                # feasibility fallbacks run
    infeasible_seen::Bool       # a restoration phase found the problem locally infeasible
end
Counters() = Counters(0, 0, 0, 0, false, STEP_NONE, false, 0, 0, 0, 0, false)

"""
    Watchdog

The watchdog's reference point (MadNLP's _line_search_step!): the iterate, its bounds and
step, and the line-search values there, with φ and φ' as affine functions of μ.
"""
struct Watchdog{V, VM, T, KV}
    w::V
    y::VM
    zl::V
    zu::V
    wl::V
    wu::V
    c::VM
    obj::T
    theta::T
    varphi::T
    varphi_d::T
    varphi_affine::NTuple{2, T}      # φ(μ) = a + μ b at the reference
    varphi_d_affine::NTuple{2, T}
    d::KV
end

"""
    Trial

Result of a line search: the trial point (w, c, obj), the primal and dual step lengths and
the number of trial step lengths.
"""
struct Trial{V, VM, T}
    w::V
    c::VM
    obj::T
    alpha::T
    alpha_z::T
    l::Int
end

"""
    State

What crosses from one phase to the next: the iterate, the barrier parameter and the
fraction to the boundary, the filter of the regular phase, the inertia corrector's memory,
the last step (the soft restoration starts from it), the watchdog reference and the
counters.
"""
struct State{IT <: Iterate, T, FT, KV, WD}
    it::IT
    mu::T
    tau::T
    filter::FT
    reg::Regularization{T}
    d::KV
    wd::WD
    cnt::Counters
end

mu_floor(opt) = min(opt.mu_min_cap, opt.tol) / (opt.barrier_tol_factor + 1)

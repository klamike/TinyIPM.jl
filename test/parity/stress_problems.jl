# The stress families G1-G15: tiny NLPs chosen to be hard or unusual (fixed variables,
# singular and rank-deficient Jacobians, infeasibility, bad scaling, nonconvexity, NaN and
# Inf), where an interior-point solver can easily differ from MadNLP. Each
# entry: name, TinyNLP, and a generator rng, K -> vector of (x0, xl, xu, gl, gu, p).
using TinyIPM, Random

# G1 fixed variable (xl = xu): both solvers make it a parameter (MakeParameter).
# f = (x1-1)² + (x2-2)² + p1 x1 x3,  x1 + x2 + x3 = 2,  x3 fixed at p2.
fixedvar = TinyNLP{3, 1, 2}(
    (x, p) -> (x[1] - 1)^2 + (x[2] - 2)^2 + p[1] * x[1] * x[3],
    (x, p) -> SVector(2(x[1] - 1) + p[1] * x[3], 2(x[2] - 2), p[1] * x[1]),
    (x, p) -> SVector(x[1] + x[2] + x[3]),
    (x, p) -> SMatrix{1, 3}(one(eltype(x)), one(eltype(x)), one(eltype(x))),
    (x, y, σ, p) -> SMatrix{3, 3}(2σ, 0, σ * p[1], 0, 2σ, 0, σ * p[1], 0, 0))
fixedvar_gen(rng, K) = [(zeros(3), [-10, -10, p2], [10, 10, p2], [2.0], [2.0], SVector(p1, p2))
    for (p1, p2) in zip(1 .+ 49rand(rng, K), 0.5 .+ 1.5rand(rng, K))]

# G1b fixed variable with a large objective gradient: the gradient scaling must leave out its
# column, and its bound multiplier is large.
fixedgrad = TinyNLP{3, 1, 2}(
    (x, p) -> (x[1] - 1)^2 + x[2]^2 + 1000p[1] * x[3],
    (x, p) -> SVector(2(x[1] - 1), 2x[2], 1000p[1]),
    (x, p) -> SVector(x[1] + x[2] - x[3]),
    (x, p) -> SMatrix{1, 3}(one(eltype(x)), one(eltype(x)), -one(eltype(x))),
    (x, y, σ, p) -> SMatrix{3, 3}(2σ, 0, 0, 0, 2σ, 0, 0, 0, 0))
fixedgrad_gen(rng, K) = [([0.0, 0.0, 0.0], [-Inf, -Inf, p2], [Inf, Inf, p2], [0.0], [Inf], SVector(p1, p2))
    for (p1, p2) in zip(1 .+ 9rand(rng, K), 0.5 .+ rand(rng, K))]

# G2 free constraint row (-Inf ≤ c2 ≤ Inf): the slack has no bound, Σs = 0.
freerow = TinyNLP{2, 2, 1}(
    (x, p) -> (x[1] - p[1])^2 + x[2]^2,
    (x, p) -> SVector(2(x[1] - p[1]), 2x[2]),
    (x, p) -> SVector(x[1] + x[2], x[1] * x[2]),
    (x, p) -> SMatrix{2, 2}(one(eltype(x)), x[2], one(eltype(x)), x[1]),
    (x, y, σ, p) -> SMatrix{2, 2}(2σ, y[2], y[2], 2σ))
freerow_gen(rng, K) = [([0.5, 0.5], [-Inf, -Inf], [Inf, Inf], [1.0, -Inf], [1.0, Inf], SVector(p)) for p in 2rand(rng, K)]

# G3 identically zero equality row (exactly singular Jacobian, consistent).
zerorow = TinyNLP{2, 2, 1}(
    (x, p) -> (x[1] - p[1])^2 + (x[2] - 1)^2,
    (x, p) -> SVector(2(x[1] - p[1]), 2(x[2] - 1)),
    (x, p) -> SVector(x[1] + x[2], zero(eltype(x))),
    (x, p) -> SMatrix{2, 2}(one(eltype(x)), zero(eltype(x)), one(eltype(x)), zero(eltype(x))),
    (x, y, σ, p) -> SMatrix{2, 2}(2σ, 0, 0, 2σ))
zerorow_gen(rng, K) = [([0.0, 0.0], [-Inf, -Inf], [Inf, Inf], [1.0, 0.0], [1.0, 0.0], SVector(p)) for p in 3rand(rng, K)]

# G4 complementarity (MPCC): x1 x2 ≤ 0, x ≥ 0 — no constraint qualification at the solution.
mpcc = TinyNLP{2, 1, 2}(
    (x, p) -> (x[1] - p[1])^2 + (x[2] - p[2])^2,
    (x, p) -> SVector(2(x[1] - p[1]), 2(x[2] - p[2])),
    (x, p) -> SVector(x[1] * x[2]),
    (x, p) -> SMatrix{1, 2}(x[2], x[1]),
    (x, y, σ, p) -> SMatrix{2, 2}(2σ, y[1], y[1], 2σ))
mpcc_gen(rng, K) = [([1.0, 1.0], [0.0, 0.0], [Inf, Inf], [-Inf], [0.0], SVector(p1, p2))
    for (p1, p2) in zip(0.5 .+ rand(rng, K), 0.5 .+ rand(rng, K))]

# G5a infeasible inequality: x1² + x2² + p ≤ 0.
infeas_ineq = TinyNLP{2, 1, 1}(
    (x, p) -> (x[1] - 1)^2 + x[2]^2,
    (x, p) -> SVector(2(x[1] - 1), 2x[2]),
    (x, p) -> SVector(x[1]^2 + x[2]^2 + p[1]),
    (x, p) -> SMatrix{1, 2}(2x[1], 2x[2]),
    (x, y, σ, p) -> SMatrix{2, 2}(2σ + 2y[1], 0, 0, 2σ + 2y[1]))
infeas_ineq_gen(rng, K) = [([1.0, 2.0], [-Inf, -Inf], [Inf, Inf], [-Inf], [0.0], SVector(p)) for p in 0.1 .+ rand(rng, K)]

# G5b infeasible pair of equalities: unit circle and x1 + x2 = p > √2.
infeas_eq = TinyNLP{2, 2, 1}(
    (x, p) -> (x[1] - x[2])^2,
    (x, p) -> SVector(2(x[1] - x[2]), -2(x[1] - x[2])),
    (x, p) -> SVector(x[1]^2 + x[2]^2, x[1] + x[2]),
    (x, p) -> SMatrix{2, 2}(2x[1], one(eltype(x)), 2x[2], one(eltype(x))),
    (x, y, σ, p) -> SMatrix{2, 2}(2σ + 2y[1], -2σ, -2σ, 2σ + 2y[1]))
infeas_eq_gen(rng, K) = [([0.3, 0.1], [-Inf, -Inf], [Inf, Inf], [1.0, p], [1.0, p], SVector(p)) for p in 1.5 .+ 2rand(rng, K)]

# G6 badly scaled: objective ×1e6, constraint ×1e-6 (the gradient scaling only scales down).
badscale = TinyNLP{2, 1, 2}(
    (x, p) -> 1e6 * ((x[1] - 1)^2 + (x[2] - p[1])^2),
    (x, p) -> SVector(2e6 * (x[1] - 1), 2e6 * (x[2] - p[1])),
    (x, p) -> SVector(1e-6 * x[1] * x[2]),
    (x, p) -> SMatrix{1, 2}(1e-6 * x[2], 1e-6 * x[1]),
    (x, y, σ, p) -> SMatrix{2, 2}(2e6σ, 1e-6y[1], 1e-6y[1], 2e6σ))
badscale_gen(rng, K) = [([1.0, 1.0], [0.0, 0.0], [1e4, 1e4], [1e-6 * p2], [Inf], SVector(p1, p2))
    for (p1, p2) in zip(0.5 .+ rand(rng, K), 3 .+ 3rand(rng, K))]

# G7 HS71 started outside its bounds (the push moves it inside).
hs71s = TinyNLP{4, 2, 2}(
    (x, p) -> x[1] * x[4] * (x[1] + x[2] + x[3]) + x[3],
    (x, p) -> SVector(x[4] * (2x[1] + x[2] + x[3]), x[1] * x[4], x[1] * x[4] + 1, x[1] * (x[1] + x[2] + x[3])),
    (x, p) -> SVector(x[1] * x[2] * x[3] * x[4], x[1]^2 + x[2]^2 + x[3]^2 + x[4]^2),
    (x, p) -> SMatrix{2, 4}(x[2] * x[3] * x[4], 2x[1], x[1] * x[3] * x[4], 2x[2],
        x[1] * x[2] * x[4], 2x[3], x[1] * x[2] * x[3], 2x[4]),
    (x, y, σ, p) -> begin
        h11 = σ * 2x[4] + 2y[2]; h21 = σ * x[4] + y[1] * x[3] * x[4]; h31 = σ * x[4] + y[1] * x[2] * x[4]
        h41 = σ * (2x[1] + x[2] + x[3]) + y[1] * x[2] * x[3]; h22 = 2y[2]; h32 = y[1] * x[1] * x[4]
        h42 = σ * x[1] + y[1] * x[1] * x[3]; h33 = 2y[2]; h43 = σ * x[1] + y[1] * x[1] * x[2]; h44 = 2y[2]
        SMatrix{4, 4}(h11, h21, h31, h41, h21, h22, h32, h42, h31, h32, h33, h43, h41, h42, h43, h44)
    end)
hs71out_gen(rng, K) = [(10 .* rand(rng, 4) .- 2, ones(4), fill(5.0, 4), [p1, p2], [Inf, p2], SVector(p1, p2))
    for (p1, p2) in zip(25 .+ rand(rng, K), 40 .+ rand(rng, K))]

# G8 nonconvex, started at a stationary point with an indefinite Hessian.
saddle = TinyNLP{2, 1, 1}(
    (x, p) -> x[1]^4 - 2x[1]^2 + x[2]^2 + p[1] * x[1] * x[2],
    (x, p) -> SVector(4x[1]^3 - 4x[1] + p[1] * x[2], 2x[2] + p[1] * x[1]),
    (x, p) -> SVector(x[1] + x[2]),
    (x, p) -> SMatrix{1, 2}(one(eltype(x)), one(eltype(x))),
    (x, y, σ, p) -> SMatrix{2, 2}(σ * (12x[1]^2 - 4), σ * p[1], σ * p[1], 2σ))
saddle_gen(rng, K) = [([0.0, 0.0], [-Inf, -Inf], [Inf, Inf], [-Inf], [3.0], SVector(p)) for p in rand(rng, K) .- 0.5]

# G9 nonconvex objective on the unit circle (inertia correction on every iteration).
circle = TinyNLP{2, 1, 1}(
    (x, p) -> -x[1] * x[2] + p[1] * x[1],
    (x, p) -> SVector(-x[2] + p[1], -x[1]),
    (x, p) -> SVector(x[1]^2 + x[2]^2),
    (x, p) -> SMatrix{1, 2}(2x[1], 2x[2]),
    (x, y, σ, p) -> SMatrix{2, 2}(2y[1], -σ, -σ, 2y[1]))
circle_gen(rng, K) = [([0.1, -0.1], [-Inf, -Inf], [Inf, Inf], [1.0], [1.0], SVector(p)) for p in rand(rng, K) .- 0.5]

# G10 HS13-like cusp: LICQ fails at the solution (p1, 0) ... (1, 0).
cusp = TinyNLP{2, 1, 1}(
    (x, p) -> (x[1] - p[1])^2 + x[2]^2,
    (x, p) -> SVector(2(x[1] - p[1]), 2x[2]),
    (x, p) -> SVector((1 - x[1])^3 - x[2]),
    (x, p) -> SMatrix{1, 2}(-3(1 - x[1])^2, -one(eltype(x))),
    (x, y, σ, p) -> SMatrix{2, 2}(2σ + 6y[1] * (1 - x[1]), 0, 0, 2σ))
cusp_gen(rng, K) = [([-2.0, -2.0], [0.0, 0.0], [Inf, Inf], [0.0], [Inf], SVector(p)) for p in 1.5 .+ rand(rng, K)]

# G11 objective undefined (NaN) outside x1 > 0 with x1 unbounded: trial points hit NaN.
nanobj = TinyNLP{2, 1, 1}(
    (x, p) -> x[1] > 0 ? x[1] - p[1] * log(x[1]) + (x[2] - 1)^2 : oftype(x[1], NaN),
    (x, p) -> SVector(x[1] > 0 ? 1 - p[1] / x[1] : oftype(x[1], NaN), 2(x[2] - 1)),
    (x, p) -> SVector(x[2]),
    (x, p) -> SMatrix{1, 2}(zero(eltype(x)), one(eltype(x))),
    (x, y, σ, p) -> SMatrix{2, 2}(x[1] > 0 ? σ * p[1] / x[1]^2 : oftype(x[1], NaN), 0, 0, 2σ))
nanobj_gen(rng, K) = [([5.0 + 5rand(rng), 0.0], [-Inf, -Inf], [Inf, Inf], [-10.0], [10.0], SVector(p)) for p in 0.01 .+ 0.1rand(rng, K)]

# G12 more equalities than variables: NOT_ENOUGH_DEGREES_OF_FREEDOM in both.
overdet = TinyNLP{1, 2, 1}(
    (x, p) -> x[1]^2,
    (x, p) -> SVector(2x[1]),
    (x, p) -> SVector(x[1], x[1]^2),
    (x, p) -> SMatrix{2, 1}(one(eltype(x)), 2x[1]),
    (x, y, σ, p) -> SMatrix{1, 1}(2σ + 2y[2]))
overdet_gen(rng, K) = [([0.0], [-Inf], [Inf], [p, p^2], [p, p^2], SVector(p)) for p in 1 .+ rand(rng, K)]

# G13 infinite gradient at the starting point: INVALID_NUMBER_GRADIENT in both.
badstart = TinyNLP{2, 1, 1}(
    (x, p) -> sqrt(abs(x[1])) + (x[2] - p[1])^2,
    (x, p) -> SVector(sign(x[1]) / (2sqrt(abs(x[1]))), 2(x[2] - p[1])),
    (x, p) -> SVector(x[1] + x[2]),
    (x, p) -> SMatrix{1, 2}(one(eltype(x)), one(eltype(x))),
    (x, y, σ, p) -> SMatrix{2, 2}(-σ / (4abs(x[1])^1.5), 0, 0, 2σ))
badstart_gen(rng, K) = [([0.0, 0.0], [-Inf, -Inf], [Inf, Inf], [-Inf], [5.0], SVector(p)) for p in rand(rng, K)]

# G14 fixed variable that makes the constraints infeasible: restoration with a fixed variable.
fixedinfeas = TinyNLP{2, 1, 1}(
    (x, p) -> (x[1] - 1)^2,
    (x, p) -> SVector(2(x[1] - 1), zero(eltype(x))),
    (x, p) -> SVector(x[1]^2 + x[2]^2),
    (x, p) -> SMatrix{1, 2}(2x[1], 2x[2]),
    (x, y, σ, p) -> SMatrix{2, 2}(2σ + 2y[1], 0, 0, 2y[1]))
fixedinfeas_gen(rng, K) = [([0.5, 0.0], [-Inf, p], [Inf, p], [-Inf], [1.0], SVector(p)) for p in 1.1 .+ rand(rng, K)]

# G15 one-sided inequality rows only (κd damps their slacks in TinyIPM, not in MadNLP),
# with a weak objective so that the damping term matters.
onesided = TinyNLP{3, 3, 3}(
    (x, p) -> 1e-3 * (x[1] + x[2] + x[3]),
    (x, p) -> SVector(1e-3, 1e-3, 1e-3),
    (x, p) -> SVector(x[1] + x[2]^2, x[2] + x[3]^2, x[3] + x[1]^2),
    (x, p) -> SMatrix{3, 3}(one(eltype(x)), 0, 2x[1], 2x[2], one(eltype(x)), 0, 0, 2x[3], one(eltype(x))),
    (x, y, σ, p) -> SMatrix{3, 3}(2y[3], 0, 0, 0, 2y[1], 0, 0, 0, 2y[2]))
onesided_gen(rng, K) = [(zeros(3), fill(-1.0, 3), fill(10.0, 3), collect(p), fill(Inf, 3), p)
    for p in (SVector{3}(1 .+ rand(rng, 3)) for _ in 1:K)]

const STRESS = [
    ("G1 fixed variable", fixedvar, fixedvar_gen),
    ("G1b fixed var, big grad", fixedgrad, fixedgrad_gen),
    ("G2 free row", freerow, freerow_gen),
    ("G3 zero eq row", zerorow, zerorow_gen),
    ("G4 MPCC", mpcc, mpcc_gen),
    ("G5a infeasible ineq", infeas_ineq, infeas_ineq_gen),
    ("G5b infeasible eqs", infeas_eq, infeas_eq_gen),
    ("G6 badly scaled", badscale, badscale_gen),
    ("G7 HS71 x0 outside", hs71s, hs71out_gen),
    ("G8 saddle start", saddle, saddle_gen),
    ("G9 nonconvex circle", circle, circle_gen),
    ("G10 cusp (HS13)", cusp, cusp_gen),
    ("G11 NaN outside domain", nanobj, nanobj_gen),
    ("G12 overdetermined", overdet, overdet_gen),
    ("G13 Inf grad at x0", badstart, badstart_gen),
    ("G14 fixed var, infeasible", fixedinfeas, fixedinfeas_gen),
    ("G15 one-sided rows", onesided, onesided_gen),
]

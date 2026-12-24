# Test problems as TinyNLPs with per-instance parameters, plus generators of perturbed batches.
using TinyIPM, Random, LinearAlgebra

# HS15: min 100 (x2 - x1²)² + (1 - x1)²  s.t. x1 x2 ≥ 1, x1 + x2² ≥ 0, x1 ≤ 0.5.
# Parameter p = (a, b): objective weight a (100 in HS15) and target b (1 in HS15).
hs15 = TinyNLP{2, 2, 2}(
    (x, p) -> p[1] * (x[2] - x[1]^2)^2 + (p[2] - x[1])^2,
    (x, p) -> SVector(-4p[1] * x[1] * (x[2] - x[1]^2) - 2(p[2] - x[1]), 2p[1] * (x[2] - x[1]^2)),
    (x, p) -> SVector(x[1] * x[2], x[1] + x[2]^2),
    (x, p) -> SMatrix{2, 2}(x[2], 1, x[1], 2x[2]),
    (x, y, σ, p) -> SMatrix{2, 2}(
        σ * (-4p[1] * (x[2] - 3x[1]^2) + 2), σ * (-4p[1] * x[1]) + y[1],
        σ * (-4p[1] * x[1]) + y[1], σ * 2p[1] + 2y[2]))
hs15_data(rng, B) = begin
    P = hcat(100 .+ 10 .* rand(rng, B), 1 .+ 0.1 .* randn(rng, B))
    X0 = repeat([-2.0 1.0], B)
    XL = fill(-Inf, B, 2); XU = repeat([0.5 Inf], B)
    GL = repeat([1.0 0.0], B); GU = fill(Inf, B, 2)
    (; X0, XL, XU, GL, GU, P)
end

# HS71: min x1 x4 (x1 + x2 + x3) + x3  s.t. x1x2x3x4 ≥ 25, Σ x² = 40, 1 ≤ x ≤ 5.
# Parameter p = (a, r): product bound a (25) and squared radius r (40).
hs71 = TinyNLP{4, 2, 2}(
    (x, p) -> x[1] * x[4] * (x[1] + x[2] + x[3]) + x[3],
    (x, p) -> SVector(x[4] * (2x[1] + x[2] + x[3]), x[1] * x[4], x[1] * x[4] + 1, x[1] * (x[1] + x[2] + x[3])),
    (x, p) -> SVector(x[1] * x[2] * x[3] * x[4], x[1]^2 + x[2]^2 + x[3]^2 + x[4]^2),
    (x, p) -> SMatrix{2, 4}(x[2] * x[3] * x[4], 2x[1], x[1] * x[3] * x[4], 2x[2],
        x[1] * x[2] * x[4], 2x[3], x[1] * x[2] * x[3], 2x[4]),
    (x, y, σ, p) -> begin
        h11 = σ * 2x[4] + 2y[2]
        h21 = σ * x[4] + y[1] * x[3] * x[4]
        h31 = σ * x[4] + y[1] * x[2] * x[4]
        h41 = σ * (2x[1] + x[2] + x[3]) + y[1] * x[2] * x[3]
        h22 = 2y[2]
        h32 = y[1] * x[1] * x[4]
        h42 = σ * x[1] + y[1] * x[1] * x[3]
        h33 = 2y[2]
        h43 = σ * x[1] + y[1] * x[1] * x[2]
        h44 = 2y[2]
        SMatrix{4, 4}(h11, h21, h31, h41, h21, h22, h32, h42, h31, h32, h33, h43, h41, h42, h43, h44)
    end)
hs71_data(rng, B) = begin
    P = hcat(25 .+ rand(rng, B), 40 .+ rand(rng, B))
    X0 = repeat([1.0 5.0 5.0 1.0], B)
    XL = fill(1.0, B, 4); XU = fill(5.0, B, 4)
    GL = hcat(P[:, 1], P[:, 2]); GU = hcat(fill(Inf, B), P[:, 2])
    (; X0, XL, XU, GL, GU, P)
end

# HS6: min (1 - x1)²  s.t. 10 (x2 - x1²) = 0. Parameter p = (a, w): target a (1) and weight w (10).
hs6 = TinyNLP{2, 1, 2}(
    (x, p) -> (p[1] - x[1])^2,
    (x, p) -> SVector(-2(p[1] - x[1]), zero(x[1])),
    (x, p) -> SVector(p[2] * (x[2] - x[1]^2)),
    (x, p) -> SMatrix{1, 2}(-2p[2] * x[1], p[2]),
    (x, y, σ, p) -> SMatrix{2, 2}(2σ - 2p[2] * y[1], zero(σ), zero(σ), zero(σ)))
hs6_data(rng, B) = begin
    P = hcat(1 .+ 0.5 .* randn(rng, B), 10 .+ rand(rng, B))
    X0 = repeat([-1.2 1.0], B)
    XL = fill(-Inf, B, 2); XU = fill(Inf, B, 2)
    GL = zeros(B, 1); GU = zeros(B, 1)
    (; X0, XL, XU, GL, GU, P)
end

# Random strictly convex QP family with n variables and m constraints:
#   min ½ xᵀ (LLᵀ + I) x + qᵀ x  s.t.  A x = b (first row), gl ≤ A x ≤ gu (others), -1 ≤ x ≤ 1
# with L, A fixed across the batch (problem structure, captured by the callbacks as SMatrix
# constants) and q (the parameter) and b, gl, gu per instance.
const QP_RNG_SEED = 1234
const QP_SLACK_WIDTH = 0.1       # half-widths of the inequality ranges around a feasible point
random_qp(N, M; seed = QP_RNG_SEED, T = Float64) = begin
    rng = MersenneTwister(seed)
    L = randn(rng, N, N) / sqrt(N)
    Q, A = SMatrix{N, N}(L * L' + I), SMatrix{M, N}(randn(rng, M, N))
    qp_nlp(SMatrix{N, N, T}(Q), SMatrix{M, N, T}(A)), (rng, B) -> qp_batch(rng, B, A)
end
# The callbacks of a QP; N, M are static parameters here so everything inlines.
qp_nlp(Q::SMatrix{N, N}, A::SMatrix{M, N}) where {N, M} = begin
    q(p) = SVector{N}(ntuple(i -> p[i], Val(N)))
    TinyNLP{N, M, N}(
        (x, p) -> TinyIPM.dot(Q' * x, x) / 2 + TinyIPM.dot(q(p), x),   # x' Q x / 2 + q' x, as (Q' x)' x
        (x, p) -> Q * x + q(p),
        (x, p) -> A * x,
        (x, p) -> A,
        (x, y, σ, p) -> σ * Q)
end
qp_batch(rng, B, A::SMatrix{M, N}) where {N, M} = begin
    P = randn(rng, B, N)
    xf = 0.5 .* (2 .* rand(rng, B, N) .- 1)           # a feasible interior point
    Ax = xf * Matrix(A)'
    w = QP_SLACK_WIDTH
    GL = hcat(Ax[:, 1], Ax[:, 2:end] .- w .* rand(rng, B, M - 1))
    GU = hcat(Ax[:, 1], Ax[:, 2:end] .+ w .* rand(rng, B, M - 1))
    (; X0 = zeros(B, N), XL = fill(-1.0, B, N), XU = fill(1.0, B, N), GL, GU, P)
end
const qp, qp_data = random_qp(6, 3)

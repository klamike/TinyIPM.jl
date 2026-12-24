# Problems that drive the solver off the regular path (from MadNLPTests and variations):
# restoration, infeasibility detection, divergence, degenerate Jacobians.

# min x² s.t. x = 0, x ≥ p₁ (> 0): infeasible.
const infeasible = TinyNLP{1, 1, 1}(
    (x, p) -> x[1]^2,
    (x, p) -> SVector(2x[1]),
    (x, p) -> SVector(x[1]),
    (x, p) -> SMatrix{1, 1}(one(eltype(x))),
    (x, y, σ, p) -> SMatrix{1, 1}(2σ))

# max x² with x free: diverging iterates (one dummy row 0 ≤ x - x ≤ 1 keeps M = 1).
const unbounded = TinyNLP{1, 1, 1}(
    (x, p) -> -x[1]^2,
    (x, p) -> SVector(-2x[1]),
    (x, p) -> SVector(zero(eltype(x))),
    (x, p) -> SMatrix{1, 1}(zero(eltype(x))),
    (x, y, σ, p) -> SMatrix{1, 1}(-2σ))

# Lootsma: square roots at bounds, restoration from x = 0.
const lootsma = TinyNLP{3, 2, 1}(
    (x, p) -> x[1]^3 + 11x[1] - p[1] * sqrt(x[1]) + x[3],
    (x, p) -> SVector(3x[1]^2 + 11 - p[1] / (2sqrt(x[1])), zero(eltype(x)), one(eltype(x))),
    (x, p) -> SVector(-sqrt(x[1]) - sqrt(x[2]) + sqrt(x[3]), sqrt(x[1]) + sqrt(x[2]) + sqrt(x[3])),
    (x, p) -> begin
        h = 1 ./ (2 .* sqrt.(x))
        SMatrix{2, 3}(-h[1], h[1], -h[2], h[2], h[3], h[3])
    end,
    (x, y, σ, p) -> begin
        q = -1 ./ (4 .* x .^ (3 // 2))       # second derivative of sqrt
        d1 = σ * (6x[1] + p[1] / (4x[1]^(3 // 2))) + q[1] * (-y[1] + y[2])
        SMatrix{3, 3}(d1, 0, 0, 0, q[2] * (-y[1] + y[2]), 0, 0, 0, q[3] * (y[1] + y[2]))
    end)

# Circle x₁² + x₂² = p₁ stated twice (rank-deficient Jacobian), min (x₁ - 2)² + (x₂ - p₂)².
const degenerate = TinyNLP{2, 2, 2}(
    (x, p) -> (x[1] - 2)^2 + (x[2] - p[2])^2,
    (x, p) -> SVector(2(x[1] - 2), 2(x[2] - p[2])),
    (x, p) -> SVector(x[1]^2 + x[2]^2, x[1]^2 + x[2]^2),
    (x, p) -> SMatrix{2, 2}(2x[1], 2x[1], 2x[2], 2x[2]),
    (x, y, σ, p) -> SMatrix{2, 2}(2σ + 2(y[1] + y[2]), 0, 0, 2σ + 2(y[1] + y[2])))

# Data generators: (X0, XL, XU, GL, GU, P) rows per instance.
infeasible_data(rng, n) = (X0 = zeros(n, 1), XL = 1 .+ rand(rng, n, 1), XU = fill(Inf, n, 1),
    GL = zeros(n, 1), GU = zeros(n, 1), P = zeros(n, 1))
unbounded_data(rng, n) = (X0 = 1 .+ rand(rng, n, 1), XL = fill(-Inf, n, 1), XU = fill(Inf, n, 1),
    GL = zeros(n, 1), GU = ones(n, 1), P = zeros(n, 1))
lootsma_data(rng, n) = (X0 = zeros(n, 3), XL = zeros(n, 3), XU = fill(5.0, n, 3),
    GL = repeat([0.0 4.0], n), GU = fill(Inf, n, 2), P = 5 .+ 2rand(rng, n, 1))
degenerate_data(rng, n) = (X0 = 3rand(rng, n, 2), XL = fill(-Inf, n, 2), XU = fill(Inf, n, 2),
    GL = (r = 0.5 .+ rand(rng, n); [r r]), GU = nothing, P = [zeros(n) 2rand(rng, n)]) |>
    d -> merge(d, (GU = d.GL,))

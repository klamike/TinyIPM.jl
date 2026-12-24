# The instance groups of the comparison with MadNLP (sweep.jl): `parity_sets(group; scale)`
# returns `(family name, TinyNLP, instances)` with
# instances `(x0, xl, xu, gl, gu, p)` as plain vectors and an SVector p.
#
#   regular      HS15, HS71, HS6, QP                                   4 × 200
#   degen2       hard_problems.jl `degenerate` (circle stated twice),
#                4 seeds × 125, x0 × 1 and × 5                         500
#   degenN_eq    N = 3, 5, 8: sphere, plane and a random combination of
#                both, as equalities (rank 2 of 3), x0 × 1 and × 5      6 × 50
#   degenN_ineq  N = 3, 5, 8: sphere ≤ r stated twice, plus the plane   6 × 50
#   lpdeg        N = 3, 5, 8 × five kinds of zero-Hessian / LP-like
#                problems with dependent rows, free and fixed variables 15 × 40
#   hard         infeasible, unbounded, lootsma (50 each) and the stress
#                families G1-G15 (40 each)                              830
#
# `scale` multiplies the instance counts; a scale below 1 selects the first instances of
# every configuration.
using TinyIPM, Random, LinearAlgebra
include(joinpath(@__DIR__, "..", "problems.jl"))
include(joinpath(@__DIR__, "..", "hard_problems.jl"))
include(joinpath(@__DIR__, "stress_problems.jl"))

const PARITY_GROUPS = ("regular", "degen2", "degenN_eq", "degenN_ineq", "lpdeg", "hard")

# Rank-deficient family of size N: sphere Σx² = r, plane Σx = s, and the dependent row
# α Σx² + β Σx. With gl/gu = eq it is three consistent equalities of rank 2; with α = 1, β = 0
# and rows 1, 3 one-sided it is a duplicated inequality Σx² ≤ r plus the plane.
degenN(::Val{N}) where {N} = TinyNLP{N, 3, N + 4}(
    (x, p) -> sum((x - SVector{N}(ntuple(i -> p[i], Val(N)))) .^ 2),
    (x, p) -> 2(x - SVector{N}(ntuple(i -> p[i], Val(N)))),
    (x, p) -> begin q = sum(x .^ 2); l = sum(x); SVector(q, l, p[N + 3] * q + p[N + 4] * l) end,
    (x, p) -> vcat((2x)', ones(SVector{N, eltype(x)})', (p[N + 3] * 2x + p[N + 4] * ones(SVector{N, eltype(x)}))'),
    (x, y, σ, p) -> TinyIPM.diagm(SVector{N}(ntuple(_ -> 2σ + 2(y[1] + p[N + 3] * y[3]), Val(N)))))

function degenN_insts(N, K, xs, ineq, rng)
    out = []
    for _ in 1:K
        a = 3randn(rng, N); r = 1 + 2rand(rng); s = (1.6rand(rng) - 0.8) * sqrt(N * r)
        x0 = xs .* 3randn(rng, N)
        if ineq
            p = SVector{N + 4}(a..., r, s, 1.0, 0.0)
            push!(out, (x0, fill(-Inf, N), fill(Inf, N), [-Inf, s, -Inf], [r, s, r], p))
        else
            α, β = randn(rng), randn(rng)
            p = SVector{N + 4}(a..., r, s, α, β)
            push!(out, (x0, fill(-Inf, N), fill(Inf, N), [r, s, α * r + β * s], [r, s, α * r + β * s], p))
        end
    end
    out
end

# Zero-Hessian / partially linear family with dependent rows: variables 1..nq quadratic
# (½(x - a)²), the rest linear with cost c (0 on free variables, which keeps the problem
# bounded). Rows c1 = A1ᵀx + κ Σ_{j≤nq} x_j², c2 = A2ᵀx, c3 = α c1 + β c2.
# p = [A1; A2; c; a; α; β; nq; κ].
pdeg(::Val{N}) where {N} = begin
    sl(p, o) = SVector{N}(ntuple(i -> p[o + i], Val(N)))
    msk(p, T) = SVector{N}(ntuple(i -> T(i <= p[4N + 3]), Val(N)))
    TinyNLP{N, 3, 4N + 4}(
        (x, p) -> sum(msk(p, eltype(x)) .* (x - sl(p, 3N)) .^ 2) / 2 + sum(sl(p, 2N) .* x),
        (x, p) -> msk(p, eltype(x)) .* (x - sl(p, 3N)) + sl(p, 2N),
        (x, p) -> begin
            c1 = sum(sl(p, 0) .* x) + p[4N + 4] * sum(msk(p, eltype(x)) .* x .^ 2)
            c2 = sum(sl(p, N) .* x)
            SVector(c1, c2, p[4N + 1] * c1 + p[4N + 2] * c2)
        end,
        (x, p) -> begin
            r1 = sl(p, 0) + p[4N + 4] * 2 .* msk(p, eltype(x)) .* x
            r2 = sl(p, N)
            vcat(r1', r2', (p[4N + 1] * r1 + p[4N + 2] * r2)')
        end,
        (x, y, σ, p) -> TinyIPM.diagm(msk(p, eltype(x)) .* (σ + 2p[4N + 4] * (y[1] + p[4N + 1] * y[3]))))
end

# kind ∈ (:lp_eq, :lp_ineqdup, :qp_eq, :nlp_eq, :nlp_ineqdup); per instance: 0-2 free linear
# variables (zero Hessian diagonal, no bounds), 30% of instances with one fixed variable. All
# instances are feasible by construction (rows evaluated at a random interior point).
function pdeg_insts(N, K, kind, rng)
    out = []
    for _ in 1:K
        nq = kind in (:lp_eq, :lp_ineqdup) ? 0 : N ÷ 2
        κ = kind in (:nlp_eq, :nlp_ineqdup) ? 1.0 : 0.0
        nfree = rand(rng, 0:min(2, N - nq - 1))
        free = (N - nfree + 1):N
        xl = [j <= nq ? -10.0 : 0.0 for j in 1:N]; xu = fill(10.0, N)
        xl[free] .= -Inf; xu[free] .= Inf
        xs = [j <= nq ? 4rand(rng) - 2 : j in free ? 6rand(rng) - 3 : 1 + 8rand(rng) for j in 1:N]
        A1, A2, a = randn(rng, N), randn(rng, N), 2randn(rng, N)
        c = [j <= nq || j in free ? 0.0 : randn(rng) for j in 1:N]
        if rand(rng) < 0.3
            jf = rand(rng, (nq + 1):(N - nfree))      # fix a bounded linear (or quadratic) variable
            jf = jf == 0 ? 1 : jf
            xl[jf] = xu[jf] = xs[jf]
        end
        c1 = sum(A1 .* xs) + κ * sum(xs[1:nq] .^ 2); c2 = sum(A2 .* xs)
        x0 = [isfinite(xl[j]) && xl[j] == xu[j] ? xl[j] : randn(rng) for j in 1:N]
        if kind in (:lp_ineqdup, :nlp_ineqdup)
            α, β = 1.0, 0.0; r = c1 + rand(rng)
            gl, gu = [-Inf, c2, -Inf], [r, c2, r]
        else
            α, β = randn(rng), randn(rng)
            gl = gu = [c1, c2, α * c1 + β * c2]
        end
        push!(out, (x0, xl, xu, gl, copy(gu), SVector{4N + 4}(A1..., A2..., c..., a..., α, β, Float64(nq), κ)))
    end
    out
end

rows(d, n, s = 1.0) = [(s .* d.X0[i, :], d.XL[i, :], d.XU[i, :], d.GL[i, :], d.GU[i, :], SVector{size(d.P, 2)}(d.P[i, :])) for i in 1:n]

function parity_sets(group; scale = 1.0)
    cnt(k) = max(1, round(Int, scale * k))
    sets = Any[]
    if group == "degen2"
        for (seed, xs) in ((7, 1.0), (8, 5.0), (9, 1.0), (10, 5.0))
            push!(sets, ("degen2 x0x$(Int(xs)) s$seed", degenerate, rows(degenerate_data(MersenneTwister(seed), cnt(125)), cnt(125), xs)))
        end
    elseif group in ("degenN_eq", "degenN_ineq")
        for N in (3, 5, 8), xs in (1.0, 5.0)
            push!(sets, ("$(group) N$N x0x$(Int(xs))", degenN(Val(N)),
                degenN_insts(N, cnt(50), xs, group == "degenN_ineq", MersenneTwister(100N + Int(xs)))))
        end
    elseif group == "lpdeg"
        for N in (3, 5, 8), (ki, kind) in enumerate((:lp_eq, :lp_ineqdup, :qp_eq, :nlp_eq, :nlp_ineqdup))
            push!(sets, ("lpdeg $(kind) N$N", pdeg(Val(N)), pdeg_insts(N, cnt(40), kind, MersenneTwister(1000N + ki))))
        end
    elseif group == "regular"
        for (name, nlp, data) in (("HS15", hs15, hs15_data), ("HS71", hs71, hs71_data), ("HS6", hs6, hs6_data), ("QP", qp, qp_data))
            push!(sets, (name, nlp, rows(data(MersenneTwister(42), cnt(200)), cnt(200))))
        end
    elseif group == "hard"
        for (name, nlp, data) in (("infeasible", infeasible, infeasible_data), ("unbounded", unbounded, unbounded_data),
                ("lootsma", lootsma, lootsma_data))
            push!(sets, (name, nlp, rows(data(MersenneTwister(7), cnt(50)), cnt(50))))
        end
        for (name, nlp, gen) in STRESS
            push!(sets, (name, nlp, gen(MersenneTwister(11), cnt(40))))
        end
    else
        error("unknown group $group; one of $PARITY_GROUPS")
    end
    return sets
end

# The static arrays, the Bunch–Kaufman factorization against LinearAlgebra, the parts of the
# interior-point method, the solver on four small problems (scalar solve, loop and threaded
# batch) and the example of the README. With TINYIPM_TEST_OPENCL=1 the GPU kernels also run
# on the CPU through pocl (from test/env; compiling them takes about 15 minutes, once).
using TinyIPM, Random, LinearAlgebra, Test
using TinyIPM: bunch_kaufman, bk_solve, bk_factor!, bk_solve!, Inertia, solve_loop!
import StaticArrays
include("problems.jl")
include("hard_problems.jl")

const BK_TRIALS = 500

@testset "static arrays" begin
    rng = MersenneTwister(1)
    a, b = SVector{3}(randn(rng, 3)), SVector{3}(randn(rng, 3))
    A, C = SMatrix{3, 4}(randn(rng, 3, 4)), SMatrix{4, 2}(randn(rng, 4, 2))
    @test a + b == Vector(a) + Vector(b) && a - b == Vector(a) - Vector(b) && -a == -Vector(a)
    @test 2a == 2Vector(a) && a / 2 == Vector(a) / 2
    @test (a .* b .+ 1) isa SVector{3, Float64}
    @test ifelse.(a .> 0, a, 0.0) == max.(Vector(a), 0.0)
    @test A * SVector{4}(1.0, 2.0, 3.0, 4.0) ≈ Matrix(A) * [1, 2, 3, 4]
    @test A * C ≈ Matrix(A) * Matrix(C) && (A * C) isa SMatrix{3, 2, Float64, 6}
    @test A' == Matrix(A)' && A' isa SMatrix{4, 3}
    @test a' * b ≈ dot(Vector(a), Vector(b))
    @test a' * SMatrix{3, 3}(Matrix(A)[:, 1:3]) * b ≈ Vector(a)' * Matrix(A)[:, 1:3] * Vector(b)
    @test vcat(a, b) == [Vector(a); Vector(b)] && vcat(a, b) isa SVector{6}
    @test vcat(A, A) == [Matrix(A); Matrix(A)] && hcat(A, A) == [Matrix(A) Matrix(A)]
    @test TinyIPM.diagm(a) == diagm(Vector(a)) && TinyIPM.diagm(a) isa SMatrix{3, 3}
    # TinyIPM's own dot
    @test TinyIPM.dot(a, b) ≈ dot(Vector(a), Vector(b))
    @test TinyIPM.dot(a, SMatrix{3, 3}(Matrix(A)[:, 1:3]), b) ≈ dot(Vector(a), Matrix(A)[:, 1:3], Vector(b))
    @test sum(a) ≈ sum(Vector(a)) && maximum(abs, a) == maximum(abs, Vector(a))
    @test count(a .> 0) == count(>(0), Vector(a)) && all(isfinite, A) && !any(isnan, a)
    @test mapreduce((x, y) -> x * y, +, a, b; init = 0.0) ≈ dot(Vector(a), Vector(b))
    @test Base.setindex(a, 7.0, 2) == [a[1], 7.0, a[3]]
    @test zero(SMatrix{2, 3, Float64}) == zeros(2, 3) && ones(SVector{2, Float64}) == [1.0, 1.0]
    @test SVector{2, Float64}((1, 2)) === SVector(1.0, 2.0)
    @test SVector{3, Float64}(StaticArrays.SVector(1, 2, 3)) === SVector(1.0, 2.0, 3.0)
    @test SMatrix{2, 2, Float64}(StaticArrays.SMatrix{2, 2}(1, 2, 3, 4)) === SMatrix{2, 2}(1.0, 2.0, 3.0, 4.0)
    @test SMatrix{2, 2}([1.0 3.0; 2.0 4.0]) === SMatrix{2, 2}(1.0, 2.0, 3.0, 4.0)
end

@testset "Bunch–Kaufman" begin
    rng = MersenneTwister(0)
    for K in (1, 2, 3, 5, 8), _ in 1:BK_TRIALS
        A0 = randn(rng, K, K)
        A = SMatrix{K, K}(A0 + A0')
        F, f = bunch_kaufman(A); I = f.inertia
        ev = eigvals(Symmetric(Matrix(A)))
        @test (I.npos, I.nneg, I.nzero) == (count(>(0), ev), count(<(0), ev), 0)
        b = SVector{K}(randn(rng, K))
        @test bk_solve(F, b) ≈ Matrix(A) \ Vector(b) rtol = 1e-8
    end
    # a KKT-shaped matrix with a zero (2,2) block needs 2×2 pivots
    A = SMatrix{3, 3}(0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 2.0, 3.0, 0.0)
    F, f = bunch_kaufman(A); I = f.inertia
    @test (I.npos, I.nneg) == (1, 2)
    @test bk_solve(F, SVector(1.0, 2.0, 3.0)) ≈ Matrix(A) \ [1.0, 2.0, 3.0]
    # singular: a zero row/column
    F, f = bunch_kaufman(SMatrix{2, 2}(1.0, 0.0, 0.0, 0.0))
    @test f.inertia.nzero == 1 && f.zero_tol == 0
    @test !bk_factor!([1.0 0.0; 0.0 0.0], zeros(2), zeros(Int32, 2), zeros(2)).ok
end

# Inertia of a symmetric matrix from LinearAlgebra's Bunch–Kaufman (eigenvalues of its D).
lapack_inertia(A) = begin
    ev = eigvals(Matrix(bunchkaufman(Symmetric(A)).D))
    (count(>(0), ev), count(<(0), ev), count(iszero, ev))
end

@testset "Bunch–Kaufman in place" begin
    rng = MersenneTwister(2)
    for K in (1, 2, 3, 5, 8, 20), _ in 1:(K <= 8 ? BK_TRIALS : 50)
        A0 = randn(rng, K, K)
        rand(rng) < 0.3 && (A0[1:(K ÷ 2), 1:(K ÷ 2)] .= 0)          # KKT-like zero block: 2×2 pivots
        A = A0 + A0'
        LD, e, perm = copy(A), zeros(K), zeros(Int32, K)
        f = bk_factor!(LD, e, perm, zeros(K))
        @test f.ok
        @test (f.inertia.npos, f.inertia.nneg, f.inertia.nzero) == lapack_inertia(A)
        b = randn(rng, K)
        x = bk_solve!(zeros(K), zeros(K), LD, e, perm, b)
        @test norm(A * x - b) <= 1e-10 * opnorm(A) * norm(x) * K
        if K <= 8                                   # the static front end runs the same loops
            Fs, fs = bunch_kaufman(SMatrix{K, K}(A))
            @test fs == f
            @test Fs.LD == SMatrix{K, K}(LD) && Fs.e == SVector{K}(e) && Fs.perm == SVector{K}(perm)
            @test bk_solve(Fs, SVector{K}(b)) == SVector{K}(x)
        end
    end
end

@testset "zero pivots of KKT matrices" begin
    pin, thr = TinyIPM.pivot_inertia, TinyIPM.zero_pivot_thresholds
    # 2×2 blocks: eigenvalue signs as the determinant says; an eigenvalue at most t is zero
    rng = MersenneTwister(6)
    for _ in 1:1000
        a, b, c = randn(rng, 3)
        ev = eigvals(Symmetric([a b; b c]))
        @test pin(a, b, c, 0.0) == Inertia(count(>(0), ev), count(<(0), ev), 0)
    end
    @test pin(1.0, 0.0, 1e-12, 1e-10) == Inertia(1, 0, 1)
    @test pin(1.0, 0.0, -1e-12, 0.0) == Inertia(1, 1, 0)
    @test pin(-1e-12, 0.0, 0.0, 0.0) == Inertia(0, 1, 1)
    kkt(W, J, D = zeros(size(J, 1))) = [W J'; J -Diagonal(D)]
    sinertia(A, N) = bunch_kaufman(SMatrix{size(A)...}(A), Val(N))[2].inertia
    # primal rows never have a threshold; with N = K all thresholds are zero (exact zeros only)
    W, J = Diagonal([2.0, 3.0, 4.0]), [1.0 2.0 0.0; 0.0 1.0 1.0]
    A = SMatrix{5, 5}(kkt(W, J))
    t = thr(A, Val(3))
    @test t[1:3] == zeros(3) && all(>(0), t[4:5]) && thr(A, Val(5)) == zeros(5)
    @test t[4] == min(1e-14 * 2.0, 1e-8 * (1 / 2 + 4 / 3))                    # column max 2, s_o = Σ J²/W
    @test TinyIPM.zero_pivot_thresholds!(zeros(5), Matrix(A), 3) == t           # in place, the same
    @test sinertia(A, 3) == Inertia(3, 2, 0)
    # a dependent constraint row is a zero eigenvalue, whatever its last bits
    Jd = [1.0 2.0 0.0; 0.0 1.0 1.0; 1.0 3.0 1.0]                               # row 3 = row 1 + row 2
    for δ in (0.0, 1e-16, -3e-16, 2e-15)
        Jp = copy(Jd); Jp[3, 2] *= 1 + δ
        @test sinertia(kkt(W, Jp), 3) == Inertia(3, 2, 1)
    end
    @test sinertia(kkt(W, Jd), 6).nzero <= 1                                    # exact zeros only
    # an active bound (barrier term 1e14 on the only variable of a row) gives a pivot of
    # 1e-14, which the column test alone would flag; it is near s_o and counts as negative
    Wa = Diagonal([2.0, 3.0, 1e14])
    Ja = [1.0 2.0 0.0; 0.0 0.0 1.0]
    @test sinertia(kkt(Wa, Ja), 3) == Inertia(3, 2, 0)
    @test bunch_kaufman(SMatrix{5, 5}(kkt(Wa, Ja)))[2].inertia == Inertia(3, 2, 0)     # exact test agrees
    # zero curvature (a free linear variable, W_jj = 0): s_o stays finite through the floor,
    # dependent rows are still found and independent ones are not
    W0 = Diagonal([2.0, 0.0, 4.0])
    @test sinertia(kkt(W0, Jd), 3).nzero == 1
    @test all(isfinite, thr(SMatrix{6, 6}(kkt(W0, Jd)), Val(3)))
    @test sinertia(kkt(Diagonal(zeros(3)), Jd), 3).nzero >= 1
    @test sinertia(kkt(W0, J), 3) == Inertia(3, 2, 0)
    # the factorization reports its largest threshold
    @test bunch_kaufman(A, Val(3))[2].zero_tol == maximum(t)
    # tolerances in units of ε(T) and √ε(T): Float64's are the constants; in Float32 a
    # dependent row is found although its pivot is at Float32 rounding level
    @test TinyIPM.zero_pivot_tols(Float64) === (1e-14, 1e-8)
    tc, tau = TinyIPM.zero_pivot_tols(Float32)
    @test tc ≈ 1e-14 * eps(Float32) / eps(Float64) && tau ≈ 1e-8 * sqrt(eps(Float32) / eps(Float64))
    sinertia32(A, N) = bunch_kaufman(SMatrix{size(A)...}(Float32.(A)), Val(N))[2].inertia
    @test sinertia32(kkt(W, Jd), 3).nzero == 1 && sinertia32(kkt(W, J), 3) == Inertia(3, 2, 0)
    @test sinertia32(kkt(Wa, Ja), 3) == Inertia(3, 2, 0)
    # a shift δc > 2 zero_tol on the dual block makes the dependent row's pivot nonzero
    Ad = SMatrix{6, 6}(kkt(W, Jd))
    tz = bunch_kaufman(Ad, Val(3))[2].zero_tol
    @test sinertia(kkt(W, Jd, fill(2.5 * tz, 3)), 3) == Inertia(3, 3, 0)
end

@testset "regularization schedule" begin
    opt = Options{Float64}()
    R0 = TinyIPM.Regularization{Float64}()
    next(dw, dc, I, R = R0; tz = 0.0) = TinyIPM.next_shifts(dw, dc, TinyIPM.Factored(false, I, tz), R, 1e-9, opt)
    # wrong primal count: δw starts at first_hessian_perturbation and grows by perturb_inc_fact_first
    @test next(0.0, 0.0, Inertia(2, 3, 0)) == (opt.first_hessian_perturbation, 0.0)
    @test next(1e-4, 0.0, Inertia(2, 3, 0)) == (1e-4 * opt.perturb_inc_fact_first, 0.0)
    # with a remembered δw: start at a fraction of it, grow by perturb_inc_fact
    R = TinyIPM.Regularization(3e-3)
    @test next(0.0, 0.0, Inertia(2, 3, 0), R) == (opt.perturb_dec_fact * 3e-3, 0.0)
    @test next(1e-3, 0.0, Inertia(2, 3, 0), R) == (1e-3 * opt.perturb_inc_fact, 0.0)
    @test next(0.0, 0.0, Inertia(2, 3, 0), TinyIPM.Regularization(1e-30)) == (opt.min_hessian_perturbation, 0.0)
    # a zero eigenvalue sets δc together with the δw schedule, also when only the dual block
    # is singular (primal count right): there is no step with δc alone
    @test next(0.0, 0.0, Inertia(3, 1, 1)) == (opt.first_hessian_perturbation, 1e-9)
    @test next(1e-4, 1e-9, Inertia(3, 1, 1)) == (1e-4 * opt.perturb_inc_fact_first, 1e-9)
    @test next(0.0, 0.0, Inertia(2, 2, 1)) == (opt.first_hessian_perturbation, 1e-9)
    @test next(0.0, 0.0, Inertia(2, 0, 1)) == (opt.first_hessian_perturbation, 1e-9)
    # δc is at least twice the factorization's zero threshold, so that the shifted pivot counts
    @test next(0.0, 0.0, Inertia(3, 1, 1); tz = 1e-6) == (opt.first_hessian_perturbation, 2e-6)
    @test next(0.0, 0.0, Inertia(3, 1, 1); tz = 1e-12) == (opt.first_hessian_perturbation, 1e-9)
    # a failed refinement with the right inertia: δw only
    @test next(0.0, 0.0, Inertia(3, 2, 0)) == (opt.first_hessian_perturbation, 0.0)
    # memory: a nonzero δw is remembered, a zero one keeps the last
    @test TinyIPM.next_regularization(R0, 1e-4) == TinyIPM.Regularization(1e-4)
    @test TinyIPM.next_regularization(TinyIPM.Regularization(1e-4), 0.0) == TinyIPM.Regularization(1e-4)
end

@testset "filter" begin
    # against an unbounded list of entries (MadNLP's filter): with pruning the same acceptance
    # decisions; beyond the capacity never more permissive
    opt = Options{Float64}()
    acc(list, th, ph) = all(((a, b),) -> th <= a || ph <= b, list)
    rng = MersenneTwister(13)
    for trial in 1:200
        F = TinyIPM.Filter{8, Float64}(1e4, 1e-4)
        list = [(1e4, -Inf)]
        nondominated() = count(((x, y),) -> !any(((u, v),) -> (u, v) != (x, y) && u <= x && v <= y, list), list)
        overflowed = false
        for k in 1:40
            th, ph = exp(4randn(rng)), randn(rng) * 10
            F = TinyIPM.augment(F, th, ph, opt)
            push!(list, ((1 - opt.gamma_theta) * th, ph - opt.gamma_phi * th))
            overflowed |= nondominated() > 8
            for _ in 1:20
                qt, qp = exp(4randn(rng)), randn(rng) * 10
                a, b = TinyIPM.filter_acceptable(F, qt, qp), acc(list, qt, qp)
                @test !a || b                                        # never more permissive
                overflowed || @test a == b                           # within capacity: the same
            end
        end
    end
    # a reset filter holds the entries of a fresh one with the same entries since the reset,
    # also after it fills up and merges
    for trial in 1:200
        F = TinyIPM.Filter{8, Float64}(1e4, 1e-4)
        G = F
        for k in 1:60
            if rand(rng) < 0.1
                tm = rand(rng) < 0.5 ? F.theta_max : F.theta_max / 2
                F = TinyIPM.reset_filter(TinyIPM.with(F; theta_max = tm))
                G = TinyIPM.Filter{8, Float64}(tm, F.theta_min)
            end
            th, ph = exp(4randn(rng)), randn(rng) * 10
            F, G = TinyIPM.augment(F, th, ph, opt), TinyIPM.augment(G, th, ph, opt)
            @test F.count == G.count
            @test F.theta[1:F.count] == G.theta[1:G.count] && F.varphi[1:F.count] == G.varphi[1:G.count]
        end
    end
end

@testset "slack reset" begin
    # MadNLP's reset_slacks!: rows within tol move the slack of a one-sided row onto g(x)
    b = TinyIPM.Bounds(SVector(-Inf, 0.0, -Inf, 1.0), SVector(Inf, Inf, Inf, Inf),
        SVector(false, true, false, true), SVector(false, false, false, false),
        SVector(true, false), SVector(0.0, 0.0))            # x1 free; row 1: s ≥ 0 (one-sided), row 2 equality
    w, c = SVector(0.5, 0.3, 0.0, 2.0), SVector(0.4, 1e-9)  # row 1: c = g - s = 0.4 > 0, no upper bound
    w2, c2 = TinyIPM.reset_slacks(b, w, c, 1e-6)
    @test w2 == SVector(0.5, 0.3, 0.4, 2.0) && c2 == SVector(0.0, 1e-9)
    @test TinyIPM.reset_slacks(b, w, SVector(0.4, 1e-3), 1e-6) == (w, SVector(0.4, 1e-3))   # equality row too far
end

const FAMILIES = (("HS15", hs15, hs15_data), ("HS71", hs71, hs71_data), ("HS6", hs6, hs6_data), ("QP", qp, qp_data))
const TEST_OPENCL = get(ENV, "TINYIPM_TEST_OPENCL", "0") == "1"
TEST_OPENCL && include("opencl_backend.jl")

@testset "families" begin
    for (name, nlp, data) in FAMILIES
        d = data(MersenneTwister(5), 64)
        ref = solve_loop!(allocate_result(d.X0, TinyIPM.ncon(nlp)), nlp, d.X0, d.XL, d.XU, d.GL, d.GU, d.P)
        @test all(==(Int32(SOLVE_SUCCEEDED)), ref.status)
        backends = Pair{String, Any}["CPU threads" => CPU()]
        TEST_OPENCL && push!(backends, "OpenCL (pocl)" => pocl_kernel(nlp))
        for (bname, backend) in backends
            k = solve_batch(nlp, d.X0, d.XL, d.XU, d.GL, d.GU, d.P; backend)
            @test k.status == ref.status && k.iter == ref.iter
            @test maximum(abs, k.x - ref.x) <= 1e-10
        end
    end
    # with the slack reset: the same solutions
    for (name, nlp, data) in FAMILIES
        d = data(MersenneTwister(5), 64)
        ref = solve_loop!(allocate_result(d.X0, TinyIPM.ncon(nlp)), nlp, d.X0, d.XL, d.XU, d.GL, d.GU, d.P)
        sr = solve_loop!(allocate_result(d.X0, TinyIPM.ncon(nlp)), nlp, d.X0, d.XL, d.XU, d.GL, d.GU, d.P;
            opt = Options{Float64}(slack_reset = true))
        @test all(==(Int32(SOLVE_SUCCEEDED)), sr.status) && maximum(abs, sr.x - ref.x) <= 1e-6
    end
    # nominal HS71 optimum
    r = solve(hs71, SVector(1.0, 5.0, 5.0, 1.0), SVector(1.0, 1.0, 1.0, 1.0), SVector(5.0, 5.0, 5.0, 5.0),
        SVector(25.0, 40.0), SVector(Inf, 40.0), SVector(25.0, 40.0))
    @test r.status == SOLVE_SUCCEEDED
    @test r.obj ≈ 17.0140173 atol = 1e-6
end

# Row i of a batch result and a scalar result as comparable named tuples (isequal: bitwise
# up to NaN).
svr(A, i, K) = SVector{K}(ntuple(k -> A[i, k], K))
row_result(R::BatchResult, i) = (x = R.x[i, :], y = R.y[i, :], zl = R.zl[i, :], zu = R.zu[i, :], c = R.c[i, :],
    obj = R.obj[i], inf_pr = R.inf_pr[i], inf_du = R.inf_du[i], compl = R.compl[i], mu = R.mu[i],
    status = R.status[i], iter = R.iter[i])
scalar_row(r::TinyResult) = (x = collect(r.x), y = collect(r.y), zl = collect(r.zl), zu = collect(r.zu),
    c = collect(r.c), obj = r.obj, inf_pr = r.inf_pr, inf_du = r.inf_du, compl = r.compl, mu = r.mu,
    status = Int32(r.status), iter = r.iter)

@testset "batch results and warm starts" begin
    # every field of a batch equals the scalar solve's, cold and warm (Y0, ZL0, ZU0), on the
    # loop and the threaded backend (and pocl with TINYIPM_TEST_OPENCL=1)
    rng = MersenneTwister(12)
    for (name, nlp, data) in FAMILIES
        N, M = TinyIPM.nvar(nlp), TinyIPM.ncon(nlp)
        d = data(MersenneTwister(6), 32)
        NP = size(d.P, 2)
        args(i) = (svr(d.X0, i, N), svr(d.XL, i, N), svr(d.XU, i, N), svr(d.GL, i, M), svr(d.GU, i, M), svr(d.P, i, NP))
        cold = solve_loop!(allocate_result(d.X0, M), nlp, d.X0, d.XL, d.XU, d.GL, d.GU, d.P)
        @test all(i -> isequal(row_result(cold, i), scalar_row(solve(nlp, args(i)...))), 1:32)
        # warm: perturbed solutions and multipliers of the cold solves
        pert(A) = A .* (1 .+ 1e-3 .* randn(rng, size(A)))
        X1, Y0, ZL0, ZU0 = pert(cold.x), pert(cold.y), pert(cold.zl), pert(cold.zu)
        opt = Options{Float64}(dual_initialized = true, mu_init = 1e-4, bound_push = 1e-4, bound_fac = 1e-4)
        warm = solve_loop!(allocate_result(d.X0, M), nlp, X1, d.XL, d.XU, d.GL, d.GU, d.P; opt, Y0, ZL0, ZU0)
        @test all(i -> isequal(row_result(warm, i), scalar_row(solve(nlp, svr(X1, i, N), args(i)[2:end]..., opt;
            y0 = svr(Y0, i, M), zl0 = svr(ZL0, i, N), zu0 = svr(ZU0, i, N)))), 1:32)
        @test all(==(Int32(SOLVE_SUCCEEDED)), warm.status) && sum(warm.iter) < sum(cold.iter)
        # an omitted multiplier is zero
        part = solve_loop!(allocate_result(d.X0, M), nlp, X1, d.XL, d.XU, d.GL, d.GU, d.P; opt, Y0)
        @test all(i -> isequal(row_result(part, i), scalar_row(solve(nlp, svr(X1, i, N), args(i)[2:end]..., opt;
            y0 = svr(Y0, i, M)))), 1:32)
        backends = Pair{String, Any}["CPU threads" => CPU()]
        TEST_OPENCL && push!(backends, "OpenCL (pocl)" => pocl_kernel(nlp))
        for (bname, backend) in backends
            k = solve_batch(nlp, X1, d.XL, d.XU, d.GL, d.GU, d.P; opt, Y0, ZL0, ZU0, backend)
            @test k.status == warm.status && k.iter == warm.iter
            @test maximum(abs, k.x - warm.x) <= 1e-10 && maximum(abs, k.zl - warm.zl) <= 1e-8
        end
    end
end

# HS71 with callbacks returning StaticArrays types and tuples: the same iterates as hs71.
const hs71_foreign = TinyNLP{4, 2, 2}(hs71.obj,
    (x, p) -> Tuple(hs71.grad(x, p)),
    (x, p) -> StaticArrays.SVector{2}(Tuple(hs71.cons(x, p))),
    (x, p) -> StaticArrays.SMatrix{2, 4}(Tuple(hs71.jac(x, p))),
    (x, y, σ, p) -> StaticArrays.SMatrix{4, 4}(Tuple(hs71.hess(x, y, σ, p))))

@testset "callback interoperability" begin
    d = hs71_data(MersenneTwister(3), 32)
    ref = solve_loop!(allocate_result(d.X0, 2), hs71, d.X0, d.XL, d.XU, d.GL, d.GU, d.P)
    r = solve_loop!(allocate_result(d.X0, 2), hs71_foreign, d.X0, d.XL, d.XU, d.GL, d.GU, d.P)
    @test r.status == ref.status && r.iter == ref.iter && r.x == ref.x && r.y == ref.y
end

# HS71 with x4 given as the last parameter instead of a variable.
const hs71_x4 = let f = hs71, v(x, p) = SVector(x[1], x[2], x[3], p[3])
    TinyNLP{3, 2, 3}((x, p) -> f.obj(v(x, p), p), (x, p) -> f.grad(v(x, p), p)[SVector(1, 2, 3)],
        (x, p) -> f.cons(v(x, p), p),
        (x, p) -> (J = f.jac(v(x, p), p); SMatrix{2, 3}(J[1, 1], J[2, 1], J[1, 2], J[2, 2], J[1, 3], J[2, 3])),
        (x, y, σ, p) -> (H = f.hess(v(x, p), y, σ, p); SMatrix{3, 3}(ntuple(k -> H[(k - 1) % 3 + 1, (k - 1) ÷ 3 + 1], 9))))
end

@testset "fixed variables are parameters" begin
    # HS71 with x4 fixed (xl == xu) takes the iterations of HS71 with x4 substituted, and
    # returns x4 exactly at its value
    rng = MersenneTwister(8)
    for _ in 1:50
        v = 1 + 4rand(rng)
        x0, gl, gu = SVector{4}(1 .+ 4rand(rng, 4)), SVector(25.0, 40.0), SVector(Inf, 40.0)
        r = solve(hs71, x0, SVector(1.0, 1.0, 1.0, v), SVector(5.0, 5.0, 5.0, v), gl, gu, SVector(25.0, 40.0))
        q = solve(hs71_x4, SVector(x0[1], x0[2], x0[3]), SVector(1.0, 1.0, 1.0), SVector(5.0, 5.0, 5.0), gl, gu, SVector(25.0, 40.0, v))
        @test r.status == q.status && r.iter == q.iter
        @test r.x[4] === v && maximum(abs, SVector(r.x[1], r.x[2], r.x[3]) - q.x) <= 1e-12 * max(1, maximum(abs, q.x))
        @test r.y ≈ q.y rtol = 1e-10
    end
end

@testset "result fields" begin
    # stationarity ∇f + Jᵀy - zl + zu = 0, constraint values, complementarity and the reported
    # measures, in the user's scale; with x4 fixed its multiplier comes from ∇f + Jᵀy
    rng = MersenneTwister(9)
    gl, gu, p = SVector(25.0, 40.0), SVector(Inf, 40.0), SVector(25.0, 40.0)
    for fix in (false, true), _ in 1:20
        v = 1 + 4rand(rng)
        xl = SVector(1.0, 1.0, 1.0, fix ? v : 1.0)
        xu = SVector(5.0, 5.0, 5.0, fix ? v : 5.0)
        r = solve(hs71, SVector{4}(1 .+ 4rand(rng, 4)), xl, xu, gl, gu, p)
        @test r.status == SOLVE_SUCCEEDED
        J = hs71.jac(r.x, p)
        @test maximum(abs, hs71.grad(r.x, p) + J' * r.y - r.zl + r.zu) <= 1e-6
        @test r.c ≈ hs71.cons(r.x, p) rtol = 1e-12
        @test all(>=(0), r.zl) && all(>=(0), r.zu)
        free = .!(xl .== xu)
        @test maximum(abs, ifelse.(free, r.zl .* (r.x - xl), 0.0)) <= 1e-6
        @test max(r.inf_pr, r.inf_du, r.compl) <= Options{Float64}().tol
        fix && @test r.zl[4] * r.zu[4] == 0 && r.zl[4] + r.zu[4] > 0
    end
end

@testset "warm start" begin
    # from the solution and its multipliers (TinyResult's), with μ_init = the final μ and a
    # small bound push: one iteration (none on HS6, whose solution has no active bound
    # pushed off); from a perturbed point and perturbed multipliers: fewer iterations than
    # the cold start, the same solution
    rng = MersenneTwister(10)
    svr(A, i, ::Val{K}) where {K} = SVector{K}(ntuple(k -> A[i, k], Val(K)))
    for (nlp, data) in ((hs15, hs15_data), (hs71, hs71_data), (hs6, hs6_data), (qp, qp_data))
        N, M = TinyIPM.nvar(nlp), TinyIPM.ncon(nlp)
        d = data(MersenneTwister(11), 20); NP = size(d.P, 2)
        for i in 1:20
            a = (svr(d.XL, i, Val(N)), svr(d.XU, i, Val(N)), svr(d.GL, i, Val(M)), svr(d.GU, i, Val(M)), svr(d.P, i, Val(NP)))
            r = solve(nlp, svr(d.X0, i, Val(N)), a...)
            exact = Options{Float64}(dual_initialized = true, mu_init = r.mu, bound_push = 1e-9, bound_fac = 1e-9)
            w = solve(nlp, r.x, a..., exact; y0 = r.y, zl0 = r.zl, zu0 = r.zu)
            @test w.status == SOLVE_SUCCEEDED && w.iter <= 1
            @test maximum(abs, w.x - r.x) <= 1e-5 * max(1, maximum(abs, r.x))
            pert(v) = v .* (1 .+ 1e-3 .* SVector{length(v)}(randn(rng, length(v))))
            near = Options{Float64}(dual_initialized = true, mu_init = 1e-4, bound_push = 1e-4, bound_fac = 1e-4)
            w = solve(nlp, pert(r.x), a..., near; y0 = pert(r.y), zl0 = pert(r.zl), zu0 = pert(r.zu))
            @test w.status == SOLVE_SUCCEEDED && w.iter < r.iter
            @test maximum(abs, w.x - r.x) <= 1e-5 * max(1, maximum(abs, r.x))
            # zero constraint multipliers instead of least squares (MadNLP's DualInitializeSetZero)
            z = solve(nlp, svr(d.X0, i, Val(N)), a..., Options{Float64}(dual_initialization = DUAL_ZERO))
            @test z.status == SOLVE_SUCCEEDED && maximum(abs, z.x - r.x) <= 1e-5 * max(1, maximum(abs, r.x))
        end
    end
    # the same through initialize and run_phases
    x0, xl, xu = SVector(1.0, 5.0, 5.0, 1.0), SVector(1.0, 1.0, 1.0, 1.0), SVector(5.0, 5.0, 5.0, 5.0)
    gl, gu, p = SVector(25.0, 40.0), SVector(Inf, 40.0), SVector(25.0, 40.0)
    r = solve(hs71, x0, xl, xu, gl, gu, p)
    opt = Options{Float64}(dual_initialized = true, mu_init = r.mu, bound_push = 1e-9, bound_fac = 1e-9)
    pb, st, status = TinyIPM.initialize(hs71, r.x, xl, xu, gl, gu, p, opt; y0 = r.y, zl0 = r.zl, zu0 = r.zu)
    @test st.it.y ≈ r.y .* pb.nlp.sf ./ pb.nlp.sc
    st, status = TinyIPM.run_phases(pb, st, status)
    @test status == SOLVE_SUCCEEDED && st.cnt.k <= 1
end

@testset "Float32" begin
    # MadNLP's default tolerance per element type
    @test Options{Float32}().tol === 1.0f-3 && Options{Float64}().tol === 1e-8
    # the Euclidean norm of a step does not overflow (this made the line search loop forever
    # on the unbounded problem in Float32: ‖d‖ = Inf, so α ‖d‖ never became negligible)
    big = SVector(3.0f19, 4.0f19)
    @test TinyIPM.norm2(big) ≈ 5.0f19 && TinyIPM.norm2(SVector(3.0f-30, 4.0f-30)) ≈ 5.0f-30
    @test TinyIPM.norm2(SVector(3.0, 4.0)) === sqrt(25.0) && TinyIPM.norm2(SVector(0.0f0, 0.0f0)) === 0.0f0
    # max -x²: in Float32 the objective overflows at |x| = √floatmax < diverging_iterates_tol,
    # and the solve stops with a negligible step instead of looping
    for x0 in (1.5f0, 1.9f0)
        r = solve(unbounded, SVector(x0), SVector(-Inf32), SVector(Inf32), SVector(0.0f0), SVector(1.0f0), SVector(0.0f0))
        @test r.status == SEARCH_DIRECTION_BECOMES_TOO_SMALL && r.iter < 100 && abs(r.x[1]) > 1.0f19
    end
    # HS71 solves in Float32 to the default tolerance
    r = solve(hs71, SVector(1.0f0, 5.0f0, 5.0f0, 1.0f0), SVector(1.0f0, 1.0f0, 1.0f0, 1.0f0), SVector(5.0f0, 5.0f0, 5.0f0, 5.0f0),
        SVector(25.0f0, 40.0f0), SVector(Inf32, 40.0f0), SVector(25.0f0, 40.0f0))
    @test r.status == SOLVE_SUCCEEDED && abs(r.obj - 17.0140173f0) <= 1.0f-2
end

@testset "resume" begin
    x0, xl, xu = SVector(1.0, 5.0, 5.0, 1.0), SVector(1.0, 1.0, 1.0, 1.0), SVector(5.0, 5.0, 5.0, 5.0)
    gl, gu, p = SVector(25.0, 40.0), SVector(Inf, 40.0), SVector(25.0, 40.0)
    pb, st, status = TinyIPM.initialize(hs71, x0, xl, xu, gl, gu, p, Options{Float64}(tol = 1e-3))
    st, status = TinyIPM.run_phases(pb, st, status)
    @test status == SOLVE_SUCCEEDED
    k = st.cnt.k
    pb, st, status = TinyIPM.resume(pb, st, Options{Float64}(), st.mu)
    st, status = TinyIPM.run_phases(pb, st, status)
    r = TinyIPM.result(pb, st, status)
    ref = solve(hs71, x0, xl, xu, gl, gu, p)
    @test r.status == SOLVE_SUCCEEDED && r.iter > k
    @test maximum(abs, r.x - ref.x) <= 1e-7 && abs(r.obj - ref.obj) <= 1e-8
end

@testset "allocation-free" begin
    # `solve` allocates when bounds checks are forced on (--check-bounds=yes)
    forced = Base.JLOptions().check_bounds == 1
    args = (hs71, SVector(1.0, 5.0, 5.0, 1.0), SVector(1.0, 1.0, 1.0, 1.0), SVector(5.0, 5.0, 5.0, 5.0),
        SVector(25.0, 40.0), SVector(Inf, 40.0), SVector(25.0, 40.0), Options{Float64}())
    solve(args...)
    @test (@allocated solve(args...)) == 0 skip = forced
    warm = (args[1:7]..., Options{Float64}(dual_initialized = true, mu_init = 1e-9))
    duals = (y0 = SVector(-0.5, 0.2), zl0 = SVector(1.0, 0.0, 0.0, 0.0), zu0 = SVector(0.0, 0.0, 0.0, 0.0))
    solve(warm...; duals...)
    @test (@allocated solve(warm...; duals...)) == 0 skip = forced
end

@testset "README example" begin
    readme = read(joinpath(@__DIR__, "..", "README.md"), String)
    example = match(r"\n```julia\n(.*?)\n```\n"s, readme)
    @test example !== nothing
    m = Module(:ReadmeExample)
    include_string(m, example[1])
    r = Base.invokelatest(getglobal, m, :r)
    @test r.status == SOLVE_SUCCEEDED && maximum(abs, (r.x[1] - 0.6, r.x[2] - 0.8)) < 1e-6
    @test all(==(Int32(SOLVE_SUCCEEDED)), Base.invokelatest(getglobal, m, :res).status)
end

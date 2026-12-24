# Time per instance on the CPU: TinyIPM (single-threaded loop and threaded batch) against
# MadNLP, one instance after the other with a dense KKT system, LAPACK's Bunch–Kaufman and
# one BLAS thread. Both solve with the same algorithmic options (the defaults, including NLP
# scaling and tol = 1e-8). MadNLP is timed with its solver objects built beforehand
# ("solve") and including their construction ("build + solve").
#
#   julia -t 1 --project=bench/env bench/cpu.jl [problem...]     (default: HS15 HS71 HS6 QP6)
using TinyIPM, Random, Printf, LinearAlgebra, MadNLP
using TinyIPM: solve_loop!
include("problems.jl")
include(joinpath(@__DIR__, "..", "test", "nlpmodel.jl"))
BLAS.set_num_threads(1)

const B_TINY = 20_000      # instances of the TinyIPM runs
const B_MADNLP = 1_000     # MadNLP solves the first B_MADNLP of them
const REPEATS = 5          # the best of REPEATS runs is reported

best_time(f) = minimum(_ -> (GC.gc(); @elapsed f()), 1:REPEATS)

madnlp_solver(m) = MadNLP.MadNLPSolver(m; print_level = MadNLP.ERROR,
    kkt_system = MadNLP.DenseKKTSystem, linear_solver = LapackCPUSolver)

function madnlp_times(models)
    iters = [MadNLP.solve!(madnlp_solver(m)).iter for m in models]      # also compiles
    t_solve = minimum(1:REPEATS) do _
        solvers = map(madnlp_solver, models)
        GC.gc()
        @elapsed foreach(MadNLP.solve!, solvers)
    end
    t_total = best_time(() -> foreach(m -> MadNLP.solve!(madnlp_solver(m)), models))
    return t_solve, t_total, iters
end

function measure(name)
    nlp, data = problem(name)
    d = data(MersenneTwister(7), B_TINY)
    res = allocate_result(d.X0, TinyIPM.ncon(nlp))
    loop() = solve_loop!(res, nlp, d.X0, d.XL, d.XU, d.GL, d.GU, d.P)
    threaded() = solve_batch!(res, nlp, d.X0, d.XL, d.XU, d.GL, d.GU, d.P)
    loop(); threaded()
    t_loop, t_threaded = best_time(loop), best_time(threaded)
    models = [TinyNLPModel(nlp, d.X0[i, :], d.XL[i, :], d.XU[i, :], d.GL[i, :], d.GU[i, :],
        SVector{size(d.P, 2)}(d.P[i, :])) for i in 1:B_MADNLP]
    t_solve, t_total, iters = madnlp_times(models)
    us(t, B) = 1e6 * t / B
    @printf("| %s | %.1f | %d/%d | %.2f | %.2f | %.1f | %.1f |\n", name, sum(res.iter) / B_TINY,
        count(iters .== res.iter[1:B_MADNLP]), B_MADNLP, us(t_loop, B_TINY), us(t_threaded, B_TINY),
        us(t_solve, B_MADNLP), us(t_total, B_MADNLP))
    all(==(Int32(SOLVE_SUCCEEDED)), res.status) || println("  not all instances solved")
    flush(stdout)
end

println("Julia ", VERSION, ", ", Sys.cpu_info()[1].model, ", threads = ", Threads.nthreads(),
    "; times in μs per instance\n")
println("| problem | mean iters | same iters as MadNLP | TinyIPM loop | TinyIPM CPU() | MadNLP solve | MadNLP build + solve |")
println("|---|---|---|---|---|---|---|")
foreach(measure, isempty(ARGS) ? ["HS15", "HS71", "HS6", "QP6"] : ARGS)

# How the CPU cost grows with the problem size: random QPs with n variables and n ÷ 2
# constraints, solved by the single-threaded loop. "first call" is the time of the first run,
# which includes compilation, minus that of a later run.
#
#   julia -t 1 --project=bench/env bench/scaling.jl [n...]     (default: 2 5 10 20 30 50)
using TinyIPM, Random, Printf
using TinyIPM: solve_loop!
include("problems.jl")

const B_SCALING = 2_000

function measure(n)
    m = n ÷ 2
    nlp, data = random_qp(n, m)
    d = data(MersenneTwister(3), B_SCALING)
    res = allocate_result(d.X0, m)
    run() = solve_loop!(res, nlp, d.X0, d.XL, d.XU, d.GL, d.GU, d.P)
    t_first = @elapsed run()
    t = minimum(_ -> @elapsed(run()), 1:3)
    @printf("| %d | %d | %d | %.1f | %d/%d | %.1f | %.1f | %.2f |\n", n, m, n + m, t_first - t,
        count(==(Int32(SOLVE_SUCCEEDED)), res.status), B_SCALING, sum(res.iter) / B_SCALING,
        1e6 * t / B_SCALING, 1e6 * t / sum(res.iter))
    flush(stdout)
end

println("| n | m | n + m | first call (s) | solved | mean iters | μs / instance | μs / iteration |")
println("|---|---|---|---|---|---|---|---|")
foreach(measure, isempty(ARGS) ? (2, 5, 10, 20, 30, 50) : parse.(Int, ARGS))

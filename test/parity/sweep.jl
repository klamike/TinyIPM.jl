# Comparison with MadNLP: TinyIPM against MadNLP 0.12.1 (DenseKKTSystem + LapackCPUSolver, MadNLP's
# defaults otherwise) on the groups of families.jl, one CSV row per (instance, solver):
#     family,inst,solver,status,iter,dx,dyz
# with dx = max |x_TinyIPM - x_MadNLP| and dyz the same for the multipliers (y, zl, zu) when
# both return SOLVE_SUCCEEDED (NaN otherwise).
#
#     julia --project=test/parity/env -t 1 test/parity/sweep.jl <outdir> [scale] [groups...]
#
# Default: all groups at scale 1 (3,330 instances). summary.py reads the CSVs.
using TinyIPM, MadNLP, NLPModels, Printf, Random, LinearAlgebra
include(joinpath(@__DIR__, "families.jl"))
include(joinpath(@__DIR__, "..", "nlpmodel.jl"))
LinearAlgebra.BLAS.set_num_threads(1)

# Jᵀv, which MadNLP's MakeParameter treatment of fixed variables calls (update_z!).
NLPModels.jtprod!(m::TinyNLPModel{N, M}, x::AbstractVector, v::AbstractVector, jtv::AbstractVector) where {N, M} =
    (jtv .= Matrix(m.nlp.jac(SVector{N}(x), m.p))' * v; jtv)

short(s) = replace(string(s), "SOLVE_SUCCEEDED" => "OK", "SOLVED_TO_ACCEPTABLE_LEVEL" => "ACCEPT",
    "SEARCH_DIRECTION_BECOMES_TOO_SMALL" => "TINYDIR", "INFEASIBLE_PROBLEM_DETECTED" => "INFEAS",
    "MAXIMUM_ITERATIONS_EXCEEDED" => "MAXIT", "RESTORATION_FAILED" => "RESTOFAIL",
    "DIVERGING_ITERATES" => "DIVERGE", "INVALID_NUMBER_DETECTED" => "INVALID", "NOT_ENOUGH_DEGREES_OF_FREEDOM" => "DOF")

sv(v, n) = SVector{n, Float64}(Tuple(Float64.(v)))

function run_tiny(nlp, x0, xl, xu, gl, gu, p)
    N, M = TinyIPM.nvar(nlp), TinyIPM.ncon(nlp)
    r = solve(nlp, sv(x0, N), sv(xl, N), sv(xu, N), sv(gl, M), sv(gu, M), p)
    (status = short(r.status), iter = Int(r.iter), x = collect(r.x), yz = [r.y; r.zl; r.zu])
end

function run_mad(nlp, x0, xl, xu, gl, gu, p)
    m = TinyNLPModel(nlp, Float64.(x0), Float64.(xl), Float64.(xu), Float64.(gl), Float64.(gu), p)
    try
        s = MadNLP.MadNLPSolver(m; print_level = MadNLP.ERROR, rethrow_error = false,
            kkt_system = MadNLP.DenseKKTSystem, linear_solver = LapackCPUSolver)
        r = MadNLP.solve!(s)
        (status = short(r.status), iter = r.iter, x = r.solution, yz = [r.multipliers; r.multipliers_L; r.multipliers_U])
    catch err
        (status = "THROW", iter = -1, x = fill(NaN, length(x0)), yz = Float64[])
    end
end

dxnorm(a, b) = all(isfinite, a) && all(isfinite, b) ? maximum(abs, a .- b; init = 0.0) : NaN

const OUT = ARGS[1]
const SCALE = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 1.0
const GROUPS = length(ARGS) > 2 ? ARGS[3:end] : collect(PARITY_GROUPS)
mkpath(OUT)
for group in GROUPS
    open(joinpath(OUT, "$group.csv"), "w") do io
        println(io, "family,inst,solver,status,iter,dx,dyz")
        for (name, nlp, insts) in parity_sets(group; scale = SCALE)
            t0 = time()
            for (j, (x0, xl, xu, gl, gu, p)) in enumerate(insts)
                b = run_mad(nlp, x0, xl, xu, gl, gu, p)
                a = run_tiny(nlp, x0, xl, xu, gl, gu, p)
                both = a.status == b.status == "OK"
                dx, dyz = both ? dxnorm(a.x, b.x) : NaN, both ? dxnorm(a.yz, b.yz) : NaN
                println(io, "\"$name\",$j,MadNLP,$(b.status),$(b.iter),0,0")
                println(io, "\"$name\",$j,TinyIPM,$(a.status),$(a.iter),$dx,$dyz")
            end
            flush(io)
            @printf("%-32s %4d instances  %.1f s\n", name, length(insts), time() - t0)
        end
    end
end

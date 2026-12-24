# Writes the CUDA kernels (PTX) that bench/gpu_cuda.jl runs into bench/kernels/. Needs the
# code generator, but no GPU (Linux or Windows: NVPTX_LLVM_Backend_jll has no macOS build).
#
#   julia --project=bench/env bench/gen_kernels.jl [problem:type...]
#
# A problem is HS15, HS71, HS6 or QP<n> (bench/problems.jl), a type Float64 or Float32; the
# default is the four problems of the tests in both types.
using TinyIPM, Random, GPUCompiler, LLVM, NVPTX_LLVM_Backend_jll
include("problems.jl")

const OUT = joinpath(@__DIR__, "kernels")
const DEFAULT = [string(name, ":", T) for T in ("Float64", "Float32") for name in ("HS15", "HS71", "HS6", "QP6")]

mkpath(OUT)
for arg in (isempty(ARGS) ? DEFAULT : ARGS)
    name, tname = split(arg, ":")
    T = tname == "Float32" ? Float32 : Float64
    nlp, _ = problem(name, T)
    # PTX ISA 8.1 allows kernel arguments above 4 KiB, which the matrices captured by the
    # callbacks of a large QP need
    isa = sizeof(TinyIPM.KernelParams{typeof(nlp), T}) > 4096 ? v"8.1" : v"7.8"
    t = @elapsed code = Base.invokelatest(ptx_code, nlp, T; cap = v"9.0", ptx = isa)
    write(joinpath(OUT, "$(name)_$(T).ptx"), code)
    println("$name $T: $(length(code)) bytes of PTX (ISA $isa), generated in $(round(t; digits = 1)) s")
    flush(stdout)
end

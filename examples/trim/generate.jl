# Generates the kernels embedded by cuda.jl and opencl.jl:
#   julia --project=examples/env examples/trim/generate.jl [ptx] [spirv]
# (NVPTX_LLVM_Backend_jll has no macOS build: generate PTX on Linux or Windows.)
using GPUCompiler, LLVM
include("hs71.jl")
if "ptx" in ARGS
    @eval using NVPTX_LLVM_Backend_jll
    write(joinpath(@__DIR__, "hs71_Float64.ptx"), ptx_code(hs71, Float64; cap = v"9.0", ptx = v"7.8"))
end
if "spirv" in ARGS
    @eval using SPIRV_LLVM_Backend_jll
    write(joinpath(@__DIR__, "hs71_Float64.spv"), spirv_code(hs71, Float64))
end

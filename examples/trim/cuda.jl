# Trimmable program: batch solve of HS71 on a CUDA GPU, from PTX embedded at build time
# (hs71_Float64.ptx next to this file). From the root of the repository:
#   julia --project=examples/env examples/trim/generate.jl ptx
#   julia --project=examples/trim/env examples/trim/build.jl examples/trim/cuda.jl tinyipm_cuda .
#   ./tinyipm_cuda 1000
include("hs71.jl")

const PTX = read(joinpath(@__DIR__, "hs71_Float64.ptx"))

function (@main)(args::Vector{String})::Cint
    B = isempty(args) ? 1000 : parse(Int, args[1])
    d = hs71_batch(B)
    k = CUDAKernel(CUDADevice(), hs71, Float64, PTX)
    r = solve_batch(hs71, d.X0, d.XL, d.XU, d.GL, d.GU, d.P; backend = k)
    print_digest(Core.stdout, r)
    return 0
end

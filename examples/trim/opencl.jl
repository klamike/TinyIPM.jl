# Trimmable program: batch solve of HS71 through OpenCL, from SPIR-V embedded at build time
# (hs71_Float64.spv next to this file). Arguments: the OpenCL library (an ICD loader or a
# driver) and the batch size. From the root of the repository:
#   julia --project=examples/env examples/trim/generate.jl spirv
#   julia --project=examples/trim/env examples/trim/build.jl examples/trim/opencl.jl tinyipm_opencl .
#   ./tinyipm_opencl libOpenCL 1000
include("hs71.jl")

const SPIRV = read(joinpath(@__DIR__, "hs71_Float64.spv"))

function (@main)(args::Vector{String})::Cint
    lib = isempty(args) ? "libOpenCL" : args[1]
    B = length(args) < 2 ? 1000 : parse(Int, args[2])
    d = hs71_batch(B)
    k = OpenCLKernel(OpenCLDevice(; lib), hs71, Float64, SPIRV)
    r = solve_batch(hs71, d.X0, d.XL, d.XU, d.GL, d.GU, d.P; backend = k)
    print_digest(Core.stdout, r)
    return 0
end

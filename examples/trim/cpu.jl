# Trimmable program: batch solve of HS71 on the CPU. From the root of the repository:
#   julia --project=examples/trim/env examples/trim/build.jl examples/trim/cpu.jl tinyipm_cpu .
#   ./tinyipm_cpu 1000
include("hs71.jl")

function (@main)(args::Vector{String})::Cint
    B = isempty(args) ? 1000 : parse(Int, args[1])
    d = hs71_batch(B)
    r = solve_batch(hs71, d.X0, d.XL, d.XU, d.GL, d.GU, d.P)
    print_digest(Core.stdout, r)
    return 0
end

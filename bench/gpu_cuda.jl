# Kernel time on a CUDA GPU, registers and local memory per thread, and agreement with the
# CPU, for the kernels written by bench/gen_kernels.jl. Needs TinyIPM and the CUDA driver.
#
#   julia -t auto --project=bench/env bench/gpu_cuda.jl [problem:type:B...]
#
# The default is the four problems of the tests in both types at B = 10⁶. The time is that of
# `launch!` (kernel start to synchronization, data already on the device), the median of
# LAUNCHES launches after an untimed one, with block size 64.
using TinyIPM, Random, Printf, Statistics
include("problems.jl")

const LAUNCHES = 5
const BLOCKSIZE = 64
const KERNELS = joinpath(@__DIR__, "kernels")
const DEFAULT = [string(name, ":", T, ":", 10^6) for T in ("Float64", "Float32") for name in ("HS15", "HS71", "HS6", "QP6")]

function measure(dev, name, nlp, data, ::Type{T}, B) where {T}
    ptx = read(joinpath(KERNELS, "$(name)_$(T).ptx"))
    t_load = @elapsed k = CUDAKernel(dev, nlp, T, ptx; blocksize = BLOCKSIZE)
    info = kernel_resources(k)
    println("$name $T: loaded in $(round(t_load; digits = 1)) s, $(info.registers) registers, ",
        "$(info.local_bytes) bytes of local memory per thread")
    flush(stdout)
    opt = bench_options(T)
    d = map(A -> Matrix{T}(A), data(MersenneTwister(7), B))
    res = allocate_result(d.X0, TinyIPM.ncon(nlp))
    batch = DeviceBatch(k, B)
    upload!(batch, d.X0, d.XL, d.XU, d.GL, d.GU, d.P)
    launch!(batch, nlp; opt)
    times = [@elapsed(launch!(batch, nlp; opt)) for _ in 1:LAUNCHES]
    download!(res, batch)
    free!(batch)
    cpu = solve_batch(nlp, d.X0, d.XL, d.XU, d.GL, d.GU, d.P; opt)
    @printf("| %s | %s | %d | %.1f | %d | %d | %d | %d | %d |\n", name, T, B, 1e3 * median(times),
        info.registers, info.local_bytes, count(==(Int32(SOLVE_SUCCEEDED)), res.status),
        count(res.status .== cpu.status), count(res.iter .== cpu.iter))
    flush(stdout)
end

println("| problem | type | B | time (ms) | registers | local bytes | solved | status = CPU | iterations = CPU |")
println("|---|---|---|---|---|---|---|---|---|")
dev = CUDADevice()
for arg in (isempty(ARGS) ? DEFAULT : ARGS)
    name, tname, B = split(arg, ":")
    T = tname == "Float32" ? Float32 : Float64
    nlp, data = problem(name, T)
    Base.invokelatest(measure, dev, name, nlp, data, T, parse(Int, B))
end

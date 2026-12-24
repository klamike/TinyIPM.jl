# Host side of the GPU backends, shared by CUDA and OpenCL: device buffers for a batch,
# upload, launch, download. The kernels themselves are generated ahead of time by
# `ptx_code` / `spirv_code` (TinyIPMCodegenExt) and loaded by `CUDAKernel` / `OpenCLKernel`.

const GPUKernel{NLP, T} = Union{CUDAKernel{NLP, T}, OpenCLKernel{NLP, T}}

# Name of the generated kernel: the generator and the loaders agree on it, so code generated
# for another problem shape, element type or parameter count is refused at load time.
function kernel_name(::Type{NLP}, ::Type{T}) where {N, M, NP, NLP <: TinyNLP{N, M, NP}, T}
    # concatenation of Strings only: a long mixed-type `string(...)` is not inferable
    # (its argument tuple is widened), which juliac --trim=safe rejects
    tname = T === Float64 ? "f64" : T === Float32 ? "f32" : "t" * string(8 * sizeof(T))
    return "tinyipm_" * string(N) * "_" * string(M) * "_" * string(NP) * "_" * tname * "_" *
        string(sizeof(KernelParams{NLP, T}))
end

"""
    ptx_code(nlp, T; cap = v"7.0", ptx = v"7.0") -> String

PTX of the batch kernel for problems of the type of `nlp` with element type `T`, for compute
capability `cap` and PTX ISA version `ptx`. Needs the code generator: `using GPUCompiler,
LLVM, NVPTX_LLVM_Backend_jll` (the TinyIPMCodegenExt extension; NVPTX_LLVM_Backend_jll is
available for Linux and Windows). Save it (e.g. `write("kernel.ptx", code)`) and load it
with [`CUDAKernel`](@ref), possibly in another program that never loads GPUCompiler.
"""
function ptx_code end

"""
    spirv_code(nlp, T) -> Vector{UInt8}

SPIR-V of the batch kernel for OpenCL (see [`ptx_code`](@ref)). Needs `using GPUCompiler,
LLVM, SPIRV_LLVM_Backend_jll`.
"""
function spirv_code end

"""
    DeviceBatch(k, B)

Device buffers for B instances of kernel `k` (a [`CUDAKernel`](@ref) or
[`OpenCLKernel`](@ref)): inputs `X0, XL, XU` (B × N), `GL, GU` (B × M), `P` (B × NP), the
starting multipliers `Y0` (B × M), `ZL0, ZU0` (B × N), zero until uploaded, and the
results. Keep it to solve the same batch shape repeatedly: [`upload!`](@ref),
[`launch!`](@ref), [`download!`](@ref); release it with [`free!`](@ref).
"""
mutable struct DeviceBatch{K <: GPUKernel}
    kernel::K
    B::Int
    bufs::NTuple{KERNEL_BUFFERS, UInt64}  # RESULT_BUFFERS, then INPUT_BUFFERS
    live::Bool
end

# Sizes (elements) of the buffers, in kernel argument order.
buffer_lengths(::GPUKernel{<:TinyNLP{N, M, NP}}, B) where {N, M, NP} =
    (B * N, B * M, B * N, B * N, B * M, B, B, B, B, B, B, B,      # x y zl zu c obj inf_pr inf_du compl mu status iter
        B * N, B * N, B * N, B * M, B * M, B * NP, B * M, B * N, B * N)  # X0 XL XU GL GU P Y0 ZL0 ZU0
buffer_eltype_size(::GPUKernel{NLP, T}, j) where {NLP, T} = j in INT32_BUFFERS ? sizeof(Int32) : sizeof(T)
const NR = length(RESULT_BUFFERS)   # inputs start at buffer NR + 1

prepare!(k::CUDAKernel) = activate(k.dev)
prepare!(::OpenCLKernel) = nothing

function DeviceBatch(k::GPUKernel, B::Integer)
    prepare!(k)
    lens = buffer_lengths(k, Int(B))
    bufs = ntuple(j -> device_alloc(k, lens[j] * buffer_eltype_size(k, j)), Val(KERNEL_BUFFERS))
    d = DeviceBatch(k, Int(B), bufs, true)
    zero_duals!(d)
    d
end

# Zero starting multipliers (what an omitted Y0, ZL0 or ZU0 means).
function zero_duals!(d::DeviceBatch{<:GPUKernel{<:TinyNLP{N, M}, T}}) where {N, M, T}
    k, b = d.kernel, d.bufs
    device_write!(k, b[NR + 7], zeros(T, d.B, M)); device_write!(k, b[NR + 8], zeros(T, d.B, N))
    device_write!(k, b[NR + 9], zeros(T, d.B, N))
    return d
end

"""
    free!(d::DeviceBatch)

Releases the device buffers.
"""
function free!(d::DeviceBatch)
    d.live || return nothing
    prepare!(d.kernel)
    for j in 1:KERNEL_BUFFERS
        device_free(d.kernel, d.bufs[j])
    end
    d.live = false
    return nothing
end

check_live(d::DeviceBatch) = d.live || throw(ArgumentError("the DeviceBatch has been freed"))

"""
    upload!(d::DeviceBatch, X0, XL, XU, GL, GU, P; Y0, ZL0, ZU0)

Copies the inputs (host matrices of the kernel's element type, sizes as in
[`solve_batch`](@ref)) to the device. The starting multipliers are copied when given and
otherwise keep their values on the device (zero for a new `DeviceBatch`).
"""
function upload!(d::DeviceBatch{<:GPUKernel{NLP, T}}, X0::Matrix{T}, XL::Matrix{T}, XU::Matrix{T},
        GL::Matrix{T}, GU::Matrix{T}, P::Matrix{T}; Y0::Union{Nothing, Matrix{T}} = nothing,
        ZL0::Union{Nothing, Matrix{T}} = nothing, ZU0::Union{Nothing, Matrix{T}} = nothing) where {NLP, T}
    B = check_batch(NLP, X0, XL, XU, GL, GU, P)
    check_duals(NLP, B, Y0, ZL0, ZU0)
    check_live(d)
    B == d.B || throw(DimensionMismatch("the inputs must have B rows"))
    prepare!(d.kernel)
    k, b = d.kernel, d.bufs
    device_write!(k, b[NR + 1], X0); device_write!(k, b[NR + 2], XL); device_write!(k, b[NR + 3], XU)
    device_write!(k, b[NR + 4], GL); device_write!(k, b[NR + 5], GU); device_write!(k, b[NR + 6], P)
    Y0 === nothing || device_write!(k, b[NR + 7], Y0)
    ZL0 === nothing || device_write!(k, b[NR + 8], ZL0)
    ZU0 === nothing || device_write!(k, b[NR + 9], ZU0)
    return d
end

"""
    launch!(d::DeviceBatch, nlp; opt = Options{T}())

Solves the uploaded batch on the device; returns when the kernel has finished.
"""
function launch!(d::DeviceBatch{<:GPUKernel{NLP, T}}, nlp::NLP; opt::Options{T} = Options{T}()) where {NLP, T}
    check_live(d)
    device_launch!(d.kernel, d.bufs, KernelParams{NLP, T}(nlp, opt, d.B))
    return d
end

"""
    download!(res::BatchResult, d::DeviceBatch) -> res

Copies the results to host arrays (as made by [`allocate_result`](@ref)).
"""
function download!(res::BatchResult{Vector{T}, Vector{Int32}, Matrix{T}, Matrix{T}},
        d::DeviceBatch{<:GPUKernel{NLP, T}}) where {NLP, T}
    check_live(d)
    size(res.x, 1) == d.B || throw(DimensionMismatch("the results must have B rows"))
    prepare!(d.kernel)
    k, b = d.kernel, d.bufs
    device_read!(res.x, k, b[1]); device_read!(res.y, k, b[2]); device_read!(res.zl, k, b[3])
    device_read!(res.zu, k, b[4]); device_read!(res.c, k, b[5]); device_read!(res.obj, k, b[6])
    device_read!(res.inf_pr, k, b[7]); device_read!(res.inf_du, k, b[8]); device_read!(res.compl, k, b[9])
    device_read!(res.mu, k, b[10]); device_read!(res.status, k, b[11]); device_read!(res.iter, k, b[12])
    return res
end

host_matrix(::Type{T}, A::Matrix{T}) where {T} = A
host_matrix(::Type{T}, A::AbstractMatrix) where {T} = Matrix{T}(A)

host_matrix(::Type, ::Nothing) = nothing

function run_batch!(k::GPUKernel{NLP, T}, res, nlp::NLP, X0, XL, XU, GL, GU, P, Y0, ZL0, ZU0, opt::Options{T}) where {NLP, T}
    d = DeviceBatch(k, size(X0, 1))
    try
        upload!(d, host_matrix(T, X0), host_matrix(T, XL), host_matrix(T, XU), host_matrix(T, GL),
            host_matrix(T, GU), host_matrix(T, P); Y0 = host_matrix(T, Y0), ZL0 = host_matrix(T, ZL0),
            ZU0 = host_matrix(T, ZU0))
        launch!(d, nlp; opt)
        download!(res, d)
    finally
        free!(d)
    end
    return nothing
end
run_batch!(k::GPUKernel, res, nlp, X0, XL, XU, GL, GU, P, Y0, ZL0, ZU0, opt) =
    throw(ArgumentError("the kernel was loaded for another problem type or element type"))

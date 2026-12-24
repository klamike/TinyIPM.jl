# CUDA runtime: loads ahead-of-time generated PTX through the driver API (libcuda, opened
# with dlopen) and launches it. Only `ccall`s through function pointers resolved once, so it
# needs no CUDA package and compiles into trimmed executables.

"""
    CUDADevice(; ordinal = 0, lib = "libcuda")

A CUDA device and its primary context, driven through the driver library `lib`.
"""
struct CUDADevice
    lib::Ptr{Cvoid}
    ctx::Ptr{Cvoid}
    cuCtxSetCurrent::Ptr{Cvoid}
    cuModuleLoadDataEx::Ptr{Cvoid}
    cuModuleGetFunction::Ptr{Cvoid}
    cuModuleUnload::Ptr{Cvoid}
    cuFuncGetAttribute::Ptr{Cvoid}
    cuMemAlloc::Ptr{Cvoid}
    cuMemFree::Ptr{Cvoid}
    cuMemcpyHtoD::Ptr{Cvoid}
    cuMemcpyDtoH::Ptr{Cvoid}
    cuLaunchKernel::Ptr{Cvoid}
    cuCtxSynchronize::Ptr{Cvoid}
end

cuda_check(code::Cint, what::String) =
    code == 0 || throw(ErrorException(string("CUDA driver error ", code, " in ", what)))

function CUDADevice(; ordinal::Integer = 0, lib::String = "libcuda")
    h = Libdl.dlopen(lib)
    sym(name) = Libdl.dlsym(h, name)
    cuda_check(ccall(sym(:cuInit), Cint, (Cuint,), 0), "cuInit")
    dev = Ref{Cint}(0)
    cuda_check(ccall(sym(:cuDeviceGet), Cint, (Ptr{Cint}, Cint), dev, ordinal), "cuDeviceGet")
    ctx = Ref{Ptr{Cvoid}}(C_NULL)
    cuda_check(ccall(sym(:cuDevicePrimaryCtxRetain), Cint, (Ptr{Ptr{Cvoid}}, Cint), ctx, dev[]),
        "cuDevicePrimaryCtxRetain")
    CUDADevice(h, ctx[], sym(:cuCtxSetCurrent), sym(:cuModuleLoadDataEx), sym(:cuModuleGetFunction),
        sym(:cuModuleUnload), sym(:cuFuncGetAttribute), sym(:cuMemAlloc_v2), sym(:cuMemFree_v2),
        sym(:cuMemcpyHtoD_v2), sym(:cuMemcpyDtoH_v2), sym(:cuLaunchKernel), sym(:cuCtxSynchronize))
end

activate(d::CUDADevice) = cuda_check(ccall(d.cuCtxSetCurrent, Cint, (Ptr{Cvoid},), d.ctx), "cuCtxSetCurrent")

"""
    CUDAKernel(dev::CUDADevice, nlp, T, ptx; blocksize = 128)

The kernel for problems of the type of `nlp` with element type `T`, loaded from PTX produced
by [`ptx_code`](@ref) for the same TinyNLP definition and `T`. Use it as the
`backend` of [`solve_batch!`](@ref), or with a [`DeviceBatch`](@ref). `blocksize` is the
number of threads per block.
"""
struct CUDAKernel{NLP, T} <: Backend
    dev::CUDADevice
    mod::Ptr{Cvoid}
    fun::Ptr{Cvoid}
    blocksize::Int
end

function CUDAKernel(dev::CUDADevice, nlp, ::Type{T}, ptx::Union{String, AbstractVector{UInt8}};
        blocksize::Integer = 128) where {T}
    activate(dev)
    image = Vector{UInt8}(codeunits_of(ptx))
    push!(image, 0x00)
    log = zeros(UInt8, 8192)
    opts = Cint[5, 6]                    # CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
    vals = Ptr{Cvoid}[pointer(log), Ptr{Cvoid}(UInt(length(log)))]
    mod = Ref{Ptr{Cvoid}}(C_NULL)
    code = GC.@preserve image log opts vals ccall(dev.cuModuleLoadDataEx, Cint,
        (Ptr{Ptr{Cvoid}}, Ptr{UInt8}, Cuint, Ptr{Cint}, Ptr{Ptr{Cvoid}}), mod, image, 2, opts, vals)
    if code != 0
        n = something(findfirst(==(0x00), log), length(log) + 1) - 1
        throw(ErrorException(string("CUDA driver error ", code, " loading the PTX: ", String(log[1:n]))))
    end
    name = kernel_name(typeof(nlp), T)
    fun = Ref{Ptr{Cvoid}}(C_NULL)
    code = ccall(dev.cuModuleGetFunction, Cint, (Ptr{Ptr{Cvoid}}, Ptr{Cvoid}, Cstring), fun, mod[], name)
    code == 0 || throw(ErrorException(string("the PTX has no kernel ", name,
        ": it was generated for another problem size, element type or parameter count")))
    CUDAKernel{typeof(nlp), T}(dev, mod[], fun[], Int(blocksize))
end

# The same loaded kernel with another block size.
CUDAKernel(k::CUDAKernel{NLP, T}; blocksize::Integer = k.blocksize) where {NLP, T} =
    CUDAKernel{NLP, T}(k.dev, k.mod, k.fun, Int(blocksize))

codeunits_of(s::String) = codeunits(s)
codeunits_of(v::AbstractVector{UInt8}) = v

"""
    kernel_resources(k::CUDAKernel) -> (; registers, local_bytes, max_threads)

Registers per thread, local memory per thread (spills and stack arrays) and the largest
block size the kernel can be launched with.
"""
function kernel_resources(k::CUDAKernel)
    attr(a) = (v = Ref{Cint}(0);
        cuda_check(ccall(k.dev.cuFuncGetAttribute, Cint, (Ptr{Cint}, Cint, Ptr{Cvoid}), v, a, k.fun), "cuFuncGetAttribute");
        Int(v[]))
    (; registers = attr(4), local_bytes = attr(3), max_threads = attr(0))
end

unload!(k::CUDAKernel) = (activate(k.dev); cuda_check(ccall(k.dev.cuModuleUnload, Cint, (Ptr{Cvoid},), k.mod), "cuModuleUnload"))

# Device buffers: global-memory addresses.
function device_alloc(k::CUDAKernel, nbytes::Int)
    p = Ref{UInt64}(0)
    cuda_check(ccall(k.dev.cuMemAlloc, Cint, (Ptr{UInt64}, Csize_t), p, max(nbytes, 1)), "cuMemAlloc")
    p[]
end
device_free(k::CUDAKernel, p::UInt64) = cuda_check(ccall(k.dev.cuMemFree, Cint, (UInt64,), p), "cuMemFree")
device_write!(k::CUDAKernel, p::UInt64, A::Array) =
    GC.@preserve A cuda_check(ccall(k.dev.cuMemcpyHtoD, Cint, (UInt64, Ptr{Cvoid}, Csize_t), p, A, sizeof(A)), "cuMemcpyHtoD")
device_read!(A::Array, k::CUDAKernel, p::UInt64) =
    GC.@preserve A cuda_check(ccall(k.dev.cuMemcpyDtoH, Cint, (Ptr{Cvoid}, UInt64, Csize_t), A, p, sizeof(A)), "cuMemcpyDtoH")

function device_launch!(k::CUDAKernel{NLP, T}, bufs::NTuple{KERNEL_BUFFERS, UInt64}, params::KernelParams{NLP, T}) where {NLP, T}
    activate(k.dev)
    B = params.B
    B == 0 && return nothing
    ptrs = Ref(bufs)
    kp = Ref(params)
    argv = Vector{Ptr{Cvoid}}(undef, KERNEL_BUFFERS + 1)
    GC.@preserve ptrs kp argv begin
        base = Ptr{UInt64}(Base.unsafe_convert(Ptr{NTuple{KERNEL_BUFFERS, UInt64}}, ptrs))
        for j in 1:KERNEL_BUFFERS
            argv[j] = Ptr{Cvoid}(base + 8 * (j - 1))
        end
        argv[KERNEL_BUFFERS + 1] = Ptr{Cvoid}(Base.unsafe_convert(Ptr{KernelParams{NLP, T}}, kp))
        bs = min(k.blocksize, B)
        cuda_check(ccall(k.dev.cuLaunchKernel, Cint,
            (Ptr{Cvoid}, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}}),
            k.fun, cld(B, bs), 1, 1, bs, 1, 1, 0, C_NULL, argv, C_NULL), "cuLaunchKernel")
    end
    cuda_check(ccall(k.dev.cuCtxSynchronize, Cint, ()), "cuCtxSynchronize (kernel execution)")
    return nothing
end

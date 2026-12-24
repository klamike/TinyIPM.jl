# Device side of the GPU kernels: a minimal matrix view of a device buffer and the kernel
# entry points. Nothing here runs on the host; the code generator (the TinyIPMCodegenExt
# extension) compiles `cuda_kernel` to PTX and `opencl_kernel` to SPIR-V for one TinyNLP
# type, element type and parameter count.

const GlobalPtr{T} = Core.LLVMPtr{T, 1}   # global memory (NVPTX and SPIR-V CrossWorkgroup)

# Loads and stores through a global pointer (0-based element offset).
for (T, lt, al) in ((Float64, "double", 8), (Float32, "float", 4), (Int32, "i32", 4))
    @eval begin
        @inline gload(p::GlobalPtr{$T}, i::Int) = Base.llvmcall(($"""
            define $lt @entry(ptr addrspace(1) %p, i64 %i) #0 {
              %q = getelementptr inbounds $lt, ptr addrspace(1) %p, i64 %i
              %v = load $lt, ptr addrspace(1) %q, align $al
              ret $lt %v
            }
            attributes #0 = { alwaysinline }""", "entry"), $T, Tuple{GlobalPtr{$T}, Int}, p, i)
        @inline gstore!(p::GlobalPtr{$T}, v::$T, i::Int) = Base.llvmcall(($"""
            define void @entry(ptr addrspace(1) %p, $lt %v, i64 %i) #0 {
              %q = getelementptr inbounds $lt, ptr addrspace(1) %p, i64 %i
              store $lt %v, ptr addrspace(1) %q, align $al
              ret void
            }
            attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{GlobalPtr{$T}, $T, Int}, p, v, i)
    end
end

"""
    DeviceMatrix{T}(ptr, rows)

A column-major matrix in device global memory with `rows` rows (no bounds checks).
"""
struct DeviceMatrix{T}
    ptr::GlobalPtr{T}
    rows::Int
end
@inline Base.getindex(A::DeviceMatrix, i::Int, j::Int) = gload(A.ptr, i - 1 + A.rows * (j - 1))
@inline Base.setindex!(A::DeviceMatrix{T}, v, i::Int, j::Int) where {T} = gstore!(A.ptr, convert(T, v), i - 1 + A.rows * (j - 1))
@inline Base.getindex(A::DeviceMatrix, i::Int) = gload(A.ptr, i - 1)
@inline Base.setindex!(A::DeviceMatrix{T}, v, i::Int) where {T} = gstore!(A.ptr, convert(T, v), i - 1)

"""
    KernelParams{NLP, T}

The by-value kernel argument: the problem callbacks, the options and the batch size B.
"""
struct KernelParams{NLP, T}
    nlp::NLP
    opt::Options{T}
    B::Int
end

# Kernel buffers in argument order (both targets): the results (the fields of BatchResult),
# then the inputs; the KernelParams follow by value. status and iter are Int32.
const RESULT_BUFFERS = (:x, :y, :zl, :zu, :c, :obj, :inf_pr, :inf_du, :compl, :mu, :status, :iter)
const INPUT_BUFFERS = (:X0, :XL, :XU, :GL, :GU, :P, :Y0, :ZL0, :ZU0)
const KERNEL_BUFFERS = length(RESULT_BUFFERS) + length(INPUT_BUFFERS)
const INT32_BUFFERS = (11, 12)

# The kernel body for instance i: all buffers are B × k, column-major.
@inline function device_solve!(i, k::KernelParams, bufs)
    B = k.B
    i > B && return nothing
    m = map(p -> DeviceMatrix(p, B), bufs)
    nr = length(RESULT_BUFFERS)
    R = BatchResult(ntuple(j -> m[j], Val(nr))...)
    solve_instance!(R, k.nlp, ntuple(j -> m[nr + j], Val(length(INPUT_BUFFERS)))..., k.opt, i)
    return nothing
end

const KERNEL_ARGS = (RESULT_BUFFERS..., INPUT_BUFFERS...)
const KERNEL_ARG_TYPES = ntuple(j -> j in INT32_BUFFERS ? :(GlobalPtr{Int32}) : :(GlobalPtr{T}), KERNEL_BUFFERS)

@eval function cuda_kernel($((:($a::$t) for (a, t) in zip(KERNEL_ARGS, KERNEL_ARG_TYPES))...),
        k::KernelParams{NLP, T}) where {NLP, T}
    tid = ccall("llvm.nvvm.read.ptx.sreg.tid.x", llvmcall, Int32, ())
    bid = ccall("llvm.nvvm.read.ptx.sreg.ctaid.x", llvmcall, Int32, ())
    bdim = ccall("llvm.nvvm.read.ptx.sreg.ntid.x", llvmcall, Int32, ())
    i = Int(bid) * Int(bdim) + Int(tid) + 1
    device_solve!(i, k, ($(KERNEL_ARGS...),))
    return nothing
end

@eval function opencl_kernel($((:($a::$t) for (a, t) in zip(KERNEL_ARGS, KERNEL_ARG_TYPES))...),
        k::KernelParams{NLP, T}) where {NLP, T}
    gid = ccall("extern _Z33__spirv_BuiltInGlobalInvocationIdi", llvmcall, UInt, (Int32,), Int32(0))
    device_solve!(gid % Int + 1, k, ($(KERNEL_ARGS...),))
    return nothing
end

# Argument types of the kernels for a problem: the nlp type and T determine the code.
kernel_signature(::Type{NLP}, ::Type{T}) where {NLP, T} =
    Tuple{ntuple(i -> i in INT32_BUFFERS ? GlobalPtr{Int32} : GlobalPtr{T}, Val(KERNEL_BUFFERS))..., KernelParams{NLP, T}}

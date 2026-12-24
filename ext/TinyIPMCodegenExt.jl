# Ahead-of-time code generation of the batch kernels with GPUCompiler: PTX for the CUDA
# driver and SPIR-V for OpenCL. Only this step needs GPUCompiler and LLVM; the generated code
# is plain data that TinyIPM's runtime loads through the driver.
module TinyIPMCodegenExt

using TinyIPM
using TinyIPM: kernel_signature, kernel_name, cuda_kernel, opencl_kernel
using GPUCompiler
using LLVM

# Device runtime: exceptions (unreachable in the solver's normal operation) end in a trap
# that GPUCompiler emits after `signal_exception`; nothing is reported and nothing is
# allocated on the device.
module Runtime
    signal_exception() = return
    malloc(sz) = C_NULL
    report_oom(sz) = return
    report_exception(ex) = return
    report_exception_name(ex) = return
    report_exception_frame(idx, func, file, line) = return
end

struct Params <: AbstractCompilerParams end
GPUCompiler.runtime_module(::CompilerJob{<:Any, Params}) = Runtime

function compile(kernel, nlp, ::Type{T}, target, format::Symbol) where {T}
    tt = kernel_signature(typeof(nlp), T)
    source = methodinstance(typeof(kernel), tt, Base.get_world_counter())
    name = kernel_name(typeof(nlp), T)
    config = CompilerConfig(target, Params(); kernel = true, name, always_inline = false)
    job = CompilerJob(source, config)
    code, entry = JuliaContext() do ctx
        obj, meta = GPUCompiler.compile(format, job)
        e = LLVM.name(meta.entry)
        LLVM.dispose(meta.ir)
        obj, e
    end
    entry == name || error("generated kernel is named $entry, expected $name")
    return code
end

function TinyIPM.ptx_code(nlp::TinyNLP, ::Type{T}; cap::VersionNumber = v"7.0",
        ptx::VersionNumber = v"7.0") where {T}
    compile(cuda_kernel, nlp, T, PTXCompilerTarget(; cap, ptx), :asm)::String
end

function TinyIPM.spirv_code(nlp::TinyNLP, ::Type{T}) where {T}
    target = SPIRVCompilerTarget(; supports_fp64 = T === Float64, validate = false)
    code = compile(opencl_kernel, nlp, T, target, :obj)
    return Vector{UInt8}(code)
end

end

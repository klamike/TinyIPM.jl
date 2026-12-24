# OpenCL runtime: loads ahead-of-time generated SPIR-V (clCreateProgramWithIL, OpenCL 2.1+ or
# cl_khr_il_program) through the OpenCL library `lib` (an ICD loader or a driver), opened
# with dlopen. Only `ccall`s through function pointers resolved once.

"""
    OpenCLDevice(; lib = "libOpenCL", platform = 1, device = 1)

Device `device` of platform `platform` (1-based, in the order the OpenCL library reports
them), with a context and an in-order command queue.
"""
struct OpenCLDevice
    lib::Ptr{Cvoid}
    platform::Ptr{Cvoid}
    device::Ptr{Cvoid}
    ctx::Ptr{Cvoid}
    queue::Ptr{Cvoid}
    clCreateProgramWithIL::Ptr{Cvoid}
    clBuildProgram::Ptr{Cvoid}
    clGetProgramBuildInfo::Ptr{Cvoid}
    clCreateKernel::Ptr{Cvoid}
    clGetKernelWorkGroupInfo::Ptr{Cvoid}
    clReleaseKernel::Ptr{Cvoid}
    clReleaseProgram::Ptr{Cvoid}
    clCreateBuffer::Ptr{Cvoid}
    clReleaseMemObject::Ptr{Cvoid}
    clEnqueueWriteBuffer::Ptr{Cvoid}
    clEnqueueReadBuffer::Ptr{Cvoid}
    clSetKernelArg::Ptr{Cvoid}
    clEnqueueNDRangeKernel::Ptr{Cvoid}
    clFinish::Ptr{Cvoid}
end

opencl_check(code::Cint, what::String) =
    code == 0 || throw(ErrorException(string("OpenCL error ", code, " in ", what)))

function OpenCLDevice(; lib::String = "libOpenCL", platform::Integer = 1, device::Integer = 1)
    h = Libdl.dlopen(lib)
    sym(name) = Libdl.dlsym(h, name)
    n = Ref{Cuint}(0)
    opencl_check(ccall(sym(:clGetPlatformIDs), Cint, (Cuint, Ptr{Ptr{Cvoid}}, Ptr{Cuint}), 0, C_NULL, n), "clGetPlatformIDs")
    1 <= platform <= n[] || throw(ArgumentError(string("no OpenCL platform ", platform, " (", n[], " found)")))
    platforms = Vector{Ptr{Cvoid}}(undef, n[])
    opencl_check(ccall(sym(:clGetPlatformIDs), Cint, (Cuint, Ptr{Ptr{Cvoid}}, Ptr{Cuint}), n[], platforms, C_NULL), "clGetPlatformIDs")
    pf = platforms[platform]
    all_types = UInt64(0xFFFFFFFF)
    opencl_check(ccall(sym(:clGetDeviceIDs), Cint, (Ptr{Cvoid}, UInt64, Cuint, Ptr{Ptr{Cvoid}}, Ptr{Cuint}),
        pf, all_types, 0, C_NULL, n), "clGetDeviceIDs")
    1 <= device <= n[] || throw(ArgumentError(string("no OpenCL device ", device, " (", n[], " found)")))
    devices = Vector{Ptr{Cvoid}}(undef, n[])
    opencl_check(ccall(sym(:clGetDeviceIDs), Cint, (Ptr{Cvoid}, UInt64, Cuint, Ptr{Ptr{Cvoid}}, Ptr{Cuint}),
        pf, all_types, n[], devices, C_NULL), "clGetDeviceIDs")
    dev = devices[device]
    err = Ref{Cint}(0)
    dref = Ref(dev)
    ctx = ccall(sym(:clCreateContext), Ptr{Cvoid}, (Ptr{Cvoid}, Cuint, Ptr{Ptr{Cvoid}}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cint}),
        C_NULL, 1, dref, C_NULL, C_NULL, err)
    opencl_check(err[], "clCreateContext")
    queue = ccall(sym(:clCreateCommandQueue), Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}, UInt64, Ptr{Cint}), ctx, dev, 0, err)
    opencl_check(err[], "clCreateCommandQueue")
    OpenCLDevice(h, pf, dev, ctx, queue, sym(:clCreateProgramWithIL), sym(:clBuildProgram),
        sym(:clGetProgramBuildInfo), sym(:clCreateKernel), sym(:clGetKernelWorkGroupInfo), sym(:clReleaseKernel),
        sym(:clReleaseProgram), sym(:clCreateBuffer), sym(:clReleaseMemObject), sym(:clEnqueueWriteBuffer),
        sym(:clEnqueueReadBuffer), sym(:clSetKernelArg), sym(:clEnqueueNDRangeKernel), sym(:clFinish))
end

"""
    OpenCLKernel(dev::OpenCLDevice, nlp, T, spirv; workgroupsize = nothing)

The kernel for problems of the type of `nlp` with element type `T`, built from SPIR-V
produced by [`spirv_code`](@ref) for the same TinyNLP definition and `T`.
`workgroupsize = nothing` lets the OpenCL implementation choose.
"""
struct OpenCLKernel{NLP, T} <: Backend
    dev::OpenCLDevice
    program::Ptr{Cvoid}
    kernel::Ptr{Cvoid}
    workgroupsize::Int                 # 0: implementation's choice
end

function OpenCLKernel(dev::OpenCLDevice, nlp, ::Type{T}, spirv::AbstractVector{UInt8};
        workgroupsize::Union{Nothing, Integer} = nothing) where {T}
    il = Vector{UInt8}(spirv)
    err = Ref{Cint}(0)
    prog = GC.@preserve il ccall(dev.clCreateProgramWithIL, Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{Cint}),
        dev.ctx, il, length(il), err)
    opencl_check(err[], "clCreateProgramWithIL")
    dref = Ref(dev.device)
    code = ccall(dev.clBuildProgram, Cint, (Ptr{Cvoid}, Cuint, Ptr{Ptr{Cvoid}}, Cstring, Ptr{Cvoid}, Ptr{Cvoid}),
        prog, 1, dref, "", C_NULL, C_NULL)
    if code != 0
        n = Ref{Csize_t}(0)
        ccall(dev.clGetProgramBuildInfo, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Cuint, Csize_t, Ptr{Cvoid}, Ptr{Csize_t}),
            prog, dev.device, 0x1183, 0, C_NULL, n)
        log = zeros(UInt8, n[])
        ccall(dev.clGetProgramBuildInfo, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Cuint, Csize_t, Ptr{UInt8}, Ptr{Csize_t}),
            prog, dev.device, 0x1183, n[], log, C_NULL)
        throw(ErrorException(string("OpenCL error ", code, " building the SPIR-V: ", String(log))))
    end
    name = kernel_name(typeof(nlp), T)
    kern = ccall(dev.clCreateKernel, Ptr{Cvoid}, (Ptr{Cvoid}, Cstring, Ptr{Cint}), prog, name, err)
    err[] == 0 || throw(ErrorException(string("the SPIR-V has no kernel ", name,
        ": it was generated for another problem size, element type or parameter count")))
    OpenCLKernel{typeof(nlp), T}(dev, prog, kern, workgroupsize === nothing ? 0 : Int(workgroupsize))
end

# The same built kernel with another work-group size.
OpenCLKernel(k::OpenCLKernel{NLP, T}; workgroupsize::Union{Nothing, Integer} = nothing) where {NLP, T} =
    OpenCLKernel{NLP, T}(k.dev, k.program, k.kernel, workgroupsize === nothing ? 0 : Int(workgroupsize))

"""
    kernel_resources(k::OpenCLKernel) -> (; private_bytes, max_workgroupsize)
"""
function kernel_resources(k::OpenCLKernel)
    v = Ref{UInt64}(0)
    info(param) = (opencl_check(ccall(k.dev.clGetKernelWorkGroupInfo, Cint,
        (Ptr{Cvoid}, Ptr{Cvoid}, Cuint, Csize_t, Ptr{UInt64}, Ptr{Csize_t}), k.kernel, k.dev.device, param, 8, v, C_NULL),
        "clGetKernelWorkGroupInfo"); Int(v[]))
    (; private_bytes = info(0x11B4), max_workgroupsize = info(0x11B0))
end

unload!(k::OpenCLKernel) = begin
    opencl_check(ccall(k.dev.clReleaseKernel, Cint, (Ptr{Cvoid},), k.kernel), "clReleaseKernel")
    opencl_check(ccall(k.dev.clReleaseProgram, Cint, (Ptr{Cvoid},), k.program), "clReleaseProgram")
end

# Device buffers: cl_mem handles.
function device_alloc(k::OpenCLKernel, nbytes::Int)
    err = Ref{Cint}(0)
    m = ccall(k.dev.clCreateBuffer, Ptr{Cvoid}, (Ptr{Cvoid}, UInt64, Csize_t, Ptr{Cvoid}, Ptr{Cint}),
        k.dev.ctx, 1, max(nbytes, 1), C_NULL, err)       # CL_MEM_READ_WRITE
    opencl_check(err[], "clCreateBuffer")
    UInt64(UInt(m))
end
device_free(k::OpenCLKernel, m::UInt64) =
    opencl_check(ccall(k.dev.clReleaseMemObject, Cint, (Ptr{Cvoid},), Ptr{Cvoid}(UInt(m))), "clReleaseMemObject")
device_write!(k::OpenCLKernel, m::UInt64, A::Array) = GC.@preserve A opencl_check(ccall(k.dev.clEnqueueWriteBuffer, Cint,
    (Ptr{Cvoid}, Ptr{Cvoid}, Cuint, Csize_t, Csize_t, Ptr{Cvoid}, Cuint, Ptr{Cvoid}, Ptr{Cvoid}),
    k.dev.queue, Ptr{Cvoid}(UInt(m)), 1, 0, sizeof(A), A, 0, C_NULL, C_NULL), "clEnqueueWriteBuffer")
device_read!(A::Array, k::OpenCLKernel, m::UInt64) = GC.@preserve A opencl_check(ccall(k.dev.clEnqueueReadBuffer, Cint,
    (Ptr{Cvoid}, Ptr{Cvoid}, Cuint, Csize_t, Csize_t, Ptr{Cvoid}, Cuint, Ptr{Cvoid}, Ptr{Cvoid}),
    k.dev.queue, Ptr{Cvoid}(UInt(m)), 1, 0, sizeof(A), A, 0, C_NULL, C_NULL), "clEnqueueReadBuffer")

function device_launch!(k::OpenCLKernel{NLP, T}, bufs::NTuple{KERNEL_BUFFERS, UInt64}, params::KernelParams{NLP, T}) where {NLP, T}
    B = params.B
    B == 0 && return nothing
    for j in 1:KERNEL_BUFFERS
        m = Ref(Ptr{Cvoid}(UInt(bufs[j])))
        opencl_check(ccall(k.dev.clSetKernelArg, Cint, (Ptr{Cvoid}, Cuint, Csize_t, Ptr{Ptr{Cvoid}}),
            k.kernel, j - 1, sizeof(Ptr{Cvoid}), m), "clSetKernelArg")
    end
    kp = Ref(params)
    opencl_check(ccall(k.dev.clSetKernelArg, Cint, (Ptr{Cvoid}, Cuint, Csize_t, Ptr{KernelParams{NLP, T}}),
        k.kernel, KERNEL_BUFFERS, sizeof(KernelParams{NLP, T}), kp), "clSetKernelArg")
    wg = k.workgroupsize
    gsize = Ref(Csize_t(wg == 0 ? B : cld(B, wg) * wg))
    lsize = Ref(Csize_t(wg))
    GC.@preserve gsize lsize begin
        lptr = wg == 0 ? Ptr{Csize_t}(C_NULL) : Base.unsafe_convert(Ptr{Csize_t}, lsize)
        opencl_check(ccall(k.dev.clEnqueueNDRangeKernel, Cint,
            (Ptr{Cvoid}, Ptr{Cvoid}, Cuint, Ptr{Csize_t}, Ptr{Csize_t}, Ptr{Csize_t}, Cuint, Ptr{Cvoid}, Ptr{Cvoid}),
            k.dev.queue, k.kernel, 1, C_NULL, gsize, lptr, 0, C_NULL, C_NULL), "clEnqueueNDRangeKernel")
    end
    opencl_check(ccall(k.dev.clFinish, Cint, (Ptr{Cvoid},), k.dev.queue), "clFinish")
    return nothing
end

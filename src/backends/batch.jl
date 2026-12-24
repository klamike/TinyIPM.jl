# Batched solves. Inputs and outputs are B × k matrices (instance index fastest), so on a GPU
# the threads of a warp read and write consecutive addresses at every step of the loop over
# k (coalesced structure-of-arrays). One instance per thread on every backend.

"""
    Backend

Where [`solve_batch!`](@ref) runs: [`CPU`](@ref), or a loaded GPU kernel
([`CUDAKernel`](@ref), [`OpenCLKernel`](@ref)).
"""
abstract type Backend end

"""
    CPU(; threads = true)

The scalar solver in a loop over the instances on the host, split across `Threads.nthreads()`
threads when `threads` is true.
"""
struct CPU <: Backend
    threads::Bool
end
CPU(; threads::Bool = true) = CPU(threads)

# Row i of a B × K matrix as an SVector{K}.
@inline row(A, i, ::Val{K}) where {K} = SVector{K}(ntuple(k -> @inbounds(A[i, k]), Val(K)))

@inline function store_row!(A, i, v::SVector{K}) where {K}
    for k in 1:K
        @inbounds A[i, k] = v[k]
    end
    return nothing
end

"""
    BatchResult

Results of a batched solve, the fields of [`TinyResult`](@ref) row by row: `x`, `zl`, `zu`
(B × N), `y`, `c` (B × M), `obj`, `inf_pr`, `inf_du`, `compl`, `mu` (length B), `status`
(Int32 codes of [`Status`](@ref)) and `iter` (length B, Int32).
"""
struct BatchResult{V, VI, Mx, My}
    x::Mx
    y::My
    zl::Mx
    zu::Mx
    c::My
    obj::V
    inf_pr::V
    inf_du::V
    compl::V
    mu::V
    status::VI
    iter::VI
end

"""
    allocate_result(X0, M) -> BatchResult

Host arrays for the results of the B = size(X0, 1) instances with M constraints.
"""
allocate_result(X0::AbstractMatrix{T}, M) where {T} = begin
    B, N = size(X0)
    vec() = Vector{T}(undef, B)
    BatchResult(Matrix{T}(undef, B, N), Matrix{T}(undef, B, M), Matrix{T}(undef, B, N), Matrix{T}(undef, B, N),
        Matrix{T}(undef, B, M), vec(), vec(), vec(), vec(), vec(), Vector{Int32}(undef, B), Vector{Int32}(undef, B))
end

# Stores the result of instance i.
@inline function store_result!(R::BatchResult, i, r::TinyResult)
    store_row!(R.x, i, r.x); store_row!(R.y, i, r.y)
    store_row!(R.zl, i, r.zl); store_row!(R.zu, i, r.zu); store_row!(R.c, i, r.c)
    @inbounds begin
        R.obj[i] = r.obj; R.inf_pr[i] = r.inf_pr; R.inf_du[i] = r.inf_du; R.compl[i] = r.compl
        R.mu[i] = r.mu; R.status[i] = Int32(r.status); R.iter[i] = r.iter
    end
    return nothing
end

# Row i of optional starting multipliers: absent ones (`nothing`) are zero.
@inline row(::Nothing, i, ::Val{K}, ::Type{T}) where {K, T} = zero(SVector{K, T})
@inline row(A, i, k::Val, ::Type) = row(A, i, k)

# Solves instance i and stores its results: the body of every backend's loop or kernel.
@inline function solve_instance!(R::BatchResult, nlp::TinyNLP{N, M, NP}, X0, XL, XU, GL, GU, P,
        Y0, ZL0, ZU0, opt::Options{T}, i) where {N, M, NP, T}
    r = solve(nlp, row(X0, i, Val(N)), row(XL, i, Val(N)), row(XU, i, Val(N)),
        row(GL, i, Val(M)), row(GU, i, Val(M)), row(P, i, Val(NP)), opt;
        y0 = row(Y0, i, Val(M), T), zl0 = row(ZL0, i, Val(N), T), zu0 = row(ZU0, i, Val(N), T))
    store_result!(R, i, r)
    return nothing
end

check_batch(::Type{<:TinyNLP{N, M, NP}}, X0, XL, XU, GL, GU, P) where {N, M, NP} = begin
    B = size(X0, 1)
    size(X0) == size(XL) == size(XU) == (B, N) || throw(DimensionMismatch("X0, XL, XU must be B × N"))
    size(GL) == size(GU) == (B, M) || throw(DimensionMismatch("GL, GU must be B × M"))
    size(P) == (B, NP) || throw(DimensionMismatch("P must be B × NP"))
    return B
end
check_duals(::Type{<:TinyNLP{N, M}}, B, Y0, ZL0, ZU0) where {N, M} = begin
    Y0 === nothing || size(Y0) == (B, M) || throw(DimensionMismatch("Y0 must be B × M"))
    ZL0 === nothing || size(ZL0) == (B, N) || throw(DimensionMismatch("ZL0 must be B × N"))
    ZU0 === nothing || size(ZU0) == (B, N) || throw(DimensionMismatch("ZU0 must be B × N"))
    return nothing
end

"""
    solve_batch(nlp, X0, XL, XU, GL, GU, P; opt, backend = CPU(), Y0, ZL0, ZU0) -> BatchResult

Solves the B instances given by the rows of `X0, XL, XU` (B × N), `GL, GU` (B × M) and the
parameters `P` (B × NP; row i is passed to the callbacks as an `SVector{NP}`), where
`nlp::TinyNLP{N, M, NP}`. Inputs and results are host arrays; `backend` is [`CPU`](@ref) or
a loaded GPU kernel ([`CUDAKernel`](@ref), [`OpenCLKernel`](@ref)). With
`opt.dual_initialized` row i of the starting multipliers `Y0` (B × M), `ZL0, ZU0` (B × N)
is the warm start of instance i (as `y0, zl0, zu0` of [`solve`](@ref)); an omitted one is
zero.

All inputs and outputs have the instance index first: `X0, XL, XU, res.x, res.zl, res.zu`
are B × N, `GL, GU, res.y, res.c` are B × M, `P` is B × NP, and `res.obj`, `res.status`,
`res.iter`, `res.inf_pr`, `res.inf_du`, `res.compl`, `res.mu` have length B. Julia arrays are
column-major, so one coordinate of all instances is contiguous, and the threads of a GPU warp
read and write consecutive addresses.

On a GPU, `solve_batch` copies the inputs to the device, launches one thread per instance,
waits, and copies the results back; use a [`DeviceBatch`](@ref) to keep the buffers for
repeated solves of the same size. A launch ends when its slowest instance ends. A callback
that throws (say `sqrt` of a negative number) aborts the whole launch.
"""
function solve_batch(nlp::TinyNLP{N, M}, X0::AbstractMatrix{T}, XL, XU, GL, GU, P;
        opt::Options{T} = Options{T}(), backend::Backend = CPU(), Y0 = nothing, ZL0 = nothing,
        ZU0 = nothing) where {N, M, T}
    res = allocate_result(X0, M)
    solve_batch!(res, nlp, X0, XL, XU, GL, GU, P; opt, backend, Y0, ZL0, ZU0)
end

"""
    solve_batch!(res, nlp, X0, XL, XU, GL, GU, P; opt, backend = CPU(), Y0, ZL0, ZU0) -> res

[`solve_batch`](@ref) into preallocated results.
"""
function solve_batch!(res::BatchResult, nlp::TinyNLP, X0::AbstractMatrix{T}, XL, XU, GL, GU, P;
        opt::Options{T} = Options{T}(), backend::Backend = CPU(), Y0 = nothing, ZL0 = nothing,
        ZU0 = nothing) where {T}
    B = check_batch(typeof(nlp), X0, XL, XU, GL, GU, P)
    check_duals(typeof(nlp), B, Y0, ZL0, ZU0)
    run_batch!(backend, res, nlp, X0, XL, XU, GL, GU, P, Y0, ZL0, ZU0, opt)
    return res
end

function run_batch!(backend::CPU, res, nlp, X0, XL, XU, GL, GU, P, Y0, ZL0, ZU0, opt)
    B = size(X0, 1)
    if backend.threads && Threads.nthreads() > 1
        Threads.@threads for i in 1:B
            solve_instance!(res, nlp, X0, XL, XU, GL, GU, P, Y0, ZL0, ZU0, opt, i)
        end
    else
        for i in 1:B
            solve_instance!(res, nlp, X0, XL, XU, GL, GU, P, Y0, ZL0, ZU0, opt, i)
        end
    end
    return nothing
end

"""
    solve_loop!(res, nlp, X0, XL, XU, GL, GU, P; opt, Y0, ZL0, ZU0)

The same B solves as a plain single-threaded loop over the scalar solver: the reference for
the other backends.
"""
solve_loop!(res::BatchResult, nlp::TinyNLP, X0::AbstractMatrix{T}, XL, XU, GL, GU, P;
    opt::Options{T} = Options{T}(), Y0 = nothing, ZL0 = nothing, ZU0 = nothing) where {T} =
    solve_batch!(res, nlp, X0, XL, XU, GL, GU, P; opt, backend = CPU(false), Y0, ZL0, ZU0)

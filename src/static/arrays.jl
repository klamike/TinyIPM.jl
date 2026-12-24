# Minimal statically sized arrays: immutable NTuple-backed `SVector{N, T}` and
# `SMatrix{M, N, T, L}` (column-major, L = M N), and a mutable `MMatrix`/`MVector` used only
# inside the Bunch–Kaufman factorization. They provide exactly what the solver and typical
# callbacks need: construction, indexing, broadcasting, arithmetic, products, reductions,
# concatenation and functional updates. Everything is unrolled at compile time through
# `ntuple(f, Val(n))` or a loop over a constant range, so it is type-stable, allocation-free
# and compiles for GPUs. Products and reductions accumulate in the order StaticArrays.jl
# uses, so results agree bitwise with it.

"""
    SVector{N, T}(t::NTuple{N}) / SVector{N}(x...) / SVector(x...)

An immutable vector of `N` elements of type `T` stored in a tuple.
"""
struct SVector{N, T} <: AbstractVector{T}
    data::NTuple{N, T}
    SVector{N, T}(x::NTuple{N, T}) where {N, T} = new{N, T}(x)
    SVector{N, T}(x::NTuple{N, Any}) where {N, T} = new{N, T}(convert_tuple(T, x))
end

"""
    SMatrix{M, N, T, L}(t::NTuple{L}) / SMatrix{M, N}(x...)

An immutable `M × N` matrix stored column by column in a tuple of length `L = M N`.
"""
struct SMatrix{M, N, T, L} <: AbstractMatrix{T}
    data::NTuple{L, T}
    function SMatrix{M, N, T, L}(x::NTuple{L, Any}) where {M, N, T, L}
        M * N == L || throw(ArgumentError("SMatrix: L must equal M N"))
        new{M, N, T, L}(convert_tuple(T, x))
    end
end

@inline convert_tuple(::Type{T}, x::NTuple{N, T}) where {N, T} = x
@inline convert_tuple(::Type{T}, x::NTuple{N, Any}) where {N, T} = ntuple(i -> convert(T, x[i]), Val(N))
@inline tuple_eltype(x::Tuple) = promote_type(map(typeof, x)...)
@inline tuple_eltype(::NTuple{N, T}) where {N, T} = T
@inline tuple_eltype(::Tuple{}) = Union{}

# --- construction ---------------------------------------------------------------------

@inline SVector{N}(x::NTuple{N, Any}) where {N} = SVector{N, tuple_eltype(x)}(x)
@inline SVector{N}(x::Vararg{Number, N}) where {N} = SVector{N}(x)
@inline SVector(x::NTuple{N, Any}) where {N} = SVector{N}(x)
@inline SVector(x::Number...) = SVector{length(x)}(x)
@inline SVector{N, T}(x::Vararg{Number, N}) where {N, T} = SVector{N, T}(x)
# From any vector of length N: a StaticArrays vector, a Vector, a tuple-like collection.
@inline SVector{N, T}(v::AbstractVector) where {N, T} = SVector{N, T}(ntuple(i -> @inbounds(v[i]), Val(N)))
@inline SVector{N}(v::AbstractVector) where {N} = SVector{N, eltype(v)}(v)
@inline SVector{N, T}(v::SVector{N, T}) where {N, T} = v
@inline SVector(v::SVector) = v

@inline SMatrix{M, N, T}(x::NTuple{L, Any}) where {M, N, T, L} = SMatrix{M, N, T, L}(x)
@inline SMatrix{M, N}(x::NTuple{L, Any}) where {M, N, L} = SMatrix{M, N, tuple_eltype(x), L}(x)
@inline SMatrix{M, N}(x::Vararg{Number, L}) where {M, N, L} = SMatrix{M, N}(x)
@inline SMatrix{M, N, T}(x::Vararg{Number, L}) where {M, N, T, L} = SMatrix{M, N, T}(x)
# From any M × N matrix (column-major order).
@inline SMatrix{M, N, T, L}(A::AbstractMatrix) where {M, N, T, L} =
    SMatrix{M, N, T, L}(ntuple(k -> @inbounds(A[k - M * div(k - 1, M), div(k - 1, M) + 1]), Val(L)))
@inline SMatrix{M, N, T}(A::AbstractMatrix) where {M, N, T} = SMatrix{M, N, T, M * N}(A)
@inline SMatrix{M, N}(A::AbstractMatrix) where {M, N} = SMatrix{M, N, eltype(A)}(A)
@inline SMatrix{M, N, T, L}(A::SMatrix{M, N, T, L}) where {M, N, T, L} = A
@inline SMatrix(A::SMatrix) = A

# --- array interface ------------------------------------------------------------------

Base.size(::SVector{N}) where {N} = (N,)
Base.size(::SMatrix{M, N}) where {M, N} = (M, N)
Base.length(::SVector{N}) where {N} = N
Base.length(::SMatrix{M, N, T, L}) where {M, N, T, L} = L
Base.IndexStyle(::Type{<:SVector}) = IndexLinear()
Base.IndexStyle(::Type{<:SMatrix}) = IndexLinear()
Base.Tuple(v::Union{SVector, SMatrix}) = v.data

Base.@propagate_inbounds function Base.getindex(v::SVector, i::Int)
    @boundscheck checkbounds(v, i)
    @inbounds v.data[i]
end
Base.@propagate_inbounds function Base.getindex(A::SMatrix, i::Int)
    @boundscheck checkbounds(A, i)
    @inbounds A.data[i]
end
Base.@propagate_inbounds function Base.getindex(A::SMatrix{M}, i::Int, j::Int) where {M}
    @boundscheck checkbounds(A, i, j)
    @inbounds A.data[i + M * (j - 1)]
end

# Functional update: a copy with entry i replaced.
@inline Base.setindex(v::SVector{N, T}, x, i::Int) where {N, T} =
    SVector{N, T}(ntuple(j -> j == i ? convert(T, x) : @inbounds(v.data[j]), Val(N)))

Base.zero(::Type{SVector{N, T}}) where {N, T} = SVector{N, T}(ntuple(_ -> zero(T), Val(N)))
Base.zero(::Type{SMatrix{M, N, T}}) where {M, N, T} = SMatrix{M, N, T}(ntuple(_ -> zero(T), Val(M * N)))
Base.zero(::Type{SMatrix{M, N, T, L}}) where {M, N, T, L} = zero(SMatrix{M, N, T})
Base.zero(v::Union{SVector, SMatrix}) = zero(typeof(v))
Base.ones(::Type{SVector{N, T}}) where {N, T} = SVector{N, T}(ntuple(_ -> one(T), Val(N)))
Base.fill(x, ::Type{SVector{N, T}}) where {N, T} = SVector{N, T}(ntuple(_ -> convert(T, x), Val(N)))

# --- broadcasting ---------------------------------------------------------------------
# Static arrays of one shape and scalars broadcast to a static array of that shape; mixing
# with dynamically sized arrays falls back to Base (an Array result).

struct StaticStyle{N} <: Broadcast.AbstractArrayStyle{N} end
StaticStyle{M}(::Val{N}) where {M, N} = StaticStyle{N}()
Broadcast.BroadcastStyle(::Type{<:SVector}) = StaticStyle{1}()
Broadcast.BroadcastStyle(::Type{<:SMatrix}) = StaticStyle{2}()
Broadcast.BroadcastStyle(s::StaticStyle, ::Broadcast.DefaultArrayStyle{0}) = s
Broadcast.BroadcastStyle(::StaticStyle{M}, ::Broadcast.DefaultArrayStyle{N}) where {M, N} =
    Broadcast.DefaultArrayStyle{max(M, N)}()

# Static shape of a broadcast argument: VecShape{N}, MatShape{M, N} or NoShape (scalars).
struct NoShape end
struct VecShape{N} end
struct MatShape{M, N} end
@inline bshape(::SVector{N}) where {N} = VecShape{N}()
@inline bshape(::SMatrix{M, N}) where {M, N} = MatShape{M, N}()
@inline bshape(bc::Broadcast.Broadcasted) = bshape_args(bc.args)
@inline bshape(_) = NoShape()
@inline bshape_args(args::Tuple) = bshape_join(bshape(args[1]), bshape_args(Base.tail(args)))
@inline bshape_args(::Tuple{}) = NoShape()
@inline bshape_join(a::S, ::S) where {S} = a
@inline bshape_join(::NoShape, b) = b
@inline bshape_join(a, ::NoShape) = a
@inline bshape_join(::NoShape, ::NoShape) = NoShape()
bshape_join(_, _) = throw(DimensionMismatch("broadcast over static arrays of different shapes"))

# Element i of a broadcast argument.
@inline bget(bc::Broadcast.Broadcasted, i) = bc.f(bget_args(bc.args, i)...)
@inline bget_args(args::Tuple, i) = (bget(args[1], i), bget_args(Base.tail(args), i)...)
@inline bget_args(::Tuple{}, i) = ()
@inline bget(v::Union{SVector, SMatrix}, i) = @inbounds v.data[i]
@inline bget(r::Base.RefValue, i) = r[]
@inline bget(t::Tuple{Any}, i) = t[1]
@inline bget(x, i) = x

Broadcast.instantiate(bc::Broadcast.Broadcasted{<:StaticStyle}) = bc
@inline Base.copy(bc::Broadcast.Broadcasted{<:StaticStyle}) = bmaterialize(bshape(bc), bc)
@inline bmaterialize(::VecShape{N}, bc) where {N} = SVector{N}(ntuple(i -> bget(bc, i), Val(N)))
@inline bmaterialize(::MatShape{M, N}, bc) where {M, N} = SMatrix{M, N}(ntuple(i -> bget(bc, i), Val(M * N)))

# --- arithmetic -----------------------------------------------------------------------

const SArr = Union{SVector, SMatrix}

@inline Base.:+(a::SVector{N}, b::SVector{N}) where {N} = a .+ b
@inline Base.:-(a::SVector{N}, b::SVector{N}) where {N} = a .- b
@inline Base.:+(a::SMatrix{M, N}, b::SMatrix{M, N}) where {M, N} = a .+ b
@inline Base.:-(a::SMatrix{M, N}, b::SMatrix{M, N}) where {M, N} = a .- b
@inline Base.:-(a::SArr) = .-a
@inline Base.:*(s::Number, a::SArr) = s .* a
@inline Base.:*(a::SArr, s::Number) = a .* s
@inline Base.:/(a::SArr, s::Number) = a ./ s

# Map over equally shaped static arrays.
@inline Base.map(f, a::SVector{N}, b::SVector{N}...) where {N} = f.(a, b...)
@inline Base.map(f, a::SMatrix{M, N}, b::SMatrix{M, N}...) where {M, N} = f.(a, b...)

# --- reductions (left folds, as StaticArrays) ------------------------------------------

struct NoInit end

@inline function Base.mapreduce(f::F, op::O, a::SArr, b::SArr...; init = NoInit()) where {F, O}
    L = length(a)
    L == 0 && return init isa NoInit ? Base.mapreduce_empty(f, op, eltype(a)) : init
    acc = init isa NoInit ? Base.reduce_first(op, f(@inbounds(a.data[1]), map(x -> @inbounds(x.data[1]), b)...)) :
        op(init, f(@inbounds(a.data[1]), map(x -> @inbounds(x.data[1]), b)...))
    for i in 2:L
        acc = op(acc, f(@inbounds(a.data[i]), map(x -> @inbounds(x.data[i]), b)...))
    end
    return acc
end
@inline Base.reduce(op::O, a::SArr; init = NoInit()) where {O} = mapreduce(identity, op, a; init)
@inline Base.sum(a::SArr) = mapreduce(identity, +, a)
@inline Base.sum(f::F, a::SArr) where {F <: Function} = mapreduce(f, +, a)
@inline Base.maximum(a::SArr) = mapreduce(identity, max, a)
@inline Base.maximum(f::F, a::SArr) where {F <: Function} = mapreduce(f, max, a)
@inline Base.minimum(a::SArr) = mapreduce(identity, min, a)
@inline Base.minimum(f::F, a::SArr) where {F <: Function} = mapreduce(f, min, a)
@inline Base.all(a::SArr) = mapreduce(identity, &, a; init = true)
@inline Base.all(f::F, a::SArr) where {F <: Function} = mapreduce(x -> f(x)::Bool, &, a; init = true)
@inline Base.any(a::SArr) = mapreduce(identity, |, a; init = false)
@inline Base.any(f::F, a::SArr) where {F <: Function} = mapreduce(x -> f(x)::Bool, |, a; init = false)
@inline Base.count(a::SArr) = mapreduce(identity, +, a; init = 0)
@inline Base.count(f::F, a::SArr) where {F <: Function} = mapreduce(x -> f(x)::Bool, +, a; init = 0)

# --- products -------------------------------------------------------------------------
# Entry (i, j) of A B is A[i, 1] B[1, j] followed by fma(A[i, k], B[k, j], ·), k = 2..K.
# Not `muladd`: whether LLVM fuses a contractable multiply-add depends on how it vectorizes
# the surrounding code, so results would change with inlining and with the layout of the
# structs the operands come from.

@inline function matmul_entry(a::SMatrix{M, K}, b, i, j, ::Type{T}) where {M, K, T}
    K == 0 && return zero(T)
    @inbounds acc = a.data[i] * b.data[1 + K * (j - 1)]
    for k in 2:K
        @inbounds acc = fma(a.data[i + M * (k - 1)], b.data[k + K * (j - 1)], acc)
    end
    return acc
end

@inline function Base.:*(a::SMatrix{M, K, Ta}, b::SVector{K, Tb}) where {M, K, Ta, Tb}
    T = promote_type(Ta, Tb)
    SVector{M, T}(ntuple(i -> matmul_entry(a, b, i, 1, T), Val(M)))
end
@inline function Base.:*(a::SMatrix{M, K, Ta}, b::SMatrix{K, N, Tb}) where {M, K, N, Ta, Tb}
    T = promote_type(Ta, Tb)
    SMatrix{M, N, T}(ntuple(l -> matmul_entry(a, b, l - M * div(l - 1, M), div(l - 1, M) + 1, T), Val(M * N)))
end

# Transposes are materialized (real elements).
@inline Base.transpose(a::SMatrix{M, N, T}) where {M, N, T <: Real} =
    SMatrix{N, M, T}(ntuple(l -> @inbounds(a.data[div(l - 1, N) + 1 + M * (l - 1 - N * div(l - 1, N))]), Val(M * N)))
@inline Base.adjoint(a::SMatrix{M, N, T}) where {M, N, T <: Real} = transpose(a)

# Internal: a·b of static real vectors, summed in the order of StaticArrays.jl (`0 + 0`,
# then a `@simd` accumulation), so that results agree bitwise with it.
@inline function dot(a::SVector{N, Ta}, b::SVector{N, Tb}) where {N, Ta <: Real, Tb <: Real}
    ret = zero(Ta) * zero(Tb) + zero(Ta) * zero(Tb)
    @inbounds @simd for j in 1:N
        ret += a.data[j] * b.data[j]
    end
    return ret
end
# x' A y: A y, then a plain left-fold dot for small real problems (StaticArrays' _dot3).
@inline function dot(x::SVector{M, <:Real}, A::SMatrix{M, N, <:Real}, y::SVector{N, <:Real}) where {M, N}
    t = A * y
    (M == 0 || N == 0 || M * N > 256 || M >= 30) && return dot(x, t)
    s = @inbounds x.data[1] * t.data[1]
    for i in 2:M
        s += @inbounds x.data[i] * t.data[i]
    end
    return s
end

# --- concatenation and diagonal matrices ----------------------------------------------

@inline Base.vcat(a::SVector{N, T}, b::SVector{M, T}) where {N, M, T} =
    SVector{N + M, T}(ntuple(i -> i <= N ? @inbounds(a.data[i]) : @inbounds(b.data[i - N]), Val(N + M)))
@inline Base.vcat(a::SMatrix{M1, N, T}, b::SMatrix{M2, N, T}) where {M1, M2, N, T} =
    SMatrix{M1 + M2, N, T}(ntuple(Val((M1 + M2) * N)) do l
        i, j = l - (M1 + M2) * div(l - 1, M1 + M2), div(l - 1, M1 + M2) + 1
        i <= M1 ? @inbounds(a.data[i + M1 * (j - 1)]) : @inbounds(b.data[i - M1 + M2 * (j - 1)])
    end)
@inline Base.hcat(a::SMatrix{M, N1, T}, b::SMatrix{M, N2, T}) where {M, N1, N2, T} =
    SMatrix{M, N1 + N2, T}(ntuple(l -> l <= M * N1 ? @inbounds(a.data[l]) : @inbounds(b.data[l - M * N1]), Val(M * (N1 + N2))))

# Internal: the diagonal matrix with diagonal v.
@inline diagm(v::SVector{N, T}) where {N, T} =
    SMatrix{N, N, T}(ntuple(l -> l - N * div(l - 1, N) == div(l - 1, N) + 1 ? @inbounds(v.data[div(l - 1, N) + 1]) : zero(T), Val(N * N)))

# --- mutable scratch arrays for in-place factorizations -------------------------------
# Not exported. A non-escaping MMatrix lives on the stack (registers or local memory on a
# GPU), like StaticArrays' MArray, whose element access this mirrors.

mutable struct MMatrix{M, N, T, L} <: AbstractMatrix{T}
    data::NTuple{L, T}
    MMatrix{M, N, T, L}(x::NTuple{L, T}) where {M, N, T, L} = new{M, N, T, L}(x)
end
mutable struct MVector{N, T} <: AbstractVector{T}
    data::NTuple{N, T}
    MVector{N, T}(x::NTuple{N, T}) where {N, T} = new{N, T}(x)
    MVector{N, T}(::UndefInitializer) where {N, T} = new{N, T}()
end
MMatrix(A::SMatrix{M, N, T, L}) where {M, N, T, L} = MMatrix{M, N, T, L}(A.data)
const MArr = Union{MMatrix, MVector}
Base.size(::MMatrix{M, N}) where {M, N} = (M, N)
Base.size(::MVector{N}) where {N} = (N,)
Base.IndexStyle(::Type{<:MArr}) = IndexLinear()

Base.@propagate_inbounds function Base.getindex(v::MArr, i::Int)
    @boundscheck checkbounds(v, i)
    GC.@preserve v unsafe_load(Base.unsafe_convert(Ptr{eltype(v)}, pointer_from_objref(v)), i)
end
Base.@propagate_inbounds function Base.setindex!(v::MArr, x, i::Int)
    @boundscheck checkbounds(v, i)
    GC.@preserve v unsafe_store!(Base.unsafe_convert(Ptr{eltype(v)}, pointer_from_objref(v)), convert(eltype(v), x), i)
    return v
end
Base.@propagate_inbounds Base.getindex(A::MMatrix{M}, i::Int, j::Int) where {M} = A[i + M * (j - 1)]
Base.@propagate_inbounds Base.setindex!(A::MMatrix{M}, x, i::Int, j::Int) where {M} = (A[i + M * (j - 1)] = x)

SMatrix(A::MMatrix{M, N, T, L}) where {M, N, T, L} = SMatrix{M, N, T, L}(A.data)
SVector(v::MVector{N, T}) where {N, T} = SVector{N, T}(v.data)

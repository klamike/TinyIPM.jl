# One instance of a TinyNLP as an NLPModels.AbstractNLPModel (dense Jacobian and lower-triangular
# Hessian in coordinate form), so scalar MadNLP can solve exactly the same problem.
using NLPModels

struct TinyNLPModel{N, M, P, Q} <: AbstractNLPModel{Float64, Vector{Float64}}
    meta::NLPModelMeta{Float64, Vector{Float64}}
    counters::Counters
    nlp::P
    p::Q
end
TinyNLPModel(nlp::TinyNLP{N, M}, x0, xl, xu, gl, gu, p) where {N, M} = TinyNLPModel{N, M, typeof(nlp), typeof(p)}(
    NLPModelMeta(N; ncon = M, x0 = collect(x0), lvar = collect(xl), uvar = collect(xu),
        lcon = collect(gl), ucon = collect(gu), y0 = zeros(M), nnzj = N * M, nnzh = N * (N + 1) ÷ 2),
    Counters(), nlp, p)

sv(::TinyNLPModel{N}, x) where {N} = SVector{N}(x)
NLPModels.obj(m::TinyNLPModel, x::AbstractVector) = m.nlp.obj(sv(m, x), m.p)
NLPModels.grad!(m::TinyNLPModel, x::AbstractVector, g::AbstractVector) = (g .= m.nlp.grad(sv(m, x), m.p); g)
NLPModels.cons!(m::TinyNLPModel, x::AbstractVector, c::AbstractVector) = (c .= m.nlp.cons(sv(m, x), m.p); c)
function NLPModels.jac_structure!(m::TinyNLPModel{N, M}, I::AbstractVector, J::AbstractVector) where {N, M}
    k = 0
    for j in 1:N, i in 1:M
        k += 1; I[k] = i; J[k] = j
    end
    I, J
end
NLPModels.jac_coord!(m::TinyNLPModel, x::AbstractVector, v::AbstractVector) = (v .= vec(m.nlp.jac(sv(m, x), m.p)); v)
function NLPModels.hess_structure!(m::TinyNLPModel{N}, I::AbstractVector, J::AbstractVector) where {N}
    k = 0
    for j in 1:N, i in j:N
        k += 1; I[k] = i; J[k] = j
    end
    I, J
end
function NLPModels.hess_coord!(m::TinyNLPModel{N, M}, x::AbstractVector, y::AbstractVector, v::AbstractVector;
        obj_weight = 1.0) where {N, M}
    H = m.nlp.hess(sv(m, x), SVector{M}(y), obj_weight, m.p)
    k = 0
    for j in 1:N, i in j:N
        k += 1; v[k] = H[i, j]
    end
    v
end

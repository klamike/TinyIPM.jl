# HS71 with a deterministic batch, shared by the trimmable programs and by the code
# generation step (the kernel must be generated from this same definition).
using TinyIPM

const hs71 = TinyNLP{4, 2, 2}(
    (x, p) -> x[1] * x[4] * (x[1] + x[2] + x[3]) + x[3],
    (x, p) -> SVector(x[4] * (2x[1] + x[2] + x[3]), x[1] * x[4], x[1] * x[4] + 1, x[1] * (x[1] + x[2] + x[3])),
    (x, p) -> SVector(x[1] * x[2] * x[3] * x[4], x[1]^2 + x[2]^2 + x[3]^2 + x[4]^2),
    (x, p) -> SMatrix{2, 4}(x[2] * x[3] * x[4], 2x[1], x[1] * x[3] * x[4], 2x[2],
        x[1] * x[2] * x[4], 2x[3], x[1] * x[2] * x[3], 2x[4]),
    (x, y, σ, p) -> begin
        h11 = σ * 2x[4] + 2y[2]
        h21 = σ * x[4] + y[1] * x[3] * x[4]
        h31 = σ * x[4] + y[1] * x[2] * x[4]
        h41 = σ * (2x[1] + x[2] + x[3]) + y[1] * x[2] * x[3]
        h22 = 2y[2]
        h32 = y[1] * x[1] * x[4]
        h42 = σ * x[1] + y[1] * x[1] * x[3]
        h33 = 2y[2]
        h43 = σ * x[1] + y[1] * x[1] * x[2]
        h44 = 2y[2]
        SMatrix{4, 4}(h11, h21, h31, h41, h21, h22, h32, h42, h31, h32, h33, h43, h41, h42, h43, h44)
    end)

# B instances: product bound 25 + a_i and squared radius 40 + r_i, a_i, r_i ∈ [0, 1).
function hs71_batch(B::Int)
    X0 = Matrix{Float64}(undef, B, 4); XL = fill(1.0, B, 4); XU = fill(5.0, B, 4)
    GL = Matrix{Float64}(undef, B, 2); GU = Matrix{Float64}(undef, B, 2); P = Matrix{Float64}(undef, B, 2)
    for i in 1:B
        a, r = 25 + mod(0.618034 * i, 1.0), 40 + mod(0.414214 * i, 1.0)
        X0[i, 1], X0[i, 2], X0[i, 3], X0[i, 4] = 1.0, 5.0, 5.0, 1.0
        P[i, 1], P[i, 2] = a, r
        GL[i, 1], GL[i, 2] = a, r
        GU[i, 1], GU[i, 2] = Inf, r
    end
    (; X0, XL, XU, GL, GU, P)
end

# A digest of the results: status counts, total iterations and an xor of the bits of x.
function digest(r::BatchResult)
    nsucc = count(==(Int32(1)), r.status)
    h = UInt64(0)
    for v in r.x
        h = xor(h * UInt64(31), reinterpret(UInt64, v))
    end
    (nsucc, sum(Int, r.iter), h)
end

function print_digest(io::IO, r::BatchResult)
    nsucc, iters, h = digest(r)
    println(io, "solved ", nsucc, "/", length(r.status), " iterations ", iters, " xbits ", string(h; base = 16))
end

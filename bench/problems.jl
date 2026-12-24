# The benchmark problems by name: "HS15", "HS71", "HS6" (test/problems.jl) and "QP<n>", the
# random convex QP with n variables and n ÷ 2 constraints ("QP6" is the QP of the tests).
include(joinpath(@__DIR__, "..", "test", "problems.jl"))

# (nlp, data) in element type T; data(rng, B) gives the batch inputs in Float64.
function problem(name, ::Type{T} = Float64) where {T}
    name == "HS15" && return (hs15, hs15_data)
    name == "HS71" && return (hs71, hs71_data)
    name == "HS6" && return (hs6, hs6_data)
    startswith(name, "QP") || error("unknown problem $name")
    n = parse(Int, name[3:end])
    return random_qp(n, n ÷ 2; T)
end

# The tolerance of a benchmark run: the default 1e-8 in Float64, 1e-4 in Float32 (tighter
# than the Float32 default of 1e-3).
bench_options(::Type{Float64}) = Options{Float64}()
bench_options(::Type{Float32}) = Options{Float32}(tol = 1.0f-4)

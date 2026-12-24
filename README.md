# TinyIPM

A zero-dependency (besides Julia's `Base`) interior-point solver for tiny nonlinear programs. It
solves

    min f(x; p)   s.t.   gl ≤ c(x; p) ≤ gu,   xl ≤ x ≤ xu

with up to about 30 variables, one instance at a time or in large batches, on the CPU or on
a GPU.

```julia
using TinyIPM

# the point of the unit disk closest to p:  min ½|x - p|²  s.t.  x₁² + x₂² ≤ 1
disk = TinyNLP{2, 1, 2}(                                                    # variables, constraints, parameters
    (x, p) -> ((x[1] - p[1])^2 + (x[2] - p[2])^2) / 2,                      # f
    (x, p) -> SVector(x[1] - p[1], x[2] - p[2]),                            # ∇f
    (x, p) -> SVector(x[1]^2 + x[2]^2),                                     # c
    (x, p) -> SMatrix{1, 2}(2x[1], 2x[2]),                                  # Jacobian of c
    (x, y, σ, p) -> SMatrix{2, 2}(σ + 2y[1], zero(σ), zero(σ), σ + 2y[1]))  # ∇²(σ f + yᵀ c)

# x0, xl, xu, gl, gu, p
r = solve(disk, SVector(0.0, 0.0), SVector(-Inf, -Inf), SVector(Inf, Inf), SVector(-Inf), SVector(1.0), SVector(3.0, 4.0))
r.status, r.x        # SOLVE_SUCCEEDED, ≈ [0.6, 0.8]

# 10,000 instances: the same arguments as matrices with one row per instance
B = 10_000
res = solve_batch(disk, zeros(B, 2), fill(-Inf, B, 2), fill(Inf, B, 2), fill(-Inf, B, 1), ones(B, 1), 4 * rand(B, 2))
```

The docstrings of `TinyNLP`, `Options` and `solve_batch` have the details, those of
`ptx_code` and `CUDAKernel` show how to run a batch on a GPU. CUDA was tested on an H100,
OpenCL only on a CPU.

To install, clone the repository and run `Pkg.develop(path = "path/to/clone")` with Julia
1.12 or later.

The algorithm is a port of [MadNLP.jl](https://github.com/MadNLP/MadNLP.jl) with a dense KKT
system. MIT license, see `LICENSE`.

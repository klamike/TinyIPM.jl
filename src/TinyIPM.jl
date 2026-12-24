"""
    TinyIPM

A batched primal-dual interior-point method for tiny dense nonlinear programs: the scalar
solver runs one instance per GPU thread (or per loop iteration on the CPU), so iteration
counts, inertia corrections and backtracking differ freely between instances. It is a port
of the interior-point method of MadNLP.jl. See [`TinyNLP`](@ref), [`solve`](@ref) and
[`solve_batch`](@ref).

The package has no dependencies (just Julia's `Base`). GPU kernels are generated ahead of time by the
TinyIPMCodegenExt extension (GPUCompiler and LLVM) and loaded at run time through the CUDA
driver or an OpenCL library opened with `dlopen`.
"""
module TinyIPM

using Base.Libc: Libdl                  # the standard library Libdl only re-exports this module

include("static/arrays.jl")              # SVector / SMatrix (and private MMatrix / MVector)
include("with.jl")                       # functional update of immutable structs
include("ipm/options.jl")                # Options, Status and the other constants
include("linalg/interface.jl")           # Inertia, Factored: what a factorization reports
include("linalg/bunch_kaufman.jl")       # dense symmetric indefinite LDLᵀ with inertia
include("nlp/tinynlp.jl")                # problem type and callback boundary
include("nlp/scaled.jl")                 # Bounds, Scaled: the problem as the solver sees it
include("ipm/rules.jl")                  # step rules: fraction to boundary, filter, ...
include("kkt/data.jl")                   # KKTVec, KKTData and the product with the unreduced matrix
include("kkt/slack_eliminated.jl")       # Reduction, SlackEliminated: assemble, factorize, solve
include("kkt/correction.jl")             # refinement, regularization schedule, inertia correction
include("ipm/measures.jl")               # barrier function, infeasibility, optimality error
include("ipm/state.jl")                  # Problem, Iterate, Counters, Watchdog, Trial, State
include("ipm/regular.jl")                # regular phase: filter line search, watchdog
include("ipm/restoration.jl")            # soft and robust restoration
include("ipm/fallback.jl")               # feasibility fallback
include("ipm/driver.jl")                 # initialize, run_phases, resume, solve
include("backends/batch.jl")             # Backend, BatchResult, CPU, solve_batch
include("backends/kernel.jl")            # device-side kernel entry points
include("backends/cuda.jl")              # CUDA driver API (dlopen libcuda)
include("backends/opencl.jl")            # OpenCL API (dlopen an OpenCL library)
include("backends/device_batch.jl")      # DeviceBatch and run_batch! for GPU kernels

export SVector, SMatrix
export TinyNLP, Options, TinyResult, BatchResult, allocate_result, solve, solve_batch, solve_batch!
export CPU, CUDADevice, CUDAKernel, OpenCLDevice, OpenCLKernel, kernel_resources, ptx_code, spirv_code
export DeviceBatch, upload!, launch!, download!, free!
export DualInitialization, DUAL_LEAST_SQUARES, DUAL_ZERO
export Status, SOLVE_SUCCEEDED, SOLVED_TO_ACCEPTABLE_LEVEL, SEARCH_DIRECTION_BECOMES_TOO_SMALL,
    DIVERGING_ITERATES, INFEASIBLE_PROBLEM_DETECTED, MAXIMUM_ITERATIONS_EXCEEDED, RESTORATION_FAILED,
    NOT_ENOUGH_DEGREES_OF_FREEDOM, INVALID_NUMBER_OBJECTIVE, INVALID_NUMBER_GRADIENT,
    INVALID_NUMBER_CONSTRAINTS, INVALID_NUMBER_JACOBIAN, INVALID_NUMBER_HESSIAN_LAGRANGIAN

end

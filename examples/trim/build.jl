# Builds one of the programs of this directory into an executable with JuliaC: `--trim=safe`,
# for the CPU of this machine, with the image heap compressed and the local symbols stripped.
#
#   julia --project=examples/trim/env examples/trim/build.jl [--debug] [--notrim] <program.jl> <exe> <project>
#
# <project> is an environment that has TinyIPM, for example the root of this repository. The
# program is compiled by the Julia that runs this script. `--debug` keeps the symbols, so
# that native backtraces show function names; `--notrim` builds without trimming (and keeps
# the symbols).
import Pkg
Pkg.instantiate(; io = devnull)          # this script's environment, examples/trim/env
using JuliaC

function build(src::String, exe::String, project::String; trim::Bool = true, debug::Bool = !trim)
    img = JuliaC.ImageRecipe(; output_type = "--output-exe", file = src, project, cpu_target = "native",
        trim_mode = trim ? "safe" : nothing,
        julia_args = trim ? ["--experimental", "--compress-sysimage=yes"] : String[])
    JuliaC.compile_products(img)
    JuliaC.link_products(JuliaC.LinkRecipe(; image_recipe = img, outname = exe))
    debug || run(`strip -x $exe`)
    return exe
end

flags = filter(startswith("--"), ARGS)
pos = filter(!startswith("--"), ARGS)
length(pos) == 3 && isempty(setdiff(flags, ("--debug", "--notrim"))) ||
    error("usage: build.jl [--debug] [--notrim] <program.jl> <exe> <project>")
trim = !("--notrim" in flags)
build(abspath(pos[1]), abspath(pos[2]), abspath(pos[3]); trim, debug = !trim || "--debug" in flags)

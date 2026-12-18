# Runs several test files in ONE Julia process:
#
#     julia --project=test test/run.jl rk_law_overlay rk_law_checkpoints test/changelog.jl
#
# Each file still runs in a fresh module of its own, as if started alone, but the
# packages the files share (BayesianRegressionModels, ReactiveKernels, Enzyme, …)
# load and compile once for the whole set instead of once per file. Running every
# file as its own `julia --project=test test/<file>.jl` pays that again per file.
#
# - Names may omit `test/` and `.jl`. Files run in the order given.
# - A file's failure is reported and the run goes on to the next file; the
#   process exits 1 if any file failed, after a summary line per file.
# - The files see an empty `ARGS`. `BRM_TEST_FILTER` (`testset_filter.jl`) still
#   applies, to every file.
# - Run a file alone instead when it tests a weak dependency being absent (for
#   example StanBlocks not loaded) after another file loads it, or when it
#   measures its own process (load time, memory).
const _RUN_FILES = map(copy(ARGS)) do arg
    name = endswith(arg, ".jl") ? arg : string(arg, ".jl")
    isfile(name) ? abspath(name) : joinpath(@__DIR__, basename(name))
end
isempty(_RUN_FILES) && error("test/run.jl: name the test files to run")
for file in _RUN_FILES
    isfile(file) || error("test/run.jl: no test file $file")
end
empty!(ARGS)

# A fresh module per file, with the `include` and `eval` a `module` block defines.
# `Main` binds it by name, as a `module` block would: `Serialization` writes a type
# the file defines as `Main.TestFileN.T` and reads it back through that name.
function _run_module(name)
    mod = Module(name)
    setglobal!(mod, :include, path -> Base.include(mod, path))
    setglobal!(mod, :eval, x -> Core.eval(mod, x))
    Core.eval(Main, Expr(:const, Expr(:(=), name, mod)))
    mod
end

const _RUN_RESULTS = Tuple{String,Float64,Any}[]
for (i, file) in enumerate(_RUN_FILES)
    println("\n==> ", relpath(file, dirname(@__DIR__)))
    started = time()
    failure = try
        Base.include(_run_module(Symbol(:TestFile, i)), file)
        nothing
    catch err
        showerror(stdout, err)
        println()
        err
    end
    push!(_RUN_RESULTS, (basename(file), time() - started, failure))
end

println("\ntest/run.jl summary")
for (name, seconds, failure) in _RUN_RESULTS
    println(rpad(name, 48), lpad(string(round(Int, seconds), " s"), 8), "  ",
        failure === nothing ? "PASS" : "FAIL")
end
any(r -> r[3] !== nothing, _RUN_RESULTS) && exit(1)

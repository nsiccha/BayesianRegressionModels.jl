# Runs several test files in ONE Julia process:
#
#     julia --project=test test/run.jl rk_law_overlay rk_law_checkpoints test/changelog.jl
#     julia --project=test test/run.jl "rk_fitted_state:a design binds,smooth" rk_cdar
#
# Each file still runs in a fresh module of its own, as if started alone, but the
# packages the files share (BayesianRegressionModels, ReactiveKernels, Enzyme, …)
# load and compile once for the whole set instead of once per file. Running every
# file as its own `julia --project=test test/<file>.jl` pays that again per file.
#
# - Names may omit `test/` and `.jl`. Files run in the order given.
# - `file:filter,filter` runs only that file's matching `@stestset` blocks: the file
#   sees the filters as its `ARGS`, as if started alone with them
#   (`testset_filter.jl`). It fails if none matches. Filters for a file without a
#   `@stestset` are an error before any file runs, since that file would run whole.
#   A file named without filters sees an empty `ARGS`.
# - `BRM_TEST_FILTER` still applies to every file with `@stestset` blocks; another
#   runs whole. A file without a match is skipped, and the process fails if no file
#   passed.
# - A file's failure is reported and the run goes on to the next file; the
#   process exits 1 if any file failed, after a summary line per file. Within a file
#   the `@stestset` blocks after a failed one still run, until three have failed.
# - One `TEST_FILE` line per file and state goes out as it happens, so a run that is
#   stopped still shows which files had ended (`_report` below).
# - Run a file alone instead when it tests a weak dependency being absent (for
#   example StanBlocks not loaded) after another file loads it, or when it
#   measures its own process (load time, memory).
const _RUN_FILES = map(copy(ARGS)) do arg
    # The first colon without a slash after it ends the name, so `C:\…` stays whole.
    # `isfile` cannot decide this: it throws when the filters are longer than a file
    # name may be.
    name, filters = (split(arg, r":(?![\\/])"; limit=2)..., "")
    name = endswith(name, ".jl") ? name : string(name, ".jl")
    path = isfile(name) ? abspath(name) : joinpath(@__DIR__, basename(name))
    (; path, filters=String[f for f in strip.(split(filters, ',')) if !isempty(f)])
end
isempty(_RUN_FILES) && error("test/run.jl: name the test files to run")
for file in _RUN_FILES
    isfile(file.path) || error("test/run.jl: no test file $(file.path)")
end
# Check just the requested files here. A new, unrelated file in a developer's
# checkout must not stop a run. External paths (including runner fixtures)
# have no entry in this directory's manifest.
if !isdefined(@__MODULE__, :TestGroups)
    include("groups.jl")
end
TestGroups.check_listed(TestGroups.manifest(),
    (basename(f.path) for f in _RUN_FILES if samefile(dirname(f.path), @__DIR__)))

# Filters choose `@stestset` blocks (`testset_filter.jl`). A file without one would
# run whole and read as if only the named sets had run.
for file in _RUN_FILES
    isempty(file.filters) || occursin(r"^\s*@stestset\b"m, read(file.path, String)) ||
        error("test/run.jl: $(basename(file.path)) has no `@stestset`, so it cannot run only ",
            join(repr.(file.filters), ", "), "; name it without filters")
end
empty!(ARGS)

_shown_path(path) = replace(relpath(path, dirname(@__DIR__)), '\\' => '/')

# The timing reader needs the scope and timed result in one write. Start on a
# fresh line even if the last test printed only part of one.
function _report(state, path, seconds=nothing; scope=nothing)
    name = _shown_path(path)
    write(stdout, string("\n",
        scope === nothing ? "" : "TEST_FILE scope $name $scope\n",
        "TEST_FILE ", state, " ", name,
        seconds === nothing ? "" : string(" ", round(seconds; digits=1), " s"), "\n"))
    flush(stdout)
end
foreach(file -> _report("queued", file.path), _RUN_FILES)

# The packages a file (and the helpers it includes) imports before its first macro
# call or conditional, that is before its first test. A file that checks that a
# weak dependency is absent imports it after that check, so it is not named here.
_imported_package(ex) = Meta.isexpr(ex, (:(:), :as)) ? _imported_package(ex.args[1]) :
    ex.args[1] === :. ? nothing : ex.args[1]
_included_path(ex, dir) = begin
    arg = length(ex.args) == 2 ? ex.args[2] : nothing
    arg isa String && return joinpath(dir, arg)
    Meta.isexpr(arg, :call) && arg.args[1] === :joinpath && Meta.isexpr(arg.args[2], :macrocall) &&
        arg.args[2].args[1] === Symbol("@__DIR__") && all(a -> a isa String, arg.args[3:end]) ?
        joinpath(dir, arg.args[3:end]...) : nothing
end
function _leading_packages!(found, path)
    for ex in Meta.parseall(read(path, String); filename=path).args
        ex isa LineNumberNode && continue
        if Meta.isexpr(ex, (:using, :import))
            union!(found, filter(!isnothing, map(_imported_package, ex.args)))
        elseif Meta.isexpr(ex, :call) && ex.args[1] === :include
            included = _included_path(ex, dirname(path))
            included !== nothing && isfile(included) &&
                _leading_packages!(found, included) || return false
        elseif Meta.isexpr(ex, (:macrocall, :if, :for, :while, :try, :let, :error, :incomplete))
            return false
        end
    end
    true
end
_leading_packages(path) = (found = Symbol[]; _leading_packages!(found, path); found)

# Load what every chosen file loads anyway, so that building it is not charged to
# the first file. A package that fails to load here fails again in the files.
module _RunShared end
for package in intersect(map(file -> _leading_packages(file.path), _RUN_FILES)...)
    try
        Core.eval(_RunShared, :(import $package))
    catch err
        println("test/run.jl: loading $package failed: ", sprint(showerror, err))
    end
end

# A module block defines include and eval even on Julia versions that reject
# setglobal! for undeclared names. Serialization resolves the file's types
# through the binding in Main (for example, Main.TestFile1.T).
_run_module(name) = Core.eval(Main, :(module $name end))

# Whether the file reads test filters, has some, and ran no matching set.
_unmatched(mod) = isdefined(mod, :_stestset_count) &&
    !isempty(getfield(mod, :_STESTSET_FILTERS)) && getfield(mod, :_stestset_count)[] == 0

# The file's own helper combines ARGS and BRM_TEST_FILTER. A file that ran
# without the helper ignored the environment filter. If loading failed first,
# we cannot tell whether the file would have applied a requested filter.
function _timing_scope(mod, state, requested)
    state == "skipped" && return nothing
    if isdefined(mod, :_STESTSET_FILTERS)
        return isempty(getfield(mod, :_STESTSET_FILTERS)) ? "full" : "partial"
    end
    state == "failed" && requested && return nothing
    "full"
end

# The file's failed sets, after which its other sets still ran.
_failed_sets(mod) = isdefined(mod, :_stestset_failed) ? getfield(mod, :_stestset_failed) : String[]

const _RUN_RESULTS = Tuple{String,Float64,String}[]
for (i, file) in enumerate(_RUN_FILES)
    _report("start", file.path)
    mod = _run_module(Symbol(:TestFile, i))
    append!(empty!(ARGS), file.filters)
    requested = !isempty(file.filters) || occursin(r"[^,\s]", get(ENV, "BRM_TEST_FILTER", ""))
    started = time()
    state = try
        Base.include(mod, file.path)
        failed = Base.invokelatest(_failed_sets, mod)
        if !isempty(failed)
            println("failed sets: ", join(repr.(failed), ", "))
            "failed"
        elseif !Base.invokelatest(_unmatched, mod)
            "passed"
        elseif isempty(file.filters)
            println("no set matches BRM_TEST_FILTER")
            "skipped"
        else
            println("no set matches ", join(repr.(file.filters), ", "))
            "failed"
        end
    catch err
        showerror(stdout, err)
        println()
        "failed"
    end
    seconds = time() - started
    empty!(ARGS)
    scope = Base.invokelatest(_timing_scope, mod, state, requested)
    _report(state, file.path, state == "skipped" ? nothing : seconds; scope)
    push!(_RUN_RESULTS, (basename(file.path), seconds, state))
end

println("\ntest/run.jl summary")
for (name, seconds, state) in _RUN_RESULTS
    println(rpad(name, 48), lpad(string(round(Int, seconds), " s"), 8), "  ",
        state == "passed" ? "PASS" : state == "failed" ? "FAIL" : "SKIP")
end
let states = last.(_RUN_RESULTS)
    ("failed" in states || !("passed" in states)) && exit(1)
end

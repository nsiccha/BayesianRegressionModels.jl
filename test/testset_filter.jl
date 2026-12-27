# test/testset_filter.jl — substring subset contract for heavy standalone test files.
#
# Included by heavy `test/*.jl` scripts so that a run can choose some of their
# sets. Usage in the including file, after `using Test`:
#
#     include(joinpath(@__DIR__, "testset_filter.jl"))
#
# and spell the blocks a run may choose `@stestset "name" begin ... end` instead of
# `@testset`. With no filter active `@stestset` is exactly `@testset` (plus a
# run counter); with a filter active only matching blocks run:
#
#     julia --project=test test/rk_emitter.jl "group-C" "fail closed: group-C"
#     BRM_TEST_FILTER="group-C,fail closed" julia --project=test test/rk_emitter.jl
#
# Contract:
# - Filters are ARGS entries plus comma-separated `BRM_TEST_FILTER` entries
#   (union; surrounding whitespace stripped; empties dropped).
# - A block runs when any filter is a substring of its name (`occursin`).
# - Empty filter set runs everything (default; CI/full runs unchanged).
# - A non-empty filter that matches NOTHING exits 1 at `atexit` time: a run
#   that silently runs zero tests would read as a green verification. Under
#   `test/run.jl`, which gives each file its own filters, that file is reported
#   instead, so the other files keep their results.
# - A file run alone ends at its first failed set, as with `@testset`. Under
#   `test/run.jl` the later sets still run and report, until three have failed; the
#   file counts as failed. `JULIA_TEST_FAILFAST=true` stops at the first failed
#   check in either case, for a run that only has to show that a set fails.
#
# Notes:
# - The name expression is evaluated twice (once for the match, once by `@testset`),
#   so it is a string literal, or one that holds a loop's label: `"blocks: $label"`.
# - Of nested `@stestset`s a filter has to match the outer name too. For cases that
#   can be chosen one by one, make each a top-level set and build its model inside.
# - Include this helper once per module. Under test/run.jl every module in
#   the same file reports its matches and failures to the same counters.

function _stestset_env_filters()
    raw = get(ENV, "BRM_TEST_FILTER", "")
    isempty(strip(raw)) && return String[]
    return [s for s in (strip(p) for p in split(raw, ",")) if !isempty(s)]
end

const _STESTSET_FILTERS = vcat(String.(ARGS), _stestset_env_filters())

const _stestset_report = isdefined(Main, :_RUN_FILES) ?
    Main._register_testsets(_STESTSET_FILTERS) : (; count=Ref(0), failed=String[])

# Called where a set's exception was caught.
function _stestset_failure(name, err)
    push!(_stestset_report.failed, name)
    isdefined(Main, :_RUN_FILES) && err isa Test.TestSetException && !Test.FAIL_FAST[] &&
        length(_stestset_report.failed) < 3 || rethrow()
    nothing
end

_stestset_selected(name::AbstractString) =
    isempty(_STESTSET_FILTERS) || any(f -> occursin(f, name), _STESTSET_FILTERS)

macro stestset(name, rest...)
    esc(quote
        if _stestset_selected($name)
            _stestset_report.count[] += 1
            try
                @testset $name $(rest...)
            catch err
                _stestset_failure($name, err)
            end
        end
    end)
end

if !isempty(_STESTSET_FILTERS)
    println(
        "test filter active (",
        join(("$(repr(f))" for f in _STESTSET_FILTERS), ", "),
        "): only matching @stestset blocks run; ",
        "a filter matching nothing exits 1.",
    )
    isdefined(Main, :_RUN_FILES) || atexit() do
        if _stestset_report.count[] == 0
            @error "test filter matched zero testsets — check the filter spelling" filters =
                _STESTSET_FILTERS
            exit(1)
        end
    end
end

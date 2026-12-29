# The pinned RK checkout owns the C descriptor bridge and the two model fixtures.
using Test, ReactiveKernels, ReactiveKernelsCpp
include("testset_filter.jl")

function run_rk_cpp_fixture(name, output_env; clang="clang++-21", opt="opt-21")
    # The benchmarks live at the repository root, above packages/ReactiveKernels.
    root = dirname(dirname(pkgdir(ReactiveKernels)))
    fixture = joinpath(root, "benchmark", name, "check.jl")
    @test isfile(fixture)
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    if isempty(plugin)
        @test_skip "set RK_CPP_ENZYME_PLUGIN to run the compiled C++ checks"
        return
    end
    @test isfile(plugin)
    @test Sys.which(clang) !== nothing
    @test Sys.which(opt) !== nothing

    # Each fixture reads its output directory from ARGS. Preserve any test filters.
    output = get(ENV, output_env, "")
    isempty(output) && (output = mktempdir())
    saved_args = copy(ARGS)
    try
        empty!(ARGS)
        push!(ARGS, abspath(output))
        include(fixture)
    finally
        empty!(ARGS)
        append!(ARGS, saved_args)
    end
end

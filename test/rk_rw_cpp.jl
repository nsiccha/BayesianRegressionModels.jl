# Run RK's committed BRM random-walk C++ acceptance against this BRM checkout.
# The fixture keeps the reported `rw(week)` declarations: a dense response with
# a Normal scale prior, and a range response with a restricted Normal prior.
# Keeping its test-only C descriptor bridge with the compiler avoids a second
# implementation here; setup_env.jl pins the fixture together with that compiler.
using Test, ReactiveKernels
include("testset_filter.jl")

@stestset "RKBRMI rw(week) compiled values, gradients and runtime inputs" begin
    fixture = joinpath(pkgdir(ReactiveKernels), "benchmark", "cpp_rw", "check.jl")
    @test isfile(fixture)
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    if isempty(plugin)
        @test_skip "set RK_CPP_ENZYME_PLUGIN to run the compiled random-walk acceptance"
    else
        @test isfile(plugin)
        @test Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21")) !== nothing
        @test Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21")) !== nothing
        # The fixture consumes ARGS as its output directory. Restore the caller's
        # arguments so this file also works in the multi-file test runner.
        saved_args = copy(ARGS)
        output = get(ENV, "BRM_CPP_RW_OUTPUT", "")
        isempty(output) && (output = mktempdir())
        try
            empty!(ARGS)
            push!(ARGS, abspath(output))
            include(fixture)
        finally
            empty!(ARGS)
            append!(ARGS, saved_args)
        end
    end
end

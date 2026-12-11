# Run RK's committed BRM consumer acceptance against this BRM checkout.
# Keeping the metadata-driven C ABI bridge with the compiler avoids a second
# implementation here; setup_env.jl pins the fixture together with that compiler.
using Test, ReactiveKernels
include("testset_filter.jl")

@stestset "RKBRMI HSGP compiled values, gradients and runtime inputs" begin
    fixture = joinpath(pkgdir(ReactiveKernels), "benchmark", "cpp_hsgp", "check.jl")
    @test isfile(fixture)
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    if isempty(plugin)
        @test_skip "set RK_CPP_ENZYME_PLUGIN to run the compiled HSGP acceptance"
    else
        @test isfile(plugin)
        @test Sys.which("clang++-21") !== nothing
        @test Sys.which("opt-21") !== nothing
        # The fixture consumes ARGS as its output directory. Restore the caller's
        # arguments so this file also works in the multi-file test runner.
        saved_args = copy(ARGS)
        output = get(ENV, "BRM_CPP_HSGP_OUTPUT", "")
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

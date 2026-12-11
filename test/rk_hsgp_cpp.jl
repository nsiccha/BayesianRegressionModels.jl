include("rk_cpp_fixture.jl")

@stestset "RKBRMI HSGP compiled values, gradients and runtime inputs" begin
    run_rk_cpp_fixture("cpp_hsgp", "BRM_CPP_HSGP_OUTPUT")
end

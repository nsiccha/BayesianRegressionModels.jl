include("rk_cpp_fixture.jl")

@stestset "RKBRMI rw(week) compiled values, gradients and runtime inputs" begin
    run_rk_cpp_fixture("cpp_rw", "BRM_CPP_RW_OUTPUT";
        clang=get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"),
        opt=get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
end

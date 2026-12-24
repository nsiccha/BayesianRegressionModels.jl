# test/rk_llvm_invalidation.jl — loading LLVM.jl keeps cached code valid.
#
# RUN: julia --project=test test/rk_llvm_invalidation.jl
#
# LLVM.jl adds a method to `convert(::Type{Ptr{T}}, x)`. Copying part of a
# vector with an abstract element type, such as `Vector{Tuple{Int,Tuple}}`,
# compiles against that call. One such copy anywhere below
# `_rk_lower_completions`, the largest function an `RKBRMI` compiles, makes an
# image lose the compiled function as soon as LLVM.jl loads.
# A fresh process compiles the function, loads LLVM.jl and asks what is left.
using Test

const SCRIPT = """
using ReactiveKernels, ReactiveKernelsPPL, BayesianRegressionModels
const EXT = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsReactiveKernelsExt)
const LLVM_ID = Base.PkgId(Base.UUID("929cbde3-209d-540e-8aea-75f648917ca0"), "LLVM")
haskey(Base.loaded_modules, LLVM_ID) && error("LLVM.jl is already loaded: nothing to check")
const LOWER = EXT._rk_lower_completions
precompile(LOWER, (Any, Tuple{}, Symbol)) || error("the function did not compile")
valid() = [mi.cache.max_world == typemax(UInt)
    for mi in Base.specializations(only(methods(LOWER))) if mi !== nothing && isdefined(mi, :cache)]
before = valid()
Base.require(LLVM_ID)
print("VALID ", !isempty(before) && all(before), " ", all(valid()))
"""

@testset "loading LLVM.jl keeps the compiled lowering of a model" begin
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $SCRIPT`
    @test endswith(readchomp(command), "VALID true true")
end

# test/rk_callable_source_invalidation.jl — loading LLVM.jl keeps cached code valid.
#
# RUN: julia --project=test test/rk_callable_source_invalidation.jl
#
# LLVM.jl adds a method to `convert(::Type{Ptr{T}}, x)`. Copying part of a
# vector with an abstract element type, such as `Vector{Tuple{Int,Tuple}}`,
# compiles against that call. When `_rk_resolve_callable_sources` did so, an
# image holding a compiled `RKBRMI` lost most of it as soon as LLVM.jl loaded.
# A fresh process compiles the function, loads LLVM.jl and asks what is left.
using Test

const SCRIPT = """
using BayesianRegressionModels
const BRM = BayesianRegressionModels
const LLVM_ID = Base.PkgId(Base.UUID("929cbde3-209d-540e-8aea-75f648917ca0"), "LLVM")
haskey(Base.loaded_modules, LLVM_ID) && error("LLVM.jl is already loaded: nothing to check")
const RESOLVE = BRM._rk_resolve_callable_sources
precompile(RESOLVE, (BRM._RKEmittedProgram,)) || error("the function did not compile")
kept() = [mi.cache.max_world == typemax(UInt)
    for mi in Base.specializations(only(methods(RESOLVE))) if mi !== nothing && isdefined(mi, :cache)]
before = kept()
Base.require(LLVM_ID)
print("KEPT ", !isempty(before) && all(before), " ", all(kept()))
"""

@testset "loading LLVM.jl keeps the compiled resolution of a program's callables" begin
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $SCRIPT`
    @test endswith(readchomp(command), "KEPT true true")
end

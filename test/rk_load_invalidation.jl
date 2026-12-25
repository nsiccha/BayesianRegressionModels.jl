# test/rk_load_invalidation.jl — loading LLVM.jl and JSON.jl keeps cached code valid.
#
# RUN: julia --project=test test/rk_load_invalidation.jl
#
# LLVM.jl adds a method to `convert(::Type{Ptr{T}}, x)`. Copying part of a
# vector with an abstract element type, such as `Vector{Tuple{Int,Tuple}}`,
# compiles against that call. JSON.jl adds a method to `lastindex`, which
# `x[2:end]` on a value of unknown type compiles against. One such expression
# anywhere below a function makes an image lose the compiled function as soon as
# the package loads.
# A fresh process compiles what an `RKBRMI` calls, loads both and asks what is
# left: first the calls into BRM's own planning and emission, then
# `_rk_lower_completions`, the largest function an `RKBRMI` compiles. The latter
# also calls ReactiveKernels, whose own copy of this kind went in 0.2.236.
using Test

const SCRIPT = """
using ReactiveKernels, ReactiveKernelsPPL, BayesianRegressionModels
const BRM = BayesianRegressionModels
const EXT = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
const LATER = [Base.PkgId(Base.UUID("929cbde3-209d-540e-8aea-75f648917ca0"), "LLVM"),
    Base.PkgId(Base.UUID("682c06a0-de6a-54ab-a142-c8b1cf79cde6"), "JSON")]
for id in LATER
    haskey(Base.loaded_modules, id) && error("\$(id.name).jl is already loaded: nothing to check")
end
const EMIT = typeof(BRM._rk_emit_ast)
keywords(coordinates) = typeof((; documentation=(), coordinates))
const PLANS = (BRM._RKStructuralPlan, BRM._RKValuePlan)
const OWN = [((BRM._rk_plan_completions, (plan, Symbol)) for plan in PLANS)...,
    ((Core.kwcall, (keywords(coordinates), EMIT, plan))
        for coordinates in (nothing, Any[]) for plan in PLANS)...]
const WHOLE = [(EXT._rk_lower_completions, (Any, Tuple{}, Symbol))]
function valid((f, types))
    signature = Tuple{Core.Typeof(f), types...}
    instance = only(mi for mi in Base.specializations(which(f, types))
        if mi !== nothing && mi.specTypes === signature)
    instance.cache.max_world == typemax(UInt)
end
for (f, types) in [OWN; WHOLE]
    precompile(f, types) || error("`\$f` did not compile for \$types")
end
before = all(valid, [OWN; WHOLE])
foreach(Base.require, LATER)
println("VALID ", before, " ", all(valid, OWN), " ",
    pkgversion(ReactiveKernels) < v"0.2.236" || all(valid, WHOLE))
"""

@testset "loading LLVM.jl and JSON.jl keeps the compiled lowering of a model" begin
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $SCRIPT`
    @test endswith(readchomp(command), "VALID true true true")
end

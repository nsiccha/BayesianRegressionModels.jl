# test/rk_load_invalidation.jl — loading other packages and defining a model's
# own functions keeps cached code valid.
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
#
# The same process then adds methods to the functions BRM asks and others
# extend: the providers a model defines for its own families and functions, and
# the vocabulary of BRM's StanBlocks extension. A caller compiled for the
# fallback would be discarded, so BRM asks through `Base.invokelatest`. The
# methods stand in for StanBlocks, which can discard the same code for a reason
# of its own and hide BRM's. Each function is checked by itself. This part also
# covers `_brm_rk_plan`, the planning of every model, which BRM's own image
# holds in any environment (src/precompile.jl).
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
        if mi !== nothing && mi.specTypes == signature)
    instance.cache.max_world == typemax(UInt)
end
for (f, types) in [OWN; WHOLE]
    precompile(f, types) || error("`\$f` did not compile for \$types")
end
before = all(valid, [OWN; WHOLE])
foreach(Base.require, LATER)
println("VALID ", before, " ", all(valid, OWN), " ",
    pkgversion(ReactiveKernels) < v"0.2.236" || all(valid, WHOLE))

# A caller of its own type for each function, so that a new method applies.
own_family() = nothing
own_function(x) = x
struct StandIn end
const FAMILY, FUNCTION = typeof(own_family), typeof(own_function)
const VOCABULARY = [name for name in names(BRM; all=true) if
    startswith(String(name), "_brm_stan_") && endswith(String(name), "_loaded")]
isempty(VOCABULARY) && error("BRM asks no `_brm_stan_…_loaded` function")
const EXTENDED = [
    (:_rk_observation_source!, :((d, b, e, ::\$FAMILY))),
    (:_rk_observation_source!, :((d, b, e, ::\$FAMILY, ::Val{2}))),
    (:_rk_callable_source!, :((d, b, e, ::\$FUNCTION))),
    (:_rk_callable_source!, :((d, b, e, ::\$FUNCTION, ::Val{2}))),
    (:_rk_callable_source!, :((d, b, e, ::\$FUNCTION, ::Val{2}, ::Val{(:k,)}))),
    (:_rk_submodel_rhs!, :((d, s, data, b, target, ::\$FUNCTION, rhs))),
    (:brm_distribution_type, :((::\$FAMILY,))),
    ((name, :((::\$type,))) for name in VOCABULARY for type in (Symbol, Function, StandIn))...,
    ((name, :((::\$StandIn,))) for name in (:_rk_kernel_stan_builtin, :_rk_kernel_function_arguments))...]
const ALL = [OWN; WHOLE; (BRM._brm_rk_plan, (BRM.BRMI,))]
for (name, arguments) in EXTENDED
    foreach(target -> precompile(target...), ALL)
    all(valid, ALL) || error("the lowering did not compile again before `\$name`")
    Core.eval(BRM, :(function \$name(\$(arguments.args...)); nothing; end))
    all(valid, ALL) || println("DISCARDS ", name, arguments)
end
println("EXTENDED ", length(EXTENDED) > 10)
"""

@testset "the compiled lowering of a model stays valid" begin
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $SCRIPT`
    lines = readlines(command)
    @testset "when LLVM.jl and JSON.jl load" begin
        @test "VALID true true true" in lines
    end
    @testset "when a model or an extension adds a method BRM asks for" begin
        @test filter(startswith("DISCARDS"), lines) == String[]
        @test last(lines) == "EXTENDED true"
    end
end

# test/declared_length_refit.jl — a declared vector or matrix follows its length
# on a refit replay.
#
# `reprocess(sb, new; freeze_constants=false)` computes a length read from the
# data (`loc[1:n_groups]`) again, so it gives the program and data a build on the
# new data gives. A frozen replay keeps the fitted length. The length is at model
# scope or in a component, whose argument can be an expression or come from an
# enclosing component's input.
#
# Run: julia --startup-file=no --project=test test/declared_length_refit.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module RefitLengths
using BayesianRegressionModels
using BayesianRegressionModels: Normal, Exponential

@brm function effects(n)
    loc[1:n] .~ Normal.(0.0, 1.0)
    return loc
end
@brm function doubled(n)
    inner ~ effects(n)
    twice = 2.0 .* inner
    return twice
end
@brm function by_code(code)
    loc[1:maximum(code)] .~ Normal.(0.0, 1.0)
    return loc
end

# Each model reads entry `g` of a value with one entry per group.
model(declaration, read) = brm(Expr(:block, declaration.args...,
    :(sigma ~ Exponential(1.0)), :(y .~ Normal.($read, sigma))); mod=@__MODULE__)
const MODELS = (;
    vector=model(:(begin loc[1:n_groups] .~ Normal.(0.0, 1.0) end), :(loc[g])),
    expression=model(:(begin loc[1:(n_groups + 1)] .~ Normal.(0.0, 1.0) end), :(loc[g])),
    column=model(:(begin loc[1:maximum(g)] .~ Normal.(0.0, 1.0) end), :(loc[g])),
    matrix=model(:(begin W[1:n_groups, 1:2] .~ Normal.(0.0, 1.0) end), :(W[g, 1])),
    component=model(:(begin z ~ effects(n_groups) end), :(z[g])),
    component_expression=model(:(begin z ~ effects(n_groups + 1) end), :(z[g])),
    component_column=model(:(begin z ~ by_code(g) end), :(z[g])),
    nested=model(:(begin z ~ doubled(n_groups) end), :(z[g])),
    nested_expression=model(:(begin z ~ doubled(n_groups + 1) end), :(z[g])))
end

const FIT = (; n_groups=3, g=[1, 2, 3, 1], y=[0.1, 0.2, 0.3, 0.4])
const NEW = (; n_groups=4, g=[1, 2, 3, 4, 4], y=[0.1, 0.2, 0.3, 0.4, 0.5])
sb_build(model, data) = SBBRMI(model(data); mod=RefitLengths, total_groups=())

@stestset "a refit replay sizes a declaration by the new data" begin
    @testset "$name" for (name, model) in pairs(RefitLengths.MODELS)
        fitted, rebuilt = sb_build(model, FIT), sb_build(model, NEW)
        # Positive control: the two data sets need different lengths.
        @test Dict(fitted.data) != Dict(rebuilt.data)
        refit = reprocess(fitted, NEW; freeze_constants=false)
        @test Dict(refit.data) == Dict(rebuilt.data)
        @test stan_code(refit) == stan_code(rebuilt)
        # A refit replays again.
        @test Dict(reprocess(refit, FIT; freeze_constants=false).data) == Dict(fitted.data)
        # RKBRMI gives the same sizes.
        rk = reprocess(RKBRMI(model(FIT)), NEW; freeze_constants=false)
        @test length(coordinate_names(rk.model.layout)) ==
            length(coordinate_names(RKBRMI(model(NEW)).model.layout))
    end
end

@stestset "a declared length without new data keeps its fitted value" begin
    rows = (; g=[3, 2], y=[0.5, 0.6])
    for name in (:vector, :component, :component_expression, :nested_expression)
        fitted = sb_build(RefitLengths.MODELS[name], FIT)
        lengths(sb) = Dict(k => v for (k, v) in sb.data if endswith(string(k), "loc_n"))
        @test !isempty(lengths(fitted))
        # Frozen, even when the data name another length.
        @test lengths(reprocess(fitted, (; n_groups=4, rows...))) == lengths(fitted)
        # A refit whose data omit the field.
        @test lengths(reprocess(fitted, rows; freeze_constants=false)) == lengths(fitted)
    end
    fractional = sb_build(RefitLengths.MODELS.vector, FIT)
    @test_throws "nonnegative integer" reprocess(fractional, merge(NEW, (; n_groups=2.5));
        freeze_constants=false)
end

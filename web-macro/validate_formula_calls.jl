#!/usr/bin/env julia

# Offline validation of the names a typed formula may call.
# Run from the repository root:
#   julia --project=web-macro web-macro/validate_formula_calls.jl
#
# `brm_formula_calls` lists names, and a formula is evaluated in the web app's
# module. Another package loaded there could give one of these names a function
# that does more than calculate.

using Test
using BRMMacroWeb
import BayesianRegressionModels, DataFrames

const Web = BRMMacroWeb
const BRM = BayesianRegressionModels

@testset "a listed name is the function BRM lists" begin
    for name in sort!(collect(BRM.brm_formula_calls()))
        # A name the app does not bind, or gets from two packages, means BRM's.
        isdefined(Web, name) || continue
        owner = isdefined(BRM, name) ? BRM : DataFrames     # `nrow` and `ncol`
        @test (name, getfield(Web, name) === getfield(owner, name)) == (name, true)
    end
end

@testset "the app builds a formula with a term its own list refused" begin
    formula = "loc ~ 1 + rw(a)\nerr ~ restricted(Normal(0, 1), 0, 2)\ny1 .~ Normal.(loc, err)"
    @test isnothing(Web.walk(Meta.parse("begin\n$formula\nend")))
    model = Core.eval(Web, Web._brm(formula; df=Web.Dataset().container(:default)))
    @test model isa BRM.BRMI
end

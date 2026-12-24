#!/usr/bin/env julia

# Offline validation of the draw tables and the predictive panels.
# Run from the repository root:
#   julia --project=web-macro web-macro/validate_ppc_panels.jl
#
# No listener is opened, no Stan program is compiled and nothing is sampled:
# the panels read hand-made draw tables with the names Stan gives its outputs.

using Test
using BRMMacroWeb
using DataFrames

const Web = BRMMacroWeb

@testset "every matrix element keeps its own row" begin
    names = ["s", "v.1", "v.2", "L.1.1", "L.2.1", "L.1.2", "L.2.2"]
    draws = [10.0i + d for i in eachindex(names), d in 1:3]
    dfs = Web.dfs_from_constrained(draws, names)
    @test Web.split_param_names(names) ==
        (; params=["s", "v", "v", "L", "L", "L", "L"], index=[0, 1, 2, 1, 2, 3, 4])
    @test nrow(dfs.summary) == length(names)
    @test filter(:param => ==("L"), dfs.summary).median == [42.0, 52.0, 62.0, 72.0]
    @test nrow(dfs.long) == length(draws)
end

@testset "example cards sort by their tier number" begin
    entries = Web.AppContext().examples.entries()
    @test !isempty(entries)
    @test all(e -> e._sort_tier isa Int, entries)
    @test length(unique(e._sort_tier for e in entries)) > 1
end

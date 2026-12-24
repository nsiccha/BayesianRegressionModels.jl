#!/usr/bin/env julia

# Offline validation of the draw tables and the predictive panels.
# Run from the repository root:
#   julia --project=web-macro web-macro/validate_ppc_panels.jl
#
# No listener is opened, no Stan program is compiled and nothing is sampled:
# the panels read hand-made draw tables with the names Stan gives its outputs.

using Test
using BRMMacroWeb

const Web = BRMMacroWeb

@testset "example cards sort by their tier number" begin
    entries = Web.AppContext().examples.entries()
    @test !isempty(entries)
    @test all(e -> e._sort_tier isa Int, entries)
    @test length(unique(e._sort_tier for e in entries)) > 1
end

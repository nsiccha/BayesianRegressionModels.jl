# test/ar_term.jl — gate for the `ar(time; p=1)` AR(1) formula term, including the
# regression that TWO `ar(...)` terms over the same time axis on different responses
# must not collide (the AR(1) column is namespaced by the response, not just the time
# column). Transpile + stanc only — no BridgeStan needed for this structural gate.

using Test
using BayesianRegressionModels
using StanBlocks
using ReactiveKernels, ReactiveKernelsPPL
using Distributions: Normal
import StanBlocks.stan: transpiles

ar_stanc_ok(brmi) = begin
    m = SBBRMI(brmi; mod = @__MODULE__).model
    transpiles(m) && StanBlocks.stanc_check(StanBlocks.stan_code(m); warn_pedantic = false).ok
end

@testset "ar(time; p=1) — single AR(1) residual term" begin
    df = (; t = collect(1.0:20.0), y = randn(20))
    brmi = @brm df begin
        mu ~ 1 + ar(t; p = 1)
        y .~ Normal.(mu, 1.0)
    end
    @test ar_stanc_ok(brmi)
end

# Regression: two `ar(t; p=1)` terms over the SAME time column on DIFFERENT responses
# used to both emit `ar_t ~ _sb_ar1(...)` and collide (`name ∉ keys(info)`). The AR(1)
# column is now namespaced by the response (`ar_<resp>_t`).
@testset "ar(time; p=1) — two AR(1) terms share a time axis (no collision)" begin
    df = (; t = collect(1.0:20.0), y = randn(20))
    brmi = @brm df begin
        a ~ 1 + ar(t; p = 1)
        b ~ 1 + ar(t; p = 1)
        y .~ Normal.(a + b, 1.0)
    end
    @test ar_stanc_ok(brmi)
end

# Each row is one step after the row before it, so the rows must be sorted by
# time and no time may repeat, as for `dar(t)`.
module ArTimeModels
using BayesianRegressionModels, Distributions
series(d) = @brm d begin
    mu ~ 1 + ar(t; p = 1)
    y .~ Normal.(mu, 1.0)
end
end

@testset "ar(time) refuses unsorted, repeated and unusable times" begin
    build = ArTimeModels.series
    y = [0.3, -0.1, 0.4, 0.2]
    refused = ([1.0, 3.0, 2.0, 4.0] => "row 3 has time 2.0 after 3.0",
        [1, 2, 2, 3] => "row 3 has time 2.0 after 2.0",
        [4.0, 3.0, 2.0, 1.0] => "must be strictly increasing",
        [1.0, 2.0, NaN, 4.0] => "finite",
        [false, true, true, true] => "plain numeric vector")
    for (t, message) in refused, backend in (SBBRMI, RKBRMI)
        @test_throws message backend(build((; t, y)))
    end
    for backend in (SBBRMI, RKBRMI)
        @test_throws "`cdar(t; by=series)`" backend(build((; t = [1, 2, 1, 2], y)))
        # The distance between two times plays no part, only their order.
        @test backend(build((; t = [1.0, 2.5, 7.0, 7.5], y))) isa backend
    end
    # Replaying a fit on other times is refused before the order is looked at.
    sb = SBBRMI(build((; t = [1.0, 2.0, 3.0, 4.0], y)))
    @test_throws "the new data has other times" reprocess(sb, (; t = [1.0, 3.0, 2.0, 4.0], y))
    @test_throws "strictly increasing" reprocess(sb, (; t = [1.0, 3.0, 2.0, 4.0], y);
        freeze_constants = false)
end

# Check of `psis_loo.jl` on two unequal observations; no model and no fit.
# Run: julia --project=. psis_loo_check.jl   (from docs/examples/, after Pkg.instantiate())
# One observation is likely under every draw, the other one unlikely and with
# more spread. Their scores must be those of each observation alone.
using Random, Test
include(joinpath(@__DIR__, "psis_loo.jl"))

@testset "psis_loo keeps observations apart" begin
    rng = Xoshiro(1)
    ll = hcat(-0.5 .+ 0.1 .* randn(rng, 1000), -6.0 .+ 0.8 .* randn(rng, 1000))
    alone = map(eachcol(ll)) do column
        weights = psis(-column; normalize=true, warn=false).log_weights
        logsumexp(column .+ weights)
    end
    loo = psis_loo(ll)
    @test loo["pointwise"] ≈ alone
    @test loo["elpd"] ≈ sum(alone)
    # A score is a weighted mean of the observation's own likelihoods.
    @test all(minimum(c) <= s <= maximum(c) for (c, s) in zip(eachcol(ll), loo["pointwise"]))
    # Leaving an observation out never makes it more likely.
    @test loo["p_loo"] > 0
    # The order of the observations does not matter.
    @test psis_loo(ll[:, [2, 1]])["pointwise"] ≈ reverse(loo["pointwise"])
end

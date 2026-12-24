# Fitted draws on a plan rebuilt for other rows (`generative_plan(plan, new_df)`,
# then `transport_draws`): every coordinate must keep the meaning it had in the
# fit. Two predictors with a plain `(1 | g)` on one grouping own separate blocks,
# and a rebuilt plan codes its covariates with the fit's preprocessing.
using Test
using BayesianRegressionModels
using StanBlocks
using BridgeStan
using Distributions
using Random

const TWO_BLOCKS = @brm begin
    mu ~ 1 + (1 | g)
    log(sigma) ~ 1 + (1 | g)
    y .~ Normal.(mu, sigma)
end
const TWO_BLOCKS_DATA = (; g=[1, 1, 2, 2, 3, 3], y=[0.1, 0.3, -0.2, 0.4, 1.1, 0.8])

@testset "two plain blocks on one grouping keep their own effects" begin
    plan = generative_plan(TWO_BLOCKS, TWO_BLOCKS_DATA; mod=@__MODULE__)
    blocks = ranef_blocks(plan)
    @test length(blocks) == 2
    @test all(b -> isnothing(b.id) && b.group === :g, blocks)
    problem = StanBlocks.stan_instantiate(plan.model)
    names = BridgeStan.param_unc_names(problem.model)
    draws = randn(MersenneTwister(1), 5, length(names))

    # The same declaration on the same data: transport is the identity.
    same = generative_plan(plan, TWO_BLOCKS_DATA)
    @test transport_draws(plan, same, draws, names, names) == draws

    # Dropping a level and reordering the rest moves each predictor's effects by
    # level label, within that predictor's own block.
    subset = (; g=[3, 3, 1], y=zeros(3))
    target = generative_plan(plan, subset)
    target_names = [n for n in names if !endswith(n, ".3")]
    moved = transport_draws(plan, target, draws, names, target_names)
    for (from, to) in zip(ranef_blocks(plan), ranef_blocks(target))
        @test from.binding === to.binding
        source = ranef_coordinates(from, names)
        placed = ranef_coordinates(to, target_names)
        for (column, level) in enumerate(to.levels)
            @test moved[:, placed[1, column]] ==
                draws[:, source[1, findfirst(isequal(level), from.levels)]]
        end
    end
end

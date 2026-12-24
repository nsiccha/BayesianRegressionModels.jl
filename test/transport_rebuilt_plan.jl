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

const PREPROCESSED = @brm begin
    mu ~ 1 + zscale(x) + factor(c) + hsgp(x; k=4) + rw(week) + (1 | g)
    y .~ Normal.(mu, 1.0)
end
const PREPROCESSED_DATA = (; x=[-1.0, 0.2, 0.9, 2.5, 3.1, 4.0], c=[1, 2, 3, 1, 2, 3],
    week=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], g=[1, 1, 2, 2, 3, 3],
    y=[0.1, 0.3, -0.2, 0.4, 1.1, 0.8])
rows(data, index) = map(column -> column[index], data)

# The data a program reads of its covariates, without the grouping codes.
covariates(sb) = Dict(key => value for (key, value) in BayesianRegressionModels.stan_data(sb)
    if !(key in (:g_idx, :n_g)))

@testset "a rebuilt plan keeps the fitted preprocessing" begin
    fit = PREPROCESSED(PREPROCESSED_DATA)
    sb = SBBRMI(fit; mod=@__MODULE__)
    plan = generative_plan(PREPROCESSED, PREPROCESSED_DATA; mod=@__MODULE__)
    # A subset without the first factor level, and shifted covariates.
    subset = rows(PREPROCESSED_DATA, [2, 3, 5])
    shifted = merge(PREPROCESSED_DATA, (; x=PREPROCESSED_DATA.x .+ 0.5))
    for design in (subset, shifted)
        rebuilt = generative_plan(plan, design)
        # The program and its covariates are those of the fit's own replay.
        @test StanBlocks.stan_code(rebuilt) == StanBlocks.stan_code(sb)
        replayed = covariates(reprocess(sb, design))
        @test keys(covariates(rebuilt)) == keys(replayed)
        for (key, value) in covariates(rebuilt)
            @test isequal(value, replayed[key])
        end
    end
    # Grouping levels come from the new rows, coded among themselves.
    new_groups = generative_plan(plan, merge(subset, (; g=[8, 7, 8])))
    @test new_groups.data[:g_idx] == [2, 1, 2]
    @test only(ranef_blocks(new_groups)).levels == [7, 8]
    # A factor level without a fitted coefficient has no meaning in the fit.
    @test_throws "not a training level" generative_plan(plan, merge(subset, (; c=[2, 4, 3])))
end

@testset "transported draws give the fitted predictor at the fitted rows" begin
    plan = generative_plan(PREPROCESSED, PREPROCESSED_DATA; mod=@__MODULE__)
    index = [2, 3, 5]
    target = generative_plan(plan, rows(PREPROCESSED_DATA, index))
    source, moved = StanBlocks.stan_instantiate(plan.model), StanBlocks.stan_instantiate(target.model)
    from, to = BridgeStan.param_unc_names(source.model), BridgeStan.param_unc_names(moved.model)
    draws = randn(MersenneTwister(2), 3, length(from))
    placed = transport_draws(plan, target, draws, from, to)
    predictor(problem, u) = let names = BridgeStan.param_names(problem.model; include_tp=true, include_gq=true)
        values = BridgeStan.param_constrain(problem.model, u; include_tp=true, include_gq=true,
            rng=BridgeStan.StanRNG(problem.model, 1))
        values[findall(n -> startswith(n, "mu."), names)]
    end
    for draw in axes(draws, 1)
        full = predictor(source, draws[draw, :])
        @test length(full) == length(PREPROCESSED_DATA.y)
        @test predictor(moved, placed[draw, :]) ≈ full[index] atol=1e-10
    end
end

const AUTOREGRESSIVE = @brm begin
    mu ~ 1 + ar(t) + (1 | g)
    y .~ Normal.(mu, 1.0)
end

@testset "a rebuilt plan holds an ar path to its fitted times" begin
    data = (; t=[1.0, 2.0, 3.0, 4.0], g=[1, 1, 2, 2], y=zeros(4))
    plan = generative_plan(AUTOREGRESSIVE, data; mod=@__MODULE__)
    @test generative_plan(plan, merge(data, (; g=[5, 5, 6, 6]))).data[:t] == data.t
    @test_throws "`ar(t)` holds one latent value per fitted time" generative_plan(
        plan, merge(data, (; t=data.t .+ 4)))
end

const LEVEL_FIELDS = @brm begin
    mu ~ 1 + hsgp(x; k=3, by=g, orthogonal_to=:intercept)
    y .~ Normal.(mu, 1.0)
end

@testset "a level's fitted projection follows its label" begin
    data = (; x=[0.0, 0.4, 1.1, 1.9, 2.4, 3.0], g=["a", "a", "b", "b", "c", "c"], y=zeros(6))
    sb = SBBRMI(LEVEL_FIELDS(data); mod=@__MODULE__)
    plan = generative_plan(LEVEL_FIELDS, data; mod=@__MODULE__)
    subset = rows(data, [3, 5, 6])
    basis(model) = model.data[:PHI_hsgp_x_by_g]
    @test basis(generative_plan(plan, subset)) == basis(reprocess(sb, subset))
    @test basis(generative_plan(plan, subset)) ≈ basis(sb)[[3, 5, 6], :] atol=1e-12
    @test_throws "level `z` has none" generative_plan(plan, merge(subset, (; g=["b", "z", "c"])))
end

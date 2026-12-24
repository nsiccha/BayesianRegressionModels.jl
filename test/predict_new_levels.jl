# Predictive draws at new rows whose group levels are partly the fit's and
# partly new: `brm_predictive_draws(fit, draws, names, rows; seed, new_levels)`.
using Test, Random, Statistics
using BayesianRegressionModels, StanBlocks, Distributions
import BridgeStan
const STAN_EXT = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsStanBlocksExt)

const NL_DATA = (; x=[-1.0, 0.0, 1.0, 2.0, 0.5, -0.5], g=["a", "b", "c", "a", "b", "c"],
    h=["u", "u", "v", "v", "u", "v"], y=[0.1, 0.4, 1.2, 1.9, 0.6, -0.2])
const NL_MODEL = @brm begin
    mu ~ 1 + x + (1 | g) + (1 | h)
    s ~ Exponential(1)
    y .~ Normal.(mu, s)
end
const NL_FIT = SBBRMI(NL_MODEL(NL_DATA); mod=@__MODULE__, total_groups=())

@testset "known levels keep their effects, new ones are drawn" begin
    model = StanBlocks.stan_instantiate(NL_FIT).model
    names = BridgeStan.param_unc_names(model)
    # Draws of a fit without residual noise, so a prediction is its mean.
    n = 400
    draws = 0.3 .* randn(Xoshiro(1), n, length(names))
    draws[:, only(findall(==("s"), names))] .= -30.0
    blocks = Dict(b.group => b for b in ranef_blocks(NL_FIT))
    values = BridgeStan.param_names(model; include_tp=true)
    constrained = reduce(vcat, permutedims.(BridgeStan.param_constrain.(Ref(model),
        collect.(eachrow(draws)); include_tp=true)))
    fitted_mu = constrained[:, startswith.(values, "mu.")]

    # Rows in no order: the fit's own rows 4 and 2, a new `g`, and new levels of both.
    rows = (; x=[0.0, 2.0, 1.0, 0.0], g=["new", "a", "other", "b"], h=["u", "v", "w", "u"])
    predict(; kw...) = brm_predictive_draws(NL_FIT, draws, names, rows; seed=3, kw...).y
    y = predict(; new_levels=[:g, :h])
    @test size(y) == (n, 4)
    @test y[:, 2] ≈ fitted_mu[:, 4]
    @test y[:, 4] ≈ fitted_mu[:, 2]
    @test y == predict(; new_levels=(:g, :h))
    # Row 1 is row 4 with another `g`: they differ by the two levels' effects,
    # and the new one is drawn anew for every posterior draw.
    difference = y[:, 1] - y[:, 4]
    @test std(difference) > 0.5
    @test abs(mean(difference)) < 4 * std(difference) / sqrt(n)

    # Rows that are new in the same groupings are one replay: the call is the
    # replay and transport written out.
    new_g = (; x=[0.0, 1.0], g=["new", "other"], h=["u", "v"])
    replay = reprocess(NL_FIT, new_g; resample_groups=[:g])
    problem = StanBlocks.stan_instantiate(replay)
    moved = transport_draws(NL_FIT, replay, draws, names, BridgeStan.param_unc_names(problem.model))
    @test brm_predictive_draws(NL_FIT, draws, names, new_g; seed=5, new_levels=:g) ==
        brm_predictive_draws(brm_descriptor(replay), moved; problem, seed=5)

    # A new level of a grouping that is not named is refused as before.
    @test_throws "unseen level" brm_predictive_draws(NL_FIT, draws, names, new_g; seed=5)
    @test_throws "unseen level" predict(; new_levels=[:g])
end

@testset "how the rows are split" begin
    parts(rows, groups) = STAN_EXT._sb_new_level_parts(NL_FIT, rows, groups)
    rows = (; x=1.0:4.0, g=["new", "a", "new", "b"], h=["u", "v", "w", "u"], k=2.5, z=[1, 2])
    split = @test_logs (:warn, r"new levels of `g` occur in rows that differ") parts(rows, (:g, :h))
    @test [part.groups for part in split] == [[:g], Symbol[], [:g, :h]]
    @test [part.rows for part in split] == [[1], [2, 4], [3]]
    @test split[2].data == (; x=[2.0, 4.0], g=["a", "b"], h=["v", "u"], k=2.5, z=[1, 2])
    # A new level whose rows are all in one part keeps one draw: no warning.
    @test_logs parts(merge(rows, (; g=["new", "a", "other", "b"])), (:g, :h))
    @test_throws "names `x`, which is no grouping column" parts(rows, (:x,))
    @test_throws "they must be columns of the same rows" parts(merge(rows, (; h=["u"])), (:g, :h))
end

@testset "a plate cell is not split" begin
    plated = @brm begin
        base ~ 1 + (1 | id)
        lift ~ 1 + (1 | site)
        s ~ Exponential(1)
        @plate for p in groups(id; order=time)
            y[p] .~ Normal.(base[p] .+ lift[p], s)
        end
    end
    data = (; id=[1, 1, 2, 2], time=[1.0, 2.0, 1.0, 2.0], site=["p", "q", "p", "q"], y=[0.1, 0.4, 0.3, 0.2])
    fit = SBBRMI(plated(data); mod=@__MODULE__, total_groups=())
    @test_throws "are one plate cell" STAN_EXT._sb_new_level_parts(fit,
        (; id=[1, 1], time=[1.0, 2.0], site=["p", "new"]), (:site,))
end

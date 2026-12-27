# A frozen replay codes a random factor slope by the fit's levels, so its rows
# need not hold all of them.
using Test, Random, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL
import CategoricalArrays as CA

include("testset_filter.jl")

const BRM = BayesianRegressionModels

const n = 24
const levels = repeat([2, 3, 4], 8)
const texts = ["lo", "mid", "top"][levels .- 1]
const fit_rows = (; h=levels, t=texts, c=CA.categorical(texts; levels=["top", "none", "lo", "mid"]),
    k=CA.categorical(levels; levels=[4, 3, 2, 1]), a=repeat(["s1", "s2", "s3", "s4"], inner=6),
    b=repeat(["g1", "g2"], 12), x=[sin(1.3i) for i in 1:n],
    y=[0.4sin(2.1i) for i in 1:n])
take(d, I) = map(v -> v[I], d)

const models = (;
    correlated=@brm(begin
        mu ~ 1 + x + (1 + factor(h) | a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    independent=@brm(begin
        mu ~ 1 + factor(h; ref=3) + x + (1 + factor(h) || a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    every_level=@brm(begin
        mu ~ 1 + x + (0 + t | a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    # The prior's address counts the fit's levels.
    addressed=@brm(begin
        mu ~ 1 + x + (1 + factor(h; ref=3) | p | a)
        sd(mu, p, h__ref_3_dummy_3) ~ Exponential(0.3)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    # The new row can hold the reference alone.
    text_reference=@brm(begin
        mu ~ 1 + x + (1 + factor(t; ref="mid") | a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    # `c` declares a level no row holds. `factor(c)` sorts the levels it sees.
    categorical=@brm(begin
        mu ~ 1 + x + (1 + c | a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    factors=@brm(begin
        mu ~ 1 + x + (1 + factor(c) | a) + (0 + factor(t) | b)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    integer_categorical=@brm(begin
        mu ~ 1 + x + (1 + factor(k) | a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end))

layout(rk) = BRM._rk_layout_coordinate_names(rk)
point(rk) = randn(Xoshiro(3), length(layout(rk))) ./ 3
function value(rk, want, u)
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=(want,), bound)
    result = Base.invokelatest(query, u)
    result isa Tuple ? only(result) : result
end

for (label, model) in pairs(models)
    @stestset "slope levels: $label" begin
        fit = RKBRMI(model(fit_rows))
        state = brm_fitted_state(fit)
        u = point(fit)
        prior, mu = value(fit, :prior, u), value(fit, :mu, u)
        # Every row, no row of one level, and one row of each level.
        for rows in (1:n, findall(!=(4), levels), [1], [2], [3])
            design = take(fit_rows, rows)
            for replay in (reprocess(fit, design), RKBRMI(model(design), state))
                @test layout(replay) == layout(fit)
                @test value(replay, :prior, u) == prior
                @test value(replay, :mu, u) ≈ mu[rows] rtol = 1e-12
            end
        end
        # A pool of the new rows' own levels codes the same.
        narrow = merge(take(fit_rows, [3]), (; c=CA.categorical(texts[[3]]),
            k=CA.categorical(levels[[3]])))
        @test value(reprocess(fit, narrow), :mu, u) ≈ mu[[3]] rtol = 1e-12
        unseen = merge(take(fit_rows, 1:2), (; h=[2, 9], t=["lo", "new"],
            c=CA.categorical(["lo", "new"]), k=CA.categorical([2, 9])))
        @test_throws r"value `(9|new)` is not a training level" reprocess(fit, unseen)
        @test_throws r"value `(9|new)` is not a training level" RKBRMI(model(unseen), state)
    end
end

# States through 0.3.183 hold the declared levels of a categorical column, and not
# which of them the fit observed.
@stestset "slope levels: a state without the observed ones" begin
    fit = RKBRMI(models.categorical(fit_rows))
    state = brm_fitted_state(fit)
    @test delete!(state.fits, (:observed_levels, :c)) === state.fits
    u = point(fit)
    # Rows that hold every level replay as before. Others could lose a coefficient.
    @test value(RKBRMI(models.categorical(take(fit_rows, 1:3)), state), :mu, u) ≈
        value(fit, :mu, u)[1:3]
    @test_throws "changes the fitted RK program" RKBRMI(models.categorical(take(fit_rows, [1])), state)
end

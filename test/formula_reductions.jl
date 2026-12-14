# test/formula_reductions.jl — `sum(x)`, `mean(x)` and the other whole-value
# reductions in a formula term are one number over the column, as in Julia.
#
# The shared formula lowering applied them to each row, so on SBBRMI
# `w - mean(w)` was a column of zeros and `exp(w - mean(w))` fitted a column of
# ones with no error (snag `generated-coeffi-c98cc61c`, todo `1ldpu20`).
# Oracle: the same model over columns computed by hand, compared on the compiled
# Stan density and on the RK density. Public synthetic data only.
#
# Run: julia --project=test test/formula_reductions.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Statistics

const REDUCTION_FRAME = (; w=[1.0, 2.0, 4.0, 3.0, 5.5], v=[0.5, 1.5, 0.2, 0.7, 1.0],
    y=[0.1, 0.4, 0.2, 0.9, 1.1])
scaled(x) = (x .- mean(x)) ./ std(x)
# The columns of `written`, computed by hand.
reduced(d) = merge(d, (; a=d.w ./ sum(d.v), b=exp.(d.w .- mean(d.w)), c=scaled(d.w ./ maximum(d.w)),
    e=d.w ./ std(d.w) .* length(d.v), o=sum(d.v) .* d.w))

const WRITTEN = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + w / sum(v) + exp(w - mean(w)) + zscale(w / maximum(w)) + w / std(w) * length(v) +
        offset(sum(v) * w)
    y .~ Normal.(mu, sigma)
end
const BY_HAND = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + a + b + c + e + offset(o)
    y .~ Normal.(mu, sigma)
end

function same_rk_density(left, right)
    (_, p), (_, q) = consumer_problem(left), consumer_problem(right)
    n = LogDensityProblems.dimension(p)
    @test n == LogDensityProblems.dimension(q)
    for u in (zeros(n), collect(range(-0.4, 0.4; length=n)))
        value, gradient = LogDensityProblems.logdensity_and_gradient(p, u)
        expected, expected_gradient = LogDensityProblems.logdensity_and_gradient(q, u)
        @test value ≈ expected rtol=1e-11
        @test gradient ≈ expected_gradient rtol=1e-9
    end
end

@stestset "reductions in formula terms equal columns computed by hand" begin
    data = REDUCTION_FRAME
    _, written = stan_density_points(WRITTEN(data), "formula_reductions_written")
    _, by_hand = stan_density_points(BY_HAND(reduced(data)), "formula_reductions_by_hand")
    @test written ≈ by_hand rtol=1e-11
    same_rk_density(WRITTEN(data), BY_HAND(reduced(data)))
end

@stestset "a replay reduces the new data and keeps a fitted transform" begin
    new = (; w=[2.0, 6.0], v=[1.0, 3.0], y=[0.0, 0.0])
    fit = SBBRMI(WRITTEN(REDUCTION_FRAME); mod=@__MODULE__)
    replay = reprocess(fit, new)
    @test replay.data[:w_div_sum_v] ≈ new.w ./ sum(new.v)
    @test replay.data[:exp_w_minus_mean_w] ≈ exp.(new.w .- mean(new.w))
    trained = REDUCTION_FRAME.w ./ maximum(REDUCTION_FRAME.w)
    @test replay.data[:zscale_w_div_maximum_w] ≈
        (new.w ./ maximum(new.w) .- mean(trained)) ./ std(trained)
end

# refused: one number is no predictor column (`mu ~ 1 + sum(w)` is a second
# intercept); SBBRMI fitted the column `w` in its place.
@stestset "a reduction alone is refused as a term" begin
    builder = @brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + sum(w)
        y .~ Normal.(mu, sigma)
    end
    @test_throws "`sum(w)` is one number" SBBRMI(builder(REDUCTION_FRAME); mod=@__MODULE__)
    @test_throws "term `sum(w)` is scalar" RKBRMI(builder(REDUCTION_FRAME))
end

@stestset "a fitted transform of a completed column reduces whole columns" begin
    data = (; x=[1.0, missing, 4.0, 3.0, 5.5], z=[1.0, 2.0, 3.0, 4.0, 5.0], y=REDUCTION_FRAME.y)
    builder = @brm begin
        sigma ~ Exponential(1)
        mi(x) .~ Normal.(0, 1)
        mu ~ 1 + zscale(x / sum(z))
        y .~ Normal.(mu, sigma)
    end
    record = only(brm_transform_constants(SBBRMI(builder(data); mod=@__MODULE__)))
    observed = collect(skipmissing(data.x)) ./ sum(data.z)
    @test record.center ≈ mean(observed)
    @test record.scale ≈ std(observed)
end

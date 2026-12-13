# Zero-bounded scale priors on sum-to-zero and exact-total blocks (snag
# `s2z-refuses-boun-116ae5e3`). `restricted(F; lower = 0)` and
# `restricted(F, 0, Inf)` on an `sd(...)` address are `F`'s own law on the
# scale's positive support, and `truncated(F; lower = 0)` differs from it by a
# constant. S2Z refused all of them ("unsupported scale prior") although the
# conventional block took them and exact totals took the truncated spelling.
# S2Z and exact totals now share one scale-prior rule.
#
# Run: julia --project=test test/s2z_scale_prior_bounds.jl
using Test, Random, Distributions
using BayesianRegressionModels, StanBlocks, BridgeStan
const BRM = BayesianRegressionModels

const DATA = let rng = Xoshiro(20261207)
    J, n = 6, 48
    klasse = ["k$(mod1(i, J))" for i in 1:n]
    (; klasse, x=randn(rng, n), y=randn(rng, n))
end

code(sb) = StanBlocks.stan_code(sb.model)
instantiate(sb, tag) = StanBlocks.stan_instantiate(sb.model;
    path=joinpath(mktempdir(), "$tag.stan")).model

# The reporter's shape: an `(1 | g)` block whose scale is addressed `sd(lp, g)`.
intercept(prior) = brm(quote
    g ~ 1 + (1 | klasse)
    sd(g, klasse) ~ $prior
    sigma ~ Exponential(1)
    y .~ Normal.(g, sigma)
end; mod=@__MODULE__)

# Two one-margin `|ID|` buckets on the S2Z grouping, each with its own law.
buckets(prior_a, prior_b) = brm(quote
    g ~ 1 + x + (1 | a | klasse) + (0 + x | b | klasse)
    sd(:, a) ~ $prior_a
    sd(:, b) ~ $prior_b
    sigma ~ Exponential(1)
    y .~ Normal.(g, sigma)
end; mod=@__MODULE__)

s2z(builder) = SBBRMI(builder(DATA); mod=@__MODULE__, s2z_groups=[:klasse], s2z_rho=0.5)

@testset "restricted at zero is the plain law on an S2Z scale" begin
    plain = s2z(intercept(:(Normal(0.0, 2.0))))
    @test only(s2z_effect_blocks(plain)).group === :klasse
    for spelling in (:(restricted(Normal(0.0, 2.0); lower = 0.0)),
                     :(restricted(Normal(0.0, 2.0); lower = 0)),
                     :(restricted(Normal(0.0, 2.0), 0.0, Inf)))
        sb = s2z(intercept(spelling))
        @test only(s2z_effect_blocks(sb)).group === :klasse
        # One program: the emitted scale prior is the plain block's.
        @test code(sb) == code(plain)
    end
    plain_ids = s2z(buckets(:(Exponential(1)), :(Normal(0, 2))))
    sb = s2z(buckets(:(restricted(Exponential(1), 0, Inf)),
                     :(restricted(Normal(0, 2); lower = 0))))
    @test only(s2z_effect_blocks(sb)).columns == (:Intercept, :x)
    @test code(sb) == code(plain_ids)
end

@testset "truncated at zero renormalizes an S2Z scale by a constant" begin
    plain = s2z(intercept(:(Normal(0.0, 2.0))))
    truncated_ = s2z(intercept(:(truncated(Normal(0.0, 2.0); lower = 0.0))))
    @test only(s2z_effect_blocks(truncated_)).group === :klasse
    p, t = instantiate(plain, "plain"), instantiate(truncated_, "truncated")
    names = BridgeStan.param_unc_names(p)
    @test BridgeStan.param_unc_names(t) == names
    offsets = map(1:4) do trial
        x = 0.4 .* randn(Xoshiro(trial), length(names))
        BridgeStan.log_density(t, x; propto=false) - BridgeStan.log_density(p, x; propto=false)
    end
    @test all(isfinite, offsets)
    @test maximum(offsets) - minimum(offsets) < 1e-9
end

@testset "other bounds stay refused, naming the supported laws" begin
    for spelling in (:(restricted(Normal(0.0, 2.0); lower = 0.5)),
                     :(restricted(Normal(0.0, 2.0), 0.0, 3.0)),
                     :(truncated(Normal(0.0, 2.0); lower = 0.5)),
                     :(Uniform(0.0, 3.0)))
        brmi = intercept(spelling)(DATA)
        @test SBBRMI(brmi; mod=@__MODULE__) isa SBBRMI
        err = try
            SBBRMI(brmi; mod=@__MODULE__, s2z_groups=[:klasse], s2z_rho=0.5)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("S2Z is unavailable for group `klasse` of predictor `g`", msg)
        @test occursin("scale prior", msg)
        @test occursin("supported: Normal, LogNormal, Cauchy, Exponential, TDist, " *
                       "LocationScale or Gamma", msg)
        @test occursin("`restricted(F; lower = 0)`", msg)
    end
end

@testset "scale-prior rule shared by S2Z and exact totals" begin
    T(prior) = BRM._sb_total_scale_prior(prior)
    N(; kw...) = BRM.ExprColumn(Normal, 0.0, 1.0; kw...)
    # `restricted(N; lower = 0)` and `restricted(N, 0, Inf)` reach the plan as
    # the declaration bound `N(...; lower = 0)`.
    @test T(N(lower=0.0))
    @test T(N(lower=0))
    @test T(N(lower=0.0, upper=Inf))
    @test T(BRM.ExprColumn(Exponential, 1.0; lower=0.0))
    @test !T(N(lower=0.5))
    @test !T(N(upper=3.0))
    @test !T(N(lower=0.0, upper=3.0))
    @test !T(BRM.ExprColumn(Uniform, 0.0, 1.0; lower=0.0))
    # A truncation's inner family carries no bound of its own.
    @test T(BRM.ExprColumn(truncated, N(); lower=0.0))
    @test !T(BRM.ExprColumn(truncated, N(lower=0.0); lower=0.0))
    # The parsed spelling reaches the plan in that form.
    brmi = intercept(:(restricted(Normal(0.0, 2.0); lower = 0.0)))(DATA)
    sb_totals = SBBRMI(brmi; mod=@__MODULE__, total_groups=[:klasse])
    @test only(total_effect_blocks(sb_totals)).predictor === :g
    @test code(sb_totals) ==
        code(SBBRMI(intercept(:(Normal(0.0, 2.0)))(DATA); mod=@__MODULE__,
                    total_groups=[:klasse]))
end

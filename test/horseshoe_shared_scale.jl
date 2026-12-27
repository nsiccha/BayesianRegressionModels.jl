# test/horseshoe_shared_scale.jl — several `effect(mu, x) ~ Horseshoe(...)`
# coefficients of one predictor share one global scale, on both backends.
#
# Each model's density and gradient are checked against an independent density
# written with Distributions, on RKBRMI and on the compiled Stan program at the
# same coordinates. `horseshoe_priors.jl` covers a predictor with one.
#
# Run: julia --startup-file=no --project=test test/horseshoe_shared_scale.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module HorseshoeModels
using BayesianRegressionModels
using BayesianRegressionModels: Normal, Exponential

equal_scales(data) = @brm data begin
    mu ~ 0 + x + z
    effect(mu, x) ~ Horseshoe()
    effect(mu, z) ~ Horseshoe()
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end

# Different global scales are ratios to one shared unit scale.
unequal_scales(data) = @brm data begin
    mu ~ 0 + x + z
    effect(mu, x) ~ Horseshoe(local_scale=0.5, global_scale=0.2)
    effect(mu, z) ~ Horseshoe(global_scale=0.3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end

field_scales(data) = @brm data begin
    mu ~ 0 + x + z
    effect(mu, x) ~ Horseshoe(local_scale=local_s, global_scale=global_s)
    effect(mu, z) ~ Horseshoe(global_scale=global_s)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
end

const ROWS = (; x=[0.1, -0.4, 0.8, 1.2], z=[0.5, 0.3, -0.7, 0.2],
    y=[0.3, -0.2, 1.1, 0.8], local_s=0.5, global_s=0.2)

half_cauchy(x, s) = log(2) + logpdf(Cauchy(0.0, s), x)

# `global_scale` is the shared scale's own prior scale and `ratios` multiply it
# per coefficient.
function reference(names; local_scales, global_scale, ratios)
    function (u)
        at(name) = u[coordinate(names, Symbol(name))]
        sigma, tau = exp(at("sigma")), exp(at("mu_tau"))
        lp = logpdf(Exponential(1.0), sigma) + log(sigma) +
            half_cauchy(tau, global_scale) + log(tau)
        beta = map((:x, :z), local_scales, ratios) do label, scale, ratio
            raw, lambda = at("mu_$label.raw"), exp(at("mu_$label.lambda"))
            lp += logpdf(Normal(), raw) + half_cauchy(lambda, scale) + log(lambda)
            raw * lambda * tau * ratio
        end
        lp + sum(logpdf.(Normal.(beta[1] .* ROWS.x .+ beta[2] .* ROWS.z, sigma), ROWS.y))
    end
end

const COORDINATES = [:sigma => "sigma", :mu_tau => "pop_mu_hs_tau",
    Symbol("mu_x.raw") => "pop_mu_hs_1_x_raw", Symbol("mu_x.lambda") => "pop_mu_hs_1_x_lambda",
    Symbol("mu_z.raw") => "pop_mu_hs_2_z_raw", Symbol("mu_z.lambda") => "pop_mu_hs_2_z_lambda"]

@stestset "Horseshoe coefficients of one predictor share a global scale" begin
    for (model, label, prior) in (
            (HorseshoeModels.equal_scales, "equal",
                (; local_scales=(1.0, 1.0), global_scale=1.0, ratios=(1.0, 1.0))),
            (HorseshoeModels.unequal_scales, "unequal",
                (; local_scales=(0.5, 1.0), global_scale=1.0, ratios=(0.2, 0.3))),
            (HorseshoeModels.field_scales, "field",
                (; local_scales=(0.5, 1.0), global_scale=0.2, ratios=(1.0, 1.0))))
        brmi = model(ROWS)
        rk, problem = consumer_problem(brmi)
        names = coordinate_names(rk.model.layout)
        @test issetequal(names, first.(COORDINATES))
        stan = consumer_stan(brmi, "horseshoe-shared-" * label; mod=HorseshoeModels)
        for u in (zeros(6), collect(range(-0.4, 0.6; length=6)))
            check_consumer_point(problem, u, reference(names; prior...))
            # Stan's half-Cauchy statements are `cauchy` densities on (0, ∞).
            check_consumer_stan(problem, stan, COORDINATES, rk, u; density_offset=3log(2))
        end
        # `brm_coordinate_transport` finds the pairs stated by hand above.
        transport = brm_coordinate_transport(rk, SBBRMI(brmi; mod=HorseshoeModels, total_groups=()),
            BridgeStan.param_unc_names(stan.model))
        @test Set(p.rk => p.stan for p in transport.pairs) == Set(COORDINATES)
        @test transport.logdensity_offset == 3log(2)
        @test brm_check_coordinate_transport(transport, rk, stan.model,
            collect(range(-0.4, 0.6; length=6))).max_error <= 1e-12
    end
end

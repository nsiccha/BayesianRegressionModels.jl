# test/historical_inventory_translate.jl — verify that every BRM model body
# emitted by research/historical_model_inventory/translate.jl uses explicit
# BRM 0.3.0 Julia broadcast syntax, builds via BayesianRegressionModels._brm,
# and lowers cleanly through SBBRMI and stanc. Check Gamma moments on RKBRMI.

using BayesianRegressionModels
using Distributions
using Random
import ReactiveKernels
using ReactiveKernelsPPL: prepare_predictive, predictive_laws
using StanBlocks
using Statistics: mean, var
using Test

module InventoryTranslate
include(joinpath(@__DIR__, "..", "research", "historical_model_inventory", "translate.jl"))
end

function _inventory_test_data()
    rng = Xoshiro(0x20261214)
    n = 12
    (;
        y = randn(rng, n),
        yp = 0.25 .+ rand(rng, n),
        ym = Union{Missing,Float64}[i in (2, 7) ? missing : 0.2 * i for i in 1:n],
        yb = collect(Int, isodd.(1:n)),
        yc = collect(mod.(1:n, 4)),
        yo = repeat(1:4, inner=3),
        yprob = collect(range(0.1, 0.9; length=n)),
        yk = fill(2, n),
        n_trials = fill(8, n),
        agree = fill(3, n),
        disagree = fill(5, n),
        size = fill(8, n),
        x = 0.25 .+ rand(rng, n),
        z = 0.25 .+ rand(rng, n),
        exposure = 0.5 .+ rand(rng, n),
        se = fill(0.2, n),
        g = repeat(1:3, inner=4),
    )
end

_inventory_model(body, data) = Core.eval(@__MODULE__, BayesianRegressionModels._brm(body; df=data))

function _build_and_stanc(body::AbstractString, data; check_stanc::Bool=true)
    brmi = _inventory_model(body, data)
    sb = SBBRMI(brmi; mod=@__MODULE__)
    if check_stanc
        code = StanBlocks.stan_code(sb)
        checked = StanBlocks.stanc_check(code; warn_pedantic=false)
        checked.ok || error("stanc failed for body:\n$body\n---\n$(checked.output)")
    end
    brmi
end

@testset "historical_model_inventory translate.jl emits BRM 0.3.0 explicit spellings" begin
    data = _inventory_test_data()

    cases = [
        ("gaussian", "y ~ 1 + x + (1 | g)", "gaussian", "ready", false, true),
        ("gaussian_hsgp", "y ~ 0 + hsgp(x, m=10, c=2)", "gaussian", "ready", false, true),
        ("gaussian_hsgp_by", "y ~ 0 + hsgp(x, by=g, m=8, c=1.5)", "gaussian", "ready", false, true),
        ("gaussian_sigma", "bf(y ~ 1 + x, sigma ~ 1 + z)", "gaussian", "ready", false, true),
        ("gaussian_known_se", "y | resp_se(se, sigma = FALSE) ~ 1 + (1 | g)", "gaussian", "ready", false, true),
        ("gaussian_known_se_residual", "y | se(se, sigma = TRUE) ~ 1 + x", "gaussian", "semantic-rewrite", false, true),
        ("gaussian_known_se_residual_sigma", "bf(y | se(se, sigma = TRUE) ~ 1 + x, sigma ~ 1 + z)", "gaussian", "semantic-rewrite", false, true),
        ("gaussian_mi", "ym | mi() ~ 1 + x", "gaussian", "ready", false, true),
        ("lognormal", "yp ~ 1 + x", "lognormal", "ready", false, true),
        ("bernoulli", "yb ~ 1 + x + (1 | g)", "bernoulli", "ready", false, true),
        ("binomial_trials_col", "yk | trials(n_trials) ~ 1 + x + (1 | g)", "binomial", "ready", false, true),
        ("binomial_p_syntax", "p(yk, n_trials) ~ 0 + g", "binomial", "ready", false, true),
        ("binomial_scalar_1", "yb | trials(1) ~ 1 + x", "binomial", "ready", false, true),
        ("binomial_scalar_20", "yk | trials(20) ~ 1 + x", "binomial", "ready", false, true),
        ("binomial_cbind_sum", "cbind(agree, disagree) ~ x + z", "binomial", "ready", false, true),
        ("binomial_cbind_diff", "cbind(agree, size - agree) ~ x + (1 | g)", "binomial", "ready", false, true),
        ("poisson_offset", "yc ~ 1 + x + offset(log(exposure))", "poisson", "ready", false, true),
        ("ordered_logistic", "yo ~ 0 + x + z", "ordered_logistic", "ready", false, true),
        # `loc = 0` builds and lowers to SBBRMI on 0.3.0; StanBlocks lacks a
        # scalar-eta vectorized `ordered_logistic_rng(::int, ::vector)` overload.
        ("ordered_logistic_zero", "yo ~ 0", "ordered_logistic", "semantic-rewrite", false, false),
        ("beta_intercept", "yprob ~ 1", "beta", "ready", false, true),
        ("beta_phi", "bf(yprob ~ 1 + x, phi ~ 1 + z)", "beta", "ready", false, true),
        ("gamma_const_shape", "yp ~ 1 + x", "gamma", "ready", false, true),
        ("gamma_var_shape", "bf(yp ~ 1 + x, shape ~ 1 + z)", "gamma", "ready", false, true),
        ("weibull", "yp ~ 1 + x", "weibull", "ready", false, true),
        ("negativebinomial", "bf(yc ~ 1 + x, phi ~ 1 + z)", "negativebinomial", "ready", false, true),
        ("student_t", "y ~ 1 + x", "student_t", "semantic-rewrite", true, true),
        ("student_t_se", "y | se(se, sigma = FALSE) ~ 1 + x", "student_t", "semantic-rewrite", true, true),
        ("student_t_se_residual", "y | se(se, sigma = TRUE) ~ 1 + x", "student_t", "semantic-rewrite", true, true),
        ("beta_binomial", "bf(yk | vint(size) ~ 1 + x + (1 | g), phi ~ 1 + z)", "beta_binomial", "ready", false, true),
    ]

    for (label, formula, family, expected_status, prepend_nu, check_stanc) in cases
        @testset "$label" begin
            status, body, _ = InventoryTranslate.translate_formula(formula, family, "ordinary_brm")
            @test status == expected_status
            @test occursin(".~", body)
            eval_body = prepend_nu ? ("nu ~ Exponential(29)\n" * body) : body
            brmi = _build_and_stanc(eval_body, data; check_stanc)
            @test brmi isa BayesianRegressionModels.BRMI
        end
    end
end

@testset "translated Gamma preserves the mean and shape" begin
    # Row 2 changes only the mean. Row 3 changes only the modeled shape.
    data = (; yp=[2.0, 5.0, 4.0], x=[0.0, 1.0, 0.0], z=[0.0, 0.0, 1.0])
    mu = (; Intercept=log(3.0), x=log(2.0))
    expected_mean = [3.0, 6.0, 3.0]
    varying = (; Intercept=log(2.0), z=log(2.0))
    for (formula, shape, k) in (
        ("yp ~ 1 + x", (; Intercept=log(2.0)), 2.0),
        ("bf(yp ~ 1 + x, shape ~ 1 + z)", varying, [2.0, 2.0, 4.0]),
        ("yp ~ 1 + x + alpha ~ 1 + z", varying, [2.0, 2.0, 4.0]),
    )
        @testset "$formula" begin
            status, body, _ = InventoryTranslate.translate_formula(formula, "gamma", "ordinary_brm")
            @test status == "ready"
            rk = RKBRMI(_inventory_model(body, data))
            u = brm_start(rk, (; mu, shape))
            prediction = prepare_predictive(rk.model, rk_bound_plan(rk))
            laws = predictive_laws(prediction, u).yp
            @test mean.(laws) ≈ expected_mean
            @test var.(laws) ≈ expected_mean .^ 2 ./ k
        end
    end
end

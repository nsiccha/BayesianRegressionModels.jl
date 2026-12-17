# Run with julia --project=test test/family_by_start.jl
include("fitting_packages.jl")
using Test, Random, BayesianRegressionModels
import ReactiveKernels, ReactiveKernelsPPL, Enzyme, Pathfinder, LogDensityProblems
using DifferentiationInterface: AutoEnzyme

@testset "RK data start with a weighted family_by negative binomial response" begin
    # The Laplace derivatives used to fail in logbeta(phi, n::Int) even
    # though the first derivative needed for sampling was finite.
    Enzyme.require_dogfood_repairs(:logbeta_mixed_type_partials; requester="BRM Laplace start")
    data = (; week=repeat(1:4; inner=4), model_type=2,
        y=[0, 1, 0, 2, 2, 5, 3, 1, 4, 8, 3, 7, 9, 6, 12, 8],
        w=repeat([1.0, 0.5, 1.0, 0.75], 4))
    model = @brm data begin
        log(mu) ~ 1 + (1 | week)
        effect(mu, Intercept) ~ Normal(1, 1)
        sd(mu, week) ~ Exponential(1)
        phi ~ Exponential(0.2)
        y .~ weighted.(family_by.(model_type, Poisson.(mu), NegativeBinomial2.(mu, phi)),
                       weights(w))
    end
    rk = RKBRMI(model)
    u = brm_start(rk; rng=Xoshiro(42))
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    @test length(u) == LogDensityProblems.dimension(problem) > 0
    @test all(isfinite, u)
    @test isfinite(LogDensityProblems.logdensity(problem, u))
end

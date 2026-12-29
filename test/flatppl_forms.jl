# Helpers of the emitted programs that FlatPPL reads in another form than Julia's
# (`ext/BayesianRegressionModelsReactiveKernelsFlatPPLExt.jl`): the exact GP's latent and
# the lognormal daily masses. Each form against the native function, and both programs of
# a model that calls it.
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, Distributions, LinearAlgebra
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsFlatPPL
const BRM = BayesianRegressionModels
const FLAT_EXT = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsFlatPPLExt)

@testset "an exact GP's latent" begin
    latent, native = FLAT_EXT._gp_latent_flat, BRM.StatisticalPreparation.gp_chol_latent
    known = BRM.StatisticalPreparation.gp_known_chol_latent
    x, z = collect(1:12) ./ 12, sin.(1:12)
    K = [exp(-(a - b)^2 / 0.18) + 1e-6 * (a == b) for a in x, b in x]
    @test latent(K, z) ≈ native(K, z) rtol=1e-12
    @test known(K, z) == native(K, z)
    # A bad trial point is recoverable. Invalid fixed data must still raise.
    @test_throws ReactiveKernels.FactorizationFailure native(K - 2I, z)
    @test_throws ArgumentError known(K - 2I, z)
    @test all(isnan, latent(K - 2I, z))
end

@testset "the scalar definitions with their loops written out" begin
    for name in (:_cd_log_G_lognormal, :_cd_log_H_lognormal)
        native, flat = getfield(BRM, name), getfield(FLAT_EXT, Symbol(:_flat, name))
        # Every branch: both tails, the narrow and the wide differences, and q at or below zero.
        for q in (-1.0, 0.0, 1e-8, 0.5, 3.0, 40.0, 1e6), mu in (-2.0, 0.1, 3.0), sigma in (0.01, 0.2, 0.6, 2.5, 12.0)
            @test isapprox(flat(q, mu, sigma), native(q, mu, sigma); rtol=1e-14, nans=true)
        end
    end
end

@testset "lognormal daily masses" begin
    graph = FLAT_EXT._cd_pmf_lognormal_flat
    for (D, w, drop_zero, shift) in ((12, 1, false, 0), (12, 2, true, 1), (30, 1.5, false, 0), (1, 1, false, 0)),
            (mu, sigma) in ((0.0, 0.6), (1.5, 0.3), (-3.0, 0.2), (6.0, 0.1), (0.5, 4.0)), normalise in (true, false)
        native = BRM._cd_pmf_lognormal(D, w, drop_zero, normalise, shift, mu, sigma)
        @test graph(D, w, drop_zero, normalise, shift, mu, sigma) ≈ native rtol=1e-12 nans=true
    end
    # An invalid scale rejects the trial point.
    @test all(isnan, graph(5, 1, false, true, 0, 0.0, -1.0))
    @test all(isnan, BRM._cd_pmf_lognormal(5, 1, false, true, 0, 0.0, -1.0))
end

const FLAT_DATA = let x = collect(1:12) ./ 12
    (; x, y=x .+ cos.(1:12), n=12)
end
flat_gp() = @brm FLAT_DATA begin
    mu ~ 1 + gp(x)
    y .~ Normal.(mu, 0.5)
end
flat_known_gp() = @brm FLAT_DATA begin
    mu ~ 1 + gp(x)
    length_scale(mu, gp(x)) = 0.3
    sd(mu, gp(x)) = 0.7
    y .~ Normal.(mu, 0.5)
end
flat_masses() = @brm FLAT_DATA begin
    mu ~ Normal(0, 1)
    pmf = censored_pmf(LogNormal(mu, 0.6); D=n)
    y .~ Normal.(pmf, 0.5)
end
@testset "both programs of a model: $name" for (name, build, call) in (
        ("exact GP", flat_gp, "lower_cholesky"), ("fixed scales", flat_known_gp, "lower_cholesky"),
        ("daily masses", flat_masses, "logsumexp"))
    rk = RKBRMI(build())
    plan = rk_bound_plan(rk)
    for program in (flatppl_model(rk.model, plan), ReactiveKernels.flatppl_source(rk.model, plan))
        @test occursin(call, program.code)
    end
end

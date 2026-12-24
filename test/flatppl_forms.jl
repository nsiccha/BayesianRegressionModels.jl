# Helpers of the emitted programs that FlatPPL reads in another form than Julia's
# (`ext/rk_flatppl.jl`): the exact GP's latent, against the native function and in both
# programs of a model.
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, Distributions, LinearAlgebra
using ReactiveKernels, ReactiveKernelsPPL
const BRM = BayesianRegressionModels
const FLAT_EXT = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)

@testset "an exact GP's latent" begin
    latent, native = FLAT_EXT._gp_latent_flat, BRM.StatisticalPreparation.gp_chol_latent
    x, z = collect(1:12) ./ 12, sin.(1:12)
    K = [exp(-(a - b)^2 / 0.18) + 1e-6 * (a == b) for a in x, b in x]
    @test latent(K, z) ≈ native(K, z) rtol=1e-12
    # Julia throws where there is no factor, and a program answers NaN.
    @test_throws ArgumentError native(K - 2I, z)
    @test all(isnan, latent(K - 2I, z))
end

const FLAT_DATA = let x = collect(1:12) ./ 12
    (; x, y=x .+ cos.(1:12))
end
flat_gp() = @brm FLAT_DATA begin
    mu ~ 1 + gp(x)
    y .~ Normal.(mu, 0.5)
end
@testset "both programs of a model: exact GP" begin
    rk = RKBRMI(flat_gp())
    plan = rk_bound_plan(rk)
    for program in (flatppl_model(rk.model, plan), ReactiveKernels.flatppl_source(rk.model, plan))
        @test occursin("lower_cholesky", program.code)
    end
end

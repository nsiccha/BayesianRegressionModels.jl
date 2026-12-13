# CAR's separated coordinates are unchanged when its body becomes a law plus
# overlay. A saved optimizer must continue the same random and gradient path.
include(joinpath(@__DIR__, "nlme_svi_fixture.jl"))
using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme
const BRM = BayesianRegressionModels

const CAR_DATA = let rng = Xoshiro(20261202)
    area = repeat(1:12, inner=2)
    (; area, subject=string.(cld.(area, 3)), from=collect(1:11), to=collect(2:12),
        y=0.2 .* randn(rng, length(area)))
end
car_model(data) = @brm data begin
    mu ~ 1 + (1 | subject) + car(area; edges=(from, to), type=:icar)
    y .~ Normal.(mu, 1)
end
const CAR_AD = AutoEnzyme(; mode=Enzyme.Reverse)
const CAR_OPT = (; batch_size=2, window=20, min_windows=6, patience=3,
    polish_windows=4, max_iterations=3000, stationarity=false, centering=nothing)
older(f) = BRM._RKLawEra(7)(f)

@testset "a separated CAR optimizer continues across its law overlay" begin
    legacy = older(() -> brm_nlme_model(RKBRMI(car_model(CAR_DATA); car_units=:subject);
        ad_backend=CAR_AD))
    current = brm_nlme_model(RKBRMI(car_model(CAR_DATA); car_units=:subject);
        ad_backend=CAR_AD)
    stopped = older(() -> brm_svi_fit(legacy; rng=Xoshiro(71), CAR_OPT...,
        stop_after=3, ndraws=0))
    checkpoint = brm_svi_optimizer_checkpoint(stopped)
    @test !BRM._brm_svi_same_binding(current.backend, checkpoint.identity)
    reference = older(() -> brm_svi_resume(legacy, checkpoint; stop_after=3, ndraws=0))
    resumed = brm_svi_resume(current, checkpoint; stop_after=3, ndraws=0)
    @test svi_same_run(brm_svi_optimizer_checkpoint(resumed).run,
        brm_svi_optimizer_checkpoint(reference).run)
    @test BRM._brm_svi_same_binding(current.backend,
        brm_svi_optimizer_checkpoint(resumed).identity)
end

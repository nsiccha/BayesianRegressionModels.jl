# A stratified block's sampled coordinates are unchanged when it is stated as
# its law (law era 9). An SVI optimizer checkpoint written by the non-centred
# spelling (law era 8) must continue the same random and gradient path on this
# BRM. Oracle: the era-8 spelling's own continuation of the same checkpoint.
#
# Run: julia --startup-file=no --project=test test/rk_law_stratified_checkpoints.jl
include(joinpath(@__DIR__, "nlme_svi_fixture.jl"))
using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme
const BRM = BayesianRegressionModels

# Eight subjects in two strata, four Normal observations each.
const STRAT_DATA = let rng = Xoshiro(20261204), N = 8
    (; subject=["s$i" for i in 1:N], stratum=repeat(["u", "v"], inner=N ÷ 2),
        x=[randn(rng, 4) for _ in 1:N], y=[0.5 .* randn(rng, 4) for _ in 1:N])
end
stratified_scalar(data) = @brm data begin
    sigma ~ Exponential(1)
    a ~ 1 + (1 | gr(subject, by=stratum))
    @plate for i in eachindex(a)
        y[i] .~ Normal.(a[i], sigma)
    end
end
stratified_correlated(data) = @brm data begin
    sigma ~ Exponential(1)
    a ~ 1 + (1 | p | gr(subject, by=stratum))
    b ~ 1 + (1 | p | gr(subject, by=stratum))
    @plate for i in eachindex(a)
        y[i] .~ Normal.(a[i] .+ b[i] .* x[i], sigma)
    end
end
const STRAT_AD = AutoEnzyme(; mode=Enzyme.Reverse)
const STRAT_OPT = (; batch_size=2, window=20, min_windows=6, patience=3,
    polish_windows=4, max_iterations=3000, stationarity=false, centering=nothing)
older(f) = BRM._RKLawEra(8)(f)

@testset "a stratified block's optimizer continues across its law overlay: $label" for (label, model) in
        ("one margin" => stratified_scalar, "correlated" => stratified_correlated)
    current = brm_nlme_model(RKBRMI(model(STRAT_DATA)); ad_backend=STRAT_AD)
    # Positive control: this BRM states the block as its law, era 8 did not.
    @test :brm_stratified_group_effects in keys(BRM._rk_retained_program(current.backend).laws)
    legacy = older(() -> brm_nlme_model(RKBRMI(model(STRAT_DATA)); ad_backend=STRAT_AD))
    @test isempty(BRM._rk_retained_program(legacy.backend).laws)
    stopped = older(() -> brm_svi_fit(legacy; rng=Xoshiro(71), STRAT_OPT...,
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

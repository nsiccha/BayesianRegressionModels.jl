# test/rk_law_checkpoints.jl — checkpoints and carried posteriors written by the
# non-centred spelling through 0.2.450, or by an earlier law era since, continue
# on this BRM.
#
# 0.2.451 states Gaussian group-level blocks and plain non-centred completions
# as their law and applies BRM's standard overlay with RKPPL's `merge`
# (src/rk_law_overlay.jl). The program it samples has the same coordinates,
# density and gradient, but its text, and so every checkpoint identity that
# hashes it, differs. BRM builds the same backend in the non-centred spelling,
# compares the checkpoint with that, and continues it on the current backend
# (src/rk_smooth_replay.jl, `_rk_older_spellings`). No coordinate is renamed.
#
# The non-centred spelling is the one `_rk_with_noncentred_bodies` emits:
# statement for statement the program through 0.2.450
# (test/rk_fitted_state_versions.jl). Each checkpoint below is written under it
# and resumed without it. Oracle: the non-centred spelling's own continuation of
# the same checkpoint. The two programs compute the same log density and
# gradient (test/rk_law_overlay.jl), so the continuations are equal.
#
# Run: julia --startup-file=no --project=test test/rk_law_checkpoints.jl [filter]
include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
include(joinpath(@__DIR__, "nlme_svi_fixture.jl"))
include(joinpath(@__DIR__, "nlme_svi_laplace_streaming_fixture.jl"))
using LinearAlgebra, Random, Serialization
const BRM = BayesianRegressionModels

const SVI_OPT = (; batch_size=4, window=20, min_windows=6, patience=3,
    polish_windows=4, max_iterations=3000, stationarity=false, centering=nothing)

noncentred(f) = BRM._rk_with_noncentred_bodies(f)
statements(rk) = BRM._rk_program_statements(BRM._rk_retained_program(rk))
has_overlay(program) = any(startswith("overlay: "), program)

@stestset "the non-centred spelling of a backend is the program through 0.2.450" begin
    data = svi_gauss_data(Xoshiro(1), 8)
    current = RKBRMI(svi_gauss_model(data))
    legacy = noncentred(() -> RKBRMI(svi_gauss_model(data)))
    # Positive control: the model's correlated block is stated as its law.
    @test !isempty(BRM._rk_retained_program(current).laws)
    @test BRM._rk_older_spellings(current) == [BRM._rk_with_noncentred_bodies]
    twin = BRM._rk_older_spelling(current, BRM._rk_with_noncentred_bodies)
    @test statements(twin) == statements(legacy) != statements(current)
    @test has_overlay(statements(current)) && !has_overlay(statements(legacy))
    # Both spellings name every coordinate alike.
    @test isempty(BRM._rk_older_coordinate_names(twin, current))
    # A model with a law block and a smooth term has both spellings, newest first.
    @test BRM._rk_older_spellings(RKBRMI(laplace_window_builder()(laplace_window_data([1, 2, 3])))) ==
        [BRM._rk_with_noncentred_bodies, BRM._rk_with_legacy_smooth]
    # The smooth-term spelling is non-centred too.
    @test !has_overlay(statements(BRM._rk_with_legacy_smooth(() ->
        RKBRMI(svi_gauss_model(data)))))
end

@stestset "an SVI optimizer checkpoint of the non-centred spelling resumes" begin
    data = svi_gauss_data(Xoshiro(1), 8)
    m = noncentred(() -> brm_nlme_model(RKBRMI(svi_gauss_model(data)); ad_backend=NLME_AD))
    stopped = noncentred(() -> brm_svi_fit(m; rng=Xoshiro(102), SVI_OPT..., stop_after=37,
        ndraws=0))
    checkpoint = brm_svi_optimizer_checkpoint(stopped)
    # Positive control: this BRM's own binding of the model is not the checkpoint's.
    @test !BRM._brm_svi_same_binding(RKBRMI(svi_gauss_model(data)), checkpoint.identity)
    # A short continuation is the non-centred spelling's own, step for step.
    short_older = noncentred(() -> brm_svi_resume(m, checkpoint; stop_after=20, ndraws=0))
    short = brm_svi_resume(svi_gauss_model(data), checkpoint; stop_after=20, ndraws=0)
    @test svi_same_run(brm_svi_optimizer_checkpoint(short).run,
        brm_svi_optimizer_checkpoint(short_older).run)
    # Run to the end it is the same run, and its checkpoint is this BRM's.
    whole_older = noncentred(() -> brm_svi_resume(m, checkpoint; ndraws=15))
    whole = brm_svi_resume(svi_gauss_model(data), checkpoint; ndraws=15)
    @test whole.diagnostics.iterations == whole_older.diagnostics.iterations
    @test whole.draws == whole_older.draws
    again = brm_svi_optimizer_checkpoint(whole)
    @test BRM._brm_svi_same_binding(RKBRMI(svi_gauss_model(data)), again.identity)
    @test !hasproperty(again.identity, :older_spelling)
    # An RKBRMI and a prepared BRMNLMEModel resume it too.
    @test brm_svi_resume(RKBRMI(svi_gauss_model(data)), checkpoint; stop_after=0,
        ndraws=0).diagnostics.iterations == 37
    @test brm_svi_resume(brm_nlme_model(RKBRMI(svi_gauss_model(data)); ad_backend=NLME_AD),
        checkpoint; stop_after=0, ndraws=0).diagnostics.iterations == 37
end

@stestset "a non-centred checkpoint of other data is refused as before" begin
    data = svi_gauss_data(Xoshiro(1), 8)
    m = noncentred(() -> brm_nlme_model(RKBRMI(svi_gauss_model(data)); ad_backend=NLME_AD))
    checkpoint = brm_svi_optimizer_checkpoint(noncentred(() -> brm_svi_fit(m;
        rng=Xoshiro(102), SVI_OPT..., stop_after=5, ndraws=0)))
    # The same model on other data: its non-centred binding is not the checkpoint's.
    @test_throws "bound data" brm_svi_resume(svi_gauss_model(svi_gauss_data(Xoshiro(2), 8)),
        checkpoint; ndraws=0)
end

@stestset "a streaming carry of the non-centred spelling continues on a new window" begin
    data, window = svi_gauss_data(Xoshiro(1), 8), svi_gauss_data(Xoshiro(2), 6)
    carry = noncentred(() -> brm_svi_checkpoint(brm_svi_fit(svi_gauss_model(data);
        rng=Xoshiro(11), SVI_OPT..., max_iterations=200, ndraws=0)))
    # Positive control: the carry holds the non-centred program.
    @test !has_overlay(carry.preprocessing.program)
    update(; kwargs...) = brm_svi_fit(carry, svi_gauss_model(window); rng=Xoshiro(12),
        SVI_OPT..., ndraws=0, kwargs...)
    reference = noncentred(() -> update(; stop_after=20))
    fit = update(; stop_after=20)
    @test svi_same_run(brm_svi_optimizer_checkpoint(fit).run,
        brm_svi_optimizer_checkpoint(reference).run)
    # The carry it writes is this BRM's: its program and its source.
    next = brm_svi_checkpoint(fit)
    @test has_overlay(next.preprocessing.program)
    @test next.source_id == BRM._brm_svi_source_id(RKBRMI(svi_gauss_model(window),
        next.preprocessing)) != carry.source_id
    @test next.globals == carry.globals
    # A window's optimizer checkpoint, which holds the non-centred carry, resumes
    # to the window's uninterrupted run.
    stopped = brm_svi_optimizer_checkpoint(noncentred(() -> update(; stop_after=7)))
    resumed = brm_svi_resume(svi_gauss_model(window), stopped; stop_after=13, ndraws=0)
    @test svi_same_run(brm_svi_optimizer_checkpoint(resumed).run,
        brm_svi_optimizer_checkpoint(fit).run)
end

@stestset "a GaussianBlockLaplace carry of the non-centred spelling continues on a new window" begin
    # The fixture's `(1 | probe)` block is stated as its law; its grouped
    # multigroup smooth term is spelled as from 0.2.441, so the carry is not of
    # the smooth-term spelling.
    builder = laplace_window_builder()
    method = GaussianBlockLaplace(averaging_window=3, carry_draws=12, carry_rank=3)
    ad_backend = AutoEnzyme(; mode=Enzyme.Reverse)
    carry = noncentred(() -> brm_svi_checkpoint(brm_svi_fit(builder(laplace_window_data([1, 2, 3]));
        laplace=method, ad_backend, rng=Xoshiro(740), family=LowRankGlobal(2),
        max_iterations=4, ndraws=0)))
    @test !has_overlay(carry.preprocessing.program)
    @test !BRM._rk_older_smooth_program(carry.preprocessing.program)
    update() = brm_svi_fit(carry, builder(laplace_window_data([3, 4]; shift=0.7));
        ad_backend, rng=Xoshiro(741), max_iterations=4, ndraws=3)
    reference = noncentred(update)
    fit = update()
    @test fit.draws == reference.draws
    @test fit.diagnostics.elbo == reference.diagnostics.elbo
    next = brm_svi_checkpoint(fit)
    @test has_overlay(next.preprocessing.program)
    # A source id holds no data, so this BRM's backend of the first window names
    # the current source.
    current = BRM._brm_svi_source_id(RKBRMI(builder(laplace_window_data([1, 2, 3]))))
    @test next.source_id == current != carry.source_id
    # A window's optimizer checkpoint, which holds the non-centred carry, resumes
    # as the non-centred spelling resumes it.
    stopped = brm_svi_optimizer_checkpoint(noncentred(() -> brm_svi_fit(carry,
        builder(laplace_window_data([3, 4]; shift=0.7)); ad_backend, rng=Xoshiro(741),
        max_iterations=4, stop_after=2, ndraws=0)))
    resume() = brm_svi_resume(builder(laplace_window_data([3, 4]; shift=0.7)), stopped;
        ad_backend, ndraws=3)
    resumed_older = noncentred(resume)
    resumed = resume()
    @test resumed.draws == resumed_older.draws
    @test resumed.diagnostics.elbo == resumed_older.diagnostics.elbo
end

# Law era 2 (src/rk_law_overlay.jl) states a one-margin Student-t block and a
# known-correlation block as their law too; era 1 (0.2.451 until era 2) kept their
# non-centred bodies. Each model below has a law of each era, so its era-1
# program differs from both this BRM's and the non-centred one. SVI fits the
# known-correlation model: its estimators own a Gaussian random-effect prior and
# refuse a Student-t block.
svi_student_t_model(data) = @brm data begin
    sigma ~ Exponential(1)
    a ~ 1 + (1 | t | subject)
    ranef(:, t) ~ TDist(4)
    b ~ 1 + (1 | subject)
    @plate for i in eachindex(a)
        y[i] ~ Normal(a[i] .+ b[i] .* x[i], sigma)
    end
end
svi_known_cor_model(data) = @brm data begin
    sigma ~ Exponential(1)
    a ~ 1 + (1 | g | subject)
    b ~ 1 + (1 | g | subject)
    cor(:, g) = [1.0 0.3; 0.3 1.0]
    c ~ 1 + (1 | subject)
    @plate for i in eachindex(a)
        y[i] ~ Normal(a[i] .+ b[i] .* x[i] .+ c[i], sigma)
    end
end
era1(f) = BRM._RKLawEra(1)(f)

@stestset "an SVI optimizer checkpoint of law era 1 resumes" begin
    data = svi_gauss_data(Xoshiro(1), 8)
    current = RKBRMI(svi_known_cor_model(data))
    # Positive control: both older eras write a program of their own.
    @test BRM._rk_older_spellings(current) == [BRM._RKLawEra(1), BRM._rk_with_noncentred_bodies]
    @test statements(era1(() -> RKBRMI(svi_known_cor_model(data)))) != statements(current)
    m = era1(() -> brm_nlme_model(RKBRMI(svi_known_cor_model(data)); ad_backend=NLME_AD))
    checkpoint = brm_svi_optimizer_checkpoint(era1(() -> brm_svi_fit(m; rng=Xoshiro(102),
        SVI_OPT..., stop_after=37, ndraws=0)))
    @test !BRM._brm_svi_same_binding(current, checkpoint.identity)
    short_older = era1(() -> brm_svi_resume(m, checkpoint; stop_after=20, ndraws=0))
    short = brm_svi_resume(svi_known_cor_model(data), checkpoint; stop_after=20, ndraws=0)
    @test svi_same_run(brm_svi_optimizer_checkpoint(short).run,
        brm_svi_optimizer_checkpoint(short_older).run)
    whole = brm_svi_resume(svi_known_cor_model(data), checkpoint; ndraws=15)
    @test BRM._brm_svi_same_binding(RKBRMI(svi_known_cor_model(data)),
        brm_svi_optimizer_checkpoint(whole).identity)
end

@stestset "a streaming carry of law era 1 continues on a new window" begin
    data, window = svi_gauss_data(Xoshiro(1), 8), svi_gauss_data(Xoshiro(2), 6)
    carry = era1(() -> brm_svi_checkpoint(brm_svi_fit(svi_known_cor_model(data);
        rng=Xoshiro(11), SVI_OPT..., max_iterations=200, ndraws=0)))
    # Positive control: the carry holds era 1's program.
    @test BRM._rk_program_law_era(carry.preprocessing.program) == 1
    update(; kwargs...) = brm_svi_fit(carry, svi_known_cor_model(window); rng=Xoshiro(12),
        SVI_OPT..., ndraws=0, kwargs...)
    reference = era1(() -> update(; stop_after=20))
    fit = update(; stop_after=20)
    @test svi_same_run(brm_svi_optimizer_checkpoint(fit).run,
        brm_svi_optimizer_checkpoint(reference).run)
    next = brm_svi_checkpoint(fit)
    @test BRM._rk_program_law_era(next.preprocessing.program) == 2
    @test next.source_id == BRM._brm_svi_source_id(RKBRMI(svi_known_cor_model(window),
        next.preprocessing)) != carry.source_id
end

@stestset "a fitted state of law era 1 replays as this BRM's" begin
    data = svi_gauss_data(Xoshiro(1), 8)
    state = era1(() -> brm_fitted_state(RKBRMI(svi_student_t_model(data))))
    own = brm_fitted_state(RKBRMI(svi_student_t_model(data)))
    # Positive control: era 1 stored another program.
    @test BRM._rk_program_law_era(state.program) == 1
    @test state.program != own.program
    replay = RKBRMI(svi_student_t_model(data), state)
    @test replay.fitted.state.program == own.program
    @test brm_fitted_state(replay).program == own.program
end

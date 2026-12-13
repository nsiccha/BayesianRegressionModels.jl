# test/rk_smooth_checkpoints.jl — checkpoints, carried posteriors and filter
# states written by the smooth-term spelling through 0.2.440 continue on this BRM.
#
# 0.2.441 restructured the program RKBRMI emits for smooth terms
# (src/rk_smooth_program.jl). Every checkpoint identity hashes that program, its
# bound inputs and its coordinate names, so a checkpoint of the older spelling
# no longer matched. BRM now builds the same backend in the older spelling,
# compares the checkpoint with that, and continues it on the current backend
# under the current names (src/rk_smooth_replay.jl).
#
# The older spelling is the one `_rk_with_legacy_smooth` emits: statement for
# statement the program through 0.2.440 (test/rk_fitted_state_smooth_terms.jl).
# Each checkpoint below is written under it and resumed without it. Oracle: the
# older spelling's own continuation of the same checkpoint. The two spellings
# compute the same densities; their reverse-mode gradients agree to rounding
# (relative 1e-15 at some points), so a run agrees to rounding. The older
# spelling writes the HSGP weights non-centred, the current one as their law
# with the standard overlay (law era 3, src/rk_law_overlay.jl), so SVI's
# per-unit gradients round differently even over a short continuation.
#
# Run: julia --startup-file=no --project=test test/rk_smooth_checkpoints.jl [filter]
include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
include(joinpath(@__DIR__, "nlme_svi_fixture.jl"))
include(joinpath(@__DIR__, "nlme_svi_laplace_streaming_fixture.jl"))
using LinearAlgebra, Random, Serialization
const BRM = BayesianRegressionModels

const SVI_OPT = (; batch_size=4, window=20, min_windows=6, patience=3,
    polish_windows=4, max_iterations=3000, stationarity=false, centering=nothing)

older(f) = BRM._rk_with_legacy_smooth(f)

# A subject-level covariate `w` under two smooth terms: `f` is a predictor that
# is one term (it takes the predictor's name from 0.2.441), `c`'s is a term in a
# sum (it keeps its own name, which the first term held before).
smooth_data(rng, N) = merge(svi_gauss_data(rng, N),
    (; w=[0.3 * i + 0.1 * randn(rng) for i in 1:N]))
smooth_model(data) = @brm data begin
    sigma ~ Exponential(1)
    a ~ 1 + (1 | g | subject)
    b ~ 1 + (1 | g | subject)
    f ~ 0 + hsgp(w; k=4)
    c ~ 1 + hsgp(w; k=3)
    @plate for i in eachindex(a)
        y[i] .~ Normal.(a[i] .+ f[i] .+ 0.1 .* c[i] .+ b[i] .* x[i], sigma)
    end
end

@stestset "the older spelling of a backend is the program through 0.2.440" begin
    data = smooth_data(Xoshiro(1), 8)
    current = RKBRMI(smooth_model(data))
    legacy = older(() -> RKBRMI(smooth_model(data)))
    twin = BRM._rk_older_spelling(current, BRM._rk_with_legacy_smooth)
    statements(rk) = BRM._rk_program_statements(BRM._rk_retained_program(rk))
    @test statements(twin) == statements(legacy) != statements(current)
    names = BRM._rk_older_coordinate_names(twin, current)
    # The one-term predictor's term takes the predictor's name, and the term in a
    # sum takes the name the first one held.
    @test names[Symbol("hsgp_w.rho_iso")] === Symbol("f.rho_iso")
    @test names[Symbol("hsgp_w_2.rho_iso")] === Symbol("hsgp_w.rho_iso")
    @test all(name -> get(names, name, name) in BRM._rk_bound_coordinate_names(current),
        BRM._rk_bound_coordinate_names(legacy))
    # A model without a smooth term has no smooth-term spelling.
    @test BRM._rk_with_legacy_smooth in BRM._rk_older_spellings(current)
    @test !(BRM._rk_with_legacy_smooth in BRM._rk_older_spellings(RKBRMI(svi_gauss_model(data))))
end

@stestset "an SVI optimizer checkpoint of the older spelling resumes" begin
    data = smooth_data(Xoshiro(1), 8)
    m = older(() -> brm_nlme_model(RKBRMI(smooth_model(data)); ad_backend=NLME_AD))
    stopped = older(() -> brm_svi_fit(m; rng=Xoshiro(102), SVI_OPT..., stop_after=37, ndraws=0))
    checkpoint = brm_svi_optimizer_checkpoint(stopped)
    # Positive control: this BRM's own binding of the model is not the checkpoint's.
    @test !BRM._brm_svi_same_binding(RKBRMI(smooth_model(data)), checkpoint.identity)
    # A short continuation is the older spelling's own, step for step, to
    # rounding: the variational arrays agree to a few ulp, as in
    # test/rk_law_checkpoints.jl.
    short_older = older(() -> brm_svi_resume(m, checkpoint; stop_after=20, ndraws=0))
    short = brm_svi_resume(smooth_model(data), checkpoint; stop_after=20, ndraws=0)
    a, b = brm_svi_optimizer_checkpoint(short).run, brm_svi_optimizer_checkpoint(short_older).run
    @test a.iteration == b.iteration
    arrays(q) = [getfield(q, n) for n in fieldnames(typeof(q)) if getfield(q, n) isa AbstractArray{<:Real}]
    @test !isempty(arrays(a.q))
    @test all(isapprox.(arrays(a.q), arrays(b.q); rtol=1e-12, atol=1e-14))
    # Run to the end it agrees to rounding, and its checkpoint is this BRM's.
    whole_older = older(() -> brm_svi_resume(m, checkpoint; ndraws=15))
    whole = brm_svi_resume(smooth_model(data), checkpoint; ndraws=15)
    @test whole.diagnostics.iterations == whole_older.diagnostics.iterations
    @test isapprox(whole.draws, whole_older.draws; rtol=1e-10, atol=1e-12)
    again = brm_svi_optimizer_checkpoint(whole)
    @test BRM._brm_svi_same_binding(RKBRMI(smooth_model(data)), again.identity)
    @test !hasproperty(again.identity, :older_spelling)
    # An RKBRMI and a prepared BRMNLMEModel resume it too.
    @test brm_svi_resume(RKBRMI(smooth_model(data)), checkpoint; stop_after=0,
        ndraws=0).diagnostics.iterations == 37
    @test brm_svi_resume(brm_nlme_model(RKBRMI(smooth_model(data)); ad_backend=NLME_AD),
        checkpoint; stop_after=0, ndraws=0).diagnostics.iterations == 37
end

@stestset "a checkpoint of neither spelling is refused as before" begin
    data = smooth_data(Xoshiro(1), 8)
    other = brm_svi_optimizer_checkpoint(brm_svi_fit(svi_gauss_model(data);
        rng=Xoshiro(5), SVI_OPT..., stop_after=5, ndraws=0))
    @test_throws "emitted program" brm_svi_resume(smooth_model(data), other; ndraws=0)
    m = older(() -> brm_nlme_model(RKBRMI(smooth_model(data)); ad_backend=NLME_AD))
    checkpoint = brm_svi_optimizer_checkpoint(older(() -> brm_svi_fit(m; rng=Xoshiro(102),
        SVI_OPT..., stop_after=5, ndraws=0)))
    # The same model on other data: its older spelling's binding is not the checkpoint's.
    @test_throws "bound data" brm_svi_resume(smooth_model(smooth_data(Xoshiro(2), 8)),
        checkpoint; ndraws=0)
end

# Two SVI runs whose spellings differ in an HSGP term (law era 3, BRM 0.2.461)
# take the same steps to rounding: the same iteration, the variational arrays
# equal to a few ulp. The exact `svi_same_run` holds only within one spelling.
function svi_close_run(a, b)
    arrays(q) = [getfield(q, n) for n in fieldnames(typeof(q)) if getfield(q, n) isa AbstractArray{<:Real}]
    a.iteration == b.iteration && !isempty(arrays(a.q)) &&
        all(isapprox.(arrays(a.q), arrays(b.q); rtol=1e-12, atol=1e-14))
end

@stestset "a streaming carry of the older spelling continues on a new window" begin
    data, window = smooth_data(Xoshiro(1), 8), smooth_data(Xoshiro(2), 6)
    carry = older(() -> brm_svi_checkpoint(brm_svi_fit(smooth_model(data); rng=Xoshiro(11),
        SVI_OPT..., max_iterations=200, ndraws=0)))
    # Positive control: the carry holds the older program and its names.
    @test BRM._rk_older_smooth_program(carry.preprocessing.program)
    @test Symbol("hsgp_w_2.rho_iso") in carry.globals
    update(; kwargs...) = brm_svi_fit(carry, smooth_model(window); rng=Xoshiro(12), SVI_OPT...,
        ndraws=0, kwargs...)
    reference = older(() -> update(; stop_after=20))
    fit = update(; stop_after=20)
    @test svi_close_run(brm_svi_optimizer_checkpoint(fit).run,
        brm_svi_optimizer_checkpoint(reference).run)
    # The carry it writes is this BRM's: its program, its source and its names.
    next = brm_svi_checkpoint(fit)
    @test !BRM._rk_older_smooth_program(next.preprocessing.program)
    @test next.source_id == BRM._brm_svi_source_id(RKBRMI(smooth_model(window), next.preprocessing))
    @test Symbol("f.rho_iso") in next.globals && Symbol("hsgp_w.rho_iso") in next.globals
    @test !(Symbol("hsgp_w_2.rho_iso") in next.globals)
    # A window's optimizer checkpoint, which holds the older carry, resumes to the
    # window's uninterrupted run.
    stopped = brm_svi_optimizer_checkpoint(older(() -> update(; stop_after=7)))
    resumed = brm_svi_resume(smooth_model(window), stopped; stop_after=13, ndraws=0)
    @test svi_close_run(brm_svi_optimizer_checkpoint(resumed).run,
        brm_svi_optimizer_checkpoint(fit).run)
    # Another model's window is refused as before.
    @test_throws "model source changed" brm_svi_fit(carry, svi_gauss_model(window);
        SVI_OPT..., ndraws=0)
end

@stestset "a GaussianBlockLaplace carry of the older spelling continues on a new window" begin
    # The fixture's term is grouped, multigroup and in a sum: it keeps its name,
    # and its fitted inputs and the program change.
    builder = laplace_window_builder()
    method = GaussianBlockLaplace(averaging_window=3, carry_draws=12, carry_rank=3)
    ad_backend = AutoEnzyme(; mode=Enzyme.Reverse)
    carry = older(() -> brm_svi_checkpoint(brm_svi_fit(builder(laplace_window_data([1, 2, 3]));
        laplace=method, ad_backend, rng=Xoshiro(740), family=LowRankGlobal(2),
        max_iterations=4, ndraws=0)))
    @test BRM._rk_older_smooth_program(carry.preprocessing.program)
    update() = brm_svi_fit(carry, builder(laplace_window_data([3, 4]; shift=0.7));
        ad_backend, rng=Xoshiro(741), max_iterations=4, ndraws=3)
    reference = older(update)
    fit = update()
    @test fit.draws == reference.draws
    @test fit.diagnostics.elbo == reference.diagnostics.elbo
    next = brm_svi_checkpoint(fit)
    @test !BRM._rk_older_smooth_program(next.preprocessing.program)
    # A source id holds no data (the update's window has a unit the first did
    # not), so this BRM's backend of the first window names the current source.
    current = BRM._brm_svi_source_id(RKBRMI(builder(laplace_window_data([1, 2, 3]))))
    @test next.source_id == current != carry.source_id
    # A window's optimizer checkpoint, which holds the older carry, resumes as the
    # older spelling resumes it.
    stopped = brm_svi_optimizer_checkpoint(older(() -> brm_svi_fit(carry,
        builder(laplace_window_data([3, 4]; shift=0.7)); ad_backend, rng=Xoshiro(741),
        max_iterations=4, stop_after=2, ndraws=0)))
    resume() = brm_svi_resume(builder(laplace_window_data([3, 4]; shift=0.7)), stopped;
        ad_backend, ndraws=3)
    resumed_older = older(resume)
    resumed = resume()
    @test resumed.draws == resumed_older.draws
    @test resumed.diagnostics.elbo == resumed_older.diagnostics.elbo
end

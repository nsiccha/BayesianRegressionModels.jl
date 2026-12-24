# test/rk_jax_delays.jl — parity of the Python/JAX modules of delay distributions
# (`censored_pmf`, `double_interval_censored`, `primary_censored`) with the native
# program. `rk_jax_parity.jl` says what is compared, where and how closely.
#
# This is over half of the compute of the JAX model tests: every compiled form
# compiles loops of up to 512 steps. Run it when `src/censored_delays.jl`, or
# ReactiveKernels' JAX lowering or version, changes.
#
# Run: RK_JAX_PYTHON=<python with jax> [BRM_JAX_REQUIRE=1] julia --project=test test/rk_jax_delays.jl ["part of a testset's name" ...]
include("rk_jax_parity.jl")
include("rkppl_delay_models.jl")

# The daily masses of a sampled delay (`censored_pmf`), as a renewal model's
# delay kernel: a formula prepares the call to the family's positional masses,
# whose source (a loop over the lags) BRM hands to `jax_source`.
@stestset "censored_pmf: daily masses in an assignment" begin
    # Include deep-tail parameter points where linear P(D < D_max) underflows
    # Float64 so eager JAX, jax.jit, jit_args and jax.grad exercise the
    # log-space series, continued fractions and softmax normalisation.
    y = censored_pmf(LogNormal(1.6, 0.4); D = 15) .+ 0.002 .* sin.(1:15)
    rk_ln = RKBRMI(@brm (; y) begin
        mu ~ Normal(1.5, 0.5)
        sigma ~ LogNormal(-0.9, 0.3)
        pmf = censored_pmf(LogNormal(mu, sigma); D = 15)
        y .~ Normal.(pmf, 0.01)
    end)
    check_model(rk_ln; values = (:pmf,), uncompiled = 1:3,
        us = [points(rk_ln)[1], [3.5, log(0.0182)], [1.0, log(50.0)]])
    # The truncation point from data (both direct `D = nlags` and data
    # arithmetic `D = delay_max + 1`, static from RK 0.1.604 on), lag 0 dropped,
    # a two-day primary window.
    g = censored_pmf(Gamma(2.5, 1.6); D = 12, drop_zero = true, primary_window = 2.0) .+
        0.002 .* cos.(1:11)
    rk_gm = RKBRMI(@brm (; g, nlags = 12) begin
        shape ~ LogNormal(1.0, 0.3)
        scale ~ LogNormal(0.5, 0.3)
        pmf = censored_pmf(Gamma(shape, scale); D = nlags, drop_zero = true,
            primary_window = 2.0)
        g .~ Normal.(pmf, 0.01)
    end)
    check_model(rk_gm; values = (:pmf,), uncompiled = 1:3,
        us = [points(rk_gm)[1], [log(200.0), log(20.0)], [log(20.0), log(0.02)]])
    rk_gm_arith = RKBRMI(@brm (; g, delay_max = 11) begin
        shape ~ LogNormal(1.0, 0.3)
        scale ~ LogNormal(0.5, 0.3)
        pmf = censored_pmf(Gamma(shape, scale); D = delay_max + 1, drop_zero = true,
            primary_window = 2.0)
        g .~ Normal.(pmf, 0.01)
    end)
    check_model(rk_gm_arith; values = (:pmf,), us = [points(rk_gm_arith)[1]], uncompiled = ())
    # Unnormalised masses of a Weibull delay (its CDF's incomplete gamma).
    v = censored_pmf(Weibull(1.5, 5.0); D = 10, normalise = false) .+ 0.002 .* sin.(1:10)
    check_model(RKBRMI(@brm (; v) begin
        shape ~ LogNormal(0.4, 0.3)
        scale ~ LogNormal(1.6, 0.3)
        pmf = censored_pmf(Weibull(shape, scale); D = 10, normalise = false)
        v .~ Normal.(pmf, 0.01)
    end); values = (:pmf,))
    # Normalised Weibull masses (`drop_zero = true`) at deep left and right tails.
    w = censored_pmf(Weibull(1.5, 5.0); D = 15, drop_zero = true) .+ 0.002 .* sin.(1:14)
    rk_wb = RKBRMI(@brm (; w) begin
        shape ~ LogNormal(0.4, 1.0)
        scale ~ LogNormal(1.6, 1.0)
        pmf = censored_pmf(Weibull(shape, scale); D = 15, drop_zero = true)
        w .~ Normal.(pmf, 0.01)
    end)
    check_model(rk_wb; values = (:pmf,), uncompiled = 1:2,
        us = [[log(200.0), log(1000.0)], [log(2.0), log(0.1)]])
    # A whole-day shift: a gamma fitted as "serial interval + 6 days", as a
    # generation time on lags 1:51; the shift is a literal and from data.
    s = censored_pmf(Gamma(2.262, 1 / 0.126); D = 52, drop_zero = true, shift = -6) .+
        0.0005 .* sin.(1:51)
    check_model(RKBRMI(@brm (; s) begin
        shape ~ LogNormal(0.8, 0.2)
        scale ~ LogNormal(2.1, 0.2)
        gt = censored_pmf(Gamma(shape, scale); D = 52, drop_zero = true, shift = -6)
        s .~ Normal.(gt, 0.002)
    end); values = (:gt,))
    rk_shift = RKBRMI(@brm (; s, nlags = 52, gt_shift = -6) begin
        shape ~ LogNormal(0.8, 0.2)
        scale ~ LogNormal(2.1, 0.2)
        gt = censored_pmf(Gamma(shape, scale); D = nlags, drop_zero = true, shift = gt_shift)
        s .~ Normal.(gt, 0.002)
    end)
    check_model(rk_shift; values = (:gt,), us = [points(rk_shift)[1]], uncompiled = ())
    # A delay family chosen by integer data (`family_by`): one JAX module serves
    # every choice. EpiNow2's `delay_dist + 1` (0 LogNormal, 1 Gamma with rate),
    # including a negative LogNormal meanlog where the unselected Gamma branch
    # would have a negative shape if evaluated; unused Weibull is not emitted.
    y_epi = censored_pmf(LogNormal(-0.3, 0.5); D = 15) .+ 0.001 .* sin.(1:15)
    epi_delay = @brm begin
        p1 ~ Normal(0.0, 2.0)
        p2 ~ LogNormal(-0.5, 0.4)
        pmf = censored_pmf(family_by(delay_dist + 1, LogNormal(p1, p2), Gamma(p1, 1 / p2));
            D = nlags)
        y_epi .~ Normal.(pmf, 0.01)
    end
    rk_ln = RKBRMI(epi_delay((; y_epi, delay_dist = 0, nlags = 15)))
    rk_ga = RKBRMI(epi_delay((; y_epi, delay_dist = 1, nlags = 15)))
    src_epi = jax_source(rk_ln.model, rk_bound_plan(rk_ln); values = (:pmf,))
    @test src_epi isa JAXSource
    @test !occursin("_cd_pmf_weibull", src_epi.text)
    if brm_jax_require_python()
        us_ln = [[-0.3, log(0.5)], [1.6, log(0.4)]]
        us_ga = [[2.5, log(0.6)], [1.4, log(0.4)]]
        run_epi = run_parity(src_epi,
            [brm_jax_inputs(rk_ln, src_epi), brm_jax_inputs(rk_ga, src_epi)], [us_ln, us_ga])
        @test run_epi.x64_after_import
        check_parity(rk_ln, run_epi, 1, us_ln; values = (:pmf,))
        check_parity(rk_ga, run_epi, 2, us_ga; values = (:pmf,))
    end
    # Three-law `family_by` with shift and drop_zero on one JAX module.
    y3 = censored_pmf(Gamma(2.0, inv(0.5)); D = 12, drop_zero = true, shift = -1) .+
        0.002 .* sin.(1:11)
    three_delay = @brm begin
        a ~ LogNormal(0.5, 0.3)
        b ~ LogNormal(0.0, 0.8)
        pmf = censored_pmf(family_by(dist, LogNormal(a, b), Gamma(a, inv(b)), Weibull(a, b));
            D = nlags, drop_zero = true, shift = gt_shift)
        y3 .~ Normal.(pmf, 0.01)
    end
    rk3 = [RKBRMI(three_delay((; y3, dist = c, nlags = 12, gt_shift = -1))) for c in 1:3]
    src3 = jax_source(rk3[1].model, rk_bound_plan(rk3[1]); values = (:pmf,))
    @test src3 isa JAXSource
    if brm_jax_require_python()
        us3 = [[[0.4, -0.8]], [[0.8, -0.5]], [[0.4, 1.6]]]
        run3 = run_parity(src3, [brm_jax_inputs(r, src3) for r in rk3], us3)
        @test run3.x64_after_import
        for c in 1:3
            check_parity(rk3[c], run3, c, us3[c]; values = (:pmf,))
        end
    end
end

# Hand-written `@rkppl` models pass RK's own `KernelObjectValue` laws to
# `censored_pmf` (RKPPL 0.1.393, RK 0.1.610): verify real Python/JAX parity
# (values, gradients and `:pmf` outputs) for LogNormal, Gamma and Weibull
# against both native `@rkppl` and `censored_pmf(::Distributions.Distribution)`.
@stestset "censored_pmf: RK law values in hand-written @rkppl models" begin
    # The shifted model of `rkppl_delay_models.jl` with its size from data.
    shifted = @rkppl begin
        shape ~ LogNormal(0.8, 0.2)
        scale ~ LogNormal(2.1, 0.2)
        d = Gamma(shape, scale)
        pmf = censored_pmf(d; D = delay_max + 1, drop_zero = true,
            primary_window = 2.0, shift = -6)
        y .~ Normal.(pmf, 0.01)
    end
    (; lognormal, gamma, weibull, shifted_gamma) = RKPPL_DELAYS
    for (label, case, inputs) in (("LogNormal", lognormal, (;)), ("Gamma", gamma, (;)),
            ("Weibull", weibull, (;)),
            ("Gamma shifted + delay_max + 1", (; shifted_gamma..., model = shifted), (; delay_max = 19)))
        @testset "$label" begin
            us = haskey(case, :tail) ? [case.u, case.tail] : [case.u]
            raw = (; inputs..., case.y)
            bound = case.model(; inputs...) | (; case.y)
            built = build_kernel(bound)
            src = jax_source(built, bound; values = (:pmf,))
            @test src isa JAXSource
            sampler = prepare_sampler(built, bound, first(us);
                backend = AutoEnzyme(; mode = Enzyme.Reverse))
            value_and_gradient(u) = (g = similar(u);
                (first(sampler_value_and_gradient!(sampler, g, u)), g))
            reference = native_reference(built, bound, built.layout, value_and_gradient, us;
                values = (:pmf,))
            for (u, n) in zip(us, reference)
                @test n.values[:pmf] ≈ case.pmf(u) rtol = 1e-12
            end
            brm_jax_require_python() || continue
            names = first.(only(f for f in src.functions if f.name == "prepare_data").inputs)
            dataset = NamedTuple{Tuple(Symbol.(names))}(Tuple(getproperty(raw, Symbol(n)) for n in names))
            run = run_parity(src, [dataset], [us]; uncompiled = eachindex(us))
            @test run.x64_after_import
            check_translated(run)
            check_points(run, 1, reference; uncompiled = eachindex(us))
        end
    end
end

# Line-list delays (`double_interval_censored`) whose parameters vary by zone,
# as epidist's `bf(mu ~ 1 + (1 | zone), sigma ~ 1 + (1 | zone))`: the
# observation law's source (`_brm_censored_delay_logpdf` and the family's
# closed forms) is what BRM hands to `jax_source`. Rows reach far into each
# law's tails (delays to 30 days against means of a few days), where the
# incomplete gamma's shape derivative is hardest.
@stestset "double_interval_censored delays by zone" begin
    rng = Xoshiro(41)
    n = 24
    zone = repeat(["A", "B", "C"], n ÷ 3)
    delay = Float64.(rand(rng, 0:30, n))
    pwindow = rand(rng, (1.0, 2.0), n)
    swindow = rand(rng, (1.0, 2.0), n)
    obs_time = [rand(rng) < 0.3 ? Inf : d + s + rand(rng, 0:6) for (d, s) in zip(delay, swindow)]
    df = (; zone, delay, pwindow, swindow, obs_time, w = rand(rng, 1:3, n))
    check_model(RKBRMI(@brm df begin
        mu ~ 1 + (1 | zone)
        log(sigma) ~ 1 + (1 | zone)
        delay .~ weighted.(double_interval_censored.(LogNormal.(mu, sigma),
            Uniform.(0, pwindow), nothing, obs_time, swindow), fweights(w))
    end); values = (:mu, :sigma))
    check_model(RKBRMI(@brm df begin
        log(shape) ~ 1 + (1 | zone)
        log(scale) ~ 1
        delay .~ weighted.(double_interval_censored.(Gamma.(shape, scale),
            Uniform.(0, pwindow), nothing, obs_time, swindow), fweights(w))
    end); values = (:shape,))
    check_model(RKBRMI(@brm df begin
        log(shape) ~ 1
        log(scale) ~ 1 + (1 | zone)
        delay .~ weighted.(double_interval_censored.(Weibull.(shape, scale),
            Uniform.(0, pwindow), nothing, obs_time, swindow), fweights(w))
    end); values = (:scale,))
    # An exact secondary time (no interval) and a primary event that starts
    # before zero (the shifted window), on the density branch of the law.
    exact = (; zone, delay = delay .+ 0.37, p_lo = -pwindow ./ 2, p_hi = pwindow ./ 2)
    check_model(RKBRMI(@brm exact begin
        mu ~ 1 + (1 | zone)
        log(sigma) ~ 1
        delay .~ primary_censored.(LogNormal.(mu, sigma), Uniform.(p_lo, p_hi))
    end))
end

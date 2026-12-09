# primary_censored / double_interval_censored: the Julia law against an
# independent quadrature of the convolution, its tail accuracy, draws, and
# native Enzyme Reverse gradients (the RKBRMI observation law).
#
#     julia --project=test test/censored_delays.jl
using Test, Random, Statistics
using BayesianRegressionModels
using BayesianRegressionModels: censored_delay_logpdf, _cd_lognormal_parts,
    _cd_gamma_parts, _cd_weibull_parts
using Distributions
import Enzyme
using StanBlocks, BridgeStan, LogDensityProblems, ReactiveKernels, ReactiveKernelsPPL, ADTypes
using DifferentiationInterface: AutoEnzyme

# Tanh-sinh (double-exponential) quadrature, generic in the number type (the
# oracle). It converges geometrically also for the endpoint power behaviour of
# a gamma or Weibull CDF with shape < 1 (F(t) ~ t^k near 0). Nodes near an end
# are placed through exp() so `b - t` and `t - a` keep full precision.
function tanh_sinh(f, a, b; h=1 / 128, smax=4.5)
    T = typeof(float(a))
    h, half = T(h), (b - a)
    total = zero(T)
    for s in -smax:Float64(h):smax
        v = T(pi) / 2 * sinh(T(s))
        e = exp(-2v)
        t = a + half / (1 + e)                        # a + (b - a)(1 + tanh v)/2
        weight = T(pi) / 2 * cosh(T(s)) / cosh(v)^2   # dx/ds of tanh(pi/2 sinh s)
        (t <= a || t >= b) && continue
        total += weight * f(t)
    end
    h * half / 2 * total
end

# The oracle: F_pc(d) = (1/w) ∫_{max(d-w,0)}^{d} F(t) dt, quadrature of the
# delay's CDF only — none of the closed-form partial expectations.
oracle_cdf(dist, d, w) = d <= 0 ? zero(d) :
    tanh_sinh(t -> cdf(dist, t), max(d - w, zero(d)), d) / w
# ∫_l^u of the density (F(t) - F(t - w)) / w: the probability of [l, u].
oracle_mass(dist, l, u, w) =
    tanh_sinh(t -> (cdf(dist, t) - cdf(dist, t - w)) / w, l, u)

@testset "censored delays" begin
    @testset "CDF and survival match the quadrature oracle" begin
        setprecision(BigFloat, 256) do
            cases = [
                (LogNormal(1.8, 0.5), _cd_lognormal_parts, (1.8, 0.5)),
                (LogNormal(0.2, 1.3), _cd_lognormal_parts, (0.2, 1.3)),
                (Weibull(1.7, 6.0), _cd_weibull_parts, (1.7, 6.0)),
                (Weibull(0.6, 2.0), _cd_weibull_parts, (0.6, 2.0)),
            ]
            for (dist, parts, (a, b)) in cases, w in (1.0, 2.5), d in (0.3, 1.0, 2.7, 6.0, 15.0)
                big_dist = typeof(dist).name.wrapper(BigFloat(a), BigFloat(b))
                want = oracle_cdf(big_dist, BigFloat(d), BigFloat(w))
                got = BayesianRegressionModels._cd_cdf(parts, d, w, a, b)
                @test got ≈ Float64(want) rtol = 1e-11 atol = 1e-300
                surv = BayesianRegressionModels._cd_ccdf(parts, d, w, a, b)
                @test surv ≈ Float64(1 - want) rtol = 1e-9 atol = 1e-300
            end
        end
        # Gamma: Float64 oracle (SpecialFunctions has no BigFloat incomplete gamma).
        for (k, θ) in ((2.0, 2.5), (0.7, 4.0)), w in (1.0, 2.5), d in (0.3, 2.7, 6.0, 15.0)
            want = oracle_cdf(Gamma(k, θ), d, w)
            @test BayesianRegressionModels._cd_cdf(_cd_gamma_parts, d, w, k, θ) ≈ want rtol = 1e-9
        end
    end

    @testset "interval probabilities stay accurate in the upper tail" begin
        setprecision(BigFloat, 256) do
            mu, sigma, w = 1.8, 0.5, 1.0
            for y in (5.0, 20.0, 40.0, 60.0)
                want = oracle_mass(LogNormal(BigFloat(mu), BigFloat(sigma)),
                    BigFloat(y), BigFloat(y + 1), BigFloat(w))
                got = censored_delay_logpdf(_cd_lognormal_parts, y, w, 0.0, Inf, 1.0, mu, sigma)
                @test got ≈ Float64(log(want)) rtol = 1e-7
            end
        end
    end

    @testset "double_interval_censored: truncation, windows, shifted primary" begin
        d = double_interval_censored(LogNormal(1.6, 0.5); primary_event=Uniform(0, 1),
            upper=12.0, interval=1.0)
        F(x) = cdf(primary_censored(LogNormal(1.6, 0.5), Uniform(0, 1)), x)
        @test logpdf(d, 4.0) ≈ log((F(5.0) - F(4.0)) / F(12.0)) rtol = 1e-12
        @test logpdf(d, 11.5) == -Inf          # window ends past the truncation bound
        # A primary window [2, 3] is the [0, 1] window shifted by 2.
        shifted = double_interval_censored(LogNormal(1.6, 0.5);
            primary_event=Uniform(2, 3), upper=14.0, interval=1.0)
        @test logpdf(shifted, 6.0) ≈ logpdf(d, 4.0) rtol = 1e-12
        # No secondary window: the truncated density.
        exact = double_interval_censored(LogNormal(1.6, 0.5); primary_event=Uniform(0, 2), upper=10.0)
        pc = primary_censored(LogNormal(1.6, 0.5), Uniform(0, 2))
        @test logpdf(exact, 3.0) ≈ logpdf(pc, 3.0) - log(cdf(pc, 10.0)) rtol = 1e-12
        # The density integrates to one and is the derivative of the CDF.
        # (split at the window width, where the density's derivative jumps)
        @test tanh_sinh(x -> pdf(pc, x), 0.0, 2.0) + tanh_sinh(x -> pdf(pc, x), 2.0, 60.0) +
              ccdf(pc, 60.0) ≈ 1 rtol = 1e-10
        @test (cdf(pc, 3.0 + 1e-6) - cdf(pc, 3.0 - 1e-6)) / 2e-6 ≈ pdf(pc, 3.0) rtol = 1e-6
        @test_throws ArgumentError primary_censored(Normal(0, 1), Uniform(0, 1))
        @test_throws ArgumentError double_interval_censored(LogNormal(0, 1); lower=3, upper=2)
    end

    @testset "draws" begin
        rng = Xoshiro(1)
        pc = primary_censored(LogNormal(1.6, 0.5), Uniform(0, 2))
        x = [rand(rng, pc) for _ in 1:200_000]
        @test mean(x) ≈ mean(LogNormal(1.6, 0.5)) + 1 rtol = 0.01
        @test mean(x .<= 5) ≈ cdf(pc, 5.0) atol = 0.005
        d = double_interval_censored(LogNormal(1.6, 0.5); primary_event=Uniform(0, 1),
            upper=8.0, interval=1.0)
        y = [rand(rng, d) for _ in 1:100_000]
        @test all(v -> isinteger(v) && 0 <= v <= 7, y)
        @test mean(y .== 4) ≈ exp(logpdf(d, 4.0)) atol = 0.005
    end

    @testset "native Enzyme Reverse gradients" begin
        fd(f, x; h=1e-6) = (f(x + h) - f(x - h)) / 2h
        for (parts, a, b) in ((_cd_lognormal_parts, 1.8, 0.5),
                              (_cd_weibull_parts, 1.7, 6.0),
                              (_cd_gamma_parts, 2.0, 2.5))
            f(a, b) = censored_delay_logpdf(parts, 4.0, 1.0, 0.0, 20.0, 1.0, a, b)
            grad = Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active,
                Enzyme.Active(a), Enzyme.Active(b))[1]
            @test grad[1] ≈ fd(x -> f(x, b), a) rtol = 1e-6
            @test grad[2] ≈ fd(x -> f(a, x), b) rtol = 1e-6
        end
    end

    @testset "censored_pmf: daily masses" begin
        # R primarycensored 1.6.0, `dpcens(0:14, pdist, pwindow = 1, swindow = 1,
        # D = 15)`: the masses EpiNow2 computes at delay_max = 14.
        reference = [
            (LogNormal(1.6, 0.4), [2.6396061748009038e-06, 0.0028637103647599889,
                0.045962792518219171, 0.14727620254378507, 0.20985404913869274,
                0.19736244785069437, 0.14892357970605818, 0.099516874601724634,
                0.062091161984877699, 0.037271383781535904, 0.021910730696072286,
                0.01275332360063298, 0.007400698639805906, 0.0043006035005514172,
                0.0025098014664148532]),
            (Gamma(2.5, 1 / 0.6), [0.017384808692935714, 0.10965797898979246,
                0.17414653868205093, 0.17846762683575285, 0.1522438516631559,
                0.11748987019431373, 0.085123784953128612, 0.059054774921623324,
                0.039692253015694998, 0.026042190521112417, 0.016764853594155523,
                0.010628179906918731, 0.0066530967823283157, 0.0041207923648299821,
                0.0025293988822065105]),
            (Weibull(1.5, 5.0), [0.035052102154140181, 0.11858173694853322,
                0.14627911797967216, 0.14595117754268785, 0.13165490804556274,
                0.11107045012112531, 0.089050443968960016, 0.068475174694977547,
                0.050799594590516882, 0.036510069852755025, 0.02549866320919859,
                0.017345945691565268, 0.011515165639852597, 0.0074713923865235609,
                0.0047440571739290503]),
        ]
        for (dist, want) in reference
            pmf = censored_pmf(dist; D=15)
            @test length(pmf) == 15
            @test all(isapprox.(pmf, want; rtol=1e-10, atol=1e-13))
            @test sum(pmf) ≈ 1 rtol = 1e-14
            # The masses `double_interval_censored` observes, lag by lag.
            law = double_interval_censored(dist; upper=15, interval=1)
            @test all(isapprox.(pmf, pdf.(law, 0:14); rtol=1e-13))
        end

        # A wider primary window, the unconditional masses and the deep tail,
        # against the 256-bit quadrature of the convolution. The quadrature is
        # split at the window width, where the density's derivative jumps
        # (unboundedly, for a shape below 1).
        split_mass(dist, l, u, w) = l < w < u ?
            oracle_mass(dist, l, w, w) + oracle_mass(dist, w, u, w) : oracle_mass(dist, l, u, w)
        setprecision(BigFloat, 256) do
            for (dist, w, D) in ((LogNormal(1.8, 0.5), 2.5, 12), (Weibull(3.0, 8.0), 1.0, 26),
                                 (Weibull(0.6, 2.0), 1.5, 10))
                big = typeof(dist).name.wrapper(BigFloat.(params(dist))...)
                want = [split_mass(big, BigFloat(k), BigFloat(k + 1), BigFloat(w)) for k in 0:D-1]
                got = censored_pmf(dist; D, primary_window=w, normalise=false)
                @test all(isapprox.(got, Float64.(want); rtol=1e-11))
            end
        end

        # drop_zero: lags 1:D-1, renormalised; normalise = false keeps P(lag).
        dist = Gamma(6.5, 0.62)
        full = censored_pmf(dist; D=14, normalise=false)
        @test sum(full) ≈ cdf(primary_censored(dist, Uniform(0, 1)), 14.0) rtol = 1e-14
        gen = censored_pmf(dist; D=14, drop_zero=true)
        @test length(gen) == 13
        @test gen ≈ full[2:end] ./ sum(full[2:end]) rtol = 1e-13
        @test censored_pmf(dist; D=14, drop_zero=true, normalise=false) ≈ full[2:end] rtol = 1e-14
        @test censored_pmf(dist; D=1) == [1.0]

        @test_throws r"`D = 0` leaves no lag" censored_pmf(dist; D=0)
        @test_throws r"`drop_zero = true` needs `D >= 2`" censored_pmf(dist; D=1, drop_zero=true)
        @test_throws r"integer number of days" censored_pmf(dist; D=14.0)
        @test_throws r"`primary_window` must be positive" censored_pmf(dist; D=14, primary_window=0)
        @test_throws r"LogNormal, Gamma or Weibull" censored_pmf(Exponential(2.0); D=14)
    end

    @testset "censored_pmf: Enzyme Reverse gradients" begin
        fd(f, x; h=1e-6) = (f(x + h) - f(x - h)) / 2h
        weights = collect(range(0.3, 2.0; length=15))
        for (law, a, b) in ((LogNormal, 1.6, 0.4), (Gamma, 2.5, 1 / 0.6), (Weibull, 1.5, 5.0))
            f(a, b, w) = sum(weights .* log.(censored_pmf(law(a, b); D=15, primary_window=w)))
            grad = Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active,
                Enzyme.Active(a), Enzyme.Active(b), Enzyme.Active(1.3))[1]
            @test grad[1] ≈ fd(x -> f(x, b, 1.3), a) rtol = 1e-6
            @test grad[2] ≈ fd(x -> f(a, x, 1.3), b) rtol = 1e-6
            @test grad[3] ≈ fd(x -> f(a, b, x), 1.3) rtol = 1e-6
        end
    end

    @testset "both backends observe the same law" begin
        df = (; delay=[3.0, 4.0, 4.0, 9.0, 7.0, 5.0, 2.0, 0.0, 12.0],
                pwindow=[1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0],
                obs_time=[9.0, 6.0, 9.0, 18.0, 10.0, 12.0, 5.0, 3.0, Inf],
                n=[3, 1, 2, 1, 4, 2, 1, 1, 2], count=[3, 1, 2, 1, 4, 2, 1, 1, 2])
        families = [
            (:LogNormal, (m, s) -> LogNormal(m, s), [(1.6, log(0.5)), (1.2, -0.2), (2.1, -1.1)]),
            (:Gamma, (k, θ) -> Gamma(k, θ), [(log(2.5), log(2.0)), (log(1.3), log(4.0))]),
            (:Weibull, (k, λ) -> Weibull(k, λ), [(log(1.7), log(6.0)), (log(0.9), log(4.0))]),
        ]
        ad = AutoEnzyme(; mode=Enzyme.Reverse)
        for (family, law, points) in families
            builder = if family === :LogNormal
                @brm begin
                    mu ~ 1
                    log(sigma) ~ 1
                    effect(mu, Intercept) ~ Normal(1.0, 1.0)
                    effect(sigma, Intercept) ~ Normal(-0.7, 0.4)
                    delay ~ weighted(double_interval_censored(LogNormal(mu, sigma);
                        primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0),
                        fweights(n))
                end
            elseif family === :Gamma
                @brm begin
                    log(shape) ~ 1
                    log(scale) ~ 1
                    effect(shape, Intercept) ~ Normal(0.5, 1.0)
                    effect(scale, Intercept) ~ Normal(1.0, 1.0)
                    delay ~ weighted(double_interval_censored(Gamma(shape, scale);
                        primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0),
                        fweights(n))
                end
            else
                @brm begin
                    log(shape) ~ 1
                    log(scale) ~ 1
                    effect(shape, Intercept) ~ Normal(0.5, 1.0)
                    effect(scale, Intercept) ~ Normal(1.0, 1.0)
                    delay ~ weighted(double_interval_censored(Weibull(shape, scale);
                        primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0),
                        fweights(n))
                end
            end
            brmi = builder(df)
            prior = family === :LogNormal ? (Normal(1.0, 1.0), Normal(-0.7, 0.4)) :
                (Normal(0.5, 1.0), Normal(1.0, 1.0))
            # The model's log density at (a, log b): `mu`/`log(sigma)` (LogNormal),
            # `log(shape)`/`log(scale)` (Gamma, Weibull), from the Julia law alone.
            function oracle(x)
                a = family === :LogNormal ? x[1] : exp(x[1])
                b = exp(x[2])
                d = [double_interval_censored(law(a, b); primary_event=Uniform(0, w),
                         upper=u, interval=1.0) for (w, u) in zip(df.pwindow, df.obs_time)]
                sum(df.n .* logpdf.(d, df.delay)) + logpdf(prior[1], x[1]) + logpdf(prior[2], x[2])
            end
            fd(x, i; h=1e-6) = (oracle(setindex!(copy(x), x[i] + h, i)) -
                                oracle(setindex!(copy(x), x[i] - h, i))) / 2h
            @testset "$family on SBBRMI" begin
                sb = SBBRMI(brmi; mod=@__MODULE__)
                @test occursin("brm_censored_delay", string(StanBlocks.stan_code(sb)))
                problem = stan_instantiate(sb)
                names = BridgeStan.param_unc_names(problem.model)
                order = occursin("sigma", names[1]) || occursin("scale", names[1]) ? [2, 1] : [1, 2]
                offsets = Float64[]
                for x in points
                    u = zeros(2); u[order] = collect(x)
                    v, g = LogDensityProblems.logdensity_and_gradient(problem, u)
                    push!(offsets, v - oracle(collect(x)))
                    @test g[order] ≈ [fd(collect(x), 1), fd(collect(x), 2)] rtol = 1e-6
                end
                # `~` drops the two normal priors' normalising constants.
                @test maximum(offsets) - minimum(offsets) < 1e-9
            end
            @testset "$family on RKBRMI" begin
                rk = RKBRMI(brmi)
                problem = rk_logdensity_problem(rk; ad_backend=ad)
                names = string.(coordinate_names(build_kernel(rk_bound_plan(rk)).layout))
                order = occursin("sigma", names[1]) || occursin("scale", names[1]) ? [2, 1] : [1, 2]
                for x in points
                    u = zeros(2); u[order] = collect(x)
                    v, g = LogDensityProblems.logdensity_and_gradient(problem, u)
                    @test v ≈ oracle(collect(x)) rtol = 1e-10
                    @test g[order] ≈ [fd(collect(x), 1), fd(collect(x), 2)] rtol = 1e-6
                end
            end
        end
    end

    @testset "censored_pmf in an @brm assignment" begin
        # The daily masses of a sampled delay, observed with noise, as a
        # renewal model's delay kernel enters it: both backends against the
        # Julia function at (mu, log sigma).
        y = censored_pmf(LogNormal(1.6, 0.4); D=15) .+ 0.002 .* sin.(1:15)
        builder = @brm begin
            mu ~ Normal(1.5, 0.5)
            sigma ~ LogNormal(-0.9, 0.3)
            pmf = censored_pmf(LogNormal(mu, sigma); D = 15)
            y .~ Normal.(pmf, 0.01)
        end
        brmi = builder((; y))
        # sigma's LogNormal prior with its log Jacobian is Normal(-0.9, 0.3) at log sigma.
        oracle(x) = sum(logpdf.(Normal.(censored_pmf(LogNormal(x[1], exp(x[2])); D=15), 0.01), y)) +
            logpdf(Normal(1.5, 0.5), x[1]) + logpdf(Normal(-0.9, 0.3), x[2])
        fd(x, i; h=1e-6) = (oracle(setindex!(copy(x), x[i] + h, i)) -
                            oracle(setindex!(copy(x), x[i] - h, i))) / 2h
        points = [[1.6, log(0.4)], [1.3, -0.7], [1.9, -1.2]]
        @testset "SBBRMI" begin
            sb = SBBRMI(brmi; mod=@__MODULE__)
            @test occursin("brm_censored_pmf", string(StanBlocks.stan_code(sb)))
            problem = stan_instantiate(sb)
            @test BridgeStan.param_unc_names(problem.model) == ["mu", "sigma"]
            offsets = Float64[]
            for x in points
                v, g = LogDensityProblems.logdensity_and_gradient(problem, x)
                push!(offsets, v - oracle(x))
                @test g ≈ [fd(x, 1), fd(x, 2)] rtol = 1e-6
            end
            # `~` drops the normal densities' normalising constants.
            @test maximum(offsets) - minimum(offsets) < 1e-9
        end
        @testset "RKBRMI" begin
            rk = RKBRMI(brmi)
            # The program calls the family's positional masses, whose source
            # BRM hands to RK's JAX and C++ emitters.
            @test occursin("_cd_pmf_lognormal", string(rkppl_model(rk)))
            problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
            @test string.(coordinate_names(build_kernel(rk_bound_plan(rk)).layout)) == ["mu", "sigma"]
            for x in points
                v, g = LogDensityProblems.logdensity_and_gradient(problem, x)
                @test v ≈ oracle(x) rtol = 1e-10
                @test g ≈ [fd(x, 1), fd(x, 2)] rtol = 1e-6
            end
            # `cpp_source` asks source providers from ReactiveKernels 0.1.601
            # on (the JAX module's parity: test/rk_jax_models.jl).
            plan = rk_bound_plan(rk)
            @test jax_source(rk.model, plan) isa ReactiveKernels.JAXSource
            if pkgversion(ReactiveKernels) >= v"0.1.601"
                @test occursin("log_density", string(cpp_source(rk.model, plan; name = :log_density)))
            end
        end
        @testset "a truncation point from data, lag 0 dropped" begin
            g = censored_pmf(Gamma(2.5, 1.6); D=12, drop_zero=true, primary_window=2.0) .+
                0.002 .* cos.(1:11)
            data_builder = @brm begin
                shape ~ LogNormal(1.0, 0.3)
                scale ~ LogNormal(0.5, 0.3)
                pmf = censored_pmf(Gamma(shape, scale); D = nlags, drop_zero = true,
                    primary_window = 2.0)
                g .~ Normal.(pmf, 0.01)
            end
            data_brmi = data_builder((; g, nlags=12))
            # At (log shape, log scale), the priors with their log Jacobians. The
            # names differ from the enclosing testset's: a local function of the
            # same name would redefine its `oracle`.
            data_oracle(x) = sum(logpdf.(Normal.(censored_pmf(Gamma(exp(x[1]), exp(x[2])); D=12,
                    drop_zero=true, primary_window=2.0), 0.01), g)) +
                logpdf(Normal(1.0, 0.3), x[1]) + logpdf(Normal(0.5, 0.3), x[2])
            xs = [[log(2.5), log(1.6)], [0.7, 0.2], [1.2, 0.7]]
            sb = stan_instantiate(SBBRMI(data_brmi; mod=@__MODULE__))
            offsets = [LogDensityProblems.logdensity(sb, x) - data_oracle(x) for x in xs]
            @test maximum(offsets) - minimum(offsets) < 1e-9
            rk = rk_logdensity_problem(RKBRMI(data_brmi); ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
            @test [LogDensityProblems.logdensity(rk, x) for x in xs] ≈ data_oracle.(xs) rtol = 1e-10
        end
    end

    @testset "exact secondary times and row checks" begin
        df = (; delay=[3.2, 4.7, 1.1], pwindow=[1.0, 2.0, 1.0])
        brmi = @brm df begin
            mu ~ 1
            log(sigma) ~ 1
            delay ~ primary_censored(LogNormal(mu, sigma), Uniform(0, pwindow))
        end
        rk = RKBRMI(brmi)
        problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        u = [1.4, -0.5]
        names = string.(coordinate_names(build_kernel(rk_bound_plan(rk)).layout))
        uu = occursin("sigma", names[1]) ? reverse(u) : u
        prior_part = LogDensityProblems.logdensity(problem, uu) -
            sum(logpdf.(primary_censored.(LogNormal(1.4, exp(-0.5)), Uniform.(0, df.pwindow)), df.delay))
        @test isfinite(prior_part)
        @test occursin("brm_censored_delay", string(StanBlocks.stan_code(SBBRMI(brmi; mod=@__MODULE__))))
        bad = (; delay=[3.0, 8.5], obs_time=[9.0, 9.0])
        builder = @brm begin
            mu ~ 1
            log(sigma) ~ 1
            delay ~ double_interval_censored(LogNormal(mu, sigma); upper=obs_time, interval=1.0)
        end
        @test_throws r"outside the truncation bounds" SBBRMI(builder(bad); mod=@__MODULE__)
        @test_throws r"outside the truncation bounds" RKBRMI(builder(bad))
        @test_throws r"LogNormal`, `Gamma` or `Weibull`" SBBRMI((@brm (; y=[1.0]) begin
            mu ~ 1
            y ~ primary_censored(Normal(mu, 1.0), Uniform(0, 1))
        end); mod=@__MODULE__)
    end
end

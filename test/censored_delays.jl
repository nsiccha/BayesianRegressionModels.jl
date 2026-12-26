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
import Enzyme, SpecialFunctions
using StanBlocks, BridgeStan, LogDensityProblems, ReactiveKernels, ReactiveKernelsPPL, ADTypes
using ReactiveKernelsJAX, ReactiveKernelsCpp
using ReactiveKernelsDistributionKernels: DistributionKernelSources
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
        # Positional methods match `(dist, primary_event, lower, upper, interval)`,
        # keeping trailing scalar slots as keywords and defaulting `primary_event=nothing`
        # to `Uniform(0, 1)`, so plain Julia broadcasting works directly.
        @test double_interval_censored(LogNormal(1.6, 0.5), Uniform(0, 1), nothing, 12.0, 1.0) == d
        @test double_interval_censored(LogNormal(1.6, 0.5), Uniform(0, 1), nothing, 12.0; interval=1.0) == d
        @test double_interval_censored(LogNormal(1.6, 0.5), nothing, nothing, 12.0; interval=1.0) == d
        @test double_interval_censored(LogNormal(1.6, 0.5), Uniform(0, 2); upper=10.0) == exact
        @test double_interval_censored(LogNormal(1.6, 0.5), Uniform(2, 3), -Inf; upper=14.0, interval=1.0) == shifted
        @test double_interval_censored(LogNormal(1.6, 0.5); primary_event=nothing, upper=12.0, interval=1.0) == d
        @test_throws MethodError double_interval_censored(LogNormal(1.6, 0.5), Uniform(0, 1); primary_event=Uniform(0, 2))
        @test_throws MethodError double_interval_censored(LogNormal(1.6, 0.5), Uniform(0, 1), nothing, 12.0; upper=10.0)
        pws = [1.0, 2.0, 1.0]
        ups = [9.0, 12.0, Inf]
        sws = [1.0, 2.0, 1.0]
        ys = [3.0, 4.0, 5.0]
        @test logpdf.(double_interval_censored.(LogNormal(1.6, 0.5), Uniform.(0, pws), nothing, ups, sws), ys) ==
              [logpdf(double_interval_censored(LogNormal(1.6, 0.5);
                  primary_event=Uniform(0, w), upper=u, interval=s), y)
               for (w, u, s, y) in zip(pws, ups, sws, ys)]
        @test logpdf.(double_interval_censored.(LogNormal(1.6, 0.5), nothing, nothing, ups; interval=1.0), ys) ==
              [logpdf(double_interval_censored(LogNormal(1.6, 0.5); upper=u, interval=1.0), y)
               for (u, y) in zip(ups, ys)]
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

    # R primarycensored 1.6.0, `dpcens(0:14, pdist, pwindow = 1, swindow = 1,
    # D = 15)`: the masses EpiNow2 computes at delay_max = 14.
    primarycensored_ref = [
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

    @testset "censored_pmf: daily masses" begin
        for (dist, want) in primarycensored_ref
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

    @testset "censored_pmf: deep tails (underflowing total mass)" begin
        # 512-bit BigFloat closed-form oracles (no Float64 underflow) for deep
        # left and right tails across all three families.
        big_norm_cdf(x::BigFloat) = SpecialFunctions.erfc(-x / sqrt(BigFloat(2))) / 2
        big_ln_G(x::BigFloat, m::BigFloat, s::BigFloat) = x <= 0 ? zero(x) :
            x * big_norm_cdf((log(x) - m) / s) - exp(m + s^2 / 2) * big_norm_cdf((log(x) - m - s^2) / s)
        big_ln_H(x::BigFloat, m::BigFloat, s::BigFloat) = x <= 0 ? exp(m + s^2 / 2) - x :
            exp(m + s^2 / 2) * big_norm_cdf((m + s^2 - log(x)) / s) - x * big_norm_cdf((m - log(x)) / s)
        function big_gamma_p(a::BigFloat, z::BigFloat)
            term = inv(a); s = term
            for n in 1:2000
                term *= z / (a + n); s += term
                abs(term) <= abs(s) * eps(BigFloat) * 4 && break
            end
            exp(a * log(z) - z - SpecialFunctions.loggamma(a)) * s
        end
        function big_gamma_q(a::BigFloat, z::BigFloat)
            z <= a + 1 && return 1 - big_gamma_p(a, z)
            f = z + 1 - a; c = BigFloat(1e300); d = inv(f); h = d
            for k in 1:400
                num = k * (a - k); f += 2
                d = inv(f + num * d); c = f + num / c
                delta = d * c; h *= delta
                k > a + 2 && abs(delta - 1) < eps(BigFloat) * 100 && break
            end
            exp(a * log(z) - z - SpecialFunctions.loggamma(a)) * h
        end
        big_gamma_G(x::BigFloat, a::BigFloat, b::BigFloat) = x <= 0 ? zero(x) :
            x * big_gamma_p(a, x / b) - a * b * big_gamma_p(a + 1, x / b)
        big_gamma_H(x::BigFloat, a::BigFloat, b::BigFloat) = x <= 0 ? a * b - x :
            b * (a * big_gamma_q(a + 1, x / b) - (x / b) * big_gamma_q(a, x / b))
        big_weibull_G(x::BigFloat, k::BigFloat, lam::BigFloat) = x <= 0 ? zero(x) : begin
            u = (x / lam)^k
            x * (1 - exp(-u)) - lam * exp(SpecialFunctions.loggamma(1 + 1 / k)) * big_gamma_p(1 + 1 / k, u)
        end
        big_weibull_H(x::BigFloat, k::BigFloat, lam::BigFloat) = x <= 0 ?
            lam * exp(SpecialFunctions.loggamma(1 + 1 / k)) - x :
            lam * exp(SpecialFunctions.loggamma(1 + 1 / k)) * big_gamma_q(1 / k, (x / lam)^k)

        function big_pmf_left(Gfn, a, b, D, w, dz)
            first_lag = dz ? 1 : 0
            F(d) = d <= 0 ? zero(BigFloat) : (Gfn(d, a, b) - Gfn(d - w, a, b)) / w
            raw = [F(BigFloat(lag + 1)) - F(BigFloat(lag)) for lag in first_lag:(D - 1)]
            raw ./ sum(raw)
        end
        function big_pmf_right(Hfn, a, b, D, w, dz)
            first_lag = dz ? 1 : 0
            S(d) = (Hfn(d - w, a, b) - Hfn(d, a, b)) / w
            raw = [S(BigFloat(lag)) - S(BigFloat(lag + 1)) for lag in first_lag:(D - 1)]
            raw ./ sum(raw)
        end

        # Far left tail where P(D < D_max) underflows Float64 (< 1e-308) on all
        # three families (including the EpiNow2 snag reproducer cases).
        left_cases = [
            (Gamma(200.0, 1 / 0.05), big_gamma_G, 15, 1.0),
            (Gamma(200.0, 1 / 0.05), big_gamma_G, 31, 1.0),
            (Gamma(200.0, 1 / 0.09369087114301923), big_gamma_G, 15, 1.0),
            (LogNormal(3.1785714285714284, 0.01), big_ln_G, 15, 1.0),
            (LogNormal(3.5, 0.01), big_ln_G, 15, 1.0),
            (LogNormal(3.5, 0.0182), big_ln_G, 15, 1.0),
            (LogNormal(1.0, 50.0), big_ln_G, 15, 1.3),
            (Weibull(200.0, 1000.0), big_weibull_G, 15, 1.0),
            (Gamma(200.0, 1 / 0.05), big_gamma_G, 15, 2.5),
            (LogNormal(3.5, 0.01), big_ln_G, 15, 2.5),
            (Weibull(200.0, 1000.0), big_weibull_G, 15, 2.5),
        ]
        setprecision(BigFloat, 512) do
            # Recurrence-based Gamma partial integrals: independent incomplete
            # gamma evaluations at a and a+1, including cancellation, the mean,
            # and both underflowing tails. Check derivatives as well as values.
            for a in (0.1, 0.7, 1.0, 2.5, 20.0, 200.0),
                z in (0.001, 0.1, 0.5a, a, a + 1, 2a, a + 80)
                b = 1.7
                q = z * b
                for (fn, oracle) in (
                    (BayesianRegressionModels._cd_log_G_gamma, big_gamma_G),
                    (BayesianRegressionModels._cd_log_H_gamma, big_gamma_H),
                )
                    Q, A, B = BigFloat(q), BigFloat(a), BigFloat(b)
                    want = log(oracle(Q, A, B))
                    @test fn(q, a, b) ≈ Float64(want) atol = 2e-10 rtol = 2e-13
                    grad = Enzyme.autodiff(Enzyme.Reverse, fn, Enzyme.Active,
                        Enzyme.Active(q), Enzyme.Active(a), Enzyme.Active(b))[1]
                    h = BigFloat(1e-16)
                    ref = (
                        (log(oracle(Q + h, A, B)) - log(oracle(Q - h, A, B))) / 2h,
                        (log(oracle(Q, A + h, B)) - log(oracle(Q, A - h, B))) / 2h,
                        (log(oracle(Q, A, B + h)) - log(oracle(Q, A, B - h))) / 2h,
                    )
                    @test all(isapprox.(grad, Float64.(ref); rtol=2e-8, atol=1e-10))
                end
            end

            for (dist, Gfn, D, w) in left_cases
                a, b = params(dist)
                got = censored_pmf(dist; D, primary_window=w)
                ref = Float64.(big_pmf_left(Gfn, BigFloat(a), BigFloat(b), D, BigFloat(w), false))
                @test all(isfinite, got)
                @test sum(got) ≈ 1.0 rtol = 1e-13
                @test all(isapprox.(got, ref; rtol=1e-11, atol=1e-12))
                # Consistent with double_interval_censored at every lag.
                law = double_interval_censored(dist; primary_event=Uniform(0, w), upper=D, interval=1)
                @test all(isapprox.(got, pdf.(law, 0:D-1); rtol=1e-11, atol=1e-12))
            end

            # Far right tail with drop_zero = true where P(D >= 1) underflows Float64.
            right_cases = [
                (LogNormal(-5.0, 0.05), big_ln_H, 15, 1.0),
                (Gamma(20.0, 0.02), big_gamma_H, 15, 1.0),
                (Gamma(2.5, 0.05), big_gamma_H, 15, 1.0),
                (Gamma(1.0, 0.05), big_gamma_H, 15, 1.0),
                (Weibull(2.0, 0.1), big_weibull_H, 15, 1.0),
                (Weibull(5.0, 0.05), big_weibull_H, 15, 1.0),
            ]
            for (dist, Hfn, D, w) in right_cases
                a, b = params(dist)
                got = censored_pmf(dist; D, primary_window=w, drop_zero=true)
                ref = Float64.(big_pmf_right(Hfn, BigFloat(a), BigFloat(b), D, BigFloat(w), true))
                @test all(isfinite, got)
                @test sum(got) ≈ 1.0 rtol = 1e-13
                @test all(isapprox.(got, ref; rtol=1e-11, atol=1e-12))
                law = double_interval_censored(dist; primary_event=Uniform(0, w),
                    lower=1, upper=D, interval=1)
                @test all(isapprox.(got, pdf.(law, 1:D-1); rtol=1e-11, atol=1e-12))
            end

            # D = 1 and normalise = false in deep left tail, plus PrimaryCensored logcdf/logccdf.
            for dist in (Gamma(200.0, 1 / 0.05), LogNormal(3.5, 0.01), Weibull(200.0, 1000.0))
                @test censored_pmf(dist; D=1) == [1.0]
                unnorm = censored_pmf(dist; D=15, normalise=false)
                @test all(isfinite, unnorm) && all(>=(0.0), unnorm)
                pc = primary_censored(dist, Uniform(0, 1))
                @test isfinite(logcdf(pc, 15.0)) && logcdf(pc, 15.0) < -700.0
            end
            @test isfinite(logccdf(primary_censored(Gamma(20.0, 0.02), Uniform(0, 1)), 10.0))
            @test isfinite(logccdf(primary_censored(Weibull(2.0, 0.1), Uniform(0, 1)), 5.0))
            @test isfinite(logccdf(primary_censored(LogNormal(-5.0, 0.05), Uniform(0, 1)), 1.0))

            # Enzyme Reverse gradients in deep left and right tails against 512-bit BigFloat FD.
            grad_cases = [
                (LogNormal, big_ln_G, true, 3.5, 0.05, 15, 1.3, false),
                (LogNormal, big_ln_G, true, 1.0, 50.0, 15, 1.3, false),
                (Gamma, big_gamma_G, true, 200.0, 20.0, 31, 1.0, false),
                (Weibull, big_weibull_G, true, 50.0, 100.0, 15, 1.3, false),
                (LogNormal, big_ln_H, false, -5.0, 0.05, 15, 1.0, true),
                (Gamma, big_gamma_H, false, 20.0, 0.02, 15, 1.0, true),
                (Gamma, big_gamma_H, false, 2.0, 0.05, 15, 1.0, true),
                (Weibull, big_weibull_H, false, 2.0, 0.1, 15, 1.0, true),
            ]
            h = BigFloat(1e-16)
            for (law, fn, is_left, a, b, D, w, dz) in grad_cases
                n = D - (dz ? 1 : 0)
                wts = collect(range(0.3, 2.0; length=n))
                f(aa, bb, ww) = sum(wts .* censored_pmf(law(aa, bb); D, primary_window=ww, drop_zero=dz))
                g = Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active,
                    Enzyme.Active(a), Enzyme.Active(b), Enzyme.Active(w))[1]
                bf(A, B, W) = sum(BigFloat.(wts) .* (is_left ?
                    big_pmf_left(fn, A, B, D, W, dz) : big_pmf_right(fn, A, B, D, W, dz)))
                A, B, W = BigFloat(a), BigFloat(b), BigFloat(w)
                ga = Float64((bf(A + h, B, W) - bf(A - h, B, W)) / 2h)
                gb = Float64((bf(A, B + h, W) - bf(A, B - h, W)) / 2h)
                gw = Float64((bf(A, B, W + h) - bf(A, B, W - h)) / 2h)
                @test all(isfinite, g)
                @test g[1] ≈ ga rtol = 1e-8 atol = 1e-14
                @test g[2] ≈ gb rtol = 1e-8 atol = 1e-14
                @test g[3] ≈ gw rtol = 1e-8 atol = 1e-14
            end
        end
    end

    @testset "censored_pmf: integer windows reuse lag integrals" begin
        for dist in (Gamma(0.7, 4.0), Gamma(2.5, 1.6), Gamma(200.0, 20.0),
                     Gamma(20.0, 0.02), LogNormal(1.6, 0.4), Weibull(1.5, 5.0)),
            w in (1, 2, 5, 50), shift in (-6, 0, 3), dz in (false, true),
            normalise in (false, true)
            got = censored_pmf(dist; D=15, primary_window=w, shift,
                drop_zero=dz, normalise)
            ref = censored_pmf(dist; D=15, primary_window=float(w), shift,
                drop_zero=dz, normalise)
            @test got ≈ ref rtol = 2e-13 atol = 1e-300
        end
        for w in (1, 2, 5), shift in (-6, 0, 3)
            weights = collect(range(0.3, 2.0; length=14))
            f(a, b) = sum(weights .* censored_pmf(Gamma(a, b); D=15,
                primary_window=w, shift, drop_zero=true))
            fw(a, b, width) = sum(weights .* censored_pmf(Gamma(a, b); D=15,
                primary_window=width, shift, drop_zero=true))
            a, b = 2.5, 1.6
            gi = Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active,
                Enzyme.Active(a), Enzyme.Active(b))[1]
            gr = Enzyme.autodiff(Enzyme.Reverse, fw, Enzyme.Active,
                Enzyme.Active(a), Enzyme.Active(b), Enzyme.Active(float(w)))[1]
            @test collect(gi) ≈ collect(gr[1:2]) rtol = 1e-10 atol = 1e-12
            h = 1e-4
            fdw = (fw(a, b, w - 2h) - 8fw(a, b, w - h) +
                   8fw(a, b, w + h) - fw(a, b, w + 2h)) / (12h)
            @test gr[3] ≈ fdw rtol = 2e-7 atol = 1e-9
        end
    end

    @testset "censored_pmf: a whole-day shift" begin
        # A generation time fitted as "serial interval + 6 days": a gamma X of
        # the interval plus 6, the generation time Y = U + X - 6 on lags 1:51.
        # With lag 0 dropped, entry k is lag k, P(k <= U + X - 6 < k + 1) over
        # the kept lags, against a quadrature of the convolution's density
        # (F(t) - F(t - 1)) over the unshifted day [k + 6, k + 7), past the
        # window width.
        dist = Gamma(2.262, 1 / 0.126)
        gt = censored_pmf(dist; D=52, drop_zero=true, shift=-6)
        @test length(gt) == 51
        want = [oracle_mass(dist, Float64(k + 6), Float64(k + 7), 1.0) for k in 1:51]
        @test maximum(abs.(gt .- want ./ sum(want))) < 1e-10
        @test sum(gt) ≈ 1 rtol = 1e-14
        # The unshifted law's lags 7:57, renormalised; normalise = false keeps them.
        raw = censored_pmf(dist; D=58, normalise=false)
        @test gt ≈ raw[8:58] ./ sum(raw[8:58]) rtol = 1e-13
        @test censored_pmf(dist; D=52, drop_zero=true, shift=-6, normalise=false) ≈
              raw[8:58] rtol = 1e-14
        # A positive shift: no mass below it, the unshifted masses above.
        law = LogNormal(1.6, 0.4)
        moved = censored_pmf(law; D=15, shift=3, primary_window=2.0)
        @test moved[1:3] == zeros(3)
        @test moved[4:15] ≈ censored_pmf(law; D=12, primary_window=2.0) rtol = 1e-14
        @test censored_pmf(law; D=15, shift=0) == censored_pmf(law; D=15)
        @test_throws r"`shift` must be an integer number of days" censored_pmf(law; D=15,
            shift=-6.0)
        @test_throws r"`shift = 15` leaves no mass below `D = 15`" censored_pmf(law; D=15,
            shift=15)
        # Enzyme Reverse through the shifted masses.
        fd(f, x; h=1e-6) = (f(x + h) - f(x - h)) / 2h
        weights = collect(range(0.3, 2.0; length=51))
        f(a, b, w) = sum(weights .* log.(censored_pmf(Gamma(a, b); D=52, drop_zero=true,
            shift=-6, primary_window=w)))
        grad = Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active,
            Enzyme.Active(2.262), Enzyme.Active(1 / 0.126), Enzyme.Active(1.3))[1]
        @test grad[1] ≈ fd(x -> f(x, 1 / 0.126, 1.3), 2.262) rtol = 1e-6
        @test grad[2] ≈ fd(x -> f(2.262, x, 1.3), 1 / 0.126) rtol = 1e-6
        @test grad[3] ≈ fd(x -> f(2.262, 1 / 0.126, x), 1.3) rtol = 1e-6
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
                    delay .~ weighted.(double_interval_censored.(LogNormal(mu, sigma),
                        Uniform.(0, pwindow), nothing, obs_time; interval=1.0),
                        fweights(n))
                end
            elseif family === :Gamma
                @brm begin
                    log(shape) ~ 1
                    log(scale) ~ 1
                    effect(shape, Intercept) ~ Normal(0.5, 1.0)
                    effect(scale, Intercept) ~ Normal(1.0, 1.0)
                    delay .~ weighted.(double_interval_censored.(Gamma(shape, scale),
                        Uniform.(0, pwindow), nothing, obs_time; interval=1.0),
                        fweights(n))
                end
            else
                @brm begin
                    log(shape) ~ 1
                    log(scale) ~ 1
                    effect(shape, Intercept) ~ Normal(0.5, 1.0)
                    effect(scale, Intercept) ~ Normal(1.0, 1.0)
                    delay .~ weighted.(double_interval_censored.(Weibull(shape, scale),
                        Uniform.(0, pwindow), nothing, obs_time; interval=1.0),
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

    # Delay parameters with group-level terms, `mu ~ 1 + (1 | zone)` as in
    # epidist's `bf(mu ~ 1 + (1 | zone), sigma ~ 1 + (1 | zone))`: each row
    # reads its own zone's parameters. Checked on RKBRMI against the Julia law
    # at the rows' own parameter values, and on SBBRMI against RKBRMI through
    # the coordinate transport. `research/epidist/epidist_zones.jl` checks the
    # same model against epidist's own program and fit.
    @testset "delay parameters that vary by zone, on both backends" begin
        rng = Xoshiro(11)
        truth = (; zone=["A", "B", "C", "D"], meanlog=[1.5, 1.7, 1.9, 2.1],
                   sdlog=[0.4, 0.5, 0.6, 0.45])
        zone, delay, pwindow, obs_time, swindow = String[], Float64[], Float64[], Float64[], Float64[]
        for (k, z) in enumerate(truth.zone), _ in 1:15
            w, T, s = rand(rng, (1.0, 2.0)), rand(rng, (12.0, 18.0, Inf)), rand(rng, (1.0, 2.0))
            law = double_interval_censored(LogNormal(truth.meanlog[k], truth.sdlog[k]);
                primary_event=Uniform(0, w), upper=T, interval=s)
            push!(zone, z); push!(delay, rand(rng, law)); push!(pwindow, w)
            push!(obs_time, T); push!(swindow, s)
        end
        df = (; zone, delay, pwindow, obs_time, swindow, n=rand(rng, 1:3, length(delay)))
        windows = (; primary=Uniform.(0, df.pwindow), upper=df.obs_time, interval=df.swindow)
        lognormal = @brm begin
            mu ~ 1 + (1 | zone)
            log(sigma) ~ 1 + (1 | zone)
            delay .~ weighted.(double_interval_censored.(LogNormal.(mu, sigma),
                Uniform.(0, pwindow), nothing, obs_time, swindow),
                fweights(n))
        end
        gamma = @brm begin
            log(shape) ~ 1 + (1 | zone)
            log(scale) ~ 1
            delay .~ weighted.(double_interval_censored.(Gamma.(shape, scale),
                Uniform.(0, pwindow), nothing, obs_time, swindow),
                fweights(n))
        end
        ad = AutoEnzyme(; mode=Enzyme.Reverse)
        for (label, builder, law, names) in (("LogNormal", lognormal, LogNormal, (:mu, :sigma)),
                                             ("Gamma", gamma, Gamma, (:shape, :scale)))
            brmi = builder(df)
            rk = RKBRMI(brmi)
            problem = rk_logdensity_problem(rk; ad_backend=ad)
            built, plan = rk.model, rk_bound_plan(rk)
            likelihood = prepare_query(built, plan, :likelihood)
            values = prepare_query(built, plan, names)
            dim = LogDensityProblems.dimension(problem)
            us = [0.4 .* randn(Xoshiro(20 + k), dim) for k in 1:3]
            @testset "$label on RKBRMI" begin
                for u in us
                    a, b = Base.invokelatest(values, u)
                    a, b = a .+ zero(df.delay), b .+ zero(df.delay)   # a row-constant value may be a number
                    @test length(unique(a)) == length(truth.zone)   # one value per zone
                    oracle = sum(df.n[i] * logpdf(double_interval_censored(law(a[i], b[i]);
                        primary_event=windows.primary[i], upper=windows.upper[i],
                        interval=windows.interval[i]), df.delay[i]) for i in eachindex(df.delay))
                    @test Base.invokelatest(likelihood, u) ≈ oracle rtol = 1e-10
                    v, g = LogDensityProblems.logdensity_and_gradient(problem, u)
                    h = 1e-6
                    fd = [(LogDensityProblems.logdensity(problem, setindex!(copy(u), u[i] + h, i)) -
                           LogDensityProblems.logdensity(problem, setindex!(copy(u), u[i] - h, i))) / 2h
                          for i in eachindex(u)]
                    @test g ≈ fd rtol = 1e-6 atol = 1e-7
                end
            end
            @testset "$label on SBBRMI, through the coordinate transport" begin
                sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
                stan = stan_instantiate(sb)
                transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
                offsets = Float64[]
                for u in us
                    v, g = LogDensityProblems.logdensity_and_gradient(problem, u)
                    stan_value, stan_grad = BridgeStan.log_density_gradient(stan.model,
                        brm_rk_point_to_stan(transport, u); propto=false)
                    push!(offsets, v - brm_stan_logdensity_to_rk(transport, u, stan_value))
                    @test brm_stan_gradient_to_rk(transport, u, stan_grad) ≈ g rtol = 1e-6 atol = 1e-8
                end
                @test maximum(offsets) - minimum(offsets) < 1e-9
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
        sb_ln_obj = SBBRMI(brmi; mod=@__MODULE__)
        sb_ln = stan_instantiate(sb_ln_obj)
        rk_ln_obj = RKBRMI(brmi)
        rk_ln = rk_logdensity_problem(rk_ln_obj; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        @testset "SBBRMI" begin
            @test occursin("brm_censored_pmf", string(StanBlocks.stan_code(sb_ln_obj)))
            @test BridgeStan.param_unc_names(sb_ln.model) == ["mu", "sigma"]
            offsets = Float64[]
            for x in points
                v, g = LogDensityProblems.logdensity_and_gradient(sb_ln, x)
                push!(offsets, v - oracle(x))
                @test g ≈ [fd(x, 1), fd(x, 2)] rtol = 1e-6
            end
            # `~` drops the normal densities' normalising constants.
            @test maximum(offsets) - minimum(offsets) < 1e-9
        end
        @testset "RKBRMI" begin
            # The program calls the family's positional masses, whose source
            # BRM hands to RK's JAX and C++ emitters.
            @test occursin("_cd_pmf_lognormal", string(rkppl_model(rk_ln_obj)))
            @test string.(coordinate_names(build_kernel(rk_bound_plan(rk_ln_obj)).layout)) == ["mu", "sigma"]
            for x in points
                v, g = LogDensityProblems.logdensity_and_gradient(rk_ln, x)
                @test v ≈ oracle(x) rtol = 1e-10
                @test g ≈ [fd(x, 1), fd(x, 2)] rtol = 1e-6
            end
            # `cpp_source` asks source providers from ReactiveKernels 0.1.601
            # on (the JAX module's parity: test/rk_jax_models.jl).
            plan = rk_bound_plan(rk_ln_obj)
            @test jax_source(rk_ln_obj.model, plan) isa ReactiveKernels.JAXSource
            if pkgversion(ReactiveKernels) >= v"0.1.601"
                @test occursin("log_density", string(cpp_source(rk_ln_obj.model, plan; name = :log_density)))
            end
        end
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
        sb_gamma = stan_instantiate(SBBRMI(data_brmi; mod=@__MODULE__))
        rk_gamma = rk_logdensity_problem(RKBRMI(data_brmi); ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        @testset "a truncation point from data, lag 0 dropped" begin
            # At (log shape, log scale), the priors with their log Jacobians. The
            # names differ from the enclosing testset's: a local function of the
            # same name would redefine its `oracle`.
            data_oracle(x) = sum(logpdf.(Normal.(censored_pmf(Gamma(exp(x[1]), exp(x[2])); D=12,
                    drop_zero=true, primary_window=2.0), 0.01), g)) +
                logpdf(Normal(1.0, 0.3), x[1]) + logpdf(Normal(0.5, 0.3), x[2])
            xs = [[log(2.5), log(1.6)], [0.7, 0.2], [1.2, 0.7]]
            offsets = [LogDensityProblems.logdensity(sb_gamma, x) - data_oracle(x) for x in xs]
            @test maximum(offsets) - minimum(offsets) < 1e-9
            @test [LogDensityProblems.logdensity(rk_gamma, x) for x in xs] ≈ data_oracle.(xs) rtol = 1e-10
        end
        @testset "deep tails on both backends" begin
            # Reuse the compiled LogNormal and Gamma models at deep-tail
            # parameters where linear P(D < D_max) underflows Float64, plus
            # one Weibull model covering both deep left and right tails.
            for x in ([3.5, log(0.05)], [3.5, log(0.0182)], [1.0, log(50.0)])
                vs, gs = LogDensityProblems.logdensity_and_gradient(sb_ln, x)
                vr, gr = LogDensityProblems.logdensity_and_gradient(rk_ln, x)
                @test isfinite(vs) && isfinite(vr)
                @test all(isfinite, gs) && all(isfinite, gr)
                @test gs ≈ gr rtol = 1e-6 atol = 1e-12
            end
            for x in ([log(200.0), log(20.0)], [log(20.0), log(0.02)])
                vs, gs = LogDensityProblems.logdensity_and_gradient(sb_gamma, x)
                vr, gr = LogDensityProblems.logdensity_and_gradient(rk_gamma, x)
                @test isfinite(vs) && isfinite(vr)
                @test all(isfinite, gs) && all(isfinite, gr)
                @test gs ≈ gr rtol = 1e-6 atol = 1e-12
            end
            wb_y = censored_pmf(Weibull(1.5, 5.0); D=15, drop_zero=true) .+ 0.002 .* sin.(1:14)
            wb_brmi = (@brm begin
                shape ~ LogNormal(0.4, 1.0)
                scale ~ LogNormal(1.6, 1.0)
                pmf = censored_pmf(Weibull(shape, scale); D = 15, drop_zero = true)
                wb_y .~ Normal.(pmf, 0.01)
            end)((; wb_y))
            sb_wb = stan_instantiate(SBBRMI(wb_brmi; mod=@__MODULE__))
            rk_wb_obj = RKBRMI(wb_brmi)
            rk_wb = rk_logdensity_problem(rk_wb_obj; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
            for x in ([log(50.0), log(100.0)], [log(2.0), log(0.1)])
                vs, gs = LogDensityProblems.logdensity_and_gradient(sb_wb, x)
                vr, gr = LogDensityProblems.logdensity_and_gradient(rk_wb, x)
                @test isfinite(vs) && isfinite(vr)
                @test all(isfinite, gs) && all(isfinite, gr)
                @test gs ≈ gr rtol = 1e-6 atol = 1e-12
            end
            plan_wb = rk_bound_plan(rk_wb_obj)
            @test jax_source(rk_wb_obj.model, plan_wb) isa ReactiveKernels.JAXSource
            if pkgversion(ReactiveKernels) >= v"0.1.601"
                @test occursin("log_density", string(cpp_source(rk_wb_obj.model, plan_wb; name = :log_density)))
            end
        end
        @testset "a whole-day shift, as a literal and from data" begin
            # A generation time fitted as "serial interval + 6 days", lags 1:51.
            s = censored_pmf(Gamma(2.262, 1 / 0.126); D=52, drop_zero=true, shift=-6) .+
                0.0005 .* sin.(1:51)
            shift_oracle(x) = sum(logpdf.(Normal.(censored_pmf(Gamma(exp(x[1]), exp(x[2]));
                    D=52, drop_zero=true, shift=-6), 0.002), s)) +
                logpdf(Normal(0.8, 0.2), x[1]) + logpdf(Normal(2.1, 0.2), x[2])
            shift_fd(x, i; h=1e-6) = (shift_oracle(setindex!(copy(x), x[i] + h, i)) -
                                      shift_oracle(setindex!(copy(x), x[i] - h, i))) / 2h
            xs = [[log(2.262), log(1 / 0.126)], [0.7, 2.0], [0.95, 2.3]]
            literal = @brm begin
                shape ~ LogNormal(0.8, 0.2)
                scale ~ LogNormal(2.1, 0.2)
                gt = censored_pmf(Gamma(shape, scale); D = 52, drop_zero = true, shift = -6)
                s .~ Normal.(gt, 0.002)
            end
            from_data = @brm begin
                shape ~ LogNormal(0.8, 0.2)
                scale ~ LogNormal(2.1, 0.2)
                gt = censored_pmf(Gamma(shape, scale); D = nlags, drop_zero = true,
                    shift = gt_shift)
                s .~ Normal.(gt, 0.002)
            end
            for (name, shifted) in (("literal", literal((; s))),
                                    ("data", from_data((; s, nlags=52, gt_shift=-6))))
                @testset "$name" begin
                    sb_model = SBBRMI(shifted; mod=@__MODULE__)
                    code = string(StanBlocks.stan_code(sb_model))
                    @test occursin("brm_censored_pmf", code)
                    sb = stan_instantiate(sb_model)
                    offsets = Float64[]
                    for x in xs
                        v, g = LogDensityProblems.logdensity_and_gradient(sb, x)
                        push!(offsets, v - shift_oracle(x))
                        @test g ≈ [shift_fd(x, 1), shift_fd(x, 2)] rtol = 1e-6
                    end
                    @test maximum(offsets) - minimum(offsets) < 1e-9
                    rk = rk_logdensity_problem(RKBRMI(shifted);
                        ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
                    for x in xs
                        v, g = LogDensityProblems.logdensity_and_gradient(rk, x)
                        @test v ≈ shift_oracle(x) rtol = 1e-10
                        @test g ≈ [shift_fd(x, 1), shift_fd(x, 2)] rtol = 1e-6
                    end
                end
            end
            # A fractional shift is refused when the program is lowered.
            fractional = @brm begin
                shape ~ LogNormal(0.8, 0.2)
                gt = censored_pmf(Gamma(shape, 8.0); D = 52, drop_zero = true, shift = -6.5)
                s .~ Normal.(gt, 0.002)
            end
            @test_throws r"`shift` must be an integer number of days" StanBlocks.stan_code(
                SBBRMI(fractional((; s)); mod=@__MODULE__))
        end
        @testset "a delay family chosen by integer data (family_by)" begin
            # R primarycensored 1.6.0 values (lags 0:14) via family_by, including
            # EpiNow2's Gamma rate -> scale (`inv(rate)` / `1 / rate`).
            ref_laws = (LogNormal(1.6, 0.4), Gamma(2.5, inv(0.6)), Weibull(1.5, 5.0))
            for code in 1:3
                got = censored_pmf(family_by(code, ref_laws...); D=15)
                @test got == censored_pmf(ref_laws[code]; D=15)
                @test all(isapprox.(got, primarycensored_ref[code][2]; rtol=1e-10, atol=1e-13))
                got_shifted = censored_pmf(family_by(code, ref_laws...); D=15,
                    drop_zero=true, shift=-1, primary_window=2.0, normalise=false)
                @test got_shifted == censored_pmf(ref_laws[code]; D=15,
                    drop_zero=true, shift=-1, primary_window=2.0, normalise=false)
            end
            # EpiNow2 `delay_dist` mapping (0 lognormal, 1 gamma with rate):
            for (delay_dist, want) in ((0, primarycensored_ref[1][2]),
                                       (1, primarycensored_ref[2][2]))
                got = censored_pmf(
                    family_by(delay_dist + 1, LogNormal(1.6, 0.4), Gamma(2.5, 1 / 0.6));
                    D=15)
                @test all(isapprox.(got, want; rtol=1e-10, atol=1e-13))
            end
            # Works for any K >= 1 without a small arity cap.
            @test censored_pmf(family_by(1, ref_laws[1]); D=12) ==
                  censored_pmf(ref_laws[1]; D=12)
            five_laws = (ref_laws..., LogNormal(1.1, 0.3), Gamma(3.0, 2.0))
            @test censored_pmf(family_by(5, five_laws...); D=12) ==
                  censored_pmf(five_laws[5]; D=12)
            # Native Enzyme Reverse differentiates only the selected law.
            fd_native(f, x; h=1e-6) = (f(x + h) - f(x - h)) / 2h
            weights = collect(range(0.3, 2.0; length=12))
            for code in 1:3
                fn(a, b, w) = sum(weights .* log.(censored_pmf(
                    family_by(code, LogNormal(a, b), Gamma(a, inv(b)), Weibull(a, b));
                    D=12, primary_window=w)))
                grad = Enzyme.autodiff(Enzyme.Reverse, fn, Enzyme.Active,
                    Enzyme.Active(1.8), Enzyme.Active(0.5), Enzyme.Active(1.4))[1]
                @test grad[1] ≈ fd_native(x -> fn(x, 0.5, 1.4), 1.8) rtol = 1e-6
                @test grad[2] ≈ fd_native(x -> fn(1.8, x, 1.4), 0.5) rtol = 1e-6
                @test grad[3] ≈ fd_native(x -> fn(1.8, 0.5, x), 1.4) rtol = 1e-6
            end
            @test_throws r"LogNormal, Gamma or Weibull" censored_pmf(
                family_by(1, LogNormal(1.0, 0.4), Normal(0.0, 1.0)); D=10)

            # Three-law @brm assignment with shift and drop_zero: one Stan program
            # and one RK program serve every code choice.
            y3 = censored_pmf(Gamma(2.0, inv(0.5)); D=12, drop_zero=true, shift=-1) .+
                0.002 .* sin.(1:11)
            three_builder = @brm begin
                a ~ LogNormal(0.5, 0.3)
                b ~ LogNormal(0.0, 0.8)
                pmf = censored_pmf(family_by(dist, LogNormal(a, b), Gamma(a, inv(b)),
                    Weibull(a, b)); D = nlags, drop_zero = true, shift = gt_shift)
                y3 .~ Normal.(pmf, 0.01)
            end
            function three_oracle(x, code)
                a, b = exp(x[1]), exp(x[2])
                d = code == 1 ? LogNormal(a, b) : code == 2 ? Gamma(a, inv(b)) : Weibull(a, b)
                sum(logpdf.(Normal.(censored_pmf(d; D=12, drop_zero=true, shift=-1), 0.01), y3)) +
                    logpdf(Normal(0.5, 0.3), x[1]) + logpdf(Normal(0.0, 0.8), x[2])
            end
            three_fd(x, code, i; h=1e-6) =
                (three_oracle(setindex!(copy(x), x[i] + h, i), code) -
                 three_oracle(setindex!(copy(x), x[i] - h, i), code)) / 2h
            three_points = (
                1 => [[0.4, -0.8], [0.6, -0.6]],
                2 => [[0.8, -0.5], [0.6, -0.7]],
                3 => [[0.4, 1.6], [0.5, 1.4]],
            )
            stan_codes, rk_asts = String[], String[]
            for (code, pts) in three_points
                brmi3 = three_builder((; y3, dist=code, nlags=12, gt_shift=-1))
                sb3 = SBBRMI(brmi3; mod=@__MODULE__)
                sc = string(StanBlocks.stan_code(sb3))
                @test occursin("brm_censored_pmf_by", sc)
                push!(stan_codes, sc)
                p3 = stan_instantiate(sb3)
                offs = Float64[]
                for x in pts
                    v, g = LogDensityProblems.logdensity_and_gradient(p3, x)
                    push!(offs, v - three_oracle(x, code))
                    @test g ≈ [three_fd(x, code, 1), three_fd(x, code, 2)] rtol = 1e-6
                end
                @test maximum(offs) - minimum(offs) < 1e-9

                rk3 = RKBRMI(brmi3)
                push!(rk_asts, sprint(Base.show_unquoted,
                    BayesianRegressionModels._rk_emit_ast(rk3.plan).main))
                rp3 = rk_logdensity_problem(rk3; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
                for x in pts
                    v, g = LogDensityProblems.logdensity_and_gradient(rp3, x)
                    @test v ≈ three_oracle(x, code) rtol = 1e-10
                    @test g ≈ [three_fd(x, code, 1), three_fd(x, code, 2)] rtol = 1e-6
                end
                plan3 = rk_bound_plan(rk3)
                @test jax_source(rk3.model, plan3) isa ReactiveKernels.JAXSource
                if pkgversion(ReactiveKernels) >= v"0.1.601"
                    @test occursin("log_density",
                        string(cpp_source(rk3.model, plan3; name=:log_density)))
                end
            end
            @test allequal(stan_codes)
            @test allequal(rk_asts)

            # EpiNow2 spelling (`delay_dist + 1`, 0 = LogNormal, 1 = Gamma with rate):
            # negative `p1` under LogNormal must not leak NaN from unselected Gamma,
            # and the 2-law JAX source must not emit unused Weibull kernels.
            y_epi = censored_pmf(LogNormal(-0.3, 0.5); D=15) .+ 0.001 .* sin.(1:15)
            epi_builder = @brm begin
                p1 ~ Normal(0.0, 2.0)
                p2 ~ LogNormal(-0.5, 0.4)
                pmf = censored_pmf(family_by(delay_dist + 1, LogNormal(p1, p2),
                    Gamma(p1, 1 / p2)); D = nlags)
                y_epi .~ Normal.(pmf, 0.01)
            end
            function epi_oracle(x, delay_dist)
                p1, p2 = x[1], exp(x[2])
                d = delay_dist == 0 ? LogNormal(p1, p2) : Gamma(p1, 1 / p2)
                sum(logpdf.(Normal.(censored_pmf(d; D=15), 0.01), y_epi)) +
                    logpdf(Normal(0.0, 2.0), x[1]) + logpdf(Normal(-0.5, 0.4), x[2])
            end
            epi_fd(x, delay_dist, i; h=1e-6) =
                (epi_oracle(setindex!(copy(x), x[i] + h, i), delay_dist) -
                 epi_oracle(setindex!(copy(x), x[i] - h, i), delay_dist)) / 2h
            epi_stan, epi_rk = String[], String[]
            for (delay_dist, pts) in (0 => [[-0.3, log(0.5)], [1.6, log(0.4)]],
                                      1 => [[2.5, log(0.6)], [1.4, log(0.4)]])
                brmi_e = epi_builder((; y_epi, delay_dist, nlags=15))
                sb_e = SBBRMI(brmi_e; mod=@__MODULE__)
                push!(epi_stan, string(StanBlocks.stan_code(sb_e)))
                p_e = stan_instantiate(sb_e)
                offs = Float64[]
                for x in pts
                    v, g = LogDensityProblems.logdensity_and_gradient(p_e, x)
                    @test isfinite(v) && all(isfinite, g)
                    push!(offs, v - epi_oracle(x, delay_dist))
                    @test g ≈ [epi_fd(x, delay_dist, 1), epi_fd(x, delay_dist, 2)] rtol = 1e-6
                end
                @test maximum(offs) - minimum(offs) < 1e-9

                rk_e = RKBRMI(brmi_e)
                push!(epi_rk, sprint(Base.show_unquoted,
                    BayesianRegressionModels._rk_emit_ast(rk_e.plan).main))
                rp_e = rk_logdensity_problem(rk_e; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
                for x in pts
                    v, g = LogDensityProblems.logdensity_and_gradient(rp_e, x)
                    @test isfinite(v) && all(isfinite, g)
                    @test v ≈ epi_oracle(x, delay_dist) rtol = 1e-10
                    @test g ≈ [epi_fd(x, delay_dist, 1), epi_fd(x, delay_dist, 2)] rtol = 1e-6
                end
                plan_e = rk_bound_plan(rk_e)
                jsrc_e = string(jax_source(rk_e.model, plan_e))
                @test !occursin("_cd_pmf_weibull", jsrc_e)
                if pkgversion(ReactiveKernels) >= v"0.1.601"
                    @test occursin("log_density",
                        string(cpp_source(rk_e.model, plan_e; name=:log_density)))
                end
            end
            @test allequal(epi_stan)
            @test allequal(epi_rk)

            # Refusals on both backends and literal-code acceptance.
            y_ref = fill(0.1, 10)
            b_ref = @brm begin
                a ~ LogNormal(0.5, 0.3)
                b ~ LogNormal(-0.5, 0.3)
                pmf = censored_pmf(family_by(code, LogNormal(a, b), Gamma(a, 1 / b)); D = 10)
                y_ref .~ Normal.(pmf, 0.01)
            end
            for bad in (0, 3, 1.5, true, [1, 2])
                @test_throws Exception RKBRMI(b_ref((; y_ref, code=bad)))
                @test_throws Exception SBBRMI(b_ref((; y_ref, code=bad)); mod=@__MODULE__)
            end
            b_param = @brm begin
                k ~ Normal(1.0, 0.5)
                a ~ LogNormal(0.5, 0.3)
                b ~ LogNormal(-0.5, 0.3)
                pmf = censored_pmf(family_by(k, LogNormal(a, b), Gamma(a, 1 / b)); D = 10)
                y_ref .~ Normal.(pmf, 0.01)
            end
            @test_throws r"integer, integer data, or an expression over data only" RKBRMI(b_param((; y_ref)))
            @test_throws r"integer, integer data, or an expression over data only" SBBRMI(b_param((; y_ref)); mod=@__MODULE__)
            b_lit = @brm begin
                a ~ LogNormal(0.5, 0.3)
                b ~ LogNormal(-0.5, 0.3)
                pmf = censored_pmf(family_by(2, LogNormal(a, b), Gamma(a, 1 / b)); D = 10)
                y_ref .~ Normal.(pmf, 0.01)
            end
            @test RKBRMI(b_lit((; y_ref))) isa RKBRMI
            @test occursin("brm_censored_pmf_by",
                string(StanBlocks.stan_code(SBBRMI(b_lit((; y_ref)); mod=@__MODULE__))))
        end
        @testset "RK law values in hand-written @rkppl models" begin
            # Direct calls on RK's `KernelObjectValue` laws match the
            # `Distributions` methods bit-for-bit across all keywords.
            direct_cases = (
                (DistributionKernelSources.lognormal(1.6, 0.4), LogNormal(1.6, 0.4)),
                (DistributionKernelSources.gamma(; shape=2.5, scale=inv(0.6)), Gamma(2.5, inv(0.6))),
                (DistributionKernelSources.gamma(2.5, 0.6), Gamma(2.5, inv(0.6))),
                (DistributionKernelSources.weibull(1.5, 5.0), Weibull(1.5, 5.0)),
            )
            for (rk_law, dist_law) in direct_cases
                @test censored_pmf(rk_law; D=15) == censored_pmf(dist_law; D=15)
                @test censored_pmf(rk_law; D=15, primary_window=2.0, drop_zero=true,
                    normalise=false, shift=-2) ==
                    censored_pmf(dist_law; D=15, primary_window=2.0, drop_zero=true,
                        normalise=false, shift=-2)
            end
            # Keyword checks and unsupported RK laws / bindings are refused cleanly.
            @test_throws ArgumentError censored_pmf(
                DistributionKernelSources.lognormal(1.6, 0.4); D=0)
            @test_throws ArgumentError censored_pmf(
                DistributionKernelSources.lognormal(1.6, 0.4); D=5, primary_window=0.0)
            @test_throws ArgumentError censored_pmf(
                DistributionKernelSources.lognormal(1.6, 0.4); D=5, shift=5)
            @test_throws ArgumentError censored_pmf(
                DistributionKernelSources.normal(0.0, 1.0); D=10)
            @test_throws ArgumentError censored_pmf(
                DistributionKernelSources.gamma(; shape=2.5, mu=4.0); D=10)
            # Native Enzyme Reverse gradients on RK law values match Distributions
            # and central differences in both law parameters and primary_window.
            fd_rk(f, x; h=1e-6) = (f(x + h) - f(x - h)) / 2h
            w_rk = collect(range(0.3, 2.0; length=12))
            for (make_rk, make_dist, a0, b0) in (
                ((a, b) -> DistributionKernelSources.lognormal(a, b),
                 (a, b) -> LogNormal(a, b), 1.6, 0.4),
                ((a, b) -> DistributionKernelSources.gamma(; shape=a, scale=b),
                 (a, b) -> Gamma(a, b), 2.5, 1.6),
                ((a, b) -> DistributionKernelSources.gamma(a, b),
                 (a, b) -> Gamma(a, inv(b)), 2.5, 0.6),
                ((a, b) -> DistributionKernelSources.weibull(a, b),
                 (a, b) -> Weibull(a, b), 1.5, 5.0),
            )
                fn_rk(a, b, w) = sum(w_rk .* log.(censored_pmf(make_rk(a, b);
                    D=12, primary_window=w)))
                fn_dist(a, b, w) = sum(w_rk .* log.(censored_pmf(make_dist(a, b);
                    D=12, primary_window=w)))
                g_rk = Enzyme.autodiff(Enzyme.Reverse, fn_rk, Enzyme.Active,
                    Enzyme.Active(a0), Enzyme.Active(b0), Enzyme.Active(1.4))[1]
                g_dist = Enzyme.autodiff(Enzyme.Reverse, fn_dist, Enzyme.Active,
                    Enzyme.Active(a0), Enzyme.Active(b0), Enzyme.Active(1.4))[1]
                @test g_rk[1] ≈ g_dist[1] rtol = 1e-12
                @test g_rk[2] ≈ g_dist[2] rtol = 1e-12
                @test g_rk[3] ≈ g_dist[3] rtol = 1e-12
                @test g_rk[1] ≈ fd_rk(x -> fn_dist(x, b0, 1.4), a0) rtol = 1e-6
                @test g_rk[2] ≈ fd_rk(x -> fn_dist(a0, x, 1.4), b0) rtol = 1e-6
                @test g_rk[3] ≈ fd_rk(x -> fn_dist(a0, b0, x), 1.4) rtol = 1e-6
            end

            # Hand-written `@rkppl` models: reporter's program for LogNormal, Gamma,
            # and Weibull, plus shifted/drop_zero/primary_window and a bound law variable.
            y_ln = censored_pmf(LogNormal(1.6, 0.4); D=15) .+ 0.002 .* sin.(1:15)
            y_gm = censored_pmf(Gamma(2.5, 1.6); D=15) .+ 0.002 .* cos.(1:15)
            y_wb = censored_pmf(Weibull(1.5, 5.0); D=15) .+ 0.002 .* sin.(1:15)
            y_sh = censored_pmf(Gamma(2.262, 1 / 0.126); D=20, drop_zero=true,
                primary_window=2.0, shift=-6) .+ 0.001 .* sin.(1:19)
            rkppl_ln = @rkppl begin
                mu ~ Normal(1.5, 0.5)
                sigma ~ LogNormal(-0.9, 0.3)
                pmf = censored_pmf(LogNormal(mu, sigma); D=15)
                y .~ Normal.(pmf, 0.01)
            end
            rkppl_gm = @rkppl begin
                shape ~ LogNormal(0.9, 0.3)
                scale ~ LogNormal(0.5, 0.3)
                pmf = censored_pmf(Gamma(shape, scale); D=15)
                y .~ Normal.(pmf, 0.01)
            end
            rkppl_wb = @rkppl begin
                shape ~ LogNormal(0.4, 0.3)
                scale ~ LogNormal(1.6, 0.3)
                pmf = censored_pmf(Weibull(shape, scale); D=15)
                y .~ Normal.(pmf, 0.01)
            end
            rkppl_sh = @rkppl begin
                shape ~ LogNormal(0.8, 0.2)
                scale ~ LogNormal(2.1, 0.2)
                d = Gamma(shape, scale)
                pmf = censored_pmf(d; D=20, drop_zero=true, primary_window=2.0, shift=-6)
                y .~ Normal.(pmf, 0.01)
            end
            rkppl_cases = (
                (:rkppl_cd_ln, rkppl_ln, y_ln, [1.6, log(0.4)],
                 u -> censored_pmf(LogNormal(u[1], exp(u[2])); D=15),
                 u -> sum(logpdf.(Normal.(censored_pmf(LogNormal(u[1], exp(u[2])); D=15), 0.01), y_ln)) +
                      logpdf(Normal(1.5, 0.5), u[1]) + logpdf(Normal(-0.9, 0.3), u[2])),
                (:rkppl_cd_gm, rkppl_gm, y_gm, [log(2.5), log(1.6)],
                 u -> censored_pmf(Gamma(exp(u[1]), exp(u[2])); D=15),
                 u -> sum(logpdf.(Normal.(censored_pmf(Gamma(exp(u[1]), exp(u[2])); D=15), 0.01), y_gm)) +
                      logpdf(Normal(0.9, 0.3), u[1]) + logpdf(Normal(0.5, 0.3), u[2])),
                (:rkppl_cd_wb, rkppl_wb, y_wb, [log(1.5), log(5.0)],
                 u -> censored_pmf(Weibull(exp(u[1]), exp(u[2])); D=15),
                 u -> sum(logpdf.(Normal.(censored_pmf(Weibull(exp(u[1]), exp(u[2])); D=15), 0.01), y_wb)) +
                      logpdf(Normal(0.4, 0.3), u[1]) + logpdf(Normal(1.6, 0.3), u[2])),
                (:rkppl_cd_sh, rkppl_sh, y_sh, [log(2.262), log(1 / 0.126)],
                 u -> censored_pmf(Gamma(exp(u[1]), exp(u[2])); D=20, drop_zero=true,
                     primary_window=2.0, shift=-6),
                 u -> sum(logpdf.(Normal.(censored_pmf(Gamma(exp(u[1]), exp(u[2])); D=20,
                     drop_zero=true, primary_window=2.0, shift=-6), 0.01), y_sh)) +
                      logpdf(Normal(0.8, 0.2), u[1]) + logpdf(Normal(2.1, 0.2), u[2])),
            )
            cpp_sources = String[]
            for (cname, model, y_obs, u, ref_pmf, ref_lp) in rkppl_cases
                bound = model() | (; y=y_obs)
                built = build_kernel(bound)
                @test prepare_query(built, bound, (:pmf,))(u) ≈ ref_pmf(u) rtol = 1e-12
                @test prepare_query(built, bound, :sampler)(u) ≈ ref_lp(u) rtol = 1e-12
                sampler = prepare_sampler(built, bound, u;
                    backend=AutoEnzyme(; mode=Enzyme.Reverse))
                g = similar(u)
                v, _ = sampler_value_and_gradient!(sampler, g, u)
                @test v ≈ ref_lp(u) rtol = 1e-12
                fd_lp(i; h=1e-6) = (ref_lp(setindex!(copy(u), u[i] + h, i)) -
                                    ref_lp(setindex!(copy(u), u[i] - h, i))) / 2h
                @test g ≈ [fd_lp(1), fd_lp(2)] rtol = 1e-6
                @test jax_source(built, bound) isa ReactiveKernels.JAXSource
                @test occursin("int $cname(", ReactiveKernels.cpp_header(built, bound; name=cname))
                push!(cpp_sources, string(cpp_source(built, bound; name=cname)))
            end
            compiler = Sys.which("c++")
            if compiler === nothing
                @test_skip "a C++17 compiler is needed to call the emitted entries"
            else
                _Libdl = BayesianRegressionModels.Libdl
                mktempdir() do dir
                    src_file = joinpath(dir, "rkppl_censored_pmf.cpp")
                    lib_file = joinpath(dir, "rkppl_censored_pmf." * _Libdl.dlext)
                    write(src_file, join(cpp_sources, "\n"))
                    run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $src_file -o $lib_file`)
                    handle = _Libdl.dlopen(lib_file)
                    try
                        for (cname, _, y_obs, u, _, ref_lp) in rkppl_cases
                            out = Ref(NaN)
                            @test ccall(_Libdl.dlsym(handle, cname), Cint,
                                (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                                u, length(u), y_obs, length(y_obs), out) == 0
                            @test out[] ≈ ref_lp(u) rtol = 1e-12
                        end
                    finally
                        _Libdl.dlclose(handle)
                    end
                end
            end
        end
    end

    @testset "delays given as whole numbers" begin
        builder = @brm begin
            mu ~ 1
            log(sigma) ~ 1
            delay .~ double_interval_censored.(LogNormal(mu, sigma), nothing, nothing,
                obs_time; interval=1)
        end
        real = (; delay=[3.0, 4.0, 1.0], obs_time=[9.0, 10.0, 8.0])
        counted = (; delay=[3, 4, 1], obs_time=[9, 10, 8])
        fits = [SBBRMI(builder(data); mod=@__MODULE__) for data in (real, counted)]
        problems = stan_instantiate.(fits)
        u = [1.4, -0.5]
        @test LogDensityProblems.logdensity(problems[1], u) ==
              LogDensityProblems.logdensity(problems[2], u)
        # Predictions, on the fitted rows and on others.
        draws = [brm_predictive_draws(brm_descriptor(fit), [u';]; problem, seed=3).delay
                 for (fit, problem) in zip(fits, problems)]
        @test draws[1] == draws[2] && size(draws[1]) == (1, 3)
        new = reprocess(fits[2], (; delay=[2, 6], obs_time=[7, 12]))
        @test LogDensityProblems.logdensity(stan_instantiate(new), u) ==
              LogDensityProblems.logdensity(stan_instantiate(reprocess(fits[1],
                  (; delay=[2.0, 6.0], obs_time=[7.0, 12.0]))), u)
        # The other continuous laws whose Stan function takes reals alone.
        inverse_gaussian = @brm begin
            s ~ Exponential(1)
            delay .~ InverseGaussian.(s, 1.0)
        end
        bounded = @brm begin
            s ~ Exponential(1)
            delay .~ truncated.(Normal.(3.0, s), 0.0, 30.0)
        end
        for law in (inverse_gaussian, bounded)
            stan = [stan_instantiate(SBBRMI(law((; data.delay)); mod=@__MODULE__))
                    for data in (real, counted)]
            @test LogDensityProblems.logdensity(stan[1], [0.3]) ==
                  LogDensityProblems.logdensity(stan[2], [0.3])
        end
    end

    @testset "exact secondary times and row checks" begin
        df = (; delay=[3.2, 4.7, 1.1], pwindow=[1.0, 2.0, 1.0])
        brmi = @brm df begin
            mu ~ 1
            log(sigma) ~ 1
            delay .~ primary_censored.(LogNormal(mu, sigma), Uniform.(0, pwindow))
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
            delay .~ double_interval_censored.(LogNormal(mu, sigma), nothing, nothing, obs_time; interval=1.0)
        end
        @test_throws r"outside the truncation bounds" SBBRMI(builder(bad); mod=@__MODULE__)
        @test_throws r"outside the truncation bounds" RKBRMI(builder(bad))
        # Scalar keywords stay keywords under broadcast; `primary_event=nothing` matches `Uniform(0, 1)`.
        ok = (; delay=[3.0, 4.5], obs_time=[9.0, 10.0])
        explicit_u = @brm ok begin
            mu ~ 1
            log(sigma) ~ 1
            delay .~ double_interval_censored.(LogNormal(mu, sigma), Uniform(0.0, 1.0), nothing, obs_time; interval=1.0)
        end
        scalar_kw = @brm ok begin
            mu ~ 1
            log(sigma) ~ 1
            delay .~ double_interval_censored.(LogNormal(mu, sigma); primary_event=Uniform(0, 1), upper=12.0, interval=1.0)
        end
        for (m1, m2) in ((builder(ok), explicit_u),)
            rk1, rk2 = RKBRMI(m1), RKBRMI(m2)
            l1 = prepare_query(rk1.model, rk_bound_plan(rk1), :likelihood)
            l2 = prepare_query(rk2.model, rk_bound_plan(rk2), :likelihood)
            @test Base.invokelatest(l1, [1.4, -0.5]) ≈ Base.invokelatest(l2, [1.4, -0.5]) rtol = 1e-12
            @test string(StanBlocks.stan_code(SBBRMI(m1; mod=@__MODULE__))) ==
                  string(StanBlocks.stan_code(SBBRMI(m2; mod=@__MODULE__)))
        end
        rk_kw = RKBRMI(scalar_kw)
        l_kw = prepare_query(rk_kw.model, rk_bound_plan(rk_kw), :likelihood)
        @test isfinite(Base.invokelatest(l_kw, [1.4, -0.5]))
        @test occursin("brm_censored_delay", string(StanBlocks.stan_code(SBBRMI(scalar_kw; mod=@__MODULE__))))
        # Duplicate positional and keyword slot is refused on both backends.
        dup = @brm ok begin
            mu ~ 1
            log(sigma) ~ 1
            delay .~ double_interval_censored.(LogNormal(mu, sigma), Uniform(0, 1); primary_event=Uniform(0, 2), interval=1.0)
        end
        @test_throws r"got `primary_event` twice" SBBRMI(dup; mod=@__MODULE__)
        @test_throws r"got `primary_event` twice" RKBRMI(dup)
        @test_throws r"LogNormal`, `Gamma` or `Weibull`" SBBRMI((@brm (; y=[1.0]) begin
            mu ~ 1
            y .~ primary_censored.(Normal(mu, 1.0), Uniform(0, 1))
        end); mod=@__MODULE__)
    end
end

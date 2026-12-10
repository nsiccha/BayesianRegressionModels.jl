using Test
using BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, LogDensityProblems
import Enzyme
using DifferentiationInterface: AutoEnzyme

const BRM = BayesianRegressionModels

@testset "censored PMFs at extreme parameters" begin
    @testset "tiny Gamma shape and large scale do not throw" begin
        # A fixed mean and an increasing standard deviation, as reached by
        # a positive parameter's unconstrained trajectory. A non-finite PMF
        # is a rejected numerical evaluation, never a clipped probability.
        for sd in (10.0, 1e3, 1e6, 1e10, 1e15, 1e40, 1e100),
            drop_zero in (false, true), normalise in (false, true)
            shape, scale = (12.0 / sd)^2, sd^2 / 12.0
            p = censored_pmf(Gamma(shape, scale); D=40, drop_zero, normalise)
            @test length(p) == 40 - drop_zero
            @test all(x -> isnan(x) || 0 <= x <= 1, p)
            if normalise && all(isfinite, p)
                @test sum(p) ≈ 1
            end
        end
    end

    @testset "huge finite Gamma shapes near their mean" begin
        # The maintained SpecialFunctions fork preserves the near-mean
        # displacement without throwing at these finite inputs. A derivative
        # may be nonfinite, but both primal and augmented primal must return.
        for (a, b) in ((1e12, 1e-12), (1e20, 1e-20), (1e300, 1e-300)), w in (1, 1.0)
            objective(a, b) = sum(BRM._cd_pmf_gamma(12, w, true, true, 0, a, b))
            p = censored_pmf(Gamma(a, b); D=12, primary_window=w, drop_zero=true)
            @test all(x -> isnan(x) || 0 <= x <= 1, p)
            @test isnan(sum(p)) || sum(p) ≈ 1
            result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, objective,
                Enzyme.Active, Enzyme.Active(a), Enzyme.Active(b))
            @test isequal(result[2], sum(p)) || result[2] ≈ sum(p)
        end
    end

    @testset "degenerate parameters in the parameter-level kernels" begin
        # RK calls these kernels without constructing a checked Distributions
        # object. Reject overflow/underflow before special functions run,
        # including during Enzyme's augmented primal.
        for (fn, logpdf_fn, invalid) in (
            (BRM._cd_pmf_gamma, BRM._cd_logpdf_gamma, ((0.0, Inf), (0.0, 1.0), (-1.0, 1.0),
                (Inf, 1.0), (1.0, Inf), (NaN, 1.0), (1.0, NaN), (1.0, 0.0))),
            (BRM._cd_pmf_lognormal, BRM._cd_logpdf_lognormal, ((0.0, Inf), (Inf, 1.0), (-Inf, 1.0),
                (NaN, 1.0), (0.0, NaN), (0.0, 0.0), (0.0, -1.0))),
            (BRM._cd_pmf_weibull, BRM._cd_logpdf_weibull, ((0.0, Inf), (0.0, 1.0), (-1.0, 1.0),
                (Inf, 1.0), (1.0, Inf), (NaN, 1.0), (1.0, NaN), (1.0, 0.0),
                (nextfloat(0.0), 1.0))),
        )
            objective(a, b) = sum(fn(12, 1.0, true, true, 0, a, b))
            for (a, b) in invalid
                @test all(isnan, fn(12, 1.0, true, true, 0, a, b))
                @test all(isnan, fn(12, 1.0, true, false, 0, a, b))
                result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, objective,
                    Enzyme.Active, Enzyme.Active(a), Enzyme.Active(b))
                @test isnan(result[2])
                for interval in (0.0, 1.0)
                    density(a, b) = logpdf_fn(4.0, 1.0, 0.0, 12.0, interval, a, b)
                    @test density(a, b) == -Inf
                    density_result = Enzyme.autodiff(Enzyme.ReverseWithPrimal,
                        density, Enzyme.Active, Enzyme.Active(a), Enzyme.Active(b))
                    @test density_result[2] == -Inf
                end
            end
        end
    end

    @testset "ordinary values retain their derivatives" begin
        for (fn, a, b) in ((BRM._cd_pmf_gamma, 2.5, 3.0),
                           (BRM._cd_pmf_lognormal, 1.5, 0.5),
                           (BRM._cd_pmf_weibull, 1.5, 4.0))
            objective(a, b) = sum((1:11) .* fn(12, 1.3, true, true, 0, a, b))
            grad = Enzyme.autodiff(Enzyme.Reverse, objective, Enzyme.Active,
                Enzyme.Active(a), Enzyme.Active(b))[1]
            h = 1e-5
            @test grad[1] ≈ (objective(a + h, b) - objective(a - h, b)) / (2h) rtol=1e-6
            @test grad[2] ≈ (objective(a, b + h) - objective(a, b - h)) / (2h) rtol=1e-6
        end
    end

    @testset "RK value and gradient survive an overflowing trajectory" begin
        builder = @brm begin
            spread ~ truncated(Normal(3.0, 1.0); lower=1.0)
            pmf = censored_pmf(Gamma((12.0 / spread)^2, spread^2 / 12.0);
                D=12, drop_zero=true)
            y .~ Normal.(pmf, 0.1)
        end
        rk = RKBRMI(builder((; y=fill(0.1, 11))))
        problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        v, g = LogDensityProblems.logdensity_and_gradient(problem, [log(2.0)])
        @test isfinite(v) && all(isfinite, g)
        for u in (5.0, 50.0, 200.0, 360.0, 400.0, 710.0, 800.0)
            value = LogDensityProblems.logdensity(problem, [u])
            ad_value, grad = LogDensityProblems.logdensity_and_gradient(problem, [u])
            @test isequal(value, ad_value) || value ≈ ad_value
            @test length(grad) == 1
            u >= 360 && @test !isfinite(value)
        end
    end
end

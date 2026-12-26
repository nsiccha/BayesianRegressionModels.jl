# Hand-written `@rkppl` models whose delay masses come from `censored_pmf` of
# ReactiveKernels' own law values, with their data, points and the same masses from
# `censored_pmf(::Distributions.Distribution)`. `censored_delays.jl` checks the native
# side and the C++ entries, `rk_jax_delays.jl` the Python modules.
const RKPPL_DELAYS = (
    lognormal = (;
        model = (@rkppl begin
            mu ~ Normal(1.5, 0.5)
            sigma ~ LogNormal(-0.9, 0.3)
            pmf = censored_pmf(LogNormal(mu, sigma); D = 15)
            y .~ Normal.(pmf, 0.01)
        end),
        y = censored_pmf(LogNormal(1.6, 0.4); D = 15) .+ 0.002 .* sin.(1:15),
        u = [1.6, log(0.4)], tail = [3.5, log(0.0182)],
        priors = (Normal(1.5, 0.5), Normal(-0.9, 0.3)),
        pmf = u -> censored_pmf(LogNormal(u[1], exp(u[2])); D = 15)),
    gamma = (;
        model = (@rkppl begin
            shape ~ LogNormal(0.9, 0.3)
            scale ~ LogNormal(0.5, 0.3)
            pmf = censored_pmf(Gamma(shape, scale); D = 15)
            y .~ Normal.(pmf, 0.01)
        end),
        y = censored_pmf(Gamma(2.5, 1.6); D = 15) .+ 0.002 .* cos.(1:15),
        u = [log(2.5), log(1.6)], tail = [log(200.0), log(20.0)],
        priors = (Normal(0.9, 0.3), Normal(0.5, 0.3)),
        pmf = u -> censored_pmf(Gamma(exp(u[1]), exp(u[2])); D = 15)),
    weibull = (;
        model = (@rkppl begin
            shape ~ LogNormal(0.4, 0.3)
            scale ~ LogNormal(1.6, 0.3)
            pmf = censored_pmf(Weibull(shape, scale); D = 15)
            y .~ Normal.(pmf, 0.01)
        end),
        y = censored_pmf(Weibull(1.5, 5.0); D = 15) .+ 0.002 .* sin.(1:15),
        u = [log(1.5), log(5.0)], tail = [log(50.0), log(100.0)],
        priors = (Normal(0.4, 0.3), Normal(1.6, 0.3)),
        pmf = u -> censored_pmf(Weibull(exp(u[1]), exp(u[2])); D = 15)),
    # A law bound to a name, a two-day primary window, lag 0 dropped and a shift.
    shifted_gamma = (;
        model = (@rkppl begin
            shape ~ LogNormal(0.8, 0.2)
            scale ~ LogNormal(2.1, 0.2)
            d = Gamma(shape, scale)
            pmf = censored_pmf(d; D = 20, drop_zero = true, primary_window = 2.0, shift = -6)
            y .~ Normal.(pmf, 0.01)
        end),
        y = censored_pmf(Gamma(2.262, 1 / 0.126); D = 20, drop_zero = true,
            primary_window = 2.0, shift = -6) .+ 0.001 .* sin.(1:19),
        u = [log(2.262), log(1 / 0.126)],
        priors = (Normal(0.8, 0.2), Normal(2.1, 0.2)),
        pmf = u -> censored_pmf(Gamma(exp(u[1]), exp(u[2])); D = 20, drop_zero = true,
            primary_window = 2.0, shift = -6)))

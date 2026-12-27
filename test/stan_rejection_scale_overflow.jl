# test/stan_rejection_scale_overflow.jl — the Stan target of an SBBRMI model
# answers -Inf where Stan's samplers reject a proposal (snag
# stan-gamma-scale-3ce876df).
#
# Run: julia --project=test test/stan_rejection_scale_overflow.jl
#
# A sampler's far leapfrog point can put a positive scale's unconstrained
# coordinate so high that Stan's `exp` overflows to `Inf`. The Gamma prior then
# raises a `std::domain_error`, which Stan's own samplers treat as a rejected
# proposal. The target used to answer `NaN` with every derivative non-finite,
# which a sampler counts as a defect in the target. StanBlocks 0.2.97 answers
# `-Inf` with a `NaN`-filled gradient for exactly that class of failure, given
# BridgeStan.jl from its dogfood line (`BridgeStan.StanDomainError`, pinned in
# test/Project.toml and test/setup_env.jl); BridgeStan called directly still
# raises it. This checks a scalar noise scale and a group scale, both in either
# `nan_on_error` mode and through BRM's adaptive-centering wrapper, and that
# ordinary points keep finite values whose gradients match finite differences.
# A second set covers an `AR1Normal` panel's saturated persistence and its
# Exponential group and `cdar` scales (co-reports of snag
# ar1normal-nan-at-9d938d4b), with near-boundary points that stay finite.
using Test
using BayesianRegressionModels
using BridgeStan
using Distributions: Beta, Exponential, Gamma, Normal
import DifferentiationInterface as DI
import Enzyme
using LogDensityProblems
import StanBlocks
using WarmupHMC

@testset "Stan target rejects overflowing Gamma scale priors" begin
    @test isdefined(BridgeStan, :StanDomainError)
    data = (; subject=[1, 2, 1, 2], y=[0.2, -0.4, 0.6, 0.1])
    model = @brm data begin
        noise ~ Gamma(3.0, 0.5)
        mu ~ 1 + (1 | p | subject)
        sd(:, p) ~ Gamma(3.0, 0.5)
        y .~ Normal.(mu, noise)
    end
    sb = SBBRMI(model; mod=@__MODULE__, total_groups=())
    problem = StanBlocks.stan_instantiate(sb)
    strict = StanBlocks.stan_instantiate(sb; nan_on_error=false)
    @test problem isa StanBlocks.StanTarget
    names = string.(BridgeStan.param_unc_names(problem.model))
    dim = LogDensityProblems.dimension(problem)
    @test dim == length(names)

    @testset "ordinary points are unchanged" begin
        for q in (zeros(dim), collect(range(-0.15, 0.15; length=dim)))
            value, grad = LogDensityProblems.logdensity_and_gradient(problem, q)
            raw, raw_grad = BridgeStan.log_density_gradient(problem.model, q)
            @test value == raw && grad == raw_grad
            @test isfinite(value) && all(isfinite, grad)
            for i in eachindex(q)
                delta = zeros(dim)
                delta[i] = 1e-5
                fd = (LogDensityProblems.logdensity(problem, q + delta) -
                      LogDensityProblems.logdensity(problem, q - delta)) / 2e-5
                @test grad[i] ≈ fd atol = 1e-7
            end
        end
    end

    # Both maps: with the grouping's mean as its own coordinate, the default, an
    # overflowing scale also reaches the intercept through that mean.
    wrappers = [adaptive_centering_problem(sb, problem, DI.AutoEnzyme(); block_means)
                for block_means in (true, false)]
    for name in ("noise", "b_p_subject_tau.1")
        @testset "overflowing $name" begin
            i = only(findall(==(name), names))
            q = zeros(dim)
            q[i] = 1000.0
            for target in (problem, strict)
                @test LogDensityProblems.logdensity(target, q) == -Inf
                value, grad = LogDensityProblems.logdensity_and_gradient(target, q)
                @test value == -Inf
                @test length(grad) == dim && all(isnan, grad)
            end
            @test_throws BridgeStan.StanDomainError BridgeStan.log_density_gradient(problem.model, q)
            for wrapped in wrappers
                @test LogDensityProblems.logdensity(wrapped, q) == -Inf
                @test first(LogDensityProblems.logdensity_and_gradient(wrapped, q)) == -Inf
            end
        end
    end
end

# Co-reports dc032bec / eb6ca815 (snag ar1normal-nan-at-9d938d4b): the same
# typed rejection covers an `AR1Normal` plate whose persistence `atanh(phi)`
# saturates `tanh`, and noncentered Exponential group and `cdar` scales whose
# `exp` overflows. The model is that report's synthetic panel, smaller.
const AR1_PANEL = @brm begin
    mu ~ 1 + (1 | country) + cdar(quarter; by = world)
    log(sigma) ~ 1 + (1 | country)
    atanh(phi) ~ 1 + (1 | country)
    effect(mu, Intercept) ~ Normal(0.5, 1)
    effect(sigma, Intercept) ~ Normal(0, 1.5)
    effect(phi, Intercept) ~ Normal(0, 1)
    sd(mu, country) ~ Exponential(1)
    sd(sigma, country) ~ Exponential(1)
    sd(phi, country) ~ Exponential(1)
    sd(mu, cdar(quarter)) ~ Exponential(1)
    ar(mu, cdar(quarter)) ~ Beta(2, 2)
    @plate for p in groups(country; order = quarter)
        y[p] ~ AR1Normal(mu[p], sigma[p], phi[p]; time = quarter[p])
    end
end

function ar1_panel(; N=4, T=10)
    country, quarter, y = String[], Int[], Float64[]
    for c in 1:N
        first = c == N ? 4 : 1    # one series starts later: an unbalanced panel
        for t in first:T
            push!(country, "c$c"); push!(quarter, t)
            push!(y, 0.7 + 0.2 * sin(1.3c + 0.7t) + 0.05 * cos(2.1t))
        end
    end
    (; country, quarter, y, world=fill("all", length(y)))
end

@testset "AR1 persistence and group scales reject where Stan does" begin
    sb = SBBRMI(AR1_PANEL(ar1_panel()); mod=@__MODULE__)
    raw = StanBlocks.stan_instantiate(sb)
    # The per-innovation frame starts at the compiled coordinates, so the
    # wrapper without the grouping means is the raw density at the same point; the
    # level frame's rejections are checked in test/adaptive_cdar_level_policy.jl.
    adaptive = adaptive_centering_problem(sb, raw, DI.AutoEnzyme(); block_means=false,
                                          cdar_coordinates=:innovations)
    split = adaptive_centering_problem(sb, raw, DI.AutoEnzyme();
                                       cdar_coordinates=:innovations)
    names = string.(BridgeStan.param_unc_names(raw.model))
    origin = zeros(length(names))
    original = LogDensityProblems.logdensity_and_gradient(raw, origin)
    @test isfinite(original[1]) && all(isfinite, original[2])
    at(name, value) = (q = copy(origin); q[only(findall(==(name), names))] = value; q)

    for (name, value) in (("pop_atanh_phi_beta_pop.1", -30.0),
                          ("pop_atanh_phi_beta_pop.1", 30.0),
                          ("b_mu__country_country_tau.1", 710.0),
                          ("cdar_mu_quarter_sigma", 710.0))
        q = at(name, value)
        for target in (raw, adaptive, split)
            @test LogDensityProblems.logdensity(target, q) == -Inf
            value_, grad = LogDensityProblems.logdensity_and_gradient(target, q)
            @test value_ == -Inf && axes(grad) == axes(q)
        end
        @test_throws BridgeStan.StanDomainError BridgeStan.log_density_gradient(raw.model, q)
    end

    # A scale that rounds to zero, or a persistence just short of one, is not a
    # rejection while its density and scores stay representable.
    for (name, value) in (("pop_atanh_phi_beta_pop.1", -19.0),
                          ("pop_atanh_phi_beta_pop.1", 19.0),
                          ("b_mu__country_country_tau.1", -750.0))
        q = at(name, value)
        expected = LogDensityProblems.logdensity_and_gradient(raw, q)
        @test isfinite(expected[1]) && all(isfinite, expected[2])
        @test expected == BridgeStan.log_density_gradient(raw.model, q)
        actual = LogDensityProblems.logdensity_and_gradient(adaptive, q)
        @test actual[1] ≈ expected[1]
        @test actual[2] ≈ expected[2]
    end
    @test LogDensityProblems.logdensity_and_gradient(raw, origin) == original
end

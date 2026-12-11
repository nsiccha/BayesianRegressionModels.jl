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
using Test
using BayesianRegressionModels
using BridgeStan
using Distributions: Gamma, Normal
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
        y ~ Normal(mu, noise)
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

    wrapped = adaptive_centering_problem(sb, problem, DI.AutoEnzyme())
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
            @test LogDensityProblems.logdensity(wrapped, q) == -Inf
            @test first(LogDensityProblems.logdensity_and_gradient(wrapped, q)) == -Inf
        end
    end
end

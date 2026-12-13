# Independent native checks for the two leveled families beside ordinals.
using Test, BayesianRegressionModels, ReactiveKernelsPPL, Distributions
using Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "rk_source_roundtrip.jl"))

function check_leveled(brmi, oracle)
    backend = check_rk_source_roundtrip(BRM.RKBRMI(brmi))
    N = backend.model.layout.total
    for u in (zeros(N), collect(range(-0.2, 0.3; length=N)))
        problem = BRM.rk_logdensity_problem(backend;
            ad_backend=AutoEnzyme(; mode=Enzyme.Reverse), u0=u)
        saved = copy(u)
        lp, g = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test lp ≈ oracle(u) atol=1e-11
        h = 1e-5
        fd = map(eachindex(u)) do i
            plus, minus = copy(u), copy(u)
            plus[i] += h
            minus[i] -= h
            (oracle(plus) - oracle(minus)) / (2h)
        end
        @test g ≈ fd atol=1e-6 rtol=1e-5
        @test isequal(u, saved)
    end
end

@testset "ordinary categorical reference probabilities" begin
    data = (; x=[-1.0, 0.2, 0.5, -0.4, 1.1, 0.0], y=[2, 1, 3, 2, 1, 3])
    model = @brm data begin
        a ~ 1 + x
        b ~ 1 + x
        y .~ CategoricalLogit.(a, b)
    end
    # Four named, unconstrained Normal coefficients in authored order.
    function oracle(u)
        a = u[1] .+ u[2] .* data.x
        b = u[3] .+ u[4] .* data.x
        likelihood = sum(eachindex(data.y)) do i
            p = exp.([0.0, a[i], b[i]])
            logpdf(Categorical(p / sum(p)), data.y[i])
        end
        likelihood + sum(logpdf.(Normal(), u))
    end
    check_leveled(model, oracle)
end

@testset "ordinary multinomial row observations" begin
    data = (; y=[3 1 0; 2 2 1; 0 0 5; 1 1 1; 4 0 0; 2 1 2],
        n=[4, 5, 5, 3, 4, 5])
    model = @brm data begin
        p ~ Dirichlet(3, 1.0)
        y ~ Multinomial(n, p)
    end
    function oracle(u)
        # Stan's simplex transform, which RK samples since ReactiveKernelsPPL
        # 0.1.377, derived independently: the softmax of the isometric
        # sum-to-zero vector of the two free coordinates, with log-Jacobian
        # `sum(log, p) + log(3) / 2`.
        z = [u[1]/sqrt(2) + u[2]/sqrt(6), -u[1]/sqrt(2) + u[2]/sqrt(6), -2u[2]/sqrt(6)]
        p = exp.(z) ./ sum(exp.(z))
        jac = sum(log, p) + log(3) / 2
        sum(logpdf(Multinomial(data.n[i], p), vec(data.y[i, :]))
            for i in axes(data.y, 1)) + logpdf(Dirichlet(3, 1.0), p) + jac
    end
    check_leveled(model, oracle)
end

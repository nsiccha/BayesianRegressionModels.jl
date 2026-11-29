# test/ar1_normal_laplace.jl — the embedded Laplace of an `AR1Normal` plate
# cell over a weekly `cdar` walk separates by series and grows linearly in the
# window.
#
# Run: julia --startup-file=no --project=test test/ar1_normal_laplace.jl [filter...]
#
# `z[p] ~ AR1Normal(mu[p], sigma[p], phi[p]; time = t[p])` in a
# `@plate for p in groups(serie; order = t)` cell, where every hour of a week
# reads its series' weekly walk state. Integrating the walks (`integrate =
# (:serie_w,)`), each series' states share likelihood terms only with each
# other, so the sparse Laplace has one component per series. Each hour's
# conditional density reads at most two weekly states, so the cost of one
# gradient grows linearly with the weeks. While ReactiveKernels reported a cell
# whose `mu` came through a population term as reading every series' states,
# and an observed `@scan` as one term over its whole series, the problem had one
# component of all states and the bytes of one gradient grew about 7× per
# doubling of the window (snag `ar1normal-plate-a2960527`; ReactiveKernels
# snags `cell-footprint-h-95e7b619` and `observed-scan-pl-df7dad18`). While it
# reported each hour's term as reading every week of its series (`vec(eta)[i]`
# of the walk frame's `eta = reshape(flat, P, W)` read whole rows, ReactiveKernels
# snag `observed-scan-en-20041955`), the problem separated by series but the
# bytes grew 2.6× and then 2.9× per doubling.
#
# The model is Gaussian in the walk states, so the Laplace marginal is exact.
# The oracle integrates the public log density over the states densely: one
# Newton step from zero with the Hessian from central differences of its
# gradient, then `f(z*) + n/2 log 2π - logdet(H)/2`.
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
using LinearAlgebra, LogDensityProblems, Random

const AR1_LAPLACE_SERIES = 3
const AR1_LAPLACE_HOURS = 24

ar1_laplace_model() = @brm begin
    level ~ 0 + serie_w + cdar(woche_w; by = serie_w)
    effect(level, serie_w) ~ Normal(0.0, 1.0)
    sd(level, cdar(woche_w)) ~ Normal(0.0, 1.0)
    ar(level, cdar(woche_w)) ~ Beta(8, 2)
    level_h = level[pos_w]
    mu ~ 0 + offset(level_h) + x
    effect(mu, x) ~ Normal(0.0, 1.0)
    atanh(phi) ~ 0 + serie
    effect(phi, serie) ~ Normal(1.5, 1.0)
    log(sigma) ~ 0 + serie
    effect(sigma, serie) ~ Normal(-1.0, 1.0)
    @plate for p in groups(serie; order = t)
        z[p] ~ AR1Normal(mu[p], sigma[p], phi[p]; time = t[p])
    end
end

# `S` series of `W` weeks of `H` hourly rows; `pos_w` is each hour's row of the
# weekly table (`serie_w`, `woche_w`).
function ar1_laplace_data(W; S = AR1_LAPLACE_SERIES, H = AR1_LAPLACE_HOURS, rng = Xoshiro(20261128))
    keys = ["s$k" for k in 1:S]
    n = W * H
    week = repeat(1:W; inner = H)
    (; serie = repeat(keys; inner = n), t = repeat(1:n, S), x = randn(rng, S * n),
        z = randn(rng, S * n), pos_w = [(k - 1) * W + w for k in 1:S for w in week],
        serie_w = repeat(keys; inner = W), woche_w = repeat(Float64.(1:W); outer = S))
end

ar1_laplace_problem(rk) = brm_laplace_problem(rk; ad_backend = NLME_AD, integrate = (:serie_w,))

# The exact marginal at sampled coordinates `x`, from the public density alone.
function ar1_laplace_oracle(public, p, x; h = 1e-4)
    u = zeros(length(p.u))
    u[p.population] .= x
    states = p.integrated
    n = length(states)
    function grad(z)
        v = copy(u)
        v[states] .= z
        LogDensityProblems.logdensity_and_gradient(public, v)[2][states]
    end
    z0 = zeros(n)
    H = -reduce(hcat, ((grad(z0 + h * e) - grad(z0 - h * e)) / (2h)
        for e in eachcol(Matrix{Float64}(I, n, n))))
    H = Symmetric((H + H') / 2)
    zstar = z0 + H \ grad(z0)
    v = copy(u)
    v[states] .= zstar
    LogDensityProblems.logdensity(public, v) + n * log(2pi) / 2 - logdet(H) / 2
end

ar1_laplace_fd(f, x; h = 1e-5) = [(f(x + h * e) - f(x - h * e)) / (2h)
    for e in eachcol(Matrix{Float64}(I, length(x), length(x)))]

@testset "AR1Normal cell under the sparse Laplace" begin
    @stestset "exact marginal: value and gradient against a dense oracle" begin
        rk = RKBRMI(ar1_laplace_model()(ar1_laplace_data(2)))
        p = ar1_laplace_problem(rk)
        public = rk_logdensity_problem(rk; ad_backend = NLME_AD)
        oracle(x) = ar1_laplace_oracle(public, p, x)
        rng = Xoshiro(20261129)
        for _ in 1:3
            x = 0.3 .* randn(rng, length(p.population))
            value, gradient = LogDensityProblems.logdensity_and_gradient(p, x)
            @test value ≈ oracle(x) atol = 1e-6 rtol = 1e-9
            @test gradient ≈ ar1_laplace_fd(oracle, x) atol = 1e-4 rtol = 1e-5
        end
    end

    @stestset "one component per series, each cell reading its own series" begin
        for W in (2, 4)
            p = ar1_laplace_problem(RKBRMI(ar1_laplace_model()(ar1_laplace_data(W))))
            @test length(p.integrated) == AR1_LAPLACE_SERIES * W
            @test sort(length.(p.components)) == fill(W, AR1_LAPLACE_SERIES)
            # One summand per hour, each reading its own week's state and, at a
            # week boundary, the previous week's: at most two of its series' W.
            terms = [t for g in p.cells if g isa BayesianRegressionModels._BRMSumCellGroup
                for c in g.cells for reduction in c.terms for t in reduction]
            @test length(terms) == AR1_LAPLACE_SERIES * W * AR1_LAPLACE_HOURS
            @test maximum(t -> length(t.lz), terms) <= 2
        end
    end

    @stestset "one gradient's bytes grow linearly with the weeks" begin
        weeks = (2, 4, 8)
        bytes = map(weeks) do W
            rk = RKBRMI(ar1_laplace_model()(ar1_laplace_data(W)))
            p = ar1_laplace_problem(rk)
            x = brm_start(rk, (;); base = :prior_median)[p.population]
            LogDensityProblems.logdensity_and_gradient(p, x)
            LogDensityProblems.logdensity_and_gradient(p, x)
            @allocated LogDensityProblems.logdensity_and_gradient(p, x)
        end
        growth = [b / a for (a, b) in zip(bytes, bytes[2:end])]
        println("AR1_LAPLACE_COST ", (; weeks, hours_per_week = AR1_LAPLACE_HOURS,
            series = AR1_LAPLACE_SERIES, bytes, growth = round.(growth; digits = 2)))
        flush(stdout)
        # Linear growth doubles the bytes; one dense block per series gave 7.
        for g in growth
            @test g <= 2.6
        end
    end
end

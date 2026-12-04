# julia --project=test test/conditional_levels.jl
#
# The plain-Julia conditional draws of `condition_groups` (src/conditional_levels.jl)
# against brute-force grid integration of the same posteriors, written with
# Distributions' densities rather than BRM's reading terms.
module TestConditionalLevels
using BayesianRegressionModels, Distributions, Random, Statistics, Test, LinearAlgebra
const BRM = BayesianRegressionModels

reading_law(family, eta, aux) = family == 0 ? Normal(eta, aux) :
    family == 1 ? Poisson(exp(eta)) : NegativeBinomial(exp(aux), exp(aux) / (exp(aux) + exp(eta)))
loglik(family, y, shift, aux, rows, location) =
    sum((logpdf(reading_law(family, shift[i] + location, aux[i]), y[i]) for i in rows); init=0.0)

const GRID = range(-10, 10; length=4001)
const STEP = step(GRID)

# Mean, SD and the 10% / 90% quantiles of an unnormalized log density on `GRID`.
function grid_summary(logdensity)
    lp = logdensity.(GRID)
    w = exp.(lp .- maximum(lp))
    w ./= sum(w)
    m = sum(w .* GRID)
    cdf = cumsum(w)
    (; mean=m, sd=sqrt(sum(w .* (GRID .- m) .^ 2)),
       q10=GRID[findfirst(>=(0.1), cdf)], q90=GRID[findfirst(>=(0.9), cdf)])
end

function check_draws(draws, ref; label)
    n = length(draws)
    @testset "$label" begin
        @test abs(mean(draws) - ref.mean) < 4.5 * ref.sd / sqrt(n)
        @test std(draws) ≈ ref.sd rtol = 0.03
        @test abs(quantile(draws, 0.1) - ref.q10) < 0.05 * ref.sd + 2STEP
        @test abs(quantile(draws, 0.9) - ref.q90) < 0.05 * ref.sd + 2STEP
    end
end

const N = 20_000

@testset "each level's draw matches its conditional on a grid" begin
    # Three levels: several readings, one zero count, and none (the prior).
    y = [0, 3, 40, 7]
    shift = [-0.4, 0.2, 2.9, 1.1]
    index = [1, 1, 2, 1]
    scale = 0.8
    for (family, aux) in ((1, zeros(4)), (3, log.([2.0, 2.0, 5.0, 0.7])))
        rng = Xoshiro(41 + family)
        draws = reduce(hcat, (BRM._brm_conditional_levels(rng, family, y, shift, aux, index,
            scale, 3) for _ in 1:N))
        for g in 1:3
            rows = findall(==(g), index)
            ref = grid_summary(x -> logpdf(Normal(), x) + loglik(family, y, shift, aux, rows, scale * x))
            check_draws(draws[g, :], ref; label="family $family, level $g")
        end
    end
    # A Normal reading: the closed form against the same grid.
    y, aux = [1.2, -0.3, 2.0], [0.5, 1.5, 0.3]
    rng = Xoshiro(7)
    draws = reduce(hcat, (BRM._brm_conditional_levels(rng, 0, y, zeros(3), aux, [1, 1, 2],
        scale, 2) for _ in 1:N))
    for g in 1:2
        rows = findall(==(g), [1, 1, 2])
        ref = grid_summary(x -> logpdf(Normal(), x) + loglik(0, y, zeros(3), aux, rows, scale * x))
        check_draws(draws[g, :], ref; label="Normal, level $g")
    end
    @test_throws "positive Normal measurement SD" BRM._brm_conditional_levels(Xoshiro(1), 0,
        [1.0], [0.0], [0.0], [1], 1.0, 1)
end

@testset "a level's integrated likelihood by Gauss–Hermite" begin
    y, shift, aux = [0, 4, 11], [-0.5, 0.3, 1.0], log.([1.5, 1.5, 3.0])
    rows, scale = [1, 2, 3], 0.6
    for family in (1, 3)
        exact(r) = log(sum(exp(logpdf(Normal(), x) + loglik(family, y, shift, aux, rows, r + scale * x))
            for x in GRID) * STEP)
        q(r) = BRM._brm_count_integrated(r, rows, family, y, shift, aux, scale)
        h = 1e-4
        for r in (-1.3, 0.0, 0.9)
            # Constants the reading terms drop cancel in a difference.
            @test q(r)[1] - q(0.25)[1] ≈ exact(r) - exact(0.25) atol = 1e-8
            @test q(r)[2] ≈ (exact(r + h) - exact(r - h)) / 2h rtol = 1e-6
            @test q(r)[3] ≈ (exact(r + h) - 2exact(r) + exact(r - h)) / h^2 rtol = 1e-4
        end
    end
end

# The joint posterior of redrawn levels ξ and conditioned levels x inside them,
# by nested grid integration: ξ's marginal integrates each x on the grid.
function joint_reference(family, y, shift, aux, index, scale, outer, outer_scale, k)
    inner = findall(==(k), outer)
    rowsof(j) = findall(==(j), index)
    xgrid = range(-9, 9; length=1201)
    function inner_terms(r, j)
        lw = [logpdf(Normal(), x) + loglik(family, y, shift, aux, rowsof(j), r + scale * x) for x in xgrid]
        c = maximum(lw)
        w = exp.(lw .- c)
        (c + log(sum(w)), sum(w .* xgrid) / sum(w), sum(w .* xgrid .^ 2) / sum(w))
    end
    ξgrid = range(-7, 7; length=701)
    terms = [[inner_terms(outer_scale * ξ, j) for j in inner] for ξ in ξgrid]
    lp = [logpdf(Normal(), ξ) + sum((t[1] for t in ts); init=0.0) for (ξ, ts) in zip(ξgrid, terms)]
    w = exp.(lp .- maximum(lp))
    w ./= sum(w)
    m = sum(w .* ξgrid)
    ξref = (; mean=m, sd=sqrt(sum(w .* (ξgrid .- m) .^ 2)))
    xref = map(eachindex(inner)) do a
        m1 = sum(w[b] * terms[b][a][2] for b in eachindex(w))
        m2 = sum(w[b] * terms[b][a][3] for b in eachindex(w))
        (; level=inner[a], mean=m1, sd=sqrt(m2 - m1^2))
    end
    ξref, xref
end

@testset "a redrawn level and the conditioned levels in it, jointly" begin
    # Outer level 1 holds inner levels 1 and 2, outer level 2 holds inner 3,
    # outer level 3 holds none (its prior).
    y = [0, 2, 9, 5, 1]
    shift = [0.1, -0.2, 1.4, 0.8, -0.6]
    index = [1, 1, 2, 3, 2]
    outer = [1, 1, 2]
    scale, outer_scale = 0.5, 1.1
    for (family, aux) in ((1, zeros(5)), (3, log.([3.0, 3.0, 1.2, 8.0, 1.2])), (0, [0.6, 0.9, 0.4, 1.0, 0.7]))
        yf = family == 0 ? float.(y) ./ 3 : y
        rng = Xoshiro(100 + family)
        samples = [BRM._brm_joint_conditional_levels(rng, family, yf, shift, aux, index, scale, 3,
            outer, outer_scale, 3) for _ in 1:N]
        ξ = reduce(hcat, first.(samples))
        x = reduce(hcat, last.(samples))
        for k in 1:2
            ξref, xref = joint_reference(family, yf, shift, aux, index, scale, outer, outer_scale, k)
            @test abs(mean(ξ[k, :]) - ξref.mean) < 4.5 * ξref.sd / sqrt(N)
            @test std(ξ[k, :]) ≈ ξref.sd rtol = 0.03
            for r in xref
                @test abs(mean(x[r.level, :]) - r.mean) < 4.5 * r.sd / sqrt(N)
                @test std(x[r.level, :]) ≈ r.sd rtol = 0.03
            end
        end
        @test abs(mean(ξ[3, :])) < 4.5 / sqrt(N)
        @test std(ξ[3, :]) ≈ 1 rtol = 0.03
    end
end

@testset "Normal readings: the joint draw is the joint Gaussian posterior" begin
    # y = shift + outer_scale·ξ[outer[index]] + scale·x[index] + noise; the
    # posterior of (ξ, x) by linear algebra.
    shift = [0.3, -0.1, 0.7, 0.0]
    index = [1, 1, 2, 3]
    outer = [1, 1, 2]
    scale, outer_scale = 0.4, 1.3
    aux = [0.5, 0.8, 0.3, 1.1]
    y = [1.5, 0.9, -0.8, 0.4]
    A = zeros(4, 5)
    for i in 1:4
        A[i, outer[index[i]]] = outer_scale
        A[i, 2 + index[i]] = scale
    end
    precision = I + A' * Diagonal(inv.(aux .^ 2)) * A
    Σ = inv(Symmetric(precision))
    μ = Σ * (A' * Diagonal(inv.(aux .^ 2)) * (y .- shift))
    rng = Xoshiro(5)
    samples = [BRM._brm_joint_conditional_levels(rng, 0, y, shift, aux, index, scale, 3, outer,
        outer_scale, 2) for _ in 1:N]
    draws = reduce(hcat, (vcat(p...) for p in samples))
    @test all(abs.(vec(mean(draws; dims=2)) .- μ) .< 4.5 .* sqrt.(diag(Σ)) ./ sqrt(N))
    @test cov(draws; dims=2) ≈ Σ rtol = 0.05 atol = 0.01
end

# Moments of every standardized latent `[ξ; x; vec(z)]` of a deviated reading's
# draw, by self-normalized importance sampling from their standard normal prior.
function deviated_reference(family, y, shift, aux, index, scale, groups, Z, tau, deviation,
        deviation_groups; outer=nothing, outer_scale=0.0, outer_groups=0, n=1_000_000)
    rng = Xoshiro(17)
    K = size(Z, 2)
    no = outer === nothing ? 0 : outer_groups
    p = no + groups + K * deviation_groups
    S = randn(rng, p, n)
    lw = map(1:n) do s
        ξ = view(S, 1:no, s)
        x = view(S, no+1:no+groups, s)
        z = reshape(view(S, no+groups+1:p, s), K, deviation_groups)
        sum(eachindex(y)) do i
            eta = scale * x[index[i]] + sum(Z[i, k] * tau[k] * z[k, deviation[i]] for k in 1:K) +
                (outer === nothing ? 0.0 : outer_scale * ξ[outer[index[i]]])
            loglik(family, y, shift, aux, (i,), eta)
        end
    end
    w = exp.(lw .- maximum(lw))
    w ./= sum(w)
    m = S * w
    C = (S .- m) * Diagonal(w) * (S .- m)'
    m, C
end

@testset "deviated readings: each nested level from its marginal" begin
    cases = [
        # One Poisson reading, deviated through its first block only.
        (1, [3], [0.2], [0.0], [1], 1.2, 1, [1.0 0.0], [0.7, 0.4], [1], 1, (;)),
        # NB2: a plain reading and one deviated through both blocks, one level.
        (3, [0, 4], [0.1, -0.3], log.([2.0, 2.0]), [1, 1], 0.9, 1, [0.0 0.0; 1.0 1.0], [0.6, 0.5],
            [1, 2], 2, (;)),
        # A redrawn level over two levels, each with one deviated Poisson reading.
        (1, [2, 0], [0.3, -0.2], [0.0, 0.0], [1, 2], 0.8, 2, [1.0 0.0; 0.0 1.0], [0.5, 0.9],
            [1, 2], 2, (; outer=[1, 1], outer_scale=0.6, outer_groups=1)),
        # A redrawn level over a level read twice (undeviated) and one read once (deviated).
        (1, [1, 3, 5], [0.0, 0.1, 0.2], zeros(3), [1, 1, 2], 0.7, 2,
            [0.0 0.0; 0.0 0.0; 1.0 0.0], [0.6, 0.3], [1, 2, 3], 3,
            (; outer=[1, 1], outer_scale=0.5, outer_groups=1)),
        # Normal readings: several deviated readings of one level, in a redrawn level.
        (0, [1.0, -0.5, 2.0], [0.0, 0.2, 0.1], [0.5, 0.8, 0.6], [1, 1, 2], 1.1, 2,
            [1.0 0.0; 1.0 1.0; 0.0 1.0], [0.7, 0.4], [1, 2, 3], 3,
            (; outer=[1, 1], outer_scale=0.9, outer_groups=1))]
    for (c, (family, y, shift, aux, index, scale, groups, Z, tau, dev, dgroups, kw)) in enumerate(cases)
        m, C = deviated_reference(family, y, shift, aux, index, scale, groups, Z, tau, dev, dgroups; kw...)
        D = reduce(hcat, map(1:N) do d
            ξ, x, z = BRM._brm_deviated_conditional_levels(Xoshiro(d), family, y, shift, aux, index,
                scale, groups, Z, tau, dev, dgroups; kw...)
            [ξ; x; vec(z)]
        end)
        sd = sqrt.(diag(C))
        @test all(abs.(vec(mean(D; dims=2)) .- m) .<= 5 .* sd ./ sqrt(N))
        @test all(isapprox.(vec(std(D; dims=2)), sd; rtol=.04))
        @test maximum(abs, cor(D; dims=2) .- C ./ (sd * sd')) < .05
    end
    # A level with a deviated count reading among several cannot be integrated
    # out of a redrawn level's marginal one reading at a time.
    @test_throws "deviated count reading among 2" BRM._brm_deviated_conditional_levels(Xoshiro(1), 1,
        [1, 2], [0.0, 0.0], [0.0, 0.0], [1, 1], 1.0, 1, [1.0 0.0; 0.0 0.0], [0.5, 0.5], [1, 2], 2;
        outer=[1], outer_scale=0.5, outer_groups=1)
    # A deviation belongs to one reading.
    @test_throws "each deviation must belong to one reading" BRM._brm_deviated_conditional_levels(
        Xoshiro(1), 1, [1, 2], [0.0, 0.0], [0.0, 0.0], [1, 2], 1.0, 2, [1.0 0.0; 1.0 0.0], [0.5, 0.5],
        [1, 1], 1)
end
end

# The Laplace mode search's rounding floor. A decrement that has stopped shrinking
# fourfold is at its floor only if the gradient is rounding. On the steep side of an
# exponential, Newton's decrement falls by a factor e per step, so it stops shrinking
# fourfold while the gradient is still far from zero. The marginal must then come from
# the mode, not from that point, on every problem kind. A Gaussian term beside a large
# intercept has a real floor above `tol`, which must still stop the search. Before the
# floor, a Newton step can gain less than the density's own rounding: it is still taken.
# RUN: julia --project=test test/laplace_mode_floor.jl
include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
using LinearAlgebra, LogDensityProblems

const FLOOR_TARGETS = (
    "whole-model" => (rk, kw) -> brm_laplace_problem(rk; ad_backend=NLME_AD, structured=false, kw...),
    "structured" => (rk, kw) -> brm_laplace_problem(rk; ad_backend=NLME_AD, kw...),
    "sparse" => (rk, kw) -> brm_laplace_problem(rk; ad_backend=NLME_AD, integrate=:g, kw...),
    "matrix-free" => (rk, kw) -> brm_laplace_problem(rk; ad_backend=NLME_AD, integrate=:g,
        solver=:matrixfree, matrixfree=MatrixFreeLaplace(; probes=4), kw...),
)

# The coordinates of the standardized effects, in the packed point.
floor_effects(p) = p isa BRMSparseLaplaceProblem ? p.integrated : setdiff(eachindex(p.u), p.population)

# Poisson row of count y at log rate w = a + τ z, with z ~ N(0, 1): the root of the
# effect's gradient τ (y − exp(w)) − z, by bisection in BigFloat, and the curvature there.
function floor_wall_oracle(a, τ, y)
    lo, hi = big(-300.0), big(60.0)
    for _ in 1:600
        m = (lo + hi) / 2
        τ * (y - exp(m)) - (m - a) / τ > 0 ? (lo = m) : (hi = m)
    end
    w = (lo + hi) / 2
    (; z=Float64((w - a) / τ), h=Float64(1 + τ^2 * exp(w)))
end

@stestset "A decrement that stops shrinking away from the mode is not a rounding floor" begin
    # Level "wall" starts e^20 up an exponential of rate τ = 1e10: the search needs
    # about 65 steps of −1/τ, and its decrement passes 1e-8 near step 38, with a
    # gradient of about 100. Level "easy" converges at once, so one component stops
    # while the other keeps going. τ is reachable by the scale's coordinate.
    y = [0, 3]
    rk = RKBRMI(@brm (; g=["a_wall", "b_easy"], y) begin
        log(mu) ~ 1 + (1 | g)
        y ~ Poisson(mu)
    end)
    a, τ = 20.0, 1e10
    oracle = [floor_wall_oracle(a, τ, yi) for yi in y]
    full = rk_logdensity_problem(rk; ad_backend=NLME_AD)
    for (name, make) in FLOOR_TARGETS
        @testset "$name" begin
            p = make(rk, (; maxiter=200))
            name == "structured" && @test p isa BRMStructuredLaplaceProblem
            mean_index = findfirst(==(:mu_Intercept), p.names)
            φ = zeros(length(p.population))
            φ[mean_index] = a
            φ[only(setdiff(eachindex(φ), mean_index))] = log(τ)
            value, gradient = LogDensityProblems.logdensity_and_gradient(p, φ)
            gradient = copy(gradient)
            @test p.unconverged == 0
            effects = floor_effects(p)
            # A decrement of `tol` leaves about 1e-12 of z, far below the 2e-9 that
            # separates the mode from where the decrement passes 1e-8.
            @test p.u[effects] ≈ getfield.(oracle, :z) atol=1e-12
            # The marginal at the mode, from the full model's density there. Its
            # determinant moves at τ/2 per unit of z, so that 1e-12 is up to 5e-3 here.
            x = zeros(length(p.u))
            x[p.population] .= φ
            x[effects] .= getfield.(oracle, :z)
            expected = LogDensityProblems.logdensity(full, x) + length(y) * log(2π) / 2 -
                sum(o -> log(o.h), oracle) / 2
            @test value ≈ expected atol=5e-3
            # The marginal is smooth here, so the gradient matches central differences.
            for j in eachindex(φ)
                h = 1e-4
                e = zeros(length(φ)); e[j] = h
                fd = (LogDensityProblems.logdensity(p, φ + e) -
                      LogDensityProblems.logdensity(p, φ - e)) / (2h)
                @test gradient[j] ≈ fd atol=1e-5 rtol=1e-5
            end
        end
    end
end

@stestset "A real rounding floor above tol stops the search" begin
    # The effect enters beside an intercept of 1e6, whose rounding sets the gradient's:
    # about 1e-4 at curvature 1e6, a decrement near 1e-14 the search cannot get under.
    a, σ = 1e6, 1e-3
    rk = RKBRMI(@brm (; g=["one"], y=[a + 0.01]) begin
        mu ~ 1 + (1 | g)
        y ~ Normal(mu, 1e-3)
    end)
    for (name, make) in FLOOR_TARGETS
        @testset "$name" begin
            p = make(rk, (; maxiter=50))
            mean_index = findfirst(==(:mu_Intercept), p.names)
            φ = zeros(length(p.population))
            φ[mean_index] = a
            value = LogDensityProblems.logdensity(p, φ)
            @test isfinite(value)
            @test p.unconverged == 0
            # Scale one: the mode is 0.01 τ²/(τ² + σ²).
            @test only(p.u[floor_effects(p)]) ≈ 0.01 / (1 + σ^2) rtol=1e-6
            p isa BRMSparseLaplaceProblem && @test only(p.search.stop) === :floor
        end
    end
end

@stestset "A Newton step whose gain the density cannot show is taken" begin
    # Two rows at ±1e30 from the mean, at σ = 1e10, add exactly -1e40 to each unit's
    # density, since y - mu rounds to ±1e30 at every z here, and exactly nothing to its
    # gradient. The density's last place, 1.2e24, then hides every step's gain, so
    # Armijo's test on the density refuses every step at every length. The third row, at
    # 1e20 r, gives the gradient r - z with the prior's -z: one Newton step reaches the
    # mode r, where the slope along the step is zero, so the slope test takes it. Snag
    # v9-laplace-quoru-ad8f3e47 is the same at a smaller scale: a component density of
    # -1.8e7 (last place 3.7e-9) hid a Newton gain of 7.4e-9 for 200 iterations.
    r = [1.0, 0.5, 2.0, 1.5]
    g = repeat(["u1", "u2", "u3", "u4"]; inner=3)
    y = reduce(vcat, [[1e30, -1e30, 1e20 * ri] for ri in r])
    rk = RKBRMI(@brm (; g, y) begin
        mu ~ 1 + (1 | g)
        y ~ Normal(mu, 1e10)
    end)
    for (name, make) in FLOOR_TARGETS
        @testset "$name" begin
            p = make(rk, (; maxiter=50))
            # Intercept zero and the effects' scale one.
            value = LogDensityProblems.logdensity(p, zeros(length(p.population)))
            @test isfinite(value)
            @test p.unconverged == 0
            @test p.nonfinite == 0
            @test p.u[floor_effects(p)] ≈ r atol=1e-12
            # One full Newton step per component, none refused.
            p isa BRMSparseLaplaceProblem && @test all(==(0), p.search.backtracks)
        end
    end
end

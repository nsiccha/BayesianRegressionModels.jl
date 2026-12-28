# The embedded Laplace marginal's conditional mode is the one continuation
# from the prior reaches: the mode followed from the prior's mode while the
# likelihood's weight rises to one. A conditional with two modes, whose
# followed mode ceases to exist on part of a line, checks the selected mode
# against a scalar oracle, the jump where it ceases to exist, the fold
# counter, finite differences on each smooth piece, and that the sparse and
# whole-model targets agree. Units far from their data, which equal stages lose,
# are checked against their closed-form paths. A log-concave model takes one stage.
# RUN: julia --project=test test/laplace_continuation.jl
include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
using LinearAlgebra, LogDensityProblems

# One unit with a standardized effect z, m = φ + z (unit SD), observations
# y = 2 of m² and x = 2 of m, both with SD 1. The stationary equation of the
# effect's density at likelihood weight one is φ + 2 + 2m − 2m³ = 0, with
# curvature 6m² − 2 there; the negative mode exists for φ < φc = −2 + 4/(3√3).
const PHI_C = -2 + 4 / (3sqrt(3))
function continuation_mode(φ)
    # The followed mode: the negative branch while it exists, else the only one.
    m = φ < PHI_C ? -0.8 : 1.2
    for _ in 1:50
        m -= (φ + 2 + 2m - 2m^3) / (2 - 6m^2)
    end
    m
end
function oracle(φ)
    m = continuation_mode(φ)
    z = m - φ
    logpdf(Normal(), z) + logpdf(Normal(m^2, 1), 2.0) + logpdf(Normal(m, 1), 2.0) +
        logpdf(Normal(0, 10), φ) + logpdf(LogNormal(), 1.0) + log(2π / (6m^2 - 2)) / 2
end

@testset "Laplace modes by continuation from the prior" begin
    rk = RKBRMI(@brm (; g=["one"], y=[2.0], x=[2.0]) begin
        mu ~ 1 + (1 | g)
        effect(mu, Intercept) ~ Normal(0, 10)
        sd(mu, g) ~ LogNormal(0, 1)
        @plate for i in eachindex(mu)
            squared = mu[i]^2
            y[i] ~ Normal(squared, 1.0)
            x[i] ~ Normal(mu[i], 1.0)
        end
    end)
    targets = [brm_laplace_problem(rk; ad_backend=NLME_AD, structured=false),
        brm_laplace_problem(rk; ad_backend=NLME_AD, integrate=:g)]
    mean_index = findfirst(==(:mu_Intercept), targets[1].names)
    point(φ) = (x = zeros(2); x[mean_index] = φ; x)
    for p in targets
        @testset "$(nameof(typeof(p)))" begin
            # Both sides of φc, away from it: the followed mode and its value.
            # The unit's effect coordinate, and so its mode m = φ + z.
            zindex = only(p isa BRMSparseLaplaceProblem ? p.integrated :
                setdiff(eachindex(p.u), p.population))
            grid = vcat(range(-1.32, -1.25; length=8), range(-1.21, -1.15; length=7))
            before = p.folds
            for φ in grid
                @test LogDensityProblems.logdensity(p, point(φ)) ≈ oracle(φ) atol=1e-9
                # The negative mode while it exists, then the positive one: the
                # marginal jumps where the followed mode ceases to exist.
                m = φ + p.u[zindex]
                @test m ≈ continuation_mode(φ) atol=1e-6
                @test sign(m) == (φ < PHI_C ? -1 : 1)
                if φ < PHI_C
                    # The negative mode is followed all the way: no fold.
                    @test p.folds == before
                end
            end

            # φ = −1: the mode followed from the prior ceases to exist at weight
            # about 2/3; the evaluation counts a fold and ends at the only mode.
            folds = p.folds
            value, gradient = LogDensityProblems.logdensity_and_gradient(p, point(-1.0))
            gradient = copy(gradient)
            @test p.folds == folds + 1
            @test value ≈ oracle(-1.0) atol=1e-9
            if p isa BRMSparseLaplaceProblem
                nc = length(p.components)
                @test length(p.search.backtracks) == length(p.search.stop) == nc
                @test all(in((:tol, :floor)), p.search.stop)
                @test all(>=(0), p.search.backtracks)
                @test all(p.search.steps .>= p.search.backtracks)
            end
            for φ in (-1.4, -1.0), j in 1:2
                x0 = point(φ)
                _, g = LogDensityProblems.logdensity_and_gradient(p, x0)
                g = copy(g)
                h = 1e-5
                e = zeros(2); e[j] = h
                fd = (LogDensityProblems.logdensity(p, x0 + e) -
                      LogDensityProblems.logdensity(p, x0 - e)) / (2h)
                @test g[j] ≈ fd atol=1e-7 rtol=1e-7
            end
        end
    end
    # The two targets select the same modes.
    for φ in (-1.4, -1.0, 0.5)
        @test LogDensityProblems.logdensity(targets[1], point(φ)) ≈
            LogDensityProblems.logdensity(targets[2], point(φ)) atol=1e-10
    end
end

# The path itself, for a test's own closed-form density: `density(z, w)` returns
# value, gradient and Hessian of the effects' prior plus w times the likelihood.
# Steps in the weight stay 100 times shorter than a stage, and a step whose
# Newton corrections contract by less than 1/10 is halved; below 1e-8 of the
# weight the mode has ceased to exist, and the ascent from just past it gives the
# next one. Returns the mode at weight one and the weights where modes ended.
function followed_path(density, d)
    z = zeros(d); w = 0.0; step = 1e-3; ends = Float64[]
    while w < 1
        target = min(1.0, w + step)
        y = z; previous = Inf; found = false
        for _ in 1:50
            _, g, H = density(y, target)
            F = cholesky(Symmetric(-H); check=false)
            issuccess(F) || break
            δ = F \ g
            λ = dot(g, δ)
            λ <= 1e-24 && (found = true; break)
            λ > 1e-12 && λ > previous / 100 && break
            previous = λ
            y = y + δ
        end
        if found
            z = y; w = target; step = min(1e-3, 2step)
        elseif step < 1e-8 * max(w, 1e-12)
            push!(ends, w)
            w = min(1.0, w * (1 + 1e-5))
            z = ascent(density, z, w)
            step = 1e-5 * w
        else
            step /= 2
        end
    end
    (; z, ends)
end
# Steps of at most 1e-2 uphill, plain Newton once inside its basin.
function ascent(density, z, w)
    for _ in 1:10^5
        _, g, H = density(z, w)
        F = cholesky(Symmetric(-H); check=false)
        if issuccess(F)
            δ = F \ g
            dot(g, δ) <= 1e-24 && return z
            norm(δ) <= 1e-2 && (z = z + δ; continue)
        end
        z = z + 1e-2 * g / norm(g)
    end
    error("the reference ascent did not end")
end

# Unit i's density in its standardized effects z at log CL intercept `cl`; the
# effects' scales are τ, uncorrelated, and the observations' SD is σ.
function far_density(i, cl; τ, σ)
    (; dose, t, dv) = NLME_FAR_DATA
    function (z, w)
        lcl, lv = cl + τ * z[1], τ * z[2]
        f = 0.0; g = zeros(2); H = zeros(2, 2)
        for (s, y) in zip(t[i], dv[i])
            rate = exp(lcl - lv)
            c = dose[i] * exp(-lv - rate * s)
            a = [-rate * s, rate * s - 1]
            D2 = c .* (a * a' .- rate * s .* [1 -1; -1 1])
            f += logpdf(Normal(c, σ), y)
            g .+= τ * (y - c) / σ^2 * c .* a
            H .+= τ^2 / σ^2 .* ((y - c) .* D2 .- c^2 .* a * a')
        end
        (w * f - dot(z, z) / 2, w .* g .- z, w .* H - I)
    end
end

# A location-scale unit's density in its standardized effects: its mean is
# a + τ[1] z[1] and its log SD b + τ[2] z[2].
function scale_density(y, a, b, τ)
    function (z, w)
        η = b + τ[2] * z[2]
        r = y .- (a + τ[1] * z[1])
        v, n = exp(-2η), length(y)
        c = -2 * τ[1] * τ[2] * sum(r) * v
        (w * (-sum(abs2, r) * v / 2 - n * η) - dot(z, z) / 2,
            w .* [τ[1] * sum(r) * v, τ[2] * (sum(abs2, r) * v - n)] .- z,
            w .* [-n * τ[1]^2 * v c; c -2 * τ[2]^2 * sum(abs2, r) * v] - I)
    end
end

# The coordinate `name` of p's population.
coordinate(p, name) = only(findall(==(Symbol(name)), p.names))

# At the zero population point the conditional log density, up to a constant,
# is -z²/2 - w((1 + |z-a|)² + (2-z)²)/2. Its maximum sits at a from weight
# a/(3-a) to a/(1-a) for 0 < a < 1. On either smooth piece the maximizer
# is w(a+3)/(1+2w) on the left or w(a+1)/(1+2w) on the right.
function corner_model(a)
    n = length(a)
    data = (; g=collect(1:n), a, y=fill(-1.0, n), x=fill(2.0, n))
    RKBRMI(@brm data begin
        mu ~ 1 + (1 | g)
        effect(mu, Intercept) ~ Normal(0, 10)
        sd(mu, g) ~ LogNormal(0, 1)
        @plate for i in eachindex(mu)
            distance = abs(mu[i] - a[i])
            y[i] ~ Normal(distance, 1.0)
            x[i] ~ Normal(mu[i], 1.0)
        end
    end)
end

@testset "Continuation past a temporary corner" begin
    # With no integrate keyword the plate observations take the whole-model route.
    routes = ((;), (; integrate=:g, solver=:exact), (; integrate=:g, solver=:matrixfree))
    # A small jump in the slope, a longer stay at a corner, and a smooth unit.
    a = [0.005, 0.25, 2.0]
    rk = corner_model(a)
    modes = [(1 + a[1]) / 3, 5 / 12, 5 / 3]
    expected = logpdf(Normal(0, 10), 0.0) + logpdf(LogNormal(), 1.0) +
        sum(logpdf(Normal(), z) + logpdf(Normal(abs(z - b), 1), -1.0) +
            logpdf(Normal(z, 1), 2.0) + log(2π / 3) / 2 for (z, b) in zip(modes, a))
    for options in routes
        p = brm_laplace_problem(rk; ad_backend=NLME_AD, options..., maxiter=50)
        @test p isa (isempty(options) ? BRMLaplaceProblem : BRMSparseLaplaceProblem)
        value, gradient = LogDensityProblems.logdensity_and_gradient(p, zeros(2))
        @test value ≈ expected atol=1e-9
        @test all(isfinite, gradient)
        @test gradient[coordinate(p, :mu_Intercept)] ≈ sum(modes) atol=1e-8
        if p isa BRMSparseLaplaceProblem
            @test sort(p.u[p.integrated]) ≈ modes atol=1e-9
            @test all(in((:tol, :floor)), p.search.stop)
            @test count(iszero, p.search.folds) == 1
        else
            @test p.u[only.(p.model.view.subject_coordinates)] ≈ modes atol=1e-9
            @test p.folds == 1
            @test p.unconverged == p.nonfinite == 0
        end
    end

    @testset "The mode moves along the corner" begin
        # With one random intercept and slope, the two predictors at zero
        # population coordinates are v = z₁ + z₂ and u = z₁ - z₂. The prior
        # contributes -(v² + u²)/4. From w = 1/22 to 1/6, v stays at 1/4
        # while u = 12w/(1 + 4w) moves. At w = 1, (v, u) = (1/2, 12/5).
        data = (; g=["one", "one"], t=[1.0, -1.0], threshold=[0.25, 3.0],
            y=[-1.0, -1.0], x=[2.0, 2.0])
        slope = RKBRMI(@brm data begin
            mu ~ 1 + (1 + t | g)
            effect(mu, Intercept) ~ Normal(0, 10)
            sd(mu, g, Intercept) ~ LogNormal(0, 1)
            sd(mu, g, t) ~ LogNormal(0, 1)
            @plate for i in eachindex(mu)
                distance = abs(mu[i] - threshold[i])
                y[i] ~ Normal(distance, 1.0)
                x[i] ~ Normal(mu[i], 1.0)
            end
        end)
        for options in routes
            p = brm_laplace_problem(slope; ad_backend=NLME_AD, options...)
            @test p isa (isempty(options) ? BRMLaplaceProblem : BRMSparseLaplaceProblem)
            point = zeros(length(p.population))
            value, gradient = LogDensityProblems.logdensity_and_gradient(p, point)
            @test isfinite(value) && all(isfinite, gradient)
            if p isa BRMSparseLaplaceProblem
                @test only(p.search.folds) > 0
                @test only(p.search.stop) in (:tol, :floor)
            else
                @test p.folds == 1
            end
            block = p isa BRMSparseLaplaceProblem ? p.integrated :
                only(p.model.view.subject_coordinates)
            @test sort(p.u[block]) ≈ [-19 / 20, 29 / 20] atol=1e-9
            @test gradient[coordinate(p, :mu_Intercept)] ≈ 29 / 20 atol=1e-8
        end
    end

    # Here the peak stays sharp at weight one. The intermediate rule must
    # neither stop the path early nor report a final mode.
    sharp = corner_model([0.75])
    whole = brm_laplace_problem(sharp; ad_backend=NLME_AD, maxiter=50)
    @test whole isa BRMLaplaceProblem
    value = @test_logs((:warn, r"did not converge .*likelihood weight 1\.0 and"),
        match_mode=:any, LogDensityProblems.logdensity(whole, zeros(2)))
    @test value == -Inf
    @test whole.unconverged == 1 && whole.nonfinite == 0

    p = brm_laplace_problem(sharp; ad_backend=NLME_AD, integrate=:g, maxiter=50)
    pop = BRM._brm_spl_population(p, zeros(2))
    search = BRM._brm_spl_search(1, BRM._brm_lap_stages(false))
    r = BRM._brm_spl_follow!(p, pop, zeros(1), search)
    @test r.status === :unconverged && only(r.weight) == 1
    @test only(search.stop) ∉ (:tol, :floor)
end

# The modes of p's last evaluation against the paths', unit by unit in
# whichever order p packs its effects.
function same_modes(p, paths)
    z = p.u[setdiff(eachindex(p.u), p.population)]
    isapprox(sort(z), sort(reduce(vcat, [path.z for path in paths])); atol=1e-6)
end

@testset "Each unit's path shortens its own steps far from the data" begin
    rk = nlme_far_model(NLME_FAR_DATA)
    paths(cl, τ, σ) = [followed_path(far_density(i, cl; τ, σ), 2) for i in 1:4]
    line = range(-1e-4, 1e-4; length=21)
    smooth = [paths(s, exp(-0.4), exp(-0.4)) for s in line]
    @test all(path -> isempty(path.ends), reduce(vcat, smooth))
    # Points where every unit's followed mode ceases to exist once and twice,
    # first at weights of 0.04 to 0.11 (within the first stage, or about its end).
    folding = [(cl, paths(cl, exp(-0.4), exp(-0.4))) for cl in (-2.0, 3.0)]
    @test [[length(path.ends) for path in r] for (_, r) in folding] == [ones(4), fill(2, 4)]
    for options in ((; structured=false), (; integrate=:subject))
        p = brm_laplace_problem(rk; ad_backend=NLME_AD, options...)
        @testset "$(nameof(typeof(p)))" begin
            function point(s)
                x = zeros(length(p.population))
                x[findall(name -> occursin("tau", String(name)) || name === :sigma,
                    p.names)] .= -0.4
                x[coordinate(p, "log_CL_Intercept")] = s
                x
            end
            values = map(line, smooth) do s, r
                value = LogDensityProblems.logdensity(p, point(s))
                @test same_modes(p, r)
                value
            end
            @test p.folds == p.unconverged == p.nonfinite == 0
            # The marginal is smooth on the line, as its gradient says.
            _, gradient = LogDensityProblems.logdensity_and_gradient(p, point(0.0))
            for k in 1:10
                fd = (values[11 + k] - values[11 - k]) / (line[11 + k] - line[11 - k])
                @test gradient[coordinate(p, "log_CL_Intercept")] ≈ fd rtol=1e-3
            end
            for (k, (cl, r)) in enumerate(folding)
                @test isfinite(LogDensityProblems.logdensity(p, point(cl)))
                @test same_modes(p, r)
                @test p.folds == k
                p isa BRMSparseLaplaceProblem &&
                    @test p.search.folds == [length(path.ends) for path in r]
            end
        end
    end
end

@testset "Location-scale units follow their paths in every engine" begin
    data = (; g=repeat(["a", "b", "c"]; inner=6), y=[1.2, 0.4, 2.3, 1.9, 0.2, 1.1,
        5.1, 6.0, 5.6, 4.7, 5.9, 5.2, -2.0, 1.5, 0.3, 3.9, -1.1, 0.8])
    rk = RKBRMI(@brm data begin
        mu ~ 1 + (1 | g)
        log(s) ~ 1 + (1 | g)
        y .~ Normal.(mu, s)
    end)
    τ = (exp(1.0), 1.0)
    # No unit's mode ends at the first point; unit b's ends at weight 0.039 at
    # the second and 0.32 at the third.
    points = [(0.0, 0.0), (-6.0, -4.0), (20.0, -4.0)]
    paths = [[followed_path(scale_density(data.y[6i-5:6i], a, b, τ), 2) for i in 1:3]
        for (a, b) in points]
    @test [[length(path.ends) for path in r] for r in paths] == [[0, 0, 0], [0, 1, 0], [0, 1, 0]]
    for options in ((; structured=true), (; structured=false), (; integrate=:g))
        p = brm_laplace_problem(rk; ad_backend=NLME_AD, options...)
        @testset "$(nameof(typeof(p)))" begin
            for (k, (a, b)) in enumerate(points)
                x = zeros(length(p.population))
                # `b_g` are the effects on mu and `b_g_` those on log(s).
                for (name, value) in ("b_g.tau.1" => log(τ[1]), "b_g_.tau.1" => log(τ[2]),
                        "mu_Intercept" => a, "s_Intercept" => b)
                    x[coordinate(p, name)] = value
                end
                @test isfinite(LogDensityProblems.logdensity(p, x))
                @test same_modes(p, paths[k])
                @test p.folds == k - 1
            end
        end
    end
end

@testset "A log-concave conditional takes one continuation stage" begin
    rk = RKBRMI(@brm (; g=["a", "a", "b", "c", "c"], y=[3, 4, 5, 2, 1]) begin
        log(mu) ~ 1 + (1 | g)
        y .~ Poisson.(mu)
    end)
    p = brm_laplace_problem(rk; ad_backend=NLME_AD, integrate=:g)
    @test isfinite(LogDensityProblems.logdensity(p, zeros(length(p.population))))
    @test p.search.stages == [1.0]
    @test p.folds == 0
end

# Grouping means as coordinates of their own in adaptive centring (snag
# mm-shares-interc-1d8e21cb): `adaptive_centering_problem(...; block_means=true)`
# samples a coefficient plus the mean of every grouping's effects on it, those
# means and the contrasts between levels.
#
# Checked on toy models, against formulas written out here:
#
# - the map is exact: its log-Jacobian is the numerical one, it inverts, and the
#   wrapped density and gradient are the model's through it;
# - which blocks are split, and that the others keep their coordinates;
# - the reflection and the weights (rows per level for an intercept, `sum(x^2)`
#   per level for a slope, a row's normalized shares under `mm`);
# - a grouping's mean leaves the likelihood, which is the point of the split;
# - draws come back in the model's coordinates, and controls recorded without
#   the split are refused with the keyword that accepts them.
#
#     julia --project=test test/adaptive_block_means.jl [testset filter...]
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, Distributions, Random, LinearAlgebra, Statistics
using StanBlocks
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems, WarmupHMC
using DifferentiationInterface: AutoEnzyme
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))

const AD = AutoEnzyme(; mode=Enzyme.Reverse)

# Uneven crossed groupings `a` (4 levels) and `b` (5), a two-column membership,
# a covariate, a factor, a time step, a grouping `unit` nested in `a`, and a
# stratum of `a`.
function toy(; n=60, seed=1)
    rng = Xoshiro(seed)
    ai = [searchsortedfirst([0.5, 0.75, 0.9, 1.0], u) for u in rand(rng, n)]
    bi = [searchsortedfirst([0.3, 0.6, 0.8, 0.95, 1.0], u) for u in rand(rng, n)]
    ai[1:4], bi[1:5] = 1:4, 1:5
    a, b = string.("a", ai), string.("b", bi)
    x, t = randn(rng, n), rand(rng, 1:6, n)
    t[1:6] = 1:6
    y = 1 .+ [0.8, -0.5, 0.2, -0.9][ai] .+ [0.6, -0.7, 0.1, 0.9, -0.4][bi] .+
        (0.5 .+ [0.3, -0.2, 0.4, 0.0][ai]) .* x .+ 0.3 .* randn(rng, n)
    (; y, x, t, a, b, ab=string.(a, "_", b),
       f=string.("f", rand(rng, 1:3, n)), unit=string.("u", ai, "_", rand(rng, 1:2, n)),
       s=string.("s", 1 .+ (ai .> 2)),
       g1=string.("m", rand(rng, 1:4, n)), g2=string.("m", rand(rng, 1:4, n)),
       w1=0.5 .+ rand(rng, n), w2=0.5 .+ rand(rng, n))
end

crossed(df) = @brm df begin
    mu ~ 1 + (1 | a) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
slopes(df) = @brm df begin
    mu ~ 1 + x + (1 + x | a) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
uncorrelated(df) = @brm df begin
    mu ~ 1 + x + (1 + x || a) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
unmatched(df) = @brm df begin
    mu ~ 1 + (1 + x | a) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
projected(df) = @brm df begin
    mu ~ 1 + x + f + rw(t) + (1 | a) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
membership(df) = @brm df begin
    mu ~ 1 + (1 | mm(g1, g2; weights=(w1, w2))) + (1 | a)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
unnormalized(df) = @brm df begin
    mu ~ 1 + (1 | mm(g1, g2; weights=(w1, w2), normalize=false)) + (1 | a)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
nested(df) = @brm df begin
    mu ~ 1 + (1 | a) + (1 | unit) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
interaction(df) = @brm df begin
    mu ~ 1 + x + (1 | a) + (1 | b) + (1 | ab)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
deep(df) = @brm df begin
    mu ~ 1 + (1 | s) + (1 | a) + (1 | unit) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
stratified(df) = @brm df begin
    mu ~ 1 + (1 | gr(a, by=s)) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
student(df) = @brm df begin
    mu ~ 1 + (1 | a) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    ranef(:, a) ~ TDist(4.0)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
budget(df) = @brm df begin
    mu ~ 1 + x + (1 + x | a) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sd(:, a) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1, reference_scale=sigma)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
bounded(df) = @brm df begin
    mu ~ 1 + (1 | a) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sd(:, a) ~ Uniform(0.1, 3.0)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end

fielded(df) = @brm df begin
    mu ~ 1 + x + hsgp(x; k=4) + (1 | a) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
# Groupings of `mu` beside one of `sigma`, for exact totals.
two_predictors(df) = @brm df begin
    mu ~ 1 + x + (1 + x | a) + (1 | b)
    log(sigma) ~ 1 + (1 | unit)
    effect(mu, :) ~ Normal(0, 2)
    effect(sigma, Intercept) ~ Normal(0, 1)
    y .~ Normal.(mu, sigma)
end
# A `cdar` level frame on `mu` beside groupings of a second predictor.
walked(df) = @brm df begin
    mu ~ 1 + x + (1 | a) + (0 + x | b) + cdar(t; by=s)
    log(sigma) ~ 1 + (1 | a) + (1 | b)
    effect(mu, Intercept) ~ Normal(0.5, 3)
    y .~ Normal.(mu, sigma)
end

layout_names(rk) = String.(BRM._rk_layout_coordinate_names(rk))
# The `k`-th population coefficient of `mu`; a lone intercept has its own name.
coefficient(names, k) =
    findall(n -> n == "mu_Intercept" || startswith(n, "pop_mu.beta_pop."), names)[k]

# The `(group, coefficient)` margins whose mean is a coordinate of its own.
split_margins(rows) = Set((r.group, r.margin.coefficient) for r in rows if r.level === :mean)

function numerical_jacobian(f, x; h=1e-6)
    reduce(hcat, [begin
        e = h .* (eachindex(x) .== i)
        (f(x .+ e) .- f(x .- e)) ./ 2h
    end for i in eachindex(x)])
end

# The wrapper is `target` through its own map, and that map is a bijection with
# the log-Jacobian it reports.
function check_exact(target, adaptive, rng; scale=0.4)
    map = WarmupHMC.reparametrizer(adaptive)
    x = scale .* randn(rng, LogDensityProblems.dimension(adaptive))
    kept = copy(x)
    ljac, y = map(x)
    @test x == kept
    @test ljac ≈ first(logabsdet(numerical_jacobian(v -> last(map(v)), x))) atol=1e-5
    back, u = WarmupHMC.InverseFunctions.inverse(map)(y)
    @test u ≈ x && back ≈ -ljac
    lp, gradient = LogDensityProblems.logdensity_and_gradient(adaptive, x)
    @test lp ≈ ljac + LogDensityProblems.logdensity(target, y)
    @test lp ≈ LogDensityProblems.logdensity(adaptive, x)
    numerical = vec(numerical_jacobian(v -> [LogDensityProblems.logdensity(adaptive, v)], x))
    @test gradient ≈ numerical rtol=1e-5
    # WarmupHMC's own composition of the two pullbacks, which transport uses.
    @test last(WarmupHMC._logdensity_and_gradient_reparam(adaptive, x)) ≈ gradient
end

@stestset "the map is exact and splits the blocks that share a coefficient" begin
    df = toy()
    ab = Set([(:a, :Intercept), (:b, :Intercept)])
    with_slope = union(ab, [(:a, :x)])
    only_b = Set([(:b, :Intercept)])
    mm = (:g1, :g2)
    for (name, model, expected) in (
            ("crossed", crossed, ab), ("slopes", slopes, with_slope),
            ("uncorrelated", uncorrelated, with_slope),
            ("unmatched slope", unmatched, with_slope), ("projected", projected, ab),
            ("mm", membership, Set([(mm, :Intercept), (:a, :Intercept)])),
            ("mm, not normalized", unnormalized, Set([(:a, :Intercept)])),
            ("nested", nested, ab), ("interaction", interaction, ab),
            ("three levels", deep, Set([(:s, :Intercept), (:b, :Intercept)])),
            ("strata", stratified, only_b),
            ("Student-t", student, only_b), ("R2D2 budget", budget, with_slope),
            ("bounded scale", bounded, ab), ("beside an HSGP", fielded, ab))
        @testset "$name" begin
            rk = RKBRMI(model(df))
            target = rk_logdensity_problem(rk; ad_backend=AD)
            adaptive = adaptive_centering_problem(rk, target, AD)
            rows = adaptive_centering_controls(adaptive, rk)
            @test split_margins(rows) == expected
            rng = Xoshiro(2)
            for controls in (zeros(length(rows)), rand(rng, length(rows)))
                check_exact(target, adaptive_centering_problem(rk, target, AD;
                    centeredness=controls), rng)
            end
            plain = adaptive_centering_problem(rk, target, AD; block_means=false)
            before = adaptive_centering_controls(plain, rk)
            @test isempty(split_margins(before))
            @test [r.index for r in before] == [r.index for r in rows]
            # A block that is not split keeps its cells and locations, unless it
            # sits in one that is.
            groups = Set(first(m) for m in expected)
            name in ("nested", "interaction", "three levels") && continue
            for (old, new) in zip(before, rows)
                old.group in groups || @test isequal(old, new)
            end
        end
    end
end

@stestset "beside a cdar level frame, which separates its own predictor's means" begin
    rk = RKBRMI(walked(toy()))
    target = rk_logdensity_problem(rk; ad_backend=AD)
    wrapped(; kw...) = adaptive_centering_problem(rk, target, AD; fields=true, kw...)
    map = WarmupHMC.reparametrizer(wrapped())
    @test typeof(map.fixed.inner) ==
        typeof(WarmupHMC.reparametrizer(wrapped(; block_means=false)).fixed)
    rows = adaptive_centering_controls(wrapped(), rk)
    # The frame reads the intercept of `mu`, so `(1 | a)` there keeps its
    # coordinates; the slope of `x` and the groupings of `sigma` are split.
    @test Set((r.margin.predictor, r.group, r.margin.coefficient) for r in rows
              if r.level === :mean) ==
        Set([(:mu, :b, :x), (:sigma, :a, :Intercept), (:sigma, :b, :Intercept)])
    rng = Xoshiro(10)
    for controls in (nothing, rand(rng, length(rows)))
        check_exact(target, wrapped(; centeredness=controls), rng)
    end
end

@stestset "a model without a shared coefficient keeps its wrapper" begin
    df = toy()
    rk = RKBRMI(@brm df begin
        mu ~ 0 + (1 | a)
        sigma ~ Exponential(1.0)
        y .~ Normal.(mu, sigma)
    end)
    target = rk_logdensity_problem(rk; ad_backend=AD)
    wrapped(; kw...) = WarmupHMC.reparametrizer(adaptive_centering_problem(rk, target, AD; kw...))
    @test wrapped() isa WarmupHMC.IndexedReparametrization
    @test typeof(wrapped()) == typeof(wrapped(; block_means=false))
    @test_throws ArgumentError wrapped(; block_means=:always)
end

# `z = H u` for the reflection that sends the constant vector to level `head`.
function reflection(n, head)
    v = (1:n .== head) .- 1 / sqrt(n)
    I(n) - 2 .* v * v' ./ dot(v, v)
end

@stestset "reflection, weights and the likelihood's view of a mean" begin
    df = toy()
    rk = RKBRMI(slopes(df))
    names = layout_names(rk)
    target = rk_logdensity_problem(rk; ad_backend=AD)
    adaptive = adaptive_centering_problem(rk, target, AD)
    x = 0.5 .* randn(Xoshiro(3), length(names))
    y = last(WarmupHMC.reparametrizer(adaptive)(x))
    blocks = Dict(b.ranef.group => b for b in adaptive_centering_blocks(rk))
    A, B = blocks[:a], blocks[:b]
    share(w) = w ./ sum(w)
    member(b, column) = [df[column][i] == l for i in eachindex(df.y), l in b.ranef.levels]
    ones_a, ones_b = member(A, :a), member(B, :b)
    rows_a, rows_b = share(vec(sum(ones_a; dims=1))), share(vec(sum(ones_b; dims=1)))
    square_a = share(vec(sum(ones_a .* abs2.(df.x); dims=1)))
    z_a = x[A.effects] * reflection(4, argmax(rows_a .+ square_a))
    z_b = x[B.effects] * reflection(5, argmax(rows_b))
    @test y[A.effects] ≈ z_a
    @test y[B.effects] ≈ z_b
    r = tanh(x[only(A.cholesky_free)])
    effects_a = Diagonal(exp.(x[A.log_scales])) * [1 0; r sqrt(1 - r^2)] * z_a
    effects_b = exp(x[only(B.log_scales)]) .* vec(z_b)
    intercept, slope = coefficient(names, 1), coefficient(names, 2)
    @test y[intercept] ≈ x[intercept] - dot(rows_a, effects_a[1, :]) - dot(rows_b, effects_b)
    @test y[slope] ≈ x[slope] - dot(square_a, effects_a[2, :])
    others = setdiff(eachindex(x), A.effects, B.effects, (intercept, slope))
    @test y[others] == x[others]

    # Moving a mean moves only priors: its own and the coefficients'.
    rows = adaptive_centering_controls(adaptive, rk)
    prior(v) = logpdf(Normal(0.5, 3), v[intercept]) - sum(abs2, v[A.effects]) / 2 -
        sum(abs2, v[B.effects]) / 2
    for row in rows
        row.level === :mean && row.margin.coefficient === :Intercept && row.group === :b || continue
        moved = last(WarmupHMC.reparametrizer(adaptive)(x .+ 1.3 .* (eachindex(x) .== row.index)))
        @test !(moved[intercept] ≈ y[intercept])
        @test LogDensityProblems.logdensity(target, moved) - LogDensityProblems.logdensity(target, y) ≈
            prior(moved) - prior(y) atol=1e-8
    end
end

@stestset "membership weights are the rows' normalized shares" begin
    df = toy()
    rk = RKBRMI(membership(df))
    names = layout_names(rk)
    target = rk_logdensity_problem(rk; ad_backend=AD)
    x = 0.5 .* randn(Xoshiro(4), length(names))
    y = last(WarmupHMC.reparametrizer(adaptive_centering_problem(rk, target, AD))(x))
    blocks = Dict(b.ranef.group => b for b in adaptive_centering_blocks(rk))
    M, A = blocks[(:g1, :g2)], blocks[:a]
    total = df.w1 .+ df.w2
    share_m = [sum((df.g1 .== l) .* df.w1 ./ total .+ (df.g2 .== l) .* df.w2 ./ total)
               for l in M.ranef.levels] ./ length(df.y)
    share_a = [count(==(l), df.a) for l in A.ranef.levels] ./ length(df.y)
    effects(b) = exp(x[only(b.log_scales)]) .* vec(y[b.effects])
    beta = coefficient(names, 1)
    @test sum(share_m) ≈ 1
    @test y[beta] ≈ x[beta] - dot(share_m, effects(M)) - dot(share_a, effects(A))
    rows = adaptive_centering_controls(adaptive_centering_problem(rk, target, AD), rk)
    @test all(r -> isnothing(r.location), rows)
    @test count(r -> r.level isa Tuple && first(r.level) === :contrast, rows) == 3 + 3
end

@stestset "contrasts are centred on the projections, without the coefficient" begin
    df = toy()
    rk = RKBRMI(projected(df))
    target = rk_logdensity_problem(rk; ad_backend=AD)
    rows = adaptive_centering_controls(adaptive_centering_problem(rk, target, AD), rk)
    for r in rows
        r.family === :ranef || continue
        r.level === :mean ? @test(isnothing(r.location)) :
            @test(occursin("pop_mu.beta_pop.2", r.location) &&
                  !occursin("pop_mu.beta_pop.1", r.location))
    end
    # A contrast's covariate weight is the same contrast of the levels' means.
    b = only(b for b in adaptive_centering_blocks(rk) if b.ranef.group === :a)
    means = [mean(df.x[df.a .== l]) for l in b.ranef.levels]
    n = [count(==(l), df.a) for l in b.ranef.levels]
    contrast = reflection(4, argmax(n)) * means
    for (g, l) in enumerate(b.ranef.levels)
        g == argmax(n) && continue
        row = only(r for r in rows if r.group === :a && r.level == (:contrast, l))
        w = match(r"(-?[0-9.e-]+)\*pop_mu\.beta_pop\.2", row.location)
        @test parse(Float64, w[1]) ≈ contrast[g] rtol=1e-5
    end
end

# With control 1 on a finer grouping's cells, its coordinate is the level's
# total without its own projections: the coefficient, the effects of the
# groupings it sits in and its own effect, plus every mean `beta'` absorbed that
# those do not hold. Levels inside a split grouping's head level included.
@stestset "a finer grouping is centred on the levels it sits in" begin
    df = toy()
    for (model, finer, parents, order) in (
            (nested, :unit, (:a,), :declared), (interaction, :ab, (:a, :b), :declared),
            (deep, :unit, (:s, :a), :declared), (interaction, :ab, (:a, :b), :learned))
        rk = RKBRMI(model(df))
        names = layout_names(rk)
        target = rk_logdensity_problem(rk; ad_backend=AD)
        rows = adaptive_centering_controls(adaptive_centering_problem(rk, target, AD), rk)
        controls = [r.group === finer ? 1.0 : r.group in parents ? 0.3 : 0.0 for r in rows]
        adaptive = adaptive_centering_problem(rk, target, AD; ranef_order=order,
                                              centeredness=controls)
        x = 0.5 .* randn(Xoshiro(11), length(names))
        y = last(WarmupHMC.reparametrizer(adaptive)(x))
        blocks = Dict(b.ranef.group => b for b in adaptive_centering_blocks(rk))
        effects = Dict(g => exp(y[only(b.log_scales)]) .* vec(y[b.effects])
                       for (g, b) in blocks)
        column(g) = getproperty(df, g)
        beta = y[coefficient(names, 1)]
        if !(:b in parents)
            share = [count(==(l), df.b) for l in blocks[:b].ranef.levels] ./ length(df.y)
            beta += dot(share, effects[:b])
        end
        for (i, l) in enumerate(blocks[finer].ranef.levels)
            row = findfirst(==(l), column(finer))
            total = beta + effects[finer][i] + sum(parents) do g
                effects[g][findfirst(==(column(g)[row]), blocks[g].ranef.levels)]
            end
            if model === interaction    # the level's mean of `x` times its slope
                total += mean(df.x[df.ab .== l]) * y[coefficient(names, 2)]
            end
            @test x[blocks[finer].effects[1, i]] ≈ total
        end
        check_exact(target, adaptive, Xoshiro(12))
    end
end

@stestset "learned order: the same split around the window-selected map" begin
    df = toy()
    rk = RKBRMI(slopes(df))
    target = rk_logdensity_problem(rk; ad_backend=AD)
    rng = Xoshiro(5)
    for controls in (nothing, rand(rng, 13))
        adaptive = adaptive_centering_problem(rk, target, AD; ranef_order=:learned,
                                              centeredness=controls)
        check_exact(target, adaptive, rng)
        rows = adaptive_centering_controls(adaptive, rk)
        @test split_margins(rows) == Set([(:a, :Intercept), (:a, :x), (:b, :Intercept)])
        isnothing(controls) || @test [r.c for r in rows] ≈ controls
    end
end

@stestset "the plain-data frame rebuilds the map" begin
    df = toy()
    rk = RKBRMI(slopes(df))
    target = rk_logdensity_problem(rk; ad_backend=AD)
    frame = adaptive_centering_frame(rk; block_means=true)
    @test frame.fixed.kind === :block_means && isnothing(frame.fixed.inner)
    @test last(frame.stages) === :fixed
    rows = adaptive_centering_controls(adaptive_centering_problem(rk, target, AD), rk)
    @test [c.level for c in frame.cells] == [r.level for r in rows]
    x = 0.4 .* randn(Xoshiro(6), LogDensityProblems.dimension(target))
    z = copy(x)                         # c = 0: the cells are the identity
    for m in frame.fixed.means
        n = size(m.effects, 2)
        for row in eachrow(m.effects)
            u = z[row]
            z[row[1]] = sum(u) / sqrt(n)
            z[row[2:end]] = u[2:end] .- (sum(u) / sqrt(n) - u[1]) / (sqrt(n) - 1)
        end
    end
    for m in frame.fixed.means, s in m.shifts
        K = size(m.effects, 1)
        L = K == 1 ? ones(1, 1) : (r = tanh(z[only(m.cholesky_free)]); [1 0; r sqrt(1 - r^2)])
        tau = [exp(z[only(scale.linear).coordinate]) for scale in m.log_scales]
        z[s.coefficient] -= dot(s.weights, (Diagonal(tau) * L * z[m.effects])[s.term, :])
    end
    @test z ≈ last(WarmupHMC.reparametrizer(adaptive_centering_problem(rk, target, AD))(x))
    # The default describes the wrapper without the split.
    @test isnothing(adaptive_centering_frame(rk).fixed)
    # A level of `ab` inside the head level of `a` or `b` reads the weighted sum
    # of that grouping's contrasts, any other one containing cell per grouping.
    inside = adaptive_centering_frame(RKBRMI(interaction(df)); block_means=true)
    @test Set(c.group for c in inside.cells if c.level === :mean) == Set((:a, :b))
    for cell in inside.cells
        cell.group === :ab || continue
        parents = Dict(g => count(c -> inside.cells[c].group === g, cell.location.containers)
                       for g in (:a, :b))
        for (g, n) in ((:a, 4), (:b, 5))
            weights = [r.weight for r in cell.location.sums if inside.cells[r.cell].group === g]
            @test parents[g] == 1 ? isempty(weights) : weights ≈ fill(1 / (sqrt(n) - 1), n - 1)
        end
    end
end

@stestset "sampling returns model coordinates; other controls are refused" begin
    df = toy(; n=200)
    rk = RKBRMI(crossed(df))
    names = layout_names(rk)
    target = rk_logdensity_problem(rk; ad_backend=AD)
    result = WarmupHMC.adaptive_warmup_mcmc(Xoshiro(7),
        adaptive_centering_problem(rk, target, AD); n_draws=300, progress=nothing)
    draws = result.posterior_position
    blocks = Dict(b.ranef.group => b for b in adaptive_centering_blocks(rk))
    level(b, column) = [findfirst(==(l), b.ranef.levels) for l in df[column]]
    ia, ib = level(blocks[:a], :a), level(blocks[:b], :b)
    fitted = mean(map(eachcol(draws)) do d
        effect(b, i) = exp(d[only(b.log_scales)]) .* d[vec(b.effects)][i]
        d[coefficient(names, 1)] .+ effect(blocks[:a], ia) .+ effect(blocks[:b], ib)
    end)
    X = [ones(length(df.y)) (ia .== (2:4)') (ib .== (2:5)')]
    @test maximum(abs, fitted .- X * (X \ df.y)) < 0.25

    split = WarmupHMC.reparametrizer(adaptive_centering_problem(rk, target, AD))
    plain = WarmupHMC.reparametrizer(adaptive_centering_problem(rk, target, AD; block_means=false))
    old, new = WarmupHMC.reparam_controls(plain), WarmupHMC.reparam_controls(split)
    refusal = try WarmupHMC.restore_reparam_controls!(split, old); nothing catch e e end
    @test refusal isa ArgumentError && occursin("block_means = false", refusal.msg)
    WarmupHMC.restore_reparam_controls!(plain, old)
    WarmupHMC.restore_reparam_controls!(split, new)
    @test isequal(WarmupHMC.reparam_controls(split), new)
    other = WarmupHMC.reparametrizer(adaptive_centering_problem(RKBRMI(crossed(toy(; n=200, seed=9))),
        target, AD))
    @test_throws ArgumentError WarmupHMC.restore_reparam_controls!(other, new)
end

@stestset "SBBRMI: correlated and compiled-centred blocks" begin
    df = toy()
    sb = SBBRMI(slopes(df); mod=@__MODULE__, total_groups=(), centered_groups=[:b])
    target = Base.invokelatest(StanBlocks.stan_instantiate, sb.model)
    rng = Xoshiro(8)
    expected = Set([(:a, :Intercept), (:a, :x), (:b, :Intercept)])
    for order in (:declared, :learned), controls in (nothing, rand(rng, 13))
        adaptive = adaptive_centering_problem(sb, target, AD; ranef_order=order,
                                              centeredness=controls)
        @test split_margins(adaptive_centering_controls(adaptive, sb)) == expected
        check_exact(target, adaptive, rng)
    end
    # A grouping inside two split ones.
    sb = SBBRMI(interaction(df); mod=@__MODULE__, total_groups=())
    target = Base.invokelatest(StanBlocks.stan_instantiate, sb.model)
    adaptive = adaptive_centering_problem(sb, target, AD)
    @test split_margins(adaptive_centering_controls(adaptive, sb)) ==
        Set([(:a, :Intercept), (:b, :Intercept)])
    check_exact(target, adaptive_centering_problem(sb, target, AD; centeredness=0.6), rng)
end

@stestset "SBBRMI: beside exact totals and sum-to-zero contrasts" begin
    df = toy()
    rng = Xoshiro(13)
    b = (:b, :Intercept)
    # Totals of `sigma`'s grouping; then `a` as sum-to-zero contrasts, whose
    # coefficient absorbs the mean of `b`.
    for (model, options, orders, expected) in (
            (two_predictors, (; total_groups=[:unit]), (:declared, :learned),
             Set([(:a, :Intercept), (:a, :x), b])),
            (crossed, (; total_groups=(), s2z_groups=[:a], s2z_rho=1.0), (:declared,),
             Set([b])))
        sb = SBBRMI(model(df); mod=@__MODULE__, options...)
        target = Base.invokelatest(StanBlocks.stan_instantiate, sb.model)
        for order in orders
            n = length(adaptive_centering_controls(adaptive_centering_problem(sb, target, AD;
                ranef_order=order), sb))
            for controls in (nothing, rand(rng, n))
                adaptive = adaptive_centering_problem(sb, target, AD; ranef_order=order,
                                                      centeredness=controls)
                @test split_margins(adaptive_centering_controls(adaptive, sb)) == expected
                check_exact(target, adaptive, rng)
            end
        end
    end
end

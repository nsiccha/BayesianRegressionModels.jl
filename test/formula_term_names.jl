using Test, Random
using BayesianRegressionModels, Distributions, ReactiveKernels, ReactiveKernelsPPL
using Enzyme, LogDensityProblems, StanBlocks
using DifferentiationInterface: AutoEnzyme

# Named terms inside one formula (snag `one-formula-term-a80f94ef`, decision
# `1yer221`): `(name = terms)` names the terms' value on their own rows, which
# `rk_draw_values` reads; the formula adds it at `[positions]`, or through a lone
# hsgp term's `at =` / `multiply =`. The model equals the hand-split one.

const named_one_formula = @brm begin
    mu ~ 1 + hsgp(month; k=3, cov=:periodic, period=12.0) + hsgp(year; k=3) +
         (place = hsgp(x, z; k=(3, 4), domain=((-2.0, 2.0), (-2.0, 2.0)), orthogonal_to=:intercept) +
                  (1 | district))[pos] +
         (season = hsgp(x, z; k=(2, 3), domain=((-2.0, 2.0), (-2.0, 2.0)), orthogonal_to=:intercept,
                        at=pos, multiply=wave))
    y .~ Normal.(mu, 1.0)
end
const hand_split = @brm begin
    place ~ 0 + hsgp(x, z; k=(3, 4), domain=((-2.0, 2.0), (-2.0, 2.0)), orthogonal_to=:intercept) + (1 | district)
    season ~ 0 + hsgp(x, z; k=(2, 3), domain=((-2.0, 2.0), (-2.0, 2.0)), orthogonal_to=:intercept)
    when ~ 1 + hsgp(month; k=3, cov=:periodic, period=12.0) + hsgp(year; k=3)
    mu = when + place[pos] + season[pos] .* wave
    y .~ Normal.(mu, 1.0)
end

function named_term_data()
    district = string.("d", 1:4)
    pos = [1, 2, 1, 4, 3, 2, 4]
    month = [1.0, 2.0, 4.0, 5.0, 7.0, 9.0, 11.0]
    (; x=[-1.0, -0.2, 0.4, 1.1], z=[0.5, -0.7, 0.9, -0.2], district, pos,
       month, wave=cos.(2pi .* month ./ 12),
       year=[-0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.4], y=[0.3, -0.1, 0.8, 0.2, -0.5, 0.4, 0.1])
end

@testset "named terms keep the authored formula and read as model values" begin
    shown = sprint(show, named_one_formula)
    @test occursin("+ (place = hsgp(x, z;", shown)
    @test occursin("(1 | district))[pos]", shown)
    @test occursin("+ (season = hsgp(x, z;", shown)
    # The printed source reads back as the same model.
    @test sprint(show, brm(Meta.parse("begin\n$shown\nend"); mod=@__MODULE__)) == shown
    columns = brm_columns(named_one_formula)
    @test :pos in columns && :wave in columns && :district in columns
    @test !(:place in columns) && !(:season in columns)
end

@testset "named terms equal the hand-split model on RKBRMI" begin
    data = named_term_data()
    a, b = RKBRMI(named_one_formula(data)), RKBRMI(hand_split(data))
    @test a.model.layout.total == b.model.layout.total
    pa = rk_logdensity_problem(a; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    pb = rk_logdensity_problem(b; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    U = hcat(zeros(a.model.layout.total), 0.3 .* randn(Xoshiro(11), a.model.layout.total, 3))
    for u in eachcol(U)
        la, ga = LogDensityProblems.logdensity_and_gradient(pa, collect(u))
        lb, gb = LogDensityProblems.logdensity_and_gradient(pb, collect(u))
        @test la ≈ lb rtol=1e-11 atol=1e-9
        @test ga ≈ gb rtol=1e-10 atol=1e-8
    end
    va = rk_draw_values(a, U, (:place, :season, :mu))
    vb = rk_draw_values(b, U, (:place, :season, :mu))
    for name in (:place, :season, :mu), k in axes(U, 2)
        @test va[name][k] ≈ vb[name][k] rtol=1e-12 atol=1e-12
    end
    # The names hold the terms on their own rows: one value per district (the
    # field's distinct axis rows), not per observation.
    @test all(v -> length(v) == length(data.x), va.place)
    @test all(v -> length(v) == length(data.x), va.season)
    @test all(v -> length(v) == length(data.y), va.mu)
end

# `multiply =` may read a model-scope assignment, here the wave computed in the
# model from data with a dotted call and `π` (snag `split-grid-model-7e9f39c9`:
# RKBRMI refused its offset as "neither a scalar nor a value on data rows").
const named_assigned_wave = @brm begin
    wave_cos = cos.(2π .* month ./ 12)
    mu ~ 1 + hsgp(month; k=3, cov=:periodic, period=12.0) + hsgp(year; k=3) +
         (place = hsgp(x, z; k=(3, 4), domain=((-2.0, 2.0), (-2.0, 2.0)), orthogonal_to=:intercept) +
                  (1 | district))[pos] +
         (season = hsgp(x, z; k=(2, 3), domain=((-2.0, 2.0), (-2.0, 2.0)), orthogonal_to=:intercept,
                        at=pos, multiply=wave_cos))
    y .~ Normal.(mu, 1.0)
end

@testset "a named term's multiply reads a model-scope assignment" begin
    data = named_term_data()
    a, b = RKBRMI(named_assigned_wave(data)), RKBRMI(hand_split(data))
    @test a.model.layout.total == b.model.layout.total
    pa = rk_logdensity_problem(a; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    pb = rk_logdensity_problem(b; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    U = hcat(zeros(a.model.layout.total), 0.3 .* randn(Xoshiro(13), a.model.layout.total, 3))
    for u in eachcol(U)
        la, ga = LogDensityProblems.logdensity_and_gradient(pa, collect(u))
        lb, gb = LogDensityProblems.logdensity_and_gradient(pb, collect(u))
        @test la ≈ lb rtol=1e-11 atol=1e-9
        @test ga ≈ gb rtol=1e-10 atol=1e-8
    end
    va = rk_draw_values(a, U, (:season, :mu))
    vb = rk_draw_values(b, U, (:season, :mu))
    for name in (:season, :mu), k in axes(U, 2)
        @test va[name][k] ≈ vb[name][k] rtol=1e-12 atol=1e-12
    end
    # SBBRMI took this form before; it still compiles.
    sb = SBBRMI(named_assigned_wave(data); mod=@__MODULE__)
    @test StanBlocks.stanc_check(StanBlocks.stan_code(sb.model); warn_pedantic=false).ok
end

@testset "named terms compile on SBBRMI" begin
    data = named_term_data()
    sb = SBBRMI(named_one_formula(data); mod=@__MODULE__)
    code = StanBlocks.stan_code(sb.model)
    @test occursin("place", code) && occursin("season", code)
    @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
    # The descriptor lists each name as a linear predictor, as it lists a
    # named formula's.
    d = brm_descriptor(sb)
    for name in (:place, :season, :mu)
        @test brm_output(d, name; role=:linear_predictor).name === name
    end
end

# A named term's priors are addressed through its name, as a named formula's
# are; that is what tells the two `hsgp(x, z)` fields of one formula apart.
const prior_named = quote
    mu ~ 1 + hsgp(month; k=3, cov=:periodic, period=12.0) +
         (place = hsgp(x, z; k=(3, 4), domain=((-2.0, 2.0), (-2.0, 2.0)), orthogonal_to=:intercept) +
                  (1 | district))[pos] +
         (season = hsgp(x, z; k=(2, 3), domain=((-2.0, 2.0), (-2.0, 2.0)), orthogonal_to=:intercept,
                        at=pos, multiply=wave))
    y .~ Normal.(mu, 1.0)
end
const prior_split = quote
    place ~ 0 + hsgp(x, z; k=(3, 4), domain=((-2.0, 2.0), (-2.0, 2.0)), orthogonal_to=:intercept) + (1 | district)
    season ~ 0 + hsgp(x, z; k=(2, 3), domain=((-2.0, 2.0), (-2.0, 2.0)), orthogonal_to=:intercept)
    when ~ 1 + hsgp(month; k=3, cov=:periodic, period=12.0)
    mu = when + place[pos] + season[pos] .* wave
    y .~ Normal.(mu, 1.0)
end
const term_priors = quote
    sd(place, hsgp(x, z)) ~ Exponential(0.5)
    sd(season, hsgp(x, z)) ~ Exponential(2.0)
    sd(place, district) ~ Exponential(3.0)
end
with_term_priors(source) = brm(Expr(:block, source.args..., term_priors.args...); mod=@__MODULE__)

@testset "named terms address their priors through their names" begin
    data = named_term_data()
    problem(builder) = rk_logdensity_problem(RKBRMI(builder(data)); ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    named = problem(with_term_priors(prior_named))
    split = problem(with_term_priors(prior_split))
    bare = problem(brm(prior_named; mod=@__MODULE__))
    n = LogDensityProblems.dimension(named)
    @test n == LogDensityProblems.dimension(split) == LogDensityProblems.dimension(bare)
    U = 0.4 .* randn(Xoshiro(17), n, 3)
    for u in eachcol(U)
        # The named terms' addresses set the priors the split model's set ...
        @test LogDensityProblems.logdensity(named, u) ≈ LogDensityProblems.logdensity(split, u) rtol=1e-11 atol=1e-9
        # ... and they set them: the default priors give another density.
        @test !isapprox(LogDensityProblems.logdensity(named, u), LogDensityProblems.logdensity(bare, u); atol=1e-6)
    end
end

@testset "brm(source) takes named terms" begin
    source = quote
        mu ~ 1 + (field = hsgp(x, z; k=(3, 4), domain=((-2.0, 2.0), (-2.0, 2.0)),
                               orthogonal_to=:intercept, at=pos))
        y .~ Normal.(mu, 1.0)
    end
    builder = brm(source; mod=@__MODULE__)
    data = named_term_data()
    rk = RKBRMI(builder(data))
    U = 0.2 .* randn(Xoshiro(5), rk.model.layout.total, 2)
    v = rk_draw_values(rk, U, (:field, :mu))
    # `mu` is the intercept plus the field read at `pos`.
    @test all(axes(U, 2)) do k
        rest = v.mu[k] .- v.field[k][data.pos]
        maximum(rest) - minimum(rest) < 1e-12
    end
    @test all(f -> length(f) == length(data.x), v.field)
end

@testset "named terms refuse what they cannot mean" begin
    refuses(source, needle) = @test_throws needle BayesianRegressionModels._brm_desugar_named_terms(source)
    # The name holds the terms' value alone; the formula's intercept stays
    # outside, or the named value would carry a second intercept.
    refuses(:(begin; mu ~ 1 + (a = 1 + x); end), "no intercept of its own")
    # A name is bound once in a model (one statement per name).
    refuses(:(begin; a ~ Normal(0, 1); mu ~ 1 + (a = x); end), "already bound")
    refuses(:(begin; mu ~ 1 + (a = x) + (a = z); end), "names two terms")
    # `at =` reads one field onto the formula's rows; a sum, or an explicit
    # `[positions]` read, has no single field for it to read.
    refuses(:(begin; mu ~ 1 + (a = hsgp(x; at = p) + z); end), "`(name = terms)[positions]`")
    refuses(:(begin; mu ~ 1 + (a = hsgp(x; at = p))[q]; end), "`(name = terms)[positions]`")
    # A nested name would have no rows of its own to hold.
    refuses(:(begin; mu ~ 1 + (a = (b = x)); end), "do not nest")
    @test BayesianRegressionModels._brm_desugar_named_terms(:(mu ~ 1 + x)) == :(mu ~ 1 + x)
end

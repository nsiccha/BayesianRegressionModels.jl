# Adaptive centring of columns the model body computes from data (`x = f(z)`).
# Each group effect is centred on the within-group least-squares fit of the
# population design to its own columns. The expected fit is computed here from
# the data, so a column that no reader sees fails even if both spellings lose it.
#
#     julia --project=test test/adaptive_computed_columns.jl [testset filter...]
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, LinearAlgebra, Random, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL
import StanBlocks

include(joinpath(@__DIR__, "testset_filter.jl"))

const BRM = BayesianRegressionModels
const evaluations = Ref(0)
twice(v) = (evaluations[] += 1; 2 .* v)
recoded(v) = (evaluations[] += 1; copy(v))

const N = 48
const rng = Xoshiro(3)
const raw = (; y=randn(rng, N), r=randn(rng, N), w=randn(rng, N),
             code=rand(rng, 1:3, N), arm=string.("t", rand(rng, 1:3, N)),
             g=string.("g", mod1.(1:N, 6)))
# The same rows with every computed column supplied under its model name.
const supplied = merge(raw, (; h=copy(raw.g), x=2 .* raw.r, kind=copy(raw.arm),
                             site=copy(raw.code)))

const computed_all = @brm begin
    h = recoded(g)
    x = twice(r)
    kind = recoded(arm)
    site = recoded(code)
    mu ~ 1 + w + x + kind + site + (1 | h)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end
const supplied_all = @brm begin
    mu ~ 1 + w + x + kind + site + (1 | h)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end
const computed_slopes = @brm begin
    h = recoded(g)
    x = twice(r)
    mu ~ 1 + w + x + (1 + x | h)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end
const supplied_slopes = @brm begin
    mu ~ 1 + w + x + (1 + x | h)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end

stan(model, data) = SBBRMI(model(data); mod=@__MODULE__, total_groups=())
native(model, data) = RKBRMI(model(data))
layout(rk) = String.(ReactiveKernelsPPL.coordinate_names(rk.model.layout))

# A cell's location as one weight per coordinate.
function weights(c, d)
    out = zeros(d)
    l = c.location
    iszero(l.coefficient) || (out[l.coefficient] = 1.0)
    for t in l.terms
        @test iszero(t.log_scale)
        out[t.coordinate] += t.weight
    end
    out
end

# `Z` holds the group's own columns, `X` the population design and `coords` the
# coordinate of each of its columns.
function check_cells(cells, d, Z, X, coords)
    for level in unique(supplied.h)
        I = findall(==(level), supplied.h)
        own = filter(c -> c.level == level, cells)
        @test length(own) == size(Z, 2)
        expected = zeros(size(Z, 2), d)
        expected[:, coords] = Z[I, :] \ X[I, :]
        for (k, c) in enumerate(own)
            @test weights(c, d) ≈ expected[k, :] atol=1e-10
        end
    end
end

const one_ = ones(N)
indicators(v, levels) = reduce(hcat, [Float64.(v .== l) for l in levels])
const all_design = [one_ supplied.w supplied.x indicators(supplied.kind, ("t2", "t3")) indicators(supplied.site, (2, 3))]
const slope_design = [one_ supplied.w supplied.x]

@stestset "computed groupings, covariates and factors enter each location" begin
    slots(n) = ["pop_mu_beta_pop.$i" for i in 1:n]
    all_names = [slots(5); "cat_mu_site_beta.1"; "cat_mu_site_beta.2";
                 "r_mu_h_log_scale"; ["r_mu_h_xi.$i" for i in 1:6]; "s"]
    slope_names = [slots(3); "r_mu_h_L.1"; "r_mu_h_L.2"; "r_mu_h_tau.1"; "r_mu_h_tau.2";
                   ["r_mu_h_z_flat.$i" for i in 1:12]; "s"]
    for (model, data) in ((computed_all, raw), (supplied_all, supplied))
        cells = adaptive_centering_cells(stan(model, data), all_names).cells
        check_cells(cells, length(all_names), one_[:, :], all_design, 1:7)
        rk = native(model, data)
        at = indexin([["pop_mu.beta_pop.$i" for i in 1:3]; "mu_kind.1"; "mu_kind.2";
                      "mu_site.1"; "mu_site.2"], layout(rk))
        check_cells(adaptive_centering_cells(rk).cells, length(layout(rk)),
                    one_[:, :], all_design, Int.(at))
    end
    # A computed slope keeps the supplied covariate beside it.
    Z = [one_ supplied.x]
    for (model, data) in ((computed_slopes, raw), (supplied_slopes, supplied))
        cells = adaptive_centering_cells(stan(model, data), slope_names).cells
        check_cells(cells, length(slope_names), Z, slope_design, 1:3)
        rk = native(model, data)
        at = indexin(["pop_mu.beta_pop.$i" for i in 1:3], layout(rk))
        check_cells(adaptive_centering_cells(rk).cells, length(layout(rk)), Z,
                    slope_design, Int.(at))
    end
end

# A text interaction beside a covariate shifted by a constant from the data.
const shifted_interaction = @brm begin
    m0 = constant(sum(r) / length(r))
    x = r .- m0
    mu ~ 1 + x + x & factor(arm) + (1 | g)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end
@stestset "a constant from the data and a text interaction enter a Stan location" begin
    names = [["pop_mu_beta_pop.$i" for i in 1:4]; "r_mu_g_log_scale";
             ["r_mu_g_xi.$i" for i in 1:6]; "s"]
    x = raw.r .- sum(raw.r) / N
    X = [one_ x x .* indicators(raw.arm, ("t2", "t3"))]
    cells = adaptive_centering_cells(stan(shifted_interaction, raw), names).cells
    check_cells(cells, length(names), one_[:, :], X, 1:4)
end

const budget = @brm begin
    x = twice(r)
    mu ~ 1 + x + w
    effect(mu, :) ~ r2d2(R2 = Beta(1, 1), alpha = 0.5)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end
@stestset "an R2D2 cell divides by the variance of a computed column" begin
    names = ["r2d2_mu_tau_bsv", "r2d2_mu_R2", "r2d2_mu_phi.1",
             "pop_mu_beta_pop.1", "pop_mu_beta_pop.2", "pop_mu_beta_pop.3", "s"]
    rk = native(budget, raw)
    spread(v) = sqrt(sum(abs2, v .- sum(v) / N) / (N - 1))
    for cells in (BRM._adaptive_population_cells(stan(budget, raw), names),
                  BRM._rk_adaptive_population_cells(rk, BRM._rk_adaptive_layout(rk, layout(rk))))
        @test isempty(cells.unsupported)
        @test [only(b.ranef.levels) for b in cells.blocks] == [:x, :w]
        # At zero the shares are equal, so only the columns tell the scales apart.
        a, b = (BRM._adaptive_log_scale(zeros(7), c.table, 1) for c in cells.blocks)
        @test a - b ≈ log(spread(raw.w) / spread(2 .* raw.r))
    end
end

const times = merge(raw, (; t=repeat(1:8; inner=6), g=string.("g", repeat(1:6, 8))))
const computed_walk = @brm begin
    u = recoded(t)
    x = twice(r)
    h = recoded(g)
    mu ~ 1 + x + cdar(u; by=h)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end
@stestset "a cdar level reads computed covariates, times and groups" begin
    sb_names = ["pop_mu_beta_pop.1"; "pop_mu_beta_pop.2"; "cdar_mu_u_sigma"; "cdar_mu_u_rho";
                ["cdar_mu_u_eta.$i" for i in 1:48]; "s"]
    sb, rk = stan(computed_walk, times), native(computed_walk, times)
    x = 2 .* times.r
    means = [sum(x[times.g .== "g$i"]) / 8 for i in 1:6]
    for (frame, at) in (
            (adaptive_centering_frame(sb, sb_names), [1, 2]),
            (adaptive_centering_frame(rk, layout(rk); fields=true, hsgp=true),
             Int.(indexin(["pop_mu.beta_pop.1", "pop_mu.beta_pop.2"], layout(rk)))))
        l = only(frame.fixed.locations)
        @test l.coordinates == at
        @test Matrix(l.weights) ≈ [ones(6) means]
    end
end

# Reading a column must not cost one evaluation of its assignment per reader.
const one_covariate = @brm begin
    x = twice(r)
    mu ~ 1 + x + (1 | g)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end
const more_covariates = @brm begin
    x = twice(r)
    mu ~ 1 + x + w + arm + factor(code) + (1 | g)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end
@stestset "an assignment is evaluated once per reflection, not once per column" begin
    group = ["r_mu_g_log_scale"; ["r_mu_g_xi.$i" for i in 1:6]; "s"]
    few = [["pop_mu_beta_pop.$i" for i in 1:2]; group]
    many = [["pop_mu_beta_pop.$i" for i in 1:5]; "cat_mu_code_beta.1"; "cat_mu_code_beta.2"; group]
    counts = map(((one_covariate, few), (more_covariates, many))) do (model, names)
        sb, rk = stan(model, raw), native(model, raw)
        evaluations[] = 0
        cells = adaptive_centering_cells(sb, names).cells
        @test all(c -> length(c.location.terms) == length(names) - 9, cells)
        onstan = evaluations[]
        adaptive_centering_cells(rk)
        (onstan, evaluations[] - onstan)
    end
    @test counts[1] == counts[2]
    @test all(<=(2), counts[1])
end

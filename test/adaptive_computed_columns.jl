# Adaptive centring of columns the model body computes from data (`x = f(z)`).
# Each group effect is centred on the within-group least-squares fit of the
# population design to its own columns. The expected fit is computed here from
# the data, so a column that no reader sees fails even if both spellings lose it.
#
#     julia --project=test test/adaptive_computed_columns.jl [testset filter...]
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, LinearAlgebra, Random, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, WarmupHMC
import LogDensityProblems, StanBlocks

include(joinpath(@__DIR__, "testset_filter.jl"))

const BRM = BayesianRegressionModels
const WH = WarmupHMC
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

mean_of(v) = sum(v) / length(v)
# `location` as weights by coordinate name, walk cells by `(:walk, step)`.
function named(c, names)
    out = Dict{Any,Float64}(names[t.coordinate] => t.weight for t in c.location.terms)
    c.location.coefficient == 0 || (out[names[c.location.coefficient]] = 1.0)
    out
end

const shifted_walk = @brm begin
    m0 = constant(sum(r) / length(r))
    x = r .- m0
    u = recoded(t)
    h = recoded(g)
    mu ~ 1 + x + rw(u) + (1 | h)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end
@stestset "a native replay reads computed columns on its rows with the fit's constant" begin
    fitted = RKBRMI(shifted_walk(times))
    m0 = mean_of(times.r)
    kept = findall(i -> times.t[i] != 3 && !(times.g[i] == "g2" && times.t[i] > 4), 1:N)
    new = map(v -> v[kept], merge(times, (; r=reverse(times.r) .^ 2, y=reverse(times.y))))
    @test !isapprox(mean_of(new.r), m0; atol=0.1)
    for (rk, rows) in ((fitted, times), (reprocess(fitted, times), times),
                       (reprocess(fitted, new), new),
                       (RKBRMI(shifted_walk(new), brm_fitted_state(fitted)), new))
        names = String.(BRM._rk_layout_coordinate_names(rk))
        cells = filter(c -> c.family === :ranef, adaptive_centering_cells(rk).cells)
        @test [c.level for c in cells] == ["g$i" for i in 1:6]
        for c in cells
            I = findall(==(c.level), rows.g)
            weights = named(c, names)
            @test weights["pop_mu.beta_pop.1"] == 1
            @test weights["pop_mu.beta_pop.2"] ≈ mean_of(rows.r[I]) - m0
            shares = [mean_of(rows.t[I] .> step) for step in 1:7]
            @test [w.weight for w in c.location.walks] ≈ filter(!iszero, shares)
        end
        # The chart leaves out cells centred on a walk's, whatever column it reads.
        skipped = rk_centering_cells(rk).skipped
        @test all(c -> c.reason == "centred on rw walk cells (nested cells)", skipped)
    end
end

@brm function computed_member(config)
    m0 = constant(sum(config.r) / length(config.r))
    x = config.r .- m0
    base ~ 1 + x + (1 | q | config.unit)
    return sum(base)
end
const computed_members = @brm begin
    for e in records
        curves[e.id] ~ computed_member(e)
    end
    y .~ Normal.(curves, 1)
end
@stestset "a record member's replay reads its computed column with the fit's constant" begin
    records = [(; id=:a, unit=["u1", "u2", "u3", "u1"], r=[0.5, -1.0, 2.0, 1.5]),
               (; id=:b, unit=["v1", "v2", "v1"], r=[1.0, 0.5, -0.25])]
    y = [0.2, -0.1]
    fitted = RKBRMI(computed_members((; records, y)))
    other = [merge(records[1], (; r=[0.25, 3.0, 1.0, 5.0])), records[2]]
    for (rk, rows) in ((fitted, records), (reprocess(fitted, (; records, y)), records),
                       (reprocess(fitted, (; records=other, y)), other),
                       (RKBRMI(computed_members((; records=other, y)), brm_fitted_state(fitted)), other))
        for c in adaptive_centering_cells(rk).cells
            r = rows[c.block].r[rows[c.block].unit .== c.level]
            @test c.location.coefficient != 0
            @test only(t.weight for t in c.location.terms) ≈
                mean_of(r) - mean_of(records[c.block].r)
        end
        @test isempty(rk_centering_cells(rk).skipped)
    end
end

struct Coordinates
    n::Int
end
LogDensityProblems.dimension(p::Coordinates) = p.n
centring_map(b, names; kw...) = WH.reparametrizer(adaptive_centering_problem(b,
    Coordinates(length(names)), nothing; unc_names=names, centeredness=0.5, kw...))
native_map(rk; kw...) = centring_map(rk, String.(BRM._rk_layout_coordinate_names(rk)); kw...)
# The random-effect cells' part of the controls, which separate grouping means wrap.
cell_controls(c) = c isa NamedTuple && haskey(c, :indexed) ? c.indexed : c
# They name their location rule first: as WarmupHMC's `definition` on an indexed
# map, beside the values on BRM's learned order.
tag(c) = (own = cell_controls(c)) isa NamedTuple ? first(own) : nothing
with_cells(c, own) = c === cell_controls(c) ? own : merge(c, (; indexed=own))
# `c` as a version with another rule saved it, or with none (`nothing`).
function retagged(c, rule)
    own = cell_controls(c)
    with_cells(c, isnothing(rule) ? last(own) :
                  merge(own, NamedTuple{(first(keys(own)),)}((rule,))))
end
# What refuses controls saved under `rule`, where `c` are the map's own.
function refusal(c, rule, differing)
    haskey(cell_controls(c), :definition) || return "$differing differ"
    saved = isnothing(rule) ? "no definition" : "the definition $(repr(rule))"
    "have $saved, the supplied map's have the definition $(repr(tag(c)))"
end

const beside_factor_slopes = @brm begin
    x = twice(r)
    mu ~ 1 + x + factor(code) + (1 + factor(code) | g)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end
const supplied_factor_slopes = @brm begin
    mu ~ 1 + x + factor(code) + (1 + factor(code) | g)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end
const computed_factor = @brm begin
    site = recoded(code)
    mu ~ 1 + site + (1 | g)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end

# These are the actual Stan coordinates. No Stan compilation or draws are
# needed to compare the sampler's within-group locations.
@stestset "Stan replay: numeric and factor slopes, sparse groups and saved controls" begin
    slots(n) = ["pop_mu_beta_pop.$i" for i in 1:n]
    block(group, k) = [["r_mu_$(group)_L.$i" for i in 1:(k * (k - 1) ÷ 2)];
                       ["r_mu_$(group)_tau.$i" for i in 1:k];
                       ["r_mu_$(group)_z_flat.$i" for i in 1:(6k)]]
    numeric = [slots(3); block("h", 2); "s"]
    factor = [slots(2); ["cat_mu_code_beta.$i" for i in 1:2]; block("g", 3); "s"]
    # Only one row in the first group. All groups and factor levels occur.
    sparse = [1; findall(i -> raw.g[i] != "g1", 1:30)]
    for (model, rows, names) in ((computed_slopes, raw, numeric),
                                 (supplied_slopes, supplied, numeric),
                                 (supplied_factor_slopes, supplied, factor))
        fit = stan(model, rows)
        cells(b) = adaptive_centering_cells(b, names).cells
        signature(b) = [(c.level, c.margin, c.name) for c in cells(b)]
        for I in (sparse, reverse(1:N))
            new = map(v -> v[I], rows)
            replay = reprocess(fit, new)
            direct = stan(model, new)
            @test keys(replay.preproc) == keys(fit.preproc)
            @test signature(replay) == signature(direct)
            for (a, b) in zip(cells(replay), cells(direct))
                @test weights(a, length(names)) ≈ weights(b, length(names)) atol=1e-10
            end
        end
        # A second replay must replace the first one's rows. Groups with no
        # rows keep their coordinates, with no projected terms.
        one = map(v -> v[[8]], rows)
        replay = reprocess(reprocess(fit, map(v -> v[sparse], rows)), one)
        @test signature(replay) == signature(fit)
        @test all(isempty(c.location.terms) for c in cells(replay) if c.level != "g2")
        for kw in ((; block_means=false), (; block_means=true))
            saved = WH.reparam_controls(centring_map(fit, names; kw...))
            same = centring_map(reprocess(fit, rows), names; kw...)
            WH.restore_reparam_controls!(same, saved)
            @test WH.reparam_controls(same) == saved
        end
    end
    fit = stan(computed_slopes, raw)
    for kw in ((; block_means=false), (; block_means=true))
        changed = centring_map(reprocess(fit, map(v -> v[sparse], raw)), numeric; kw...)
        controls = WH.reparam_controls(changed)
        @test tag(controls) === :brm_stan_replay_rows_v1
        @test_throws refusal(controls, :brm_computed_columns_v1,
                             "locations on this Stan replay's rows") begin
            WH.restore_reparam_controls!(changed, retagged(controls, :brm_computed_columns_v1))
        end
        WH.restore_reparam_controls!(changed, controls)
        @test WH.reparam_controls(changed) == controls
    end
end

@stestset "Stan replay: a walk's grid and a fitted shift on new rows" begin
    names = ["pop_mu_beta_pop.1"; "pop_mu_beta_pop.2"; "rw_mu_u_sigma";
             ["rw_mu_u_z.$i" for i in 1:7]; "r_mu_h_log_scale";
             ["r_mu_h_xi.$i" for i in 1:6]; "s"]
    fit = stan(shifted_walk, times)
    keep = findall(i -> times.t[i] != 3 && times.g[i] != "g6", 1:N)
    new = map(v -> v[keep], merge(times, (; r=times.r .^ 2)))
    for rows in (new, Base.structdiff(new, NamedTuple{(:y,)}))
        replay = reprocess(fit, rows)
        cells = filter(c -> c.family === :ranef, adaptive_centering_cells(replay, names).cells)
        @test [c.level for c in cells] == ["g$i" for i in 1:6]
        for c in cells
            I = findall(==(c.level), rows.g)
            if isempty(I)
                @test isempty(c.location.walks) && isempty(c.location.terms)
                continue
            end
            @test weights(c, length(names))[2] ≈ mean_of(rows.r[I]) - mean_of(times.r)
            shares = [mean_of(rows.t[I] .> step) for step in 1:7]
            @test [w.weight for w in c.location.walks] ≈ filter(!iszero, shares)
        end
    end
    cdar_names = ["pop_mu_beta_pop.1"; "pop_mu_beta_pop.2"; "cdar_mu_u_sigma"; "cdar_mu_u_rho";
                  ["cdar_mu_u_eta.$i" for i in 1:48]; "s"]
    short = map(v -> v[times.t .!= 3], times)
    replay = reprocess(stan(computed_walk, times), short)
    frame = adaptive_centering_frame(replay, cdar_names)
    means = [mean_of(2 .* short.r[short.g .== "g$i"]) for i in 1:6]
    @test Matrix(only(frame.fixed.locations).weights) ≈ [ones(6) means]
end

@stestset "Stan replay: a single row keeps the fitted scale" begin
    scaled = @brm begin
        mu ~ 1 + standardize(r) + (1 | g)
        s ~ Exponential(1.0)
        y .~ Normal.(mu, s)
    end
    names = ["pop_mu_beta_pop.1"; "pop_mu_beta_pop.2"; "r_mu_g_log_scale";
             ["r_mu_g_xi.$i" for i in 1:6]; "s"]
    fit = stan(scaled, raw)
    one = (; r=[1.25], g=["g3"])
    center = mean_of(raw.r)
    scale = sqrt(sum(abs2, raw.r .- center) / (N - 1))
    replay = reprocess(fit, one)
    copied = copy(replay.preproc)
    @test copied.records !== replay.preproc.records
    @test copied.columns !== replay.preproc.columns
    @test copied.columns[:r] === replay.preproc.columns[:r]
    @test copied.freeze == replay.preproc.freeze
    rebuilt = SBBRMI(replay.parent, replay.model, replay.data, copied,
                     replay.held_out, replay.bindings)
    with_source = SBBRMI(replay.parent, replay.model, replay.data, copied,
                         replay.held_out, replay.bindings, replay.source)
    for model in (replay, generative_plan(replay), rebuilt, with_source)
        cells = adaptive_centering_cells(model, names).cells
        @test length(cells) == 6
        for c in cells
            expected = c.level == "g3" ? (only(one.r) - center) / scale : 0.0
            @test weights(c, length(names))[2] ≈ expected
        end
    end
end

const constant_prior = @brm begin
    scale = constant(2.0)
    mu ~ 1 + w + (1 | g)
    effect(mu, w) ~ Normal(0, scale)
    s ~ Exponential(1.0)
    y .~ Normal.(mu, s)
end
@stestset "saved controls name a location that reads a computed column" begin
    group = ["r_mu_g_log_scale"; ["r_mu_g_xi.$i" for i in 1:6]; "s"]
    two = [["pop_mu_beta_pop.$i" for i in 1:2]; group]
    sites = ["pop_mu_beta_pop.1"; ["cat_mu_site_beta.$i" for i in 1:2]; group]
    for kw in ((; block_means=false), (; block_means=true),
               (; block_means=false, ranef_order=:learned))
        moved = Any[native_map(RKBRMI(m(raw)); kw...) for m in (one_covariate, beside_factor_slopes)]
        # A replay on the fit's rows moves no location of its own.
        push!(moved, native_map(reprocess(RKBRMI(one_covariate(raw)), raw); kw...),
              centring_map(stan(one_covariate, raw), two; kw...),
              centring_map(stan(computed_factor, raw), sites; kw...))
        for ir in moved
            controls = WH.reparam_controls(ir)
            @test tag(controls) === :brm_computed_columns_v1
            for rule in (nothing, :brm_factor_slopes_v1, :brm_replay_rows_v1)
                @test_throws refusal(controls, rule, "locations that read a computed column") begin
                    WH.restore_reparam_controls!(ir, retagged(controls, rule))
                end
                @test WH.reparam_controls(ir) == controls
            end
            # How indexed maps saved this same rule before WarmupHMC compared it.
            own = cell_controls(controls)
            if haskey(own, :definition)
                old = with_cells(controls, (; factor_slopes=own.definition, values=own.controls))
                @test_throws refusal(controls, nothing, "") begin
                    WH.restore_reparam_controls!(ir, old)
                end
                @test WH.reparam_controls(ir) == controls
            end
            WH.restore_reparam_controls!(ir, controls)
            @test WH.reparam_controls(ir) == controls
        end

        # Without a computed column, or where RKBRMI read it before, nothing changes.
        plain = (native_map(RKBRMI(supplied_slopes(supplied)); kw...),
                 native_map(RKBRMI(computed_factor(raw)); kw...),
                 native_map(RKBRMI(constant_prior(raw)); kw...),
                 centring_map(stan(constant_prior, raw), two; kw...))
        @test all(ir -> isnothing(tag(WH.reparam_controls(ir))), plain)
        # Levels that are not their own codes, which 0.3.174 looked up as if they were.
        shifted = merge(supplied, (; code=supplied.code .+ 1))
        factors = WH.reparam_controls(native_map(RKBRMI(supplied_factor_slopes(shifted)); kw...))
        @test tag(factors) === :brm_factor_slopes_v1
    end
end

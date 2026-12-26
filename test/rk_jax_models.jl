# test/rk_jax_models.jl — model-level parity of RKBRMI backends and their
# Python/JAX modules. `rk_jax_parity.jl` says what is compared, where and how
# closely; `rk_jax_delays.jl` does the same for delay distributions.
#
# One module also serves other datasets, with other sizes and other prior values
# given as data: the RKPPL program and the module's text are identical and the bound
# values differ (user principle `0ikeidi`: sizes and numeric values are runtime inputs).
#
# Run: RK_JAX_PYTHON=<python with jax> [BRM_JAX_REQUIRE=1] julia --project=test test/rk_jax_models.jl ["part of a testset's name" ...]
include("rk_jax_parity.jl")
include(joinpath(@__DIR__, "rk_program_text.jl"))

module JaxModelSet
using BayesianRegressionModels, Distributions
# Prior settings are data fields, so datasets that differ only in them share
# one program (brm-use references/priors.md).
regression = @brm begin
    "Residual scale of the response."
    sigma ~ Exponential(sigma_rate)
    "Expected response: intercept, standardized covariates and a group effect."
    mu ~ 1 + zscale(x) + center(w) + (1 | g)
    effect(mu, Intercept) ~ Normal(b0_loc, b0_scale)
    sd(mu, g) ~ Exponential(sd_rate)
    "Measured response."
    y .~ Normal.(mu, sigma)
end
counts = @brm begin
    log(lambda) ~ 1 + x + (1 | g)
    effect(lambda, Intercept) ~ Normal(b0_loc, b0_scale)
    c .~ Poisson.(lambda)
end
positive = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | g)
    yp .~ LogNormal.(mu, sigma)
end
missing_covariate = @brm begin
    rain_loc ~ Normal(0, 1)
    rain_scale ~ Exponential(1)
    mi(rain) .~ Normal.(rain_loc, rain_scale)
    sigma ~ Exponential(1)
    mu ~ 1 + rain + (1 | g)
    y .~ Normal.(mu, sigma)
end
bounded = @brm begin
    a ~ Uniform(-1, 1)
    b ~ Normal(0, 1; lower = 0.0)
    sigma ~ Exponential(1)
    mu ~ 1 + x
    y .~ Normal.(mu, sigma)
end
# Ragged per-subject series read in a `@plate` cell.
series = @brm begin
    sigma ~ Exponential(sigma_rate)
    log_CL ~ 1 + zscale(weight) + (1 | p | subject)
    effect(log_CL, Intercept) ~ Normal(0, 1)
    sd(:, p) ~ Exponential(1)
    @plate for i in eachindex(log_CL)
        conc[i] = dose[i] .* exp.(-exp(log_CL[i]) .* t[i])
        y[i] .~ Normal.(conc[i], sigma)
    end
end
detection_limit = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x
    y .~ censored.(Normal.(mu, sigma), lod, nothing)
end
rounded = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x
    y_lo .~ interval_censored.(Normal.(mu, sigma), y_hi)
end
truncated_response = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x
    y .~ truncated.(Normal.(mu, sigma); lower = 0.0)
end
differenced_walk = @brm begin
    sigma ~ Exponential(1)
    level ~ 1 + dar(day_grid; p = 1)
    mu = level[day_idx]
    y .~ Normal.(mu, sigma)
end
ar1_residuals = @brm begin
    sigma ~ Exponential(1)
    phi ~ Normal(0, 0.5)
    mu ~ 1 + x + (1 | g)
    @plate for p in groups(g; order = day)
        y[p] ~ AR1Normal(mu[p], sigma, tanh(phi); time = day[p])
    end
end
station_daily = @brm begin
    "Residual scale of the log daily mean."
    sigma ~ Exponential(sigma_scale)
    "Annual cycle over a period held as data."
    cycle_sin = sinpi.(2 * day / period)
    cycle_cos = cospi.(2 * day / period)
    "Day on the scale of the series."
    trend = (day .- day_center) / day_span
    "Log daily mean: network level, annual cycle, station level and trend, and each station's AR(1) deviations."
    mu ~ 1 + cycle_sin + cycle_cos + (1 + trend | p | station) + cdar(day; by = station, cor = I_station)
    sd(:, p) ~ Exponential(station_scale)
    y .~ Normal.(mu, sigma)
end
station_daily_censored = @brm begin
    sigma ~ Exponential(sigma_scale)
    cycle_sin = sinpi.(2 * day / period)
    cycle_cos = cospi.(2 * day / period)
    trend = (day .- day_center) / day_span
    mu ~ 1 + cycle_sin + cycle_cos + (1 + trend | p | station)
    sd(:, p) ~ Exponential(station_scale)
    y .~ censored.(Normal.(mu, sigma), lod, nothing)
end
end
const JMS = JaxModelSet

regression_data(n, k; rng = Xoshiro(n), sigma_rate = 1.0, b0_loc = 0.0, b0_scale = 1.0, sd_rate = 1.0) =
    (; x = randn(rng, n), w = randn(rng, n), g = string.("g", mod1.(1:n, k)), y = randn(rng, n),
       sigma_rate, b0_loc, b0_scale, sd_rate)
counts_data(n, k; rng = Xoshiro(n), b0_loc = 0.0, b0_scale = 1.0) =
    (; x = randn(rng, n), g = string.("g", mod1.(1:n, k)), c = rand(rng, 0:4, n), b0_loc, b0_scale)
function series_data(lengths; rng = Xoshiro(length(lengths)), sigma_rate = 1.0)
    S = length(lengths)
    (; subject = string.("s", 1:S), weight = 60 .+ 30 .* rand(rng, S), dose = 100 .+ 50 .* rand(rng, S),
       t = [sort(4 .* rand(rng, L)) for L in lengths], y = [rand(rng, L) for L in lengths], sigma_rate)
end
function station_data(; n = 36, k = 4, rng = Xoshiro(42))
    x = randn(rng, n)
    y = 0.5 .+ 0.3 .* x .+ 0.2 .* randn(rng, n)
    rain = Union{Missing,Float64}[i % 5 == 0 ? missing : r for (i, r) in enumerate(randn(rng, n))]
    lo = floor.(y .* 10) ./ 10
    (; x, y, g = string.("g", mod1.(1:n, k)), day = Float64.(div.(0:n-1, k) .+ 1), rain,
       lod = fill(0.3, n), ycens = max.(y, 0.3), y_lo = lo, y_hi = lo .+ 0.1)
end

# `S` stations, each observed on 20–60 days of 90 (absent rows are missing
# days); sizes and every numeric setting are data.
function station_daily_data(S; rng = Xoshiro(S), lod = -Inf, period = 365.0, sigma_scale = 0.1,
        station_scale = 0.3)
    station = String[]; day = Float64[]; y = Float64[]
    for s in 1:S, t in sort(unique(rand(rng, 1:90, rand(rng, 20:60))))
        push!(station, "station_$s"); push!(day, t)
        push!(y, 0.3 * s / S + 0.1 * sinpi(2t / period) + 0.05 * randn(rng))
    end
    (; y = max.(y, lod), day, station, period, day_center = 45.0, day_span = 45.0, sigma_scale,
       station_scale, lod = fill(lod, length(y)), I_station = Matrix{Float64}(I, S, S))
end

# One module, emitted by the first of `rks`, evaluates all of them.
function check_shared_module(rks; checks...)
    foreach(check_documented, rks)
    @test allequal(rk_program_text(rk.model) for rk in rks)
    srcs = [jax_source(rk.model, rk_bound_plan(rk)) for rk in rks]
    @test allequal(src.text for src in srcs)
    brm_jax_require_python() || return
    src, uss = first(srcs), map(points, rks)
    run = run_parity(src, [brm_jax_inputs(rk, src) for rk in rks], uss; checks...)
    @test run.x64_after_import
    for (k, rk) in enumerate(rks)
        check_parity(rk, run, k, uss[k]; checks...)
    end
end

@stestset "one module serves datasets of other sizes and prior values" begin
    A = regression_data(9, 3)
    B = regression_data(23, 5; sigma_rate = 2.5, b0_loc = 0.7, b0_scale = 3.0, sd_rate = 0.4)
    rks = [RKBRMI(JMS.regression(d)) for d in (A, B)]
    @test rk_bound_data(rks[1]).sigma_rate != rk_bound_data(rks[2]).sigma_rate
    # Here each of the four functions also takes the prepared data as arguments.
    check_shared_module(rks; by_argument = first.(FUNCTIONS))
end

@stestset "families, groupings, missing covariates and bounded priors" begin
    S = station_data()
    check_model(RKBRMI(JMS.regression(regression_data(9, 3))); values = (:mu,))
    check_model(RKBRMI(JMS.counts(counts_data(12, 4))))
    check_model(RKBRMI(JMS.positive((; yp = exp.(S.y), S.x, S.g))))
    check_model(RKBRMI(JMS.missing_covariate((; S.y, S.rain, S.g))))
    check_model(RKBRMI(JMS.bounded((; S.y, S.x))))
end

@stestset "ragged per-subject series, an empty subject included" begin
    check_model(RKBRMI(JMS.series(series_data([3, 2, 4, 1, 2]))))
    check_model(RKBRMI(JMS.series(series_data([3, 0, 2]))))
end

@stestset "replays: reprocess and a data-free replay of the fitted state" begin
    rk = RKBRMI(JMS.regression(regression_data(9, 3)))
    design = regression_data(5, 2; rng = Xoshiro(7))
    check_model(reprocess(rk, design))
    check_model(RKBRMI(JMS.regression(design), brm_fitted_state(rk)))
end

# CDF-based laws, a `dar` walk's truncated persistence prior included.
@stestset "censored, interval-censored and truncated laws" begin
    S = station_data()
    # RK 0.1.467 masks scalar-rule input checks to the lanes taking the call,
    # restoring the interval-censored Normal's JAX translation (RK todo 17a1mb4).
    for build in (() -> RKBRMI(JMS.detection_limit((; y = S.ycens, S.x, S.lod))),
            () -> RKBRMI(JMS.rounded((; S.y_lo, S.y_hi, S.x))),
            () -> RKBRMI(JMS.truncated_response((; y = abs.(S.y), S.x))),
            () -> RKBRMI(JMS.differenced_walk((; S.y, day_grid = collect(1.0:9.0), day_idx = Int.(S.day)))))
        check_model(build())
    end
end

# A per-group scan (`AR1Normal` residuals over `groups(g; order = day)`).
@stestset "AR(1) residuals per group" begin
    S = station_data()
    check_model(RKBRMI(JMS.ar1_residuals((; S.y, S.x, S.g, S.day))))
end

# A forecast of later rows of an `mi()` fit (`reprocess(...; resample_covariates,
# keep_observed=true)`): the replay's module evaluates the design with its own
# missing entries as coordinates, and the fit's draws transported onto it
# (`transport_draws`) give the same values in Python as natively.
@stestset "forecast of an mi() covariate on new rows" begin
    S = station_data()
    rk = RKBRMI(JMS.missing_covariate((; S.y, S.rain, S.g)); completions = [:rain])
    D = station_data(; n = 20, rng = Xoshiro(77))
    design = (; D.y, rain = Union{Missing,Float64}[i in (4, 11) ? missing : r
        for (i, r) in enumerate(coalesce.(D.rain, 0.0))], D.g)
    replay = reprocess(rk, design; resample_covariates = [:rain], keep_observed = true)
    draws = reduce(vcat, permutedims.(points(rk)))
    moved = transport_draws(rk, replay, draws; resample_covariates = [:rain], rng = Xoshiro(78))
    # The first random point and the first transported draw run without `jax.jit` too.
    us = vcat(points(replay), [moved[d, :] for d in axes(moved, 1)])
    check_model(replay; values = (:mu,), us, uncompiled = (1, length(points(replay)) + 1))
end

# Networks of 2, 6 and 12 stations with other prior scales and period are one
# program: the `cdar` walk's stations and days are fitted values of fit-role
# inputs, P and W their lengths, and the walk is one O(P W) recurrence per
# station (BRM 0.2.273; before it the levels and counts were written into the
# program and the walk was a W × W product). So the 6-station fit's module
# evaluates all three networks. Not built yet: a station with no days, which
# needs the stations as a level table read through positions (brm-use
# formulas, "Labels from a level table").
@stestset "Station daily series: networks of 2, 6 and 12 stations" begin
    datasets = (station_daily_data(6), station_daily_data(2; sigma_scale = 0.2, period = 300.0),
        station_daily_data(12; station_scale = 0.5))
    check_shared_module([RKBRMI(JMS.station_daily(d)) for d in datasets])
    check_model(RKBRMI(JMS.station_daily_censored(station_daily_data(6; lod = 0.1))))
end

@stestset "Shared fields: HSGP terms" begin
    rng = Xoshiro(6)
    n = 30
    e, nn, t = randn(rng, n), randn(rng, n), collect(range(0, 3; length = n))
    y = sin.(e) .+ 0.1 .* randn(rng, n)
    region = string.("r", mod1.(1:n, 3))
    check_model(RKBRMI(@brm (; y, t) begin
        s ~ Exponential(1)
        mu ~ 1 + hsgp(t)
        y .~ Normal.(mu, s)
    end))
    check_model(RKBRMI(@brm (; y, t, region, K = 3, eta = 2.0) begin
        s ~ Exponential(1)
        Omega ~ LKJCholesky(K, eta)
        mu ~ 1 + hsgp(t; by = region, cor = Omega)
        y .~ Normal.(mu, s)
    end))
    check_model(RKBRMI(@brm (; y, t, region, cb = 5, cc = 1.5) begin
        s ~ Exponential(1)
        mu ~ 1 + t + hsgp(t; k = cb, c = cc, by = region, orthogonal_to = :linear)
        y .~ Normal.(mu, s)
    end))
    check_model(RKBRMI(@brm (; y, e, nn) begin
        s ~ Exponential(1)
        mu ~ 1 + hsgp(e, nn)
        y .~ Normal.(mu, s)
    end))
    check_model(RKBRMI(@brm (; y, e, nn, t) begin
        s ~ Exponential(1)
        mu ~ 1 + hsgp(e, nn, t; iso = false)
        y .~ Normal.(mu, s)
    end))
end

# A `car(...)` field's graph sizes (the number of structured areas, each
# component's start and size, the components' sum-to-zero scales) are bound
# graph data (BRM 0.2.278; snag `rkbrmi-car-term-878e3dbd`), so graphs of other
# sizes and component counts share one RKPPL program, and the first graph's
# module also evaluates a graph with an island. The island contributes only
# unstructured noise, so its BYM2 effect has zero derivative with respect to rho.
module JaxCarModels
using BayesianRegressionModels, Distributions
icar = @brm begin
    mu ~ 1 + car(area; edges = (from, to), type = :icar)
    y .~ Normal.(mu, se)
end
bym2 = @brm begin
    mu ~ 1 + car(area; edges = (from, to), type = :bym2)
    y .~ Normal.(mu, se)
end
end

car_data(area, from, to) = (; area, from, to, y = 0.2 .* sin.(1:length(area)),
    se = fill(0.5, length(area)))

@stestset "car fields: graphs of other sizes share one module" begin
    path5 = car_data([1, 2, 3, 4, 5], [1, 2, 3, 4], [2, 3, 4, 5])
    path3 = car_data([1, 2, 3], [1, 2], [2, 3])
    two = car_data([1, 2, 3, 4, 5], [1, 2, 4], [2, 3, 5])           # components of 3 and 2
    island = car_data([1, 2, 3, 4, 5, 6], [1, 2, 4], [2, 3, 5])     # and an island
    for (model, graphs) in ((JaxCarModels.icar, (path5, path3, island)),
            (JaxCarModels.bym2, (path5, path3, two, island)))
        check_shared_module([RKBRMI(model(d)) for d in graphs])
    end
end

@stestset "BYM2 on repeated string areas with an island" begin
    # As in car_term.jl, g has no neighbours and h occurs only in the edges.
    d = car_data(["a", "b", "c", "d", "e", "f", "g", "a", "e"],
        ["a", "b", "c", "a", "d", "e"], ["b", "c", "d", "c", "h", "f"])
    rk = RKBRMI(JaxCarModels.bym2(d))
    src = check_model(rk)
    inputs = rk_bound_data(rk, src)
    @test inputs.area == d.area
    @test inputs.car_mu_area_nodes == string.('a':'h')
    @test !haskey(inputs, :car_mu_area_area)  # row positions are computed in prepare_data
end

@stestset "An indexed BYM2 field in a logit predictor" begin
    # This gather used to fail during emission even on a single edge.
    data = (; area = ["b", "a"], from = ["a"], to = ["b"],
        pos = [2, 1, 2], y = [1, 0, 1])
    check_model(RKBRMI(@brm data begin
        logit(p) ~ 1 + (place = car(area; edges = (from, to), type = :bym2))[pos]
        y .~ Bernoulli.(p)
    end))
end

@stestset "BYM2 and an HSGP projected over integer and string labels" begin
    area = repeat(["b", "a", "c", "d", "f", "e"], outer = 4)
    year = repeat(1:4, inner = 6)
    data = (; area, year, from = ["a", "b", "d"], to = ["b", "c", "e"],
        x = sin.(1:24), y = cos.(1:24))
    check_model(RKBRMI(@brm data begin
        mu ~ 1 + car(area; edges = (from, to), type = :bym2) +
            hsgp(x; k = 3, orthogonal_to = (:intercept, year, area))
        y .~ Normal.(mu, 1.0)
    end); untranslated = (:hsgp_x_basis,))   # a joint projection is Julia's (docs/src/jax.md)
end

# A keyed collection whose members return a number for some records and a
# vector for others, or vectors of different lengths, joins its members' rows
# (`_brm_concat_members`) before a parent `@plate` reads them with
# `brm_subject_value`, as `test/component_collection_subject_gather.jl` checks
# against Stan. Its JAX module needs ReactiveKernels 0.1.455, which joins vectors
# of vectors row by row as Julia's `vcat` does (snag `jax-source-membe-a8a378ae`).
module JaxKeyedMembers
using BayesianRegressionModels, Distributions
"A record's readings: its grid or its level, moved by a bias of its own."
@brm function reading(entry)
    bias ~ Normal(0, 1)
    if entry.series
        value = bias .+ entry.grid
    else
        value = bias + entry.level
    end
    return (; value)
end
"A record's grid, moved by a bias of its own or scaled by it."
@brm function scaled_reading(entry)
    bias ~ Normal(0, 1)
    if entry.series
        value = bias .+ entry.grid
    else
        value = bias .* entry.grid
    end
    return (; value)
end
gathered = @brm begin
    for entry in records
        channels[entry.id] ~ reading(entry)
    end
    values = channels.value
    n_members = constant(length(records))
    @plate for i in eachindex(y)
        selected = [brm_subject_value(values[j], i) for j in 1:n_members]
        shared[i] = sum(weights .* selected)
        y[i] ~ Normal(shared[i], 1)
    end
end
gathered_scaled = @brm begin
    for entry in records
        channels[entry.id] ~ scaled_reading(entry)
    end
    values = channels.value
    n_members = constant(length(records))
    @plate for i in eachindex(y)
        selected = [brm_subject_value(values[j], i) for j in 1:n_members]
        shared[i] = sum(weights .* selected)
        y[i] ~ Normal(shared[i], 1)
    end
end
end

@stestset "keyed members of mixed shape" begin
    vector_b = (; id = :b, series = true, grid = [0.5, 1.2, -0.3], level = 0.0)
    vector_a = (; id = :a, series = true, grid = [1.1, -0.2, 0.7], level = 0.0)
    scalar_b = (; id = :b, series = false, grid = Float64[], level = 0.4)
    scalar_a = (; id = :a, series = false, grid = Float64[], level = -0.3)
    joined(records) = (; records, weights = [0.3, 0.8], y = [0.2, -0.1, 0.3])
    # Not yet: a collection's branch variant loses its component's docstring
    # (`_brm_variant_component`).
    check_members(rk) = check_model(rk; undocumented = r"_member_\w+_component")
    # A number beside a vector, in both member orders.
    check_members(RKBRMI(JaxKeyedMembers.gathered(joined([vector_b, scalar_a]))))
    check_members(RKBRMI(JaxKeyedMembers.gathered(joined([scalar_b, vector_a]))))
    # Every member a vector or every member a number: one shape, no row join.
    check_members(RKBRMI(JaxKeyedMembers.gathered(joined([vector_b, vector_a]))))
    check_members(RKBRMI(JaxKeyedMembers.gathered(joined([scalar_b, scalar_a]))))
    # Two branch variants that both return vectors, of lengths 3 and 4.
    check_members(RKBRMI(JaxKeyedMembers.gathered_scaled(joined([vector_b,
        (; id = :a, series = false, grid = [1.1, -0.2, 0.7, 0.4], level = 0.0)]))))
end

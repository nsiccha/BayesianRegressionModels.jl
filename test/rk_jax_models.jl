# test/rk_jax_models.jl — model-level parity of RKBRMI backends and their
# Python/JAX modules, `jax_source(rk.model, rk_bound_plan(rk))` run in a real
# Python process (`test/jax_module_driver.jl`; brm-use
# references/reactivekernels.md, "A Python/JAX module").
#
# For each model, at several points of the unconstrained space:
# - `log_density`, `log_prior`, `log_likelihood` and `log_jacobian`, eagerly and
#   under `jax.jit` with the prepared data closed over, against RKPPL's native
#   `:sampler`, `:prior`, `:likelihood` and `:log_jacobian` queries;
# - `jax.grad` of `log_density` under `jax.jit` against the native Enzyme
#   gradient of `rk_logdensity_problem`;
# - `constrain` against the native constrained values, and `values=` outputs
#   against the native value query;
# - the same module on a second dataset with other sizes and other prior values
#   given as data: the RKPPL program is identical, the bound values differ, and
#   one module serves both (user principle `0ikeidi`: sizes and numeric values
#   are runtime inputs).
#
# Tolerances. Both sides compute in float64 (the module enables x64 itself,
# which the driver checks) with the same operations; they differ only in
# summation order and fused operations, so values agree to a few ulp times the
# number of summands (measured ≤ 4e-16 relative) and gradients, both exact AD,
# to the same order (measured ≤ 3e-14). `rtol = 1e-12` for values and `1e-10`
# for gradients leave two orders of margin without hiding a modelling
# difference, which shows at 1e-3 or larger.
#
# Each construct that does not translate yet is a `@test_broken` naming its
# owner's gap, so the fix flips it.
#
# Run: RK_JAX_PYTHON=<python with jax> [BRM_JAX_REQUIRE=1] julia --project=test test/rk_jax_models.jl
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, Random, LinearAlgebra
using BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL
using Enzyme, ADTypes, LogDensityProblems

include("jax_module_driver.jl")

# The module contract tested here is RK's JAX lowering as it landed on RK main
# (`ddc30859`, RK 0.1.130 / RKPPL 0.1.140): CDF-based laws and derivative-rule
# primals translate, a module is generic in sizes (`prepare_data(**raw)`,
# `m.dimension(prepared)`, `(unconstrained, **prepared)`, integer sizes static
# under `jax.jit(f)(u, **prepared)`), an observed `@scan` runs per group and
# `constrain` nests by scope, as native `constrain` does. RK 0.1.132 (`88813eb3`)
# also translates multi-axis and level-correlated HSGP terms. RK 0.1.678
# handles differently typed grouping columns in a joint HSGP projection.
pkgversion(ReactiveKernels) >= v"0.1.678" && pkgversion(ReactiveKernelsPPL) >= v"0.1.140" ||
    error("test/rk_jax_models.jl needs ReactiveKernels 0.1.678 and ReactiveKernelsPPL " *
        "0.1.140 or later (run test/setup_env.jl)")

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
# Gaps (see the testset "constructs that do not translate yet").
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

# A binding's own layout: a forecast replay shares the fit's graph but binds the
# design's missing entries, so its coordinates differ from `rk.model.layout`'s.
const RK_EXT = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsReactiveKernelsExt)
bound_layout(rk) = RK_EXT._rk_bound_layout(rk)
points(rk) = [0.3 .* randn(Xoshiro(100 + k), bound_layout(rk).total) for k in 1:3]

# Native references of one binding at `us`.
function native_reference(rk, us; values = ())
    built, plan = rk.model, rk_bound_plan(rk)
    queries = Dict(p => prepare_query(built, plan, p) for p in (:sampler, :prior, :likelihood, :log_jacobian))
    problem = rk_logdensity_problem(rk; ad_backend = AutoEnzyme(; mode = Enzyme.Reverse))
    value_queries = Dict(v => prepare_query(built, plan, (v,)) for v in values)
    map(us) do u
        lp, g = LogDensityProblems.logdensity_and_gradient(problem, u)
        (; densities = Dict(p => Base.invokelatest(q, u) for (p, q) in queries), lp, g,
           constrained = ReactiveKernelsPPL.constrain(bound_layout(rk), u),
           values = Dict(v => Base.invokelatest(q, u) for (v, q) in value_queries))
    end
end

# The module's `constrain` names a submodel's parameter `<submodel>.<name>`.
flat_names(nt::NamedTuple, prefix = "") = reduce(vcat,
    [v isa NamedTuple ? flat_names(v, prefix * string(k) * ".") : [(prefix * string(k), v)] for (k, v) in pairs(nt)];
    init = Tuple{String,Any}[])

const FUNCTIONS = (("log_density", :sampler), ("log_prior", :prior),
    ("log_likelihood", :likelihood), ("log_jacobian", :log_jacobian))

# Compare dataset `k` of a Python run with the native binding `rk`.
# The module's `constrain`, keyed `<scope>.<name>` as `flat_names` keys the
# native values (nested by scope).
flat_constrain(d::AbstractDict, prefix = "") = reduce(merge,
    (v isa AbstractDict ? flat_constrain(v, prefix * k * ".") : Dict(prefix * k => v) for (k, v) in d);
    init = Dict{String,Any}())

# `constrain_gaps`: native constrained names the module's `constrain` does not
# return yet (an RK lowering gap each, reported to ReactiveKernels:JAX).
function check_parity(rk, run, k, us; values = (), constrain_gaps = ())
    reference = native_reference(rk, us; values)
    for (j, u) in enumerate(us)
        p, n = run.datasets[k]["points"][j], reference[j]
        @test n.lp ≈ n.densities[:sampler] rtol = 1e-12
        for (f, preset) in FUNCTIONS
            @test p[f]["eager"] ≈ n.densities[preset] rtol = 1e-12 atol = 1e-12
            @test p[f]["jit"] ≈ n.densities[preset] rtol = 1e-12 atol = 1e-12
            # The prepared data traced as arguments: one executable for every
            # dataset of these shapes.
            @test p[f]["jit_args"]["ok"]
            if p[f]["jit_args"]["ok"]
                @test p[f]["jit_args"]["value"] ≈ n.densities[preset] rtol = 1e-12 atol = 1e-12
            end
        end
        @test p["grad_args"]["ok"]
        if p["grad_args"]["ok"]
            @test vec(collect(p["grad_args"]["value"])) ≈ n.g rtol = 1e-10 atol = 1e-10
        end
        @test vec(collect(p["grad"])) ≈ n.g rtol = 1e-10 atol = 1e-10
        cjit, ceager = flat_constrain(p["constrain_jit"]), flat_constrain(p["constrain_eager"])
        for (name, value) in flat_names(n.constrained)
            @test haskey(cjit, name) broken = name in constrain_gaps
            haskey(cjit, name) || continue
            @test vec(collect(cjit[name])) ≈ vec(collect(Float64.(value))) rtol = 1e-12 atol = 1e-12
            @test vec(collect(ceager[name])) ≈ vec(collect(Float64.(value))) rtol = 1e-12 atol = 1e-12
        end
        for (v, value) in n.values
            @test vec(collect(cjit[String(v)])) ≈ vec(collect(Float64.(value))) rtol = 1e-12 atol = 1e-12
        end
    end
end

function check_model(rk; values = (), constrain_gaps = (), us = points(rk))
    src = jax_source(rk.model, rk_bound_plan(rk); values)
    @test src isa JAXSource
    brm_jax_require_python() || return src
    run = brm_jax_run(src, [brm_jax_inputs(rk, src)], [us])
    @test run.x64_after_import   # the module enables float64 itself
    check_parity(rk, run, 1, us; values, constrain_gaps)
    src
end

# The module text without its binding's layout constants (`DIMENSION`,
# `PARAMETERS`), which state the emitting binding's sizes.
function without_layout_constants(src)
    join(filter(l -> !startswith(l, "DIMENSION = ") && !startswith(l, "PARAMETERS = "),
        split(src.text, '\n')), '\n')
end

# BRM's half of a readable module (user requirement: the generated JAX is
# readable and documented by itself): every definition BRM emits into the
# program carries a docstring, and RKPPL keeps each submodel's as its
# definition record, which RK's JAX export turns into the Python function's
# docstring.
@testset "every definition BRM emits is documented" begin
    S = station_data()
    t = collect(range(0, 3; length = 20))
    rks = (RKBRMI(JMS.regression(regression_data(9, 3))),
        RKBRMI(JMS.missing_covariate((; S.y, S.rain, S.g))),
        RKBRMI(JMS.series(series_data([3, 2, 4]))),
        RKBRMI(JMS.differenced_walk((; S.y, day_grid = collect(1.0:9.0), day_idx = Int.(S.day)))),
        RKBRMI(JMS.ar1_residuals((; S.y, S.x, S.g, S.day))),
        RKBRMI(JMS.station_daily(station_daily_data(3))),
        RKBRMI(@brm (; y = sin.(t), t) begin
            s ~ Exponential(1)
            mu ~ 1 + hsgp(t)
            y .~ Normal.(mu, s)
        end))
    for rk in rks
        emitted = BayesianRegressionModels._rk_emit_ast(rk.plan)
        records = rkppl_documentation(rk_bound_plan(rk))
        for definition in emitted.defs
            source = BayesianRegressionModels._rk_source_definition(definition)
            @test BayesianRegressionModels._brm_is_doc(definition)
            @test !isempty(strip(definition.args[3]))
            source.kind === :rkppl || continue
            @test any(r -> r.definition === source.name && r.markdown == definition.args[3],
                records)
        end
    end
end

@testset "one module serves datasets of other sizes and prior values" begin
    A = regression_data(9, 3)
    B = regression_data(23, 5; sigma_rate = 2.5, b0_loc = 0.7, b0_scale = 3.0, sd_rate = 0.4)
    rkA, rkB = RKBRMI(JMS.regression(A)), RKBRMI(JMS.regression(B))
    @test string(rkA.model.program) == string(rkB.model.program)
    @test rk_bound_data(rkA).sigma_rate != rk_bound_data(rkB).sigma_rate
    srcA = jax_source(rkA.model, rk_bound_plan(rkA))
    srcB = jax_source(rkB.model, rk_bound_plan(rkB))
    @test without_layout_constants(srcA) == without_layout_constants(srcB)
    @test srcA.text == srcB.text
    if brm_jax_require_python()
        usA, usB = points(rkA), points(rkB)
        run = brm_jax_run(srcA, [brm_jax_inputs(rkA, srcA), brm_jax_inputs(rkB, srcA)], [usA, usB])
        @test run.x64_after_import
        check_parity(rkA, run, 1, usA)
        check_parity(rkB, run, 2, usB)
    end
end

@testset "families, groupings, missing covariates and bounded priors" begin
    S = station_data()
    check_model(RKBRMI(JMS.regression(regression_data(9, 3))); values = (:mu,))
    check_model(RKBRMI(JMS.counts(counts_data(12, 4))))
    check_model(RKBRMI(JMS.positive((; yp = exp.(S.y), S.x, S.g))))
    check_model(RKBRMI(JMS.missing_covariate((; S.y, S.rain, S.g))))
    check_model(RKBRMI(JMS.bounded((; S.y, S.x))))
end

@testset "ragged per-subject series, an empty subject included" begin
    check_model(RKBRMI(JMS.series(series_data([3, 2, 4, 1, 2]))))
    check_model(RKBRMI(JMS.series(series_data([3, 0, 2]))))
end

@testset "replays: reprocess and a data-free replay of the fitted state" begin
    rk = RKBRMI(JMS.regression(regression_data(9, 3)))
    design = regression_data(5, 2; rng = Xoshiro(7))
    check_model(reprocess(rk, design))
    check_model(RKBRMI(JMS.regression(design), brm_fitted_state(rk)))
end

# CDF-based laws, a `dar` walk's truncated persistence prior included.
@testset "censored, interval-censored and truncated laws" begin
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
@testset "AR(1) residuals per group" begin
    S = station_data()
    check_model(RKBRMI(JMS.ar1_residuals((; S.y, S.x, S.g, S.day))))
end

# A forecast of later rows of an `mi()` fit (`reprocess(...; resample_covariates,
# keep_observed=true)`): the replay's module evaluates the design with its own
# missing entries as coordinates, and the fit's draws transported onto it
# (`transport_draws`) give the same values in Python as natively.
@testset "forecast of an mi() covariate on new rows" begin
    S = station_data()
    rk = RKBRMI(JMS.missing_covariate((; S.y, S.rain, S.g)); completions = [:rain])
    D = station_data(; n = 20, rng = Xoshiro(77))
    design = (; D.y, rain = Union{Missing,Float64}[i in (4, 11) ? missing : r
        for (i, r) in enumerate(coalesce.(D.rain, 0.0))], D.g)
    replay = reprocess(rk, design; resample_covariates = [:rain], keep_observed = true)
    check_model(replay; values = (:mu,))
    if brm_jax_require_python()
        draws = reduce(vcat, permutedims.(points(rk)))
        moved = transport_draws(rk, replay, draws; resample_covariates = [:rain],
            rng = Xoshiro(78))
        us = [moved[d, :] for d in axes(moved, 1)]
        src = jax_source(replay.model, rk_bound_plan(replay); values = (:mu,))
        run = brm_jax_run(src, [brm_jax_inputs(replay, src)], [us])
        check_parity(replay, run, 1, us; values = (:mu,))
    end
end

# Networks of 2, 6 and 12 stations with other prior scales and period are one
# program: the `cdar` walk's stations and days are fitted values of fit-role
# inputs, P and W their lengths, and the walk is one O(P W) recurrence per
# station (BRM 0.2.273; before it the levels and counts were written into the
# program and the walk was a W × W product). So the 6-station fit's module
# evaluates all three networks. Not built yet: a station with no days, which
# needs the stations as a level table read through positions (brm-use
# formulas, "Labels from a level table").
@testset "Station daily series: networks of 2, 6 and 12 stations" begin
    datasets = (station_daily_data(6), station_daily_data(2; sigma_scale = 0.2, period = 300.0),
        station_daily_data(12; station_scale = 0.5))
    rks = [RKBRMI(JMS.station_daily(d)) for d in datasets]
    @test allequal(string(rk.model.program) for rk in rks)
    src = jax_source(rks[1].model, rk_bound_plan(rks[1]))
    @test src isa JAXSource
    @test all(rk -> without_layout_constants(jax_source(rk.model, rk_bound_plan(rk))) ==
        without_layout_constants(src), rks)
    if brm_jax_require_python()
        uss = map(points, rks)
        run = brm_jax_run(src, [brm_jax_inputs(rk, src) for rk in rks], uss)
        @test run.x64_after_import
        for (k, rk) in enumerate(rks)
            check_parity(rk, run, k, uss[k])
        end
    end
    check_model(RKBRMI(JMS.station_daily_censored(station_daily_data(6; lod = 0.1))))
end

@testset "Shared fields: HSGP terms" begin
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

@testset "car fields: graphs of other sizes share one module" begin
    path5 = car_data([1, 2, 3, 4, 5], [1, 2, 3, 4], [2, 3, 4, 5])
    path3 = car_data([1, 2, 3], [1, 2], [2, 3])
    two = car_data([1, 2, 3, 4, 5], [1, 2, 4], [2, 3, 5])           # components of 3 and 2
    island = car_data([1, 2, 3, 4, 5, 6], [1, 2, 4], [2, 3, 5])     # and an island
    for (model, graphs) in ((JaxCarModels.icar, (path5, path3, island)),
            (JaxCarModels.bym2, (path5, path3, two, island)))
        rks = [RKBRMI(model(d)) for d in graphs]
        @test allequal(string(rk.model.program) for rk in rks)
        src = jax_source(rks[1].model, rk_bound_plan(rks[1]))
        @test src isa JAXSource
        @test all(rk -> without_layout_constants(jax_source(rk.model, rk_bound_plan(rk))) ==
            without_layout_constants(src), rks)
        if brm_jax_require_python()
            uss = map(points, rks)
            run = brm_jax_run(src, [brm_jax_inputs(rk, src) for rk in rks], uss)
            @test run.x64_after_import
            for (k, rk) in enumerate(rks)
                check_parity(rk, run, k, uss[k])
            end
        end
    end
end

@testset "BYM2 on repeated string areas with an island" begin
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

@testset "An indexed BYM2 field in a logit predictor" begin
    # This gather used to fail during emission even on a single edge.
    data = (; area = ["b", "a"], from = ["a"], to = ["b"],
        pos = [2, 1, 2], y = [1, 0, 1])
    check_model(RKBRMI(@brm data begin
        logit(p) ~ 1 + (place = car(area; edges = (from, to), type = :bym2))[pos]
        y .~ Bernoulli.(p)
    end))
end

@testset "BYM2 and an HSGP projected over integer and string labels" begin
    area = repeat(["b", "a", "c", "d", "f", "e"], outer = 4)
    year = repeat(1:4, inner = 6)
    data = (; area, year, from = ["a", "b", "d"], to = ["b", "c", "e"],
        x = sin.(1:24), y = cos.(1:24))
    check_model(RKBRMI(@brm data begin
        mu ~ 1 + car(area; edges = (from, to), type = :bym2) +
            hsgp(x; k = 3, orthogonal_to = (:intercept, year, area))
        y .~ Normal.(mu, 1.0)
    end))
end

# A keyed collection whose members return a number for some records and a
# vector for others, or vectors of different lengths, joins its members' rows
# (`_brm_concat_members`) before a parent `@plate` reads them with
# `brm_subject_value`, as `test/component_collection_subject_gather.jl` checks
# against Stan. Its JAX module needs ReactiveKernels 0.1.455, which joins vectors
# of vectors row by row as Julia's `vcat` does (snag `jax-source-membe-a8a378ae`).
module JaxKeyedMembers
using BayesianRegressionModels, Distributions
@brm function reading(entry)
    bias ~ Normal(0, 1)
    if entry.series
        value = bias .+ entry.grid
    else
        value = bias + entry.level
    end
    return (; value)
end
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

@testset "keyed members of mixed shape" begin
    vector_b = (; id = :b, series = true, grid = [0.5, 1.2, -0.3], level = 0.0)
    vector_a = (; id = :a, series = true, grid = [1.1, -0.2, 0.7], level = 0.0)
    scalar_b = (; id = :b, series = false, grid = Float64[], level = 0.4)
    scalar_a = (; id = :a, series = false, grid = Float64[], level = -0.3)
    joined(records) = (; records, weights = [0.3, 0.8], y = [0.2, -0.1, 0.3])
    # A number beside a vector, in both member orders.
    check_model(RKBRMI(JaxKeyedMembers.gathered(joined([vector_b, scalar_a]))))
    check_model(RKBRMI(JaxKeyedMembers.gathered(joined([scalar_b, vector_a]))))
    # Every member a vector or every member a number: one shape, no row join.
    check_model(RKBRMI(JaxKeyedMembers.gathered(joined([vector_b, vector_a]))))
    check_model(RKBRMI(JaxKeyedMembers.gathered(joined([scalar_b, scalar_a]))))
    # Two branch variants that both return vectors, of lengths 3 and 4.
    check_model(RKBRMI(JaxKeyedMembers.gathered_scaled(joined([vector_b,
        (; id = :a, series = false, grid = [1.1, -0.2, 0.7, 0.4], level = 0.0)]))))
end

# The daily masses of a sampled delay (`censored_pmf`), as a renewal model's
# delay kernel: a formula prepares the call to the family's positional masses,
# whose source (a loop over the lags) BRM hands to `jax_source`.
@testset "censored_pmf: daily masses in an assignment" begin
    # Include deep-tail parameter points where linear P(D < D_max) underflows
    # Float64 so eager JAX, jax.jit, jit_args and jax.grad exercise the
    # log-space series, continued fractions and softmax normalisation.
    y = censored_pmf(LogNormal(1.6, 0.4); D = 15) .+ 0.002 .* sin.(1:15)
    rk_ln = RKBRMI(@brm (; y) begin
        mu ~ Normal(1.5, 0.5)
        sigma ~ LogNormal(-0.9, 0.3)
        pmf = censored_pmf(LogNormal(mu, sigma); D = 15)
        y .~ Normal.(pmf, 0.01)
    end)
    check_model(rk_ln; values = (:pmf,),
        us = [points(rk_ln)[1], [3.5, log(0.0182)], [1.0, log(50.0)]])
    # The truncation point from data (both direct `D = nlags` and data
    # arithmetic `D = delay_max + 1`, static from RK 0.1.604 on), lag 0 dropped,
    # a two-day primary window.
    g = censored_pmf(Gamma(2.5, 1.6); D = 12, drop_zero = true, primary_window = 2.0) .+
        0.002 .* cos.(1:11)
    rk_gm = RKBRMI(@brm (; g, nlags = 12) begin
        shape ~ LogNormal(1.0, 0.3)
        scale ~ LogNormal(0.5, 0.3)
        pmf = censored_pmf(Gamma(shape, scale); D = nlags, drop_zero = true,
            primary_window = 2.0)
        g .~ Normal.(pmf, 0.01)
    end)
    check_model(rk_gm; values = (:pmf,),
        us = [points(rk_gm)[1], [log(200.0), log(20.0)], [log(20.0), log(0.02)]])
    rk_gm_arith = RKBRMI(@brm (; g, delay_max = 11) begin
        shape ~ LogNormal(1.0, 0.3)
        scale ~ LogNormal(0.5, 0.3)
        pmf = censored_pmf(Gamma(shape, scale); D = delay_max + 1, drop_zero = true,
            primary_window = 2.0)
        g .~ Normal.(pmf, 0.01)
    end)
    check_model(rk_gm_arith; values = (:pmf,), us = [points(rk_gm_arith)[1]])
    # Unnormalised masses of a Weibull delay (its CDF's incomplete gamma).
    v = censored_pmf(Weibull(1.5, 5.0); D = 10, normalise = false) .+ 0.002 .* sin.(1:10)
    check_model(RKBRMI(@brm (; v) begin
        shape ~ LogNormal(0.4, 0.3)
        scale ~ LogNormal(1.6, 0.3)
        pmf = censored_pmf(Weibull(shape, scale); D = 10, normalise = false)
        v .~ Normal.(pmf, 0.01)
    end); values = (:pmf,))
    # Normalised Weibull masses (`drop_zero = true`) at deep left and right tails.
    w = censored_pmf(Weibull(1.5, 5.0); D = 15, drop_zero = true) .+ 0.002 .* sin.(1:14)
    rk_wb = RKBRMI(@brm (; w) begin
        shape ~ LogNormal(0.4, 1.0)
        scale ~ LogNormal(1.6, 1.0)
        pmf = censored_pmf(Weibull(shape, scale); D = 15, drop_zero = true)
        w .~ Normal.(pmf, 0.01)
    end)
    check_model(rk_wb; values = (:pmf,),
        us = [[log(200.0), log(1000.0)], [log(2.0), log(0.1)]])
    # A whole-day shift: a gamma fitted as "serial interval + 6 days", as a
    # generation time on lags 1:51; the shift is a literal and from data.
    s = censored_pmf(Gamma(2.262, 1 / 0.126); D = 52, drop_zero = true, shift = -6) .+
        0.0005 .* sin.(1:51)
    check_model(RKBRMI(@brm (; s) begin
        shape ~ LogNormal(0.8, 0.2)
        scale ~ LogNormal(2.1, 0.2)
        gt = censored_pmf(Gamma(shape, scale); D = 52, drop_zero = true, shift = -6)
        s .~ Normal.(gt, 0.002)
    end); values = (:gt,))
    check_model(RKBRMI(@brm (; s, nlags = 52, gt_shift = -6) begin
        shape ~ LogNormal(0.8, 0.2)
        scale ~ LogNormal(2.1, 0.2)
        gt = censored_pmf(Gamma(shape, scale); D = nlags, drop_zero = true, shift = gt_shift)
        s .~ Normal.(gt, 0.002)
    end); values = (:gt,))
    # A delay family chosen by integer data (`family_by`): one JAX module serves
    # every choice. EpiNow2's `delay_dist + 1` (0 LogNormal, 1 Gamma with rate),
    # including a negative LogNormal meanlog where the unselected Gamma branch
    # would have a negative shape if evaluated; unused Weibull is not emitted.
    y_epi = censored_pmf(LogNormal(-0.3, 0.5); D = 15) .+ 0.001 .* sin.(1:15)
    epi_delay = @brm begin
        p1 ~ Normal(0.0, 2.0)
        p2 ~ LogNormal(-0.5, 0.4)
        pmf = censored_pmf(family_by(delay_dist + 1, LogNormal(p1, p2), Gamma(p1, 1 / p2));
            D = nlags)
        y_epi .~ Normal.(pmf, 0.01)
    end
    rk_ln = RKBRMI(epi_delay((; y_epi, delay_dist = 0, nlags = 15)))
    rk_ga = RKBRMI(epi_delay((; y_epi, delay_dist = 1, nlags = 15)))
    src_epi = jax_source(rk_ln.model, rk_bound_plan(rk_ln); values = (:pmf,))
    @test src_epi isa JAXSource
    @test !occursin("_cd_pmf_weibull", src_epi.text)
    if brm_jax_require_python()
        us_ln = [[-0.3, log(0.5)], [1.6, log(0.4)]]
        us_ga = [[2.5, log(0.6)], [1.4, log(0.4)]]
        run_epi = brm_jax_run(src_epi,
            [brm_jax_inputs(rk_ln, src_epi), brm_jax_inputs(rk_ga, src_epi)],
            [us_ln, us_ga])
        @test run_epi.x64_after_import
        check_parity(rk_ln, run_epi, 1, us_ln; values = (:pmf,))
        check_parity(rk_ga, run_epi, 2, us_ga; values = (:pmf,))
    end
    # Three-law `family_by` with shift and drop_zero on one JAX module.
    y3 = censored_pmf(Gamma(2.0, inv(0.5)); D = 12, drop_zero = true, shift = -1) .+
        0.002 .* sin.(1:11)
    three_delay = @brm begin
        a ~ LogNormal(0.5, 0.3)
        b ~ LogNormal(0.0, 0.8)
        pmf = censored_pmf(family_by(dist, LogNormal(a, b), Gamma(a, inv(b)), Weibull(a, b));
            D = nlags, drop_zero = true, shift = gt_shift)
        y3 .~ Normal.(pmf, 0.01)
    end
    rk3 = [RKBRMI(three_delay((; y3, dist = c, nlags = 12, gt_shift = -1))) for c in 1:3]
    src3 = jax_source(rk3[1].model, rk_bound_plan(rk3[1]); values = (:pmf,))
    @test src3 isa JAXSource
    if brm_jax_require_python()
        us3 = [[[0.4, -0.8]], [[0.8, -0.5]], [[0.4, 1.6]]]
        run3 = brm_jax_run(src3, [brm_jax_inputs(r, src3) for r in rk3], us3)
        @test run3.x64_after_import
        for c in 1:3
            check_parity(rk3[c], run3, c, us3[c]; values = (:pmf,))
        end
    end
end

# Hand-written `@rkppl` models pass RK's own `KernelObjectValue` laws to
# `censored_pmf` (RKPPL 0.1.393, RK 0.1.610): verify real Python/JAX parity
# (values, gradients and `:pmf` outputs) for LogNormal, Gamma and Weibull
# against both native `@rkppl` and `censored_pmf(::Distributions.Distribution)`.
@testset "censored_pmf: RK law values in hand-written @rkppl models" begin
    y_ln = censored_pmf(LogNormal(1.6, 0.4); D = 15) .+ 0.002 .* sin.(1:15)
    y_gm = censored_pmf(Gamma(2.5, 1.6); D = 15) .+ 0.002 .* cos.(1:15)
    y_wb = censored_pmf(Weibull(1.5, 5.0); D = 15) .+ 0.002 .* sin.(1:15)
    y_sh = censored_pmf(Gamma(2.262, 1 / 0.126); D = 20, drop_zero = true,
        primary_window = 2.0, shift = -6) .+ 0.001 .* sin.(1:19)
    rkppl_cases = (
        ("LogNormal", (@rkppl begin
            mu ~ Normal(1.5, 0.5)
            sigma ~ LogNormal(-0.9, 0.3)
            pmf = censored_pmf(LogNormal(mu, sigma); D = 15)
            y .~ Normal.(pmf, 0.01)
        end), (;), (; y = y_ln), [[1.6, log(0.4)], [3.5, log(0.0182)]],
         u -> censored_pmf(LogNormal(u[1], exp(u[2])); D = 15)),
        ("Gamma", (@rkppl begin
            shape ~ LogNormal(0.9, 0.3)
            scale ~ LogNormal(0.5, 0.3)
            pmf = censored_pmf(Gamma(shape, scale); D = 15)
            y .~ Normal.(pmf, 0.01)
        end), (;), (; y = y_gm), [[log(2.5), log(1.6)], [log(200.0), log(20.0)]],
         u -> censored_pmf(Gamma(exp(u[1]), exp(u[2])); D = 15)),
        ("Weibull", (@rkppl begin
            shape ~ LogNormal(0.4, 0.3)
            scale ~ LogNormal(1.6, 0.3)
            pmf = censored_pmf(Weibull(shape, scale); D = 15)
            y .~ Normal.(pmf, 0.01)
        end), (;), (; y = y_wb), [[log(1.5), log(5.0)], [log(50.0), log(100.0)]],
         u -> censored_pmf(Weibull(exp(u[1]), exp(u[2])); D = 15)),
        ("Gamma shifted + delay_max + 1", (@rkppl begin
            shape ~ LogNormal(0.8, 0.2)
            scale ~ LogNormal(2.1, 0.2)
            d = Gamma(shape, scale)
            pmf = censored_pmf(d; D = delay_max + 1, drop_zero = true,
                primary_window = 2.0, shift = -6)
            y .~ Normal.(pmf, 0.01)
        end), (; delay_max = 19), (; y = y_sh), [[log(2.262), log(1 / 0.126)]],
         u -> censored_pmf(Gamma(exp(u[1]), exp(u[2])); D = 20, drop_zero = true,
             primary_window = 2.0, shift = -6)),
    )
    for (label, model, inputs, observed, us, ref_pmf) in rkppl_cases
        @testset "$label" begin
            bound = model(; inputs...) | observed
            built = build_kernel(bound)
            src = jax_source(built, bound; values = (:pmf,))
            @test src isa JAXSource
            brm_jax_require_python() || continue
            raw = (; inputs..., observed...)
            names = first.(only(f for f in src.functions if f.name == "prepare_data").inputs)
            dataset = NamedTuple{Tuple(Symbol.(names))}(Tuple(getproperty(raw, Symbol(n)) for n in names))
            run = brm_jax_run(src, [dataset], [us])
            @test run.x64_after_import
            sampler = prepare_sampler(built, bound, first(us);
                backend = AutoEnzyme(; mode = Enzyme.Reverse))
            q_sampler = prepare_query(built, bound, :sampler)
            q_prior = prepare_query(built, bound, :prior)
            q_lik = prepare_query(built, bound, :likelihood)
            q_jac = prepare_query(built, bound, :log_jacobian)
            q_pmf = prepare_query(built, bound, (:pmf,))
            for (j, u) in enumerate(us)
                p = run.datasets[1]["points"][j]
                g = similar(u)
                lp, _ = sampler_value_and_gradient!(sampler, g, u)
                @test lp ≈ q_sampler(u) rtol = 1e-12
                for (fname, q) in (("log_density", q_sampler), ("log_prior", q_prior),
                                   ("log_likelihood", q_lik), ("log_jacobian", q_jac))
                    expected = q(u)
                    @test p[fname]["eager"] ≈ expected rtol = 1e-12 atol = 1e-12
                    @test p[fname]["jit"] ≈ expected rtol = 1e-12 atol = 1e-12
                    @test p[fname]["jit_args"]["ok"]
                    if p[fname]["jit_args"]["ok"]
                        @test p[fname]["jit_args"]["value"] ≈ expected rtol = 1e-12 atol = 1e-12
                    end
                end
                @test vec(collect(p["grad"])) ≈ g rtol = 1e-10 atol = 1e-10
                @test p["grad_args"]["ok"]
                if p["grad_args"]["ok"]
                    @test vec(collect(p["grad_args"]["value"])) ≈ g rtol = 1e-10 atol = 1e-10
                end
                native_pmf = q_pmf(u)
                dist_pmf = ref_pmf(u)
                @test native_pmf ≈ dist_pmf rtol = 1e-12
                cjit = flat_constrain(p["constrain_jit"])
                @test vec(collect(cjit["pmf"])) ≈ native_pmf rtol = 1e-12 atol = 1e-12
                @test vec(collect(cjit["pmf"])) ≈ dist_pmf rtol = 1e-12 atol = 1e-12
            end
        end
    end
end

# Line-list delays (`double_interval_censored`) whose parameters vary by zone,
# as epidist's `bf(mu ~ 1 + (1 | zone), sigma ~ 1 + (1 | zone))`: the
# observation law's source (`_brm_censored_delay_logpdf` and the family's
# closed forms) is what BRM hands to `jax_source`. Rows reach far into each
# law's tails (delays to 30 days against means of a few days), where the
# incomplete gamma's shape derivative is hardest.
@testset "double_interval_censored delays by zone" begin
    rng = Xoshiro(41)
    n = 24
    zone = repeat(["A", "B", "C"], n ÷ 3)
    delay = Float64.(rand(rng, 0:30, n))
    pwindow = rand(rng, (1.0, 2.0), n)
    swindow = rand(rng, (1.0, 2.0), n)
    obs_time = [rand(rng) < 0.3 ? Inf : d + s + rand(rng, 0:6) for (d, s) in zip(delay, swindow)]
    df = (; zone, delay, pwindow, swindow, obs_time, w = rand(rng, 1:3, n))
    check_model(RKBRMI(@brm df begin
        mu ~ 1 + (1 | zone)
        log(sigma) ~ 1 + (1 | zone)
        delay ~ weighted(double_interval_censored(LogNormal(mu, sigma);
            primary_event = Uniform(0, pwindow), upper = obs_time, interval = swindow), fweights(w))
    end); values = (:mu, :sigma))
    check_model(RKBRMI(@brm df begin
        log(shape) ~ 1 + (1 | zone)
        log(scale) ~ 1
        delay ~ weighted(double_interval_censored(Gamma(shape, scale);
            primary_event = Uniform(0, pwindow), upper = obs_time, interval = swindow), fweights(w))
    end); values = (:shape,))
    check_model(RKBRMI(@brm df begin
        log(shape) ~ 1
        log(scale) ~ 1 + (1 | zone)
        delay ~ weighted(double_interval_censored(Weibull(shape, scale);
            primary_event = Uniform(0, pwindow), upper = obs_time, interval = swindow), fweights(w))
    end); values = (:scale,))
    # An exact secondary time (no interval) and a primary event that starts
    # before zero (the shifted window), on the density branch of the law.
    exact = (; zone, delay = delay .+ 0.37, p_lo = -pwindow ./ 2, p_hi = pwindow ./ 2)
    check_model(RKBRMI(@brm exact begin
        mu ~ 1 + (1 | zone)
        log(sigma) ~ 1
        delay ~ primary_censored(LogNormal(mu, sigma), Uniform(p_lo, p_hi))
    end))
end

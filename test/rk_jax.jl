# test/rk_jax.jl — RKBRMI backends as Python/JAX modules,
# `jax_source(rk.model, rk_bound_plan(rk))` (brm-use
# references/reactivekernels.md, "A Python/JAX module"; snag
# `rkbrmi-to-rk-jax-a465a405`).
#
# Every run checks that representative backends, fits and replays, emit a
# module whose `prepare_data` holds BRM's preprocessing (level codes, fitted
# `zscale`/`center` anchors, cell flattens) as translated host code. With
# `RK_JAX_PYTHON` naming a Python that has `jax`, each module's `log_density`
# and `jax.grad` are also compared with the native density and its central
# differences, through the driver in ReactiveKernelsJAX
# (`test/jax_python.jl`); without it those checks are skipped.
#
# Run: RK_JAX_PYTHON=<python with jax> julia --project=test test/rk_jax.jl
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test
using BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsJAX
import CategoricalArrays

include(joinpath(pkgdir(ReactiveKernelsJAX), "test", "jax_python.jl"))

module JaxModels
using BayesianRegressionModels, Distributions
grouped(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + zscale(x) + center(w) + (1 | g)
    y .~ Normal.(mu, sigma)
end
counts(d) = @brm d begin
    log(lambda) ~ 1 + x + (1 | g)
    c .~ Poisson.(lambda)
end
toy(d) = @brm d begin
    mu ~ 1 + (1 | g)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
member(d) = @brm d begin
    mu ~ 1 + (1 | mm(g, g2))
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
# Grouped reads through `groups(group => cells)`: dose rows and long-format
# observation rows joined to their subject by label (`test/rk_design_binder.jl`'s
# `flat_pk`), and dose rows read in `order=dose_rank`.
flat_pk(d) = @brm d begin
    sigma ~ Exponential(1)
    log_CL ~ 1 + weight + (1 | p | subject)
    log_V ~ 1 + (1 | p | subject)
    log_F ~ 0 + log_dose
    effect(log_CL, Intercept) ~ Normal(0, 1)
    effect(log_V, Intercept) ~ Normal(0, 1)
    effect(log_F, :) ~ Normal(0, 0.5)
    sd(:, p) ~ Exponential(1)
    doses = groups(dose_subject => subject)
    obs = groups(obs_subject => subject)
    @plate for i in eachindex(log_CL)
        dose = sum(exp.(log_F[doses[i]]))
        loc[i] = dose / exp(log_V[i]) .* exp.(-exp(log_CL[i]) .* obs_time[obs[i]])
        y[obs[i]] .~ Normal.(loc[i], sigma)
    end
end
# Two columns read through each join: the second column of a join reads the
# first one's partition (`brm_ragged_rows_shared`).
flat_pk_two(d) = @brm d begin
    sigma ~ Exponential(1)
    log_CL ~ 1 + weight + (1 | p | subject)
    log_V ~ 1 + (1 | p | subject)
    log_F ~ 0 + log_dose
    effect(log_CL, Intercept) ~ Normal(0, 1)
    effect(log_V, Intercept) ~ Normal(0, 1)
    effect(log_F, :) ~ Normal(0, 0.5)
    sd(:, p) ~ Exponential(1)
    doses = groups(dose_subject => subject)
    obs = groups(obs_subject => subject)
    @plate for i in eachindex(log_CL)
        dose = sum(dose_amount[doses[i]] .* exp.(log_F[doses[i]]))
        loc[i] = dose / exp(log_V[i]) .* exp.(-exp(log_CL[i]) .* obs_time[obs[i]]) .*
            obs_scale[obs[i]]
        y[obs[i]] .~ Normal.(loc[i], sigma)
    end
end
flat_pk_ordered(d) = @brm d begin
    sigma ~ Exponential(1)
    log_CL ~ 1 + (1 | subject)
    log_F ~ 0 + log_dose
    effect(log_CL, Intercept) ~ Normal(0, 1)
    effect(log_F, :) ~ Normal(0, 0.5)
    doses = groups(dose_subject => subject; order=dose_rank)
    obs = groups(obs_subject => subject)
    @plate for i in eachindex(log_CL)
        first_dose = exp(first(log_F[doses[i]]))
        loc[i] = first_dose .* exp.(-exp(log_CL[i]) .* obs_time[obs[i]])
        y[obs[i]] .~ Normal.(loc[i], sigma)
    end
end
# The same reads in a model without a grouping term.
joined(d) = @brm d begin
    sigma ~ Exponential(1)
    slope ~ Normal(0, 1)
    rows = groups(g => cells)
    @plate for i in eachindex(cells)
        y[rows[i]] .~ Normal.(slope .* x[rows[i]], sigma)
    end
end
joined_ordered(d) = @brm d begin
    sigma ~ Exponential(1)
    slope ~ Normal(0, 1)
    rows = groups(g => cells; order=rank)
    @plate for i in eachindex(cells)
        y[rows[i]] .~ Normal.(slope .* cumsum(x[rows[i]]), sigma)
    end
end
# A per-subject `zscale` read in a `@plate`: its anchor is computed in the
# program, not bound, so it reaches the module's `prepare_data`.
pk(d) = @brm d begin
    sigma ~ Exponential(1)
    log_CL ~ 1 + zscale(weight) + (1 | p | subject)
    effect(log_CL, Intercept) ~ Normal(0, 1)
    sd(:, p) ~ Exponential(1)
    @plate for i in eachindex(log_CL)
        conc[i] = dose[i] .* exp.(-exp(log_CL[i]) .* t[i])
        y[i] .~ Normal.(conc[i], sigma)
    end
end
end
const JM = JaxModels

const TRAIN = (; x=collect(range(0.3, 4.1; length=9)), w=cos.(1:9),
    g=["a", "b", "c"][mod1.(1:9, 3)], y=sin.(1:9), c=[0, 2, 1, 3, 0, 1, 4, 2, 1])
const PK = (; subject=["s1", "s2", "s3", "s4", "s5"],
    weight=[60.0, 72.0, 81.0, 55.0, 90.0], dose=[100.0, 120.0, 80.0, 100.0, 150.0],
    t=[[0.5, 1.0, 2.0], [0.25, 1.5], [0.5, 1.0, 2.0, 4.0], [1.0], [0.5, 2.0]],
    y=[[1.0, 0.8, 0.5], [1.2, 0.7], [0.9, 0.7, 0.4, 0.2], [0.6], [1.3, 0.5]])

# Subjects with uneven dose and observation rows, listed out of subject order;
# `s4` has no dose row.
const FLAT_PK = (; subject=["s1", "s2", "s3", "s4"], weight=[61.0, 75.0, 68.0, 82.0],
    dose_subject=["s2", "s1", "s2", "s3", "s1", "s2"],
    log_dose=log.([1.4, 1.1, 1.7, 1.2, 1.9, 1.3]), dose_rank=[3, 2, 1, 1, 1, 2],
    obs_subject=["s1", "s3", "s2", "s1", "s4", "s2", "s3", "s4", "s1"],
    obs_time=[0.5, 0.5, 0.5, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0],
    y=[0.9, 0.6, 1.4, 0.7, 0.2, 0.8, 0.3, 0.1, 0.4])
const FLAT_PK_TWO = merge(FLAT_PK, (; dose_amount=[100.0, 80.0, 120.0, 90.0, 60.0, 110.0],
    obs_scale=[1.0, 0.8, 1.2, 0.9, 1.1, 1.0, 0.7, 1.3, 0.95]))
# The ordered join reads each subject's first dose in `dose_rank` order, so
# every subject has one here.
const FLAT_PK_ORDERED = merge(FLAT_PK, (; dose_subject=[FLAT_PK.dose_subject; "s4"],
    log_dose=[FLAT_PK.log_dose; log(1.6)], dose_rank=[FLAT_PK.dose_rank; 1]))

point(rk) = collect(range(-0.6, 0.8; length=rk.model.layout.total))
jax_function(src, name) = only(f for f in src.functions if f.name == name)

# The module's `prepare_data` takes the bound columns it lists, by name.
function raw_inputs(rk, src)
    bound = rk_bound_data(rk, src)
    Tuple(bound[Symbol(first(input))] for input in jax_function(src, "prepare_data").inputs)
end

function check_module(rk; anchors)
    src = jax_source(rk.model, rk_bound_plan(rk))
    @test src isa JAXSource
    @test issubset(("prepare_data", "log_density", "log_prior", "log_likelihood",
        "log_jacobian", "constrain"), [f.name for f in src.functions])
    # Module inputs have exactly the names prepare_data lists. The native
    # binding can also hold intermediate values and omitted fit-role columns.
    inputs = Set(Symbol(first(input)) for input in jax_function(src, "prepare_data").inputs)
    @test inputs == Set(keys(rk_bound_data(rk, src)))
    # A fitted anchor computed in the program is translated host code, its
    # guards included.
    @test occursin("requires at least one training value", src.text) == anchors
    if rk_jax_available()
        u = point(rk)
        density = prepare_query(rk.model, rk_bound_plan(rk), :sampler)
        r = rk_jax_evaluate(src, "log_density", (u, raw_inputs(rk, src)...);
            grad=true, prepare=true)
        @test r.value ≈ Base.invokelatest(density, u) rtol=1e-12
        @test r.grad ≈ rk_fd_gradient(v -> Base.invokelatest(density, v), u) rtol=1e-6 atol=1e-6
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
    src
end

@testset "explicit cell vector width in JAX" begin
    data = (; y=[0.3, -0.2], K=3, mu=[[0.4], [-0.7]])
    model = @brm data begin
        @plate for i in eachindex(y)
            z[1:K] .~ Normal.(mu[i], 1)
            y[i] ~ Normal(sum(z), 1)
        end
    end
    rk = RKBRMI(model)
    @test rk.model.layout.total == 6
    check_module(rk; anchors=false)
end

@testset "bound anchors and level codes: the fit and a replay" begin
    rk = RKBRMI(JM.grouped(TRAIN))
    # Fit-role rows reach prepare_data, which computes zscale/center anchors
    # and their training-data guards. A data-free replay below supplies the
    # fitted values instead.
    check_module(rk; anchors=true)
    check_module(reprocess(rk, (; x=[1.0, 2.0, 3.0, 4.0], w=[0.1, -0.2, 0.3, 0.0],
        g=["a", "c", "c", "b"], y=[0.2, -0.1, 0.4, 0.0])); anchors=true)
    check_module(RKBRMI(JM.counts(TRAIN)); anchors=false)
end

# A grouping's level coding, its fitted levels (`g_fit_levels =
# brm_fit_levels(g_fit)`) and each row's position among them (`g_level`), is
# `prepare_data` host code translated from the source Julia runs, so a module
# fed the raw labels alone runs without Julia (snag `rkbrmi-grouping-589e4a34`).
# So are a multi-membership block's positions among its members' joint labels.
# A categorical column's declared level order is not in the labels a module
# reads: its levels and positions stay inputs.
prepare_inputs(src) = Set(Symbol(first(i)) for i in jax_function(src, "prepare_data").inputs)
untranslated(src) = something(match(r"^UNTRANSLATED = (.*)$"m, src.text), (; captures=[""])).captures[1]
@testset "a grouping's level coding is prepare_data host code" begin
    y = [0.1, -0.2, 0.3, 0.5, -0.1, 0.2]
    for g in ([1, 1, 2, 3, 3, 3], ["a", "a", "b", "c", "c", "c"], [30, 10, 20, 10, 30, 5])
        src = check_module(RKBRMI(JM.toy((; g, y))); anchors=false)
        @test prepare_inputs(src) == Set([:g, :g_fit, :y])
        @test untranslated(src) == "{}"
    end
    src = check_module(RKBRMI(JM.member((; g=["b", "a", "c", "a", "b", "b"],
        g2=["d", "a", "a", "c", "b", "d"], y))); anchors=false)
    @test prepare_inputs(src) == Set([:g, :g2, :y])
    @test untranslated(src) == "{}"
    # So are absent members, `missing` labels weighted 0 (decision 0wliplh).
    src = check_module(RKBRMI(JM.member((;
        g=Union{Missing,String}["b", "a", missing, "a", "b", "b"],
        g2=Union{Missing,String}["d", missing, "a", "c", "b", "d"], y))); anchors=false)
    @test prepare_inputs(src) == Set([:g, :g2, :y])
    @test untranslated(src) == "{}"
    g = CategoricalArrays.categorical(["b", "a", "c", "a", "b", "b"];
        levels=["c", "b", "a", "z"])
    rk = RKBRMI(JM.toy((; g, y)))
    src = check_module(rk; anchors=false)
    @test issubset((:g_fit_levels, :g_level), prepare_inputs(src))
    @test CategoricalArrays.levels(rk_bound_data(rk, src).g_fit_levels) == ["c", "b", "a", "z"]
    @test rk_bound_data(rk, src).g_level == [2, 3, 1, 3, 2, 2]
    # A replay's labels outside the fitted levels: Julia and the module refuse
    # them with one message.
    rk = RKBRMI(JM.toy((; g=["a", "a", "b"], y=y[1:3])))
    @test_throws "is not one of the 2 fitted levels" BayesianRegressionModels.brm_level_indices(
        ["a", "q"], ["a", "b"])
    if rk_jax_available()
        src = jax_source(rk.model, rk_bound_plan(rk))
        bad = merge(rk_bound_data(rk, src), (; g=["a", "q", "b"]))
        @test_throws "is not one of the 2 fitted levels" rk_jax_evaluate(src, "log_density",
            (point(rk), Tuple(bad[Symbol(first(i))]
                for i in jax_function(src, "prepare_data").inputs)...); prepare=true)
    end
end

# The element type decides whether a column is categorical, because an export
# knows no more of a column than `AbstractVector{String}` (snag
# `export-rkbrmi-gr-2754cebe`). A `CategoricalArray` keeps its unobserved levels;
# its values in another container give the observed ones, in the declared order.
@testset "a grouping's fitted levels by container and element type" begin
    fit_levels = BayesianRegressionModels.brm_fit_levels
    categorical, levels = CategoricalArrays.categorical, CategoricalArrays.levels
    isordered = CategoricalArrays.isordered
    for labels in (["b", "a", "b"], view(["b", "a", "b"], 1:3),
            Union{Missing,String}["b", missing, "a"])
        @test fit_levels(labels) isa Vector{String}
        @test fit_levels(labels) == ["a", "b"]
    end
    @test fit_levels(3:-1:1) isa Vector{Int}
    for ordered in (false, true), labels in (["b", "a"], Union{Missing,String}["b", missing])
        g = fit_levels(categorical(labels; levels=["z", "b", "a"], ordered))
        @test g isa CategoricalArrays.CategoricalVector
        @test levels(g) == g == ["z", "b", "a"]
        @test isordered(g) == ordered
    end
    g = categorical(["b", "a", "b"]; levels=["z", "b", "a"])
    for labels in (view(g, 1:3), collect(CategoricalArrays.CategoricalValue, g))
        @test fit_levels(labels) == ["b", "a"]
    end
    @test isempty(fit_levels([missing, missing]))
end

const PK_DESIGN = (; subject=["s2", "s4"], weight=[72.0, 55.0], dose=[120.0, 100.0],
    t=[[0.25, 1.5, 3.0], [1.0, 2.0]], y=[[1.1, 0.6, 0.3], [0.5, 0.4]])

@testset "an anchor computed in the program is prepare_data host code" begin
    rk = RKBRMI(JM.pk(PK))
    src = check_module(rk; anchors=true)
    @test occursin("requires nonzero sample variance", src.text)
    check_module(reprocess(rk, PK_DESIGN); anchors=true)
end

# A `@plate` cell's collected value (`conc`, one vector per subject, read
# from the sampled `log_CL`) in `values`, which `constrain` returns flat.
# RK 0.1.231 preserves the lengths from `t[i]` even when the emitted plate
# iterates another vector. Reuse one module across a fitted model and a replay
# with different subject/visit counts (snag jax-source-value-c55e9b6f).
@testset "a plate cell's collected value in `values`" begin
    rk = RKBRMI(JM.pk(PK))
    src = jax_source(rk.model, rk_bound_plan(rk); values=(:conc,))
    @test src isa JAXSource
    if rk_jax_available()
        for (binding, data) in ((rk, PK), (reprocess(rk, PK_DESIGN), PK_DESIGN))
            plan = rk_bound_plan(binding)
            conc = prepare_query(binding.model, plan, (:conc,))
            log_cl = prepare_query(binding.model, plan, (:log_CL,))
            density = prepare_query(binding.model, plan, :sampler)
            for shift in (0.0, 0.2, -0.3)
                u = point(binding) .+ shift
                cl = Base.invokelatest(log_cl, u)
                expected = [data.dose[i] * exp(-exp(cl[i]) * t)
                    for i in eachindex(data.dose) for t in data.t[i]]
                native = Base.invokelatest(conc, u)
                @test native ≈ expected rtol=1e-12
                r = rk_jax_evaluate(src, "constrain", (u, raw_inputs(binding, src)...);
                    prepare=:arguments)
                @test r.value["conc"] ≈ native rtol=1e-12
                @test length(r.value["conc"]) == sum(length, data.t)
                r = rk_jax_evaluate(src, "log_density", (u, raw_inputs(binding, src)...);
                    grad=true, prepare=:arguments)
                @test r.value ≈ Base.invokelatest(density, u) rtol=1e-12
                @test r.grad ≈ rk_fd_gradient(v -> Base.invokelatest(density, v), u) rtol=1e-6 atol=1e-6
            end
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

# `RKBRMI(build(design), brm_fitted_state(rk))` binds the fitted values, not
# the training rows: they are `prepare_data` inputs, which
# `rk_bound_data(rk, src)` holds under the names `src.functions` lists.
@testset "a data-free replay passes its fitted values to prepare_data" begin
    rk = RKBRMI(JM.grouped(TRAIN))
    design = (; x=[1.0, 2.0, 3.0, 4.0], w=[0.1, -0.2, 0.3, 0.0],
        g=["a", "c", "c", "b"], y=[0.2, -0.1, 0.4, 0.0])
    check_module(RKBRMI(JM.grouped(design), brm_fitted_state(rk)); anchors=false)
    pk = RKBRMI(JM.pk(PK))
    check_module(RKBRMI(JM.pk(PK_DESIGN), brm_fitted_state(pk)); anchors=false)
end

# A grouped read's row partition (`brm_ragged_rows`, `brm_ragged_rows_ordered`;
# `src/ragged_rows.jl`) is `prepare_data` host code, translated from the same
# source Julia runs (snag `jax-source-brm-r-f6503407`). It needs ReactiveKernels
# 0.1.138: host writes into a list of arrays the source built and only the
# taken arm of a decided type test (RK 0.1.136), and reductions over a gather
# through a ragged index masked (RK 0.1.138), which the cells'
# `sum(exp.(log_F[doses[i]]))` and observations make. The ordered join's merge
# sort runs in `prepare_data` too.
@testset "a grouped read's row partition is prepare_data host code" begin
    for (model, data) in ((JM.flat_pk, FLAT_PK), (JM.flat_pk_ordered, FLAT_PK_ORDERED),
            (JM.flat_pk_two, FLAT_PK_TWO))
        rk = RKBRMI(model(data))
        src = check_module(rk; anchors=false)
        @test occursin("def prepare_data", src.text)
        @test occursin("_brm_partition_rows", src.text)
        model === JM.flat_pk_two && @test occursin("brm_ragged_rows_shared",
            sprint(Base.show_unquoted, BayesianRegressionModels._rk_emit_ast(rk.plan).main))
    end
end

# The module takes the raw label columns and no rows, whatever plain vectors hold
# the labels (snag `export-a-grouped-be2d057a`). With ReactiveKernelsJAX 0.1.79, a
# method of a partition helper for one container of labels breaks this
# (`test/ragged_partition.jl`). A categorical column's rows stay an input.
@testset "a grouped read's module needs only the raw columns" begin
    x, y = [0.4, -0.3, 1.1, 0.8, -0.6, 0.2], [0.1, -0.2, 0.3, 0.5, -0.1, 0.2]
    rank = [3, 1, 2, 1, 2, 1]
    for (g, cells) in (([2, 1, 2, 3, 1, 2], [1, 2, 3]), ([20, 10^9, 20, 7, 7, 20], [10^9, 7, 20]),
            (["b", "a", "b", "c", "a", "b"], ["c", "a", "b"]))
        src = check_module(RKBRMI(JM.joined((; g, cells, x, y))); anchors=false)
        @test prepare_inputs(src) == Set([:g, :cells, :x, :y])
        @test untranslated(src) == "{}"
        src = check_module(RKBRMI(JM.joined_ordered((; g, cells, x, y, rank))); anchors=false)
        @test prepare_inputs(src) == Set([:g, :cells, :x, :y, :rank])
        @test untranslated(src) == "{}"
    end
    g = CategoricalArrays.categorical(["b", "a", "b", "c", "a", "b"]; levels=["z", "c", "b", "a"])
    rk = RKBRMI(JM.joined((; g, cells=["c", "a", "b"], x, y)))
    src = check_module(rk; anchors=false)
    @test occursin("rows", untranslated(src))
end

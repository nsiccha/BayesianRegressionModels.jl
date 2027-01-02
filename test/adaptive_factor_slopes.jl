# A shared column's ordinal may name another level on RK. Test the actual
# projections and checkpoint boundaries independently of the column readers.
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, LinearAlgebra, Random, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, WarmupHMC
using DifferentiationInterface: AutoEnzyme
using Serialization: deserialize
import Enzyme, LogDensityProblems, StanBlocks

include("testset_filter.jl")

const WH = WarmupHMC
const BS = StanBlocks.BridgeStan
const rng = Xoshiro(1)
const n = 60
const data = (; y=randn(rng, n), h=mod1.(1:n, 3) .+ 1,
              f=string.("f", mod1.(1:n, 3)), a=string.("a", rand(rng, 1:4, n)),
              x=randn(rng, n))
const numeric_levels = @brm begin
    mu ~ 1 + factor(h) + (1 + factor(h) | a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
const releveled = @brm begin
    mu ~ 1 + factor(h; ref=3) + (1 + factor(h; ref=3) | a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
const strings = @brm begin
    mu ~ 1 + f + (1 + f | a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end

# The same column, supplied or computed from data. Earlier versions left a computed
# column out of the locations, so the two name different rules.
doubled(u) = 2 .* u
const supplied_column = @brm begin
    mu ~ 1 + x + factor(h) + (1 + factor(h) | a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
const computed_column = @brm begin
    x = doubled(u)
    mu ~ 1 + x + factor(h) + (1 + factor(h) | a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end

# Saved controls name their location rule: as WarmupHMC's `definition` on an
# indexed map, beside the values on BRM's learned order.
rule_of(saved) = hasproperty(saved, :definition) ? saved.definition : saved.factor_slopes
values_of(saved) = hasproperty(saved, :definition) ? saved.controls : saved.values
described(rule) = isnothing(rule) ? "no definition" : "the definition $(repr(rule))"
other_definition(saved, own) =
    "have $(described(saved)), the supplied map's have $(described(own))"

# The map and checkpoint reader need only the dimension of the target.
struct Coordinates
    n::Int
end
LogDensityProblems.dimension(p::Coordinates) = p.n
layout(rk) = String.(ReactiveKernelsPPL.coordinate_names(rk.model.layout))
function location(c, x)
    l = c.location
    total = iszero(l.coefficient) ? 0.0 : x[l.coefficient]
    for t in l.terms
        @test iszero(t.log_scale)
        total += t.weight * x[t.coordinate]
    end
    total
end

function check_fit(cells, group, Z, X, coords, d)
    # Independent least squares on the identifiable columns, in formula order.
    for a in unique(group)
        I = findall(==(a), group)
        local_cells = filter(c -> c.level == a, cells)
        @test length(local_cells) == size(Z, 2)
        kept = Int[]
        for k in axes(Z, 2)
            rank(Z[I, [kept; k]]) > length(kept) && push!(kept, k)
        end
        expected = zeros(size(Z, 2), length(coords))
        expected[kept, :] = Z[I, kept] \ X[I, :]
        for (j, coord) in enumerate(coords)
            x = zeros(d)
            x[coord] = 1.0
            @test [location(c, x) for c in local_cells] ≈ expected[:, j] atol=1e-12
        end
    end
end

function check_checkpoint(model, target, names; changed=true, order=:declared)
    cells = adaptive_centering_cells(model, names).cells
    controls = collect(range(0.1, 0.9; length=length(cells)))
    wrap(c) = adaptive_centering_problem(model, target, nothing;
        unc_names=names, centeredness=c, ranef_order=order, block_means=false)
    a, b = wrap(controls), wrap(0.0)
    rows = adaptive_centering_controls(a, model; unc_names=names)
    frame = adaptive_centering_frame(model, names; centeredness=controls, block_means=false)
    @test [(c.effect, c.location, c.c) for c in frame.cells] ==
          [(c.effect, c.location, controls[c.cell]) for c in cells]
    @test [(r.index, r.margin, r.c) for r in rows] ==
          [(c.effect, c.margin, controls[c.cell]) for c in cells]
    ir = WH.reparametrizer(a)
    dest = WH.reparametrizer(b)
    saved, start = WH.reparam_controls(ir), WH.reparam_controls(dest)
    q = 0.25 .* randn(Xoshiro(4), length(names))
    jac, point = ir(q)
    invjac, back = WH.InverseFunctions.inverse(ir)(point)
    @test q ≈ back
    @test jac ≈ -invjac atol=1e-12
    payload(s) = (; dimension=length(names), reparam_sources=s)
    # An old control vector cannot establish which locations its saved
    # position used (checkpoint design decision 16vo11t).
    indexed = ir isa WH.IndexedReparametrization
    @test indexed == (order == :declared)
    # How indexed maps saved a rule before WarmupHMC compared definitions.
    tagged(values) = (; factor_slopes=:brm_factor_slopes_v1, values)
    if changed
        @test rule_of(saved) == :brm_factor_slopes_v1
        @test hasproperty(saved, :definition) == indexed
        values = values_of(saved)
        refusal = indexed ? other_definition(nothing, :brm_factor_slopes_v1) : "factor-slope"
        for old in (indexed ? (values, tagged(values)) : (values,))
            @test_throws refusal WH.restore_reparam_controls!(dest, old)
            @test_throws refusal WH.back_transform(payload(old), b, q)
        end
        if indexed
            malformed = merge(saved, (; controls=reverse(values)))
            @test_throws "checkpoint pair" WH.restore_reparam_controls!(dest, malformed)
        end
    else
        @test saved isa AbstractVector
        refusal = indexed ? "expected indexed pair and chain controls" : "factor-slope"
        @test_throws refusal WH.restore_reparam_controls!(dest, tagged(saved))
    end
    @test WH.reparam_controls(dest) == start
    @test WH.back_transform(payload(saved), b, q) ≈ point
    @test WH.reparam_controls(dest) == start
    WH.restore_reparam_controls!(dest, saved)
    @test WH.reparam_controls(dest) == saved
    @test last(dest(q)) ≈ point
end

function check_fitted_levels()
    @test all(length(unique(data.h[data.a .== a])) == 3 for a in unique(data.a))
    for (builder, levels, label, prefix) in (
            (numeric_levels, (3, 4), :h_dummy_, "mu_h"),
            (strings, (3, 4), :f_dummy_f, "mu_f"),
            (releveled, (2, 4), :h__ref_3_dummy_, "mu_h"))
        rk = RKBRMI(builder(data))
        names = layout(rk)
        cells = adaptive_centering_cells(rk).cells
        Z = hcat(ones(n), data.h .== levels[1], data.h .== levels[2])
        coords = [only(findall(==(key), names)) for key in ("mu_Intercept", "$prefix.1", "$prefix.2")]
        check_fit(cells, data.a, Z, Z, coords, length(names))
        labels = builder === strings ? (2, 3) : levels
        @test [c.margin.coefficient for c in cells[2:3]] == collect(Symbol.(label, labels))
        for c in cells
            c.term == 1 && continue
            @test only(c.location.terms).coordinate == coords[c.term]
        end
    end
    rk = RKBRMI(numeric_levels(data))
    names = layout(rk)
    for order in (:declared, :learned)
        check_checkpoint(rk, Coordinates(length(names)), names; order)
    end
    # Bounded scales use the joint wrapper.
    bounded = RKBRMI(@brm data begin
        mu ~ 1 + factor(h) + (1 + factor(h) | a)
        sd(:, a) ~ Uniform(0.1, 3.0)
        sigma ~ Exponential(1.0)
        y .~ Normal.(mu, sigma)
    end)
    names = layout(bounded)
    check_checkpoint(bounded, Coordinates(length(names)), names)
end

function without_four_in_a1()
    h = copy(data.h)
    h[(data.a .== "a1") .& (h .== 4)] .= 2
    merge(data, (; h))
end

# The chart reads a factor slope as its column's fitted level and computes the
# same locations as the native cells.
function check_chart(rk, columns)
    cells = adaptive_centering_cells(rk; population=false).cells
    chart = rk_centering_cells(rk)
    @test isempty(chart.skipped)
    @test chart.coverage.in_cells == length(cells)
    key = only(keys(chart.design))
    @test chart.design[key].columns == columns
    x = randn(Xoshiro(5), length(layout(rk)))
    query = ReactiveKernelsPPL.prepare_query(chart.model, chart.plan,
        (chart.cells[key].location,); exemplars=(x,))
    locations = vec(Base.invokelatest(query, x))
    @test locations ≈ [location(cells[i], x) for i in chart.design[key].rows]
    locations
end

function check_rk_chart()
    slope(column, level) = (; column, level)
    df = merge(data, (; g=mod1.(cld.(1:n, 3), 3) .+ 1))
    locations = check_chart(RKBRMI(numeric_levels(data)), (nothing, slope(:h, 3), slope(:h, 4)))
    check_chart(RKBRMI(strings(data)), (nothing, slope(:f, "f2"), slope(:f, "f3")))
    check_chart(RKBRMI(releveled(data)), (nothing, slope(:h, 2), slope(:h, 4)))
    for builder in (numeric_levels, releveled)
        # Group a1 has no 4: its locations need the joint fit on its own rows.
        levels = builder === releveled ? (2, 4) : (3, 4)
        check_chart(RKBRMI(builder(without_four_in_a1())), (nothing, slope.(:h, levels)...))
    end
    # Two factors with the same levels beside a numeric slope, and scales
    # derived from an R2D2 budget.
    check_chart(RKBRMI(@brm df begin
        mu ~ 1 + factor(h) + x + (1 + factor(h) + x + factor(g) | a)
        sigma ~ Exponential(1.0)
        sd(:, a) ~ r2d2(reference_scale=sigma)
        y .~ Normal.(mu, sigma)
    end), (nothing, slope(:h, 3), slope(:h, 4), :x, slope(:g, 3), slope(:g, 4)))

    # The same design with explicit indicator columns.
    df = merge(data, (; three=Float64.(data.h .== 3), four=Float64.(data.h .== 4)))
    indicators = RKBRMI(@brm df begin
        mu ~ 1 + factor(h) + (1 + three + four | a)
        sigma ~ Exponential(1.0)
        y .~ Normal.(mu, sigma)
    end)
    @test check_chart(indicators, (nothing, :three, :four)) ≈ locations

    # The chart computes the indicators from the rows it is bound to.
    rk = RKBRMI(numeric_levels(data))
    new = (; a=repeat(sort(unique(data.a)); inner=3), h=repeat([4, 2, 3], 4), y=zeros(12))
    for (model, h) in ((rk, data.h), (reprocess(rk, new), new.h))
        chart = rk_centering_cells(model)
        x = zeros(length(layout(rk)))
        query = ReactiveKernelsPPL.prepare_query(chart.model, chart.plan,
            (:centering_design_b_a_z,); exemplars=(x,))
        @test Base.invokelatest(query, x) == hcat(ones(length(h)), h .== 3, h .== 4)
    end
end

function check_missing_levels()
    df = without_four_in_a1()
    h = df.h
    rk = RKBRMI(@brm df begin
        mu ~ 1 + factor(h) + (1 + factor(h; ref=3) | a)
        sigma ~ Exponential(1.0)
        y .~ Normal.(mu, sigma)
    end)
    names = layout(rk)
    coords = [only(findall(==(key), names)) for key in ("mu_Intercept", "mu_h.1", "mu_h.2")]
    check_fit(adaptive_centering_cells(rk).cells, df.a, hcat(ones(n), h .== 2, h .== 4),
              hcat(ones(n), h .== 3, h .== 4), coords, length(names))
    rk = RKBRMI(@brm df begin
        mu ~ 0 + factor(h) + (0 + factor(h) | a)
        sigma ~ Exponential(1.0)
        y .~ Normal.(mu, sigma)
    end)
    names = layout(rk)
    coords = [only(findall(==("mu_h.$i"), names)) for i in 1:3]
    X = hcat(h .== 2, h .== 3, h .== 4) .* 1.0
    check_fit(adaptive_centering_cells(rk).cells, df.a, X, X, coords, length(names))
end

function check_unchanged()
    for rk in (RKBRMI(@brm data begin
            mu ~ 1 + x + (1 + x | a)
            sigma ~ Exponential(1.0)
            y .~ Normal.(mu, sigma)
        end), RKBRMI(numeric_levels(merge(data, (; h=data.h .- 1)))),
        RKBRMI(@brm data begin
            # Different column labels, no population slope to project.
            mu ~ 1 + (1 + f | a)
            sigma ~ Exponential(1.0)
            y .~ Normal.(mu, sigma)
        end))
        names = layout(rk)
        for order in (:declared, :learned)
            check_checkpoint(rk, Coordinates(length(names)), names; changed=false, order)
        end
    end
end

function check_split_checkpoint(model, names, h, fourth; changed)
    target = Coordinates(length(names))
    plan = adaptive_centering_frame(model, names; block_means=true)
    split = only(plan.fixed.means)
    @test length(split.shifts) == 3
    # The coefficient for 4 enters once per group with observations at 4.
    # Check the per-level fit, then reflect it in head-first order. The
    # shifted slope's mean cell is centered on zero.
    plain = adaptive_centering_cells(model, names).cells
    ids = split.effects[3, :]
    levels = [only(c for c in plain if c.effect == i) for i in ids]
    cells = [only(c for c in plan.cells if c.effect == i) for i in ids]
    v = Float64[4 in h[data.a .== c.level] for c in levels]
    x = zeros(length(names))
    x[fourth] = 1.0
    @test [location(c, x) for c in levels] ≈ v atol=1e-12
    r = sqrt(length(v))
    expected = [0.0; v[2:end] .- (sum(v) / r - first(v)) / (r - 1)]
    @test [location(c, x) for c in cells] ≈ expected atol=1e-12

    for order in (:declared, :learned)
        wrap(c) = adaptive_centering_problem(model, target, nothing; unc_names=names,
            centeredness=c, ranef_order=order)
        src, dst = wrap(0.7), wrap(0.0)
        rows = adaptive_centering_controls(src, model; unc_names=names)
        @test [(r.index, r.level) for r in rows] == [(c.effect, c.level) for c in plan.cells]
        a, b = WH.reparametrizer(src), WH.reparametrizer(dst)
        saved, start = WH.reparam_controls(a), WH.reparam_controls(b)
        stage = order == :declared ? saved.indexed : only(saved.indexed.stages)
        q = randn(Xoshiro(2), length(names)) .* 0.2
        payload(s) = (; dimension=length(names), reparam_sources=s)
        # A checkpoint from before both changes stores a bare vector.
        # Even when the correction cancels in the split, turning the split
        # off cannot recover the old per-level coordinates.
        unsplit(c) = adaptive_centering_problem(model, target, nothing; unc_names=names,
            centeredness=c, ranef_order=order, block_means=false)
        legacy = values_of(WH.reparam_controls(WH.reparametrizer(unsplit(0.7))))
        advice = "original BRM version or start a fresh run"
        undefined = other_definition(nothing, :brm_factor_slopes_v1)
        own = order == :declared ? undefined : advice
        for (problem, restoring, transforming) in (
                (dst, advice, "not recorded for a ComposedReparametrization"),
                (unsplit(0.0), own, own))
            ir = WH.reparametrizer(problem)
            before = WH.reparam_controls(ir)
            @test_throws restoring WH.restore_reparam_controls!(ir, legacy)
            @test_throws transforming WH.back_transform(payload(legacy), problem, q)
            @test WH.reparam_controls(ir) == before
        end
        @test_throws "Only if the factor-slope locations are unchanged" begin
            WH.restore_reparam_controls!(b, legacy)
        end
        if changed
            @test rule_of(stage) == :brm_factor_slopes_v1
            indexed = order == :declared ? stage.controls :
                merge(saved.indexed, (; stages=(stage.values,)))
            old = merge(saved, (; indexed))
            refusal = order == :declared ? undefined : "factor-slope"
            @test_throws refusal WH.restore_reparam_controls!(b, old)
            @test_throws refusal WH.back_transform(payload(old), dst, q)
            @test WH.reparam_controls(b) == start
        else
            # The correction cancels identically in all contrasts.
            @test stage isa AbstractVector
        end
        @test WH.back_transform(payload(saved), dst, q) ≈ last(a(q))
        WH.restore_reparam_controls!(b, saved)
        @test last(a(q)) ≈ last(b(q))
    end
end

function check_stan()
    sb = SBBRMI(releveled(data); mod=@__MODULE__)
    target = Base.invokelatest(StanBlocks.stan_instantiate, sb.model)
    names = BS.param_unc_names(target.model)
    cells = adaptive_centering_cells(sb, names).cells
    Z = hcat(ones(n), data.h .== 2, data.h .== 4)
    check_fit(cells, data.a, Z, Z, [1, 2, 3], length(names))
    for order in (:declared, :learned)
        check_checkpoint(sb, target, names; order)
    end
    check_split_checkpoint(sb, names, data.h, 3; changed=false)
    # One group loses a level. The overall fitted levels and compiled
    # parameter layout are unchanged, so the same names apply.
    df = without_four_in_a1()
    sb_missing = SBBRMI(releveled(df); mod=@__MODULE__)
    check_split_checkpoint(sb_missing, names, df.h, 3; changed=true)
    a = adaptive_centering_problem(sb, target, nothing; centeredness=1.0, block_means=false)
    q = 0.3 .* randn(Xoshiro(25), length(names))
    _, point = WH.reparametrizer(a)(q)
    lp, gradient = BS.log_density_gradient(target.model, point)
    @test isfinite(lp) && all(isfinite, gradient)
    constrained = BS.param_constrain(target.model, point; include_tp=true)
    outputs = BS.param_names(target.model; include_tp=true)
    mu = constrained[findall(name -> startswith(name, "mu."), outputs)]
    @test length(mu) == n
    for g in unique(data.a)
        I = findall(==(g), data.a)
        @test q[[c.effect for c in cells if c.level == g]] ≈ Z[I, :] \ mu[I]
    end
end

function check_means()
    for (df, missing_level) in ((data, false), (without_four_in_a1(), true))
        rk = RKBRMI(numeric_levels(df))
        names = layout(rk)
        fourth = only(findall(==("mu_h.2"), names))
        check_split_checkpoint(rk, names, df.h, fourth; changed=missing_level)
    end
end

# Independently of either backend's slope names: margin `k` has the scale
# `sigma * sqrt(phi[k] * R2 / (1 - R2))` and multiplies column `k` of `Z`.
function check_r2d2_scales(rk, df, Z, X, coefficients)
    names = layout(rk)
    at(key) = only(findall(==(key), names))
    stem = chopsuffix(only(filter(endswith("_r2d2_1_R2"), names)), "_r2d2_1_R2")
    K, groups = size(Z, 2), sort(unique(df.a))
    block = only(adaptive_centering_blocks(rk))
    @test block isa R2D2AdaptiveCenteringBlock
    @test [only(s.simplex).entry for s in block.scales] == 1:K
    x = 0.7 .* randn(Xoshiro(3), length(names))
    read = (:mu, :sigma, Symbol.(stem, ("_tau", "_r2d2_1_phi", "_r2d2_1_R2", ".L"))...)
    query = ReactiveKernelsPPL.prepare_query(rk.model,
        BayesianRegressionModels.rk_bound_plan(rk), read; exemplars=(x,))
    mu, sigma, tau, phi, R2, L = Base.invokelatest(query, x)
    @test allunique(phi)
    scales = sigma .* sqrt.(phi .* R2 ./ (1 - R2))
    @test tau ≈ scales
    z = [x[at("$stem.z.$g.$k")] for g in eachindex(groups), k in 1:K]
    effects = (z * (Diagonal(scales) * L)')[indexin(df.a, groups), :]
    @test mu ≈ X * x[at.(coefficients)] .+ vec(sum(Z .* effects; dims=2))
    (; names, x, mu, sigma, tau, phi, R2, L, z)
end

function check_r2d2_checkpoint()
    allocated(formula) = Core.eval(@__MODULE__, BayesianRegressionModels._brm("""
        mu ~ $formula
        sigma ~ Exponential(1.0)
        sd(:, a) ~ r2d2(reference_scale=sigma)
        y .~ Normal.(mu, sigma)
        """))
    # `g` has the levels of `h`, so a level alone does not name a slope.
    df = merge(data, (; g=mod1.(cld.(1:n, 3), 3) .+ 1))
    h(level) = df.h .== level
    f(level) = df.f .== level
    g(level) = df.g .== level
    one = ones(n)
    for (formula, Z, coefficients) in (
            ("1 + factor(h) + (1 + factor(h) | a)", hcat(one, h(3), h(4)), ["mu_h.1", "mu_h.2"]),
            ("1 + f + (1 + f | a)", hcat(one, f("f2"), f("f3")), ["mu_f.1", "mu_f.2"]),
            ("1 + factor(h; ref=3) + (1 + factor(h; ref=3) | a)", hcat(one, h(2), h(4)),
                ["mu_h.1", "mu_h.2"]),
            ("1 + factor(h) + factor(g) + (1 + factor(h) + factor(g) | a)",
                hcat(one, h(3), h(4), g(3), g(4)), ["mu_h.1", "mu_h.2", "mu_g.1", "mu_g.2"]))
        rk = RKBRMI(allocated(formula)(df))
        point = check_r2d2_scales(rk, df, Z, Z, ["mu_Intercept"; coefficients])
        check_checkpoint(rk, Coordinates(length(point.names)), point.names)
    end

    # The shares go by position. Margins that are not the block's, in its
    # order, would give a slope another slope's scale.
    check = BayesianRegressionModels._rk_check_r2d2_margins
    slope(source, column, level) = (; predictor=:mu,
        coefficient=Symbol(source, :_dummy_, column), level, source)
    design = [(; predictor=:mu, coefficient=:Intercept, level=nothing, source=nothing),
        slope(:h, 2, 3), slope(:h, 3, 4), slope(:g, 2, 3)]
    shares = [(; m.predictor, m.coefficient, m.level) for m in design]
    @test isnothing(check(design, design, shares; prefix="block"))
    for wrong in ([1, 3, 2, 4], [1, 4, 3, 2], [1, 2, 3], [1, 2, 2, 4])
        @test_throws "R2D2 margin order" check(design[wrong], design, shares; prefix="block")
        @test_throws "other margins than its block" check(design, design, shares[wrong];
            prefix="block")
    end

    # An explicit reference exposes the old Stan slope lookup, so the
    # checkpoint must carry the factor-slope tag even with derived scales.
    model = allocated("1 + factor(h; ref=3) + (1 + factor(h; ref=3) | a)")(data)
    sb = SBBRMI(model; mod=@__MODULE__)
    target = Base.invokelatest(StanBlocks.stan_instantiate, sb.model)
    names = BS.param_unc_names(target.model)
    block = only(adaptive_centering_blocks(sb, names))
    @test block isa R2D2AdaptiveCenteringBlock
    @test block.ranef.n_terms == 3
    @test [only(s.simplex).entry for s in block.scales] == [1, 2, 3]
    check_checkpoint(sb, target, names)

    # Both backends at the same parameter values. RK calls the last slope
    # `h__ref_3_dummy_4` and Stan calls it `h__ref_3_dummy_3`.
    rk = RKBRMI(model)
    slopes(cells) = unique(c.margin.coefficient for c in cells.cells)
    @test last(slopes(adaptive_centering_cells(rk))) === :h__ref_3_dummy_4
    @test last(slopes(adaptive_centering_cells(sb, names))) === :h__ref_3_dummy_3
    p = check_r2d2_scales(rk, df, hcat(one, h(2), h(4)), hcat(one, h(2), h(4)),
        ["mu_Intercept", "mu_h.1", "mu_h.2"])
    coefficient(key) = p.x[only(findall(==(key), p.names))]
    stem = "b_mu__a_a"
    values = Dict("sigma" => p.sigma, "$(stem)_r2d2_1_R2" => p.R2,
        "pop_mu_beta_pop.1" => coefficient("mu_Intercept"),
        ("cat_mu_h__ref_3_beta.$k" => coefficient("mu_h.$k") for k in 1:2)...,
        ("$(stem)_r2d2_1_phi.$k" => p.phi[k] for k in 1:3)...,
        ("$(stem)_L.$i.$j" => p.L[i, j] for i in 1:3, j in 1:3)...,
        ("$(stem)_z_flat.$(3 * (g - 1) + k)" => p.z[g, k] for g in 1:4, k in 1:3)...)
    parameters = BS.param_names(target.model)
    @test Set(keys(values)) == Set(parameters)
    u = BS.param_unconstrain(target.model, [values[name] for name in parameters])
    outputs = BS.param_names(target.model; include_tp=true)
    constrained = BS.param_constrain(target.model, u; include_tp=true)
    of(name) = constrained[findall(startswith(name * "."), outputs)]
    @test of("$(stem)_r2d2_tau") ≈ p.tau
    @test of("mu") ≈ p.mu
    plan = BayesianRegressionModels.rk_bound_plan(rk)
    density(part) = Base.invokelatest(ReactiveKernelsPPL.prepare_query(rk.model, plan, part), p.x)
    @test density(:prior) + sum(density(:pointwise).y) ≈
        BS.log_density(target.model, u; propto=false, jacobian=false)
end

function check_resume(; block_means)
    # Missing level 4 in a1 leaves a contrast after the mean split.
    df = without_four_in_a1()
    rk = RKBRMI(supplied_column(df))
    computed = RKBRMI(computed_column(
        merge(Base.structdiff(df, NamedTuple{(:x,)}), (; u=df.x ./ 2))))
    @test layout(computed) == layout(rk)
    ad = AutoEnzyme(; mode=Enzyme.Reverse)
    target = rk_logdensity_problem(rk; ad_backend=ad)
    wrap(model=rk) = adaptive_centering_problem(model, target, ad; block_means)
    cells(c) = block_means ? c.indexed : c
    controls_of(problem) = WH.reparam_controls(WH.reparametrizer(problem))
    mktempdir() do dir
        settings = (; n_evaluations=150, stepsize_adaptation_limit=20, max_tree_depth=7,
                    progress=nothing, monitor_ess=false, checkpoint_dir=dir)
        online = wrap()
        # A definition leaves the map's type alone, so BRM's pullbacks still take it.
        enzyme = Base.get_extension(BayesianRegressionModels,
                                    :BayesianRegressionModelsWarmupHMCEnzymeExt)
        @test block_means || online isa enzyme.PairOnlyProblem
        fit = WH.adaptive_warmup_mcmc(Xoshiro(0xfe1c24fa), online; n_draws=20, settings...)
        @test all(isfinite, fit.posterior_position)
        saved = deserialize(joinpath(dir, "cp_latest.jls")).reparam_sources
        @test cells(saved).definition == :brm_factor_slopes_v1
        @test isequal(saved, controls_of(online))

        # The same coordinates under another rule: refused, and no control changes.
        other = wrap(computed)
        before = controls_of(other)
        @test cells(before).definition == :brm_computed_columns_v1
        @test !block_means || isequal(before.fixed, saved.fixed)
        refusal = other_definition(:brm_factor_slopes_v1, :brm_computed_columns_v1)
        @test_throws refusal WH.adaptive_warmup_mcmc(Xoshiro(1), other; n_draws=30,
                                                     resume=true, settings...)
        @test isequal(controls_of(other), before)

        resumed = wrap()
        refit = WH.adaptive_warmup_mcmc(Xoshiro(1), resumed; n_draws=30, resume=true,
                                        settings...)
        @test size(refit.posterior_position, 2) >= 30
        @test all(isfinite, refit.posterior_position)
        controls = cells(controls_of(resumed))
        @test controls.definition == :brm_factor_slopes_v1
        rows = adaptive_centering_controls(resumed, rk)
        @test [r.c for r in rows] == [last(c).c for c in controls.controls]
    end
end

@testset "Adaptive factor slopes" begin
    @stestset "Grouping means and checkpoint compatibility" begin
        check_means()
    end
    @stestset "R2D2 factor-slope checkpoint compatibility" begin
        check_r2d2_checkpoint()
    end
    @stestset "RK warmup and resume with a missing level: one map" begin
        check_resume(; block_means=false)
    end
    @stestset "RK warmup and resume with a missing level: separate means" begin
        check_resume(; block_means=true)
    end
    @stestset "Factor slopes on the fitted levels" begin
        check_fitted_levels()
    end
    @stestset "RK chart and fitted indicators" begin
        check_rk_chart()
    end
    @stestset "Missing levels and different references" begin
        check_missing_levels()
    end
    @stestset "Unchanged numeric and ordinal maps" begin
        check_unchanged()
    end
    @stestset "Stan reference and correlated slopes at full centering" begin
        check_stan()
    end
end

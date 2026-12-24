# `rk_centering_cells(rk)`: an RKBRMI's adaptive-centring cells as the `cells`
# of ReactiveKernelsPPL's `jax_source(built, plan; cells)` (decision
# `BayesianRegressionModels/decisions/2026-12-01T10-05-24-275-14cvta4`, todo
# `BayesianRegressionModels:jax-cells/todos/2026-12-01T10-06-02-214-0f1zn0u`).
#
# The fixture holds a one-term block `(1 | g)` centred on the intercept, a
# numeric column and a factor's levels, beside an ungrouped HSGP term. The
# cells' endpoints, natively and in the emitted Python/JAX module, equal the
# location and log scale `row_endpoints` rebuilds from `adaptive_centering_cells`'
# rows alone, as `test/adaptive_centering_cells.jl`'s public map does, at 1e-12.
# In the module, `from_model` inverts `to_model`, the log density at the chart
# equal to each cell's target is the module's without `cells`, and at any chart
# it is that density at `to_model(q)` plus the chart's `Σ (t − c) · s`. Without
# the call nothing changes: `jax_source(rk.model, rk_bound_plan(rk))`'s text and
# the binding identity are the same before and after it.
#
#     julia --project=test test/rk_centering_cells.jl [testset filter...]
#
# The Python checks need `RK_JAX_PYTHON` (test/jax_module_driver.jl).
using Test
include(joinpath(@__DIR__, "jax_module_driver.jl"))
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, Random
using ReactiveKernelsJAX
using CategoricalArrays
using DifferentiationInterface: AutoEnzyme
import Enzyme, MutatingFunctions
import SpecialFunctions
include(joinpath(@__DIR__, "testset_filter.jl"))

const BRM = BayesianRegressionModels

function centering_data(; seed=5, G=8, n=10)
    rng = Xoshiro(seed)
    g = repeat(1:G; inner=n)
    x = randn(rng, G * n)
    t = sort(4 .* rand(rng, G * n))
    y = 1 .+ 0.5 .* randn(rng, G)[g] .+ 0.3 .* x .+ sin.(t) .+ 0.2 .* randn(rng, G * n)
    # `f` is constant within each level of `g` and `h` varies within it.
    (; y, x, t, g=categorical(string.("g", lpad.(g, 2, '0'))),
       f=categorical(["f" * string(mod1(i, 3)) for i in g]),
       h=categorical(rand(rng, ["h1", "h2", "h3"], G * n)))
end

# A lone population intercept is emitted as a scalar, also beside factors or
# smooths. Its projection onto a random slope is not generally weight one.
function scalar_intercept_models(data)
    (
        intercept=RKBRMI(@brm data begin
            sigma ~ restricted(Normal(0, 1); lower=0.0)
            mu ~ 1 + (1 | g)
            y .~ Normal.(mu, sigma)
        end),
        slope=RKBRMI(@brm data begin
            sigma ~ Exponential(1)
            mu ~ 1 + (0 + x | g)
            y .~ Normal.(mu, sigma)
        end),
        factor=RKBRMI(@brm data begin
            sigma ~ Exponential(1)
            mu ~ 1 + factor(h) + (1 | g)
            y .~ Normal.(mu, sigma)
        end),
        renamed=RKBRMI(@brm data begin
            sigma ~ Exponential(1)
            eta ~ 1 + (1 | g)
            mu = eta
            y .~ Normal.(mu, sigma)
        end),
    )
end

# ---- the rows' map, from the rows alone -------------------------------------

logistic(v) = inv(1 + exp(-v))
softplus(v) = v > 0 ? v + log1p(exp(-v)) : log1p(exp(v))
hyper(h, x) = h.coordinate == 0 ? h.lower : isfinite(h.upper) ?
    h.lower + (h.upper - h.lower) * logistic(x[h.coordinate]) : h.lower + exp(x[h.coordinate])

function hsgp_log_scale(c, x)
    sc = c.scale
    sigma = hyper(sc.sigma, x)
    rho(a) = hyper(sc.length_scales[length(sc.length_scales) == 1 ? 1 : a], x)
    l = sc.spectrum === :periodic ?
        log(sigma) + (log(2) + log(SpecialFunctions.besselix(sc.harmonic, 1 / rho(1)^2))) / 2 :
        log(sigma) + sum(log(rho(a) * sqrt(2pi)) / 2 - rho(a)^2 * sc.omega2[a] / 4
                         for a in eachindex(sc.omega2))
    l > -110 ? l : -150 + softplus(l + 150)
end

# `log(simplex[entry])` of Stan's (>= 2.37) isometric log-ratio simplex transform
# of the `N` free values `y`: the sum-to-zero vector
# `z[j] = sum(y[i] / sqrt(i (i + 1)) for i in j:N) - (j - 1) y[j-1] / sqrt((j - 1) j)`,
# then the softmax.
function log_simplex(y, entry)
    N = length(y)
    z = [sum((y[i] / sqrt(i * (i + 1)) for i in j:N); init=0.0) -
         (j > 1 ? (j - 1) * y[j - 1] / sqrt((j - 1) * j) : 0.0) for j in 1:N+1]
    m = maximum(z)
    z[entry] - (m + log(sum(exp.(z .- m))))
end

# A term's log scale from its atoms, as `adaptive_centering_cells` documents them.
function atoms_log_scale(ls, x)
    acc = ls.constant + sum((a.weight * x[a.coordinate] for a in ls.linear); init=0.0)
    for a in ls.unit   # log σ(v) = -softplus(-v), log(1 - σ(v)) = -softplus(v)
        v = x[a.coordinate]
        acc -= a.log_weight * softplus(-v) + a.log1m_weight * softplus(v)
    end
    for a in ls.simplex
        a.transform === :stan || error("unexpected simplex transform $(a.transform)")
        acc += a.weight * log_simplex(x[a.coordinates], a.entry)
    end
    for a in ls.bounded
        acc += a.weight * log(hyper(a, x))
    end
    acc
end

# `log L[k, k]` of Stan's `cholesky_factor_corr` from its canonical partial
# correlations: `L[k, k]^2 = Π (1 - cpc^2)` over row `k`'s entries.
function log_corr_diagonal(b, x, k)
    k == 1 && return 0.0
    cpc = isempty(b.correlation.cpc) ? tanh.(x[b.correlation.free]) : b.correlation.cpc
    first = (k - 1) * (k - 2) ÷ 2
    sum(log1p(-cpc[first + j]^2) for j in 1:(k - 1)) / 2
end

# Each covered cell row's location and log scale at the unconstrained point `x`
# (the map `adaptive_centering_cells` documents), by row id. A random-effect
# cell's log scale is `log C[k, k]`, `C = r_g diag(τ) L`; its location is the
# rows' population location, without the earlier terms' conditional mean (which
# reads the cell's own latent: the chart's documented approximation).
function row_endpoints(rows, x)
    out = Dict{Int,Tuple{Float64,Float64}}()
    for c in rows.cells
        if c.family in (:ranef, :rw)
            b = rows.blocks[c.block]
            k = length(b.log_scales) == 1 ? 1 : c.term
            log_s = atoms_log_scale(b.log_scales[k], x)
            if c.family === :ranef
                log_s += log_corr_diagonal(b, x, k)
                isempty(b.mixing) || (log_s += x[b.mixing[c.level_index]] / 2)
            end
            loc = c.location.coefficient == 0 ? 0.0 : x[c.location.coefficient]
            for t in c.location.terms
                loc += t.weight * x[t.coordinate]
            end
            out[c.cell] = (loc, log_s)
        elseif c.family === :hsgp
            out[c.cell] = (0.0, hsgp_log_scale(c, x))
        elseif c.family === :pop
            out[c.cell] = (c.location.constant, atoms_log_scale(c.scale, x))
        end
    end
    out
end

# Independent toy data: observations on weeks, and an interpolation onto a
# separate knot axis. These exercise walks read directly and through a matrix.
function walk_centering_models()
    week = repeat(1:5; inner=3)
    data = (; y=repeat([0, 1, 2], 5), week, g=repeat(1:3, 5), knot=1:4,
        W=[max(0.0, 1 - abs((w - 1) * 3 / 4 - (k - 1))) for w in week, k in 1:4])
    binary = merge(data, (; y=Int.(data.y .> 0)))
    (
        walk=RKBRMI(@brm(data, begin
            mu ~ 1 + rw(week)
            sd(:, rw(week)) ~ Normal(0, 0.5)
            y .~ Poisson.(exp.(mu))
        end)),
        order2=RKBRMI(@brm(data, begin
            mu ~ 1 + rw(week; order=2)
            y .~ Poisson.(exp.(mu))
        end)),
        mixed=RKBRMI(@brm(data, begin
            eta ~ 1 + (1 | g)
            sd(eta, g) ~ truncated(Normal(0, 0.5); lower=1e-4)
            log_R ~ 0 + rw(knot)
            mu = eta + W * log_R
            y .~ Poisson.(exp.(mu))
        end)),
        lower=RKBRMI(@brm(binary, begin
            eta ~ 1 + (1 | g)
            effect(eta, Intercept) ~ Normal(0, 1)
            sd(eta, g) ~ truncated(Normal(0, 0.5); lower=1e-4)
            y .~ BernoulliLogit.(eta)
        end)),
        interval=RKBRMI(@brm(data, begin
            eta ~ 1 + (1 | g)
            sd(eta, g) ~ Uniform(0.1, 0.8)
            y .~ Poisson.(exp.(eta))
        end)),
        upper=RKBRMI(@brm(data, begin
            eta ~ 1 + (1 | g)
            sd(eta, g) ~ truncated(Normal(0, 0.5); lower=0.0, upper=0.8)
            y .~ Poisson.(exp.(eta))
        end)),
    )
end

# A covered latent's endpoints as vectors over its rows, from the module's or
# native values (a scalar endpoint broadcasts over the latent).
flat(v, n) = v isa Real ? fill(Float64(v), n) : vec(Float64.(v))

function check_endpoints(c, rows, x, endpoints; atol=1e-12)
    expected = row_endpoints(rows, x)
    for (key, d) in pairs(c.design)
        n = length(d.rows)
        loc, ls = endpoints(key)
        @test flat(loc, n) ≈ [expected[r][1] for r in d.rows] rtol=1e-12 atol=atol
        @test flat(ls, n) ≈ [expected[r][2] for r in d.rows] rtol=1e-12 atol=atol
    end
end

centering_model(data) = @brm data begin
    mu ~ 1 + x + factor(f) + hsgp(t; k=4) + (1 | g)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end

# Unconstrained points: two near the prior's centre, and one whose length scale
# underflows the HSGP's high-frequency spectral scales (its log scales on the floor).
function centering_points(rk, rows; seed=3)
    rng = Xoshiro(seed)
    d = length(BRM._rk_layout_coordinate_names(rk))
    points = [0.3 .* randn(rng, d) for _ in 1:2]
    long = 0.3 .* randn(rng, d)
    for c in rows.cells, h in (c.family === :hsgp ? c.scale.length_scales : ())
        h.coordinate == 0 || (long[h.coordinate] = 4.0)
    end
    push!(points, long)
    points
end

# ---- native ------------------------------------------------------------------

@stestset "coverage includes coordinates that were never cell candidates" begin
    data = (; y=zeros(12), g=repeat(1:3, 4), n=12)
    rk = RKBRMI(@brm data begin
        mu ~ 1 + (1 | g)
        z[1:n] .~ Normal.(0.0, 1.0)
        y .~ Normal.(mu .+ z, 1.0)
    end)
    c = rk_centering_cells(rk)
    @test isempty(c.skipped)
    @test length(only(values(c.design)).effects) == 3
    # The intercept, group scale and one latent per observation are outside.
    @test length(ReactiveKernelsPPL.coordinate_names(rk.model.layout)) == 17
    @test c.coverage == (total=17, in_cells=3, outside_cells=14)
end

@stestset "the fixture's cells, design and native endpoints" begin
    rk = RKBRMI(centering_model(centering_data()))
    plain = jax_source(rk.model, rk_bound_plan(rk)).text
    identity_before = BRM._brm_rk_binding_identity(rk, "brm-test")
    c = rk_centering_cells(rk)
    rows = adaptive_centering_cells(rk)
    # nothing changes without the call, and the call changes nothing of `rk`
    @test jax_source(rk.model, rk_bound_plan(rk)).text == plain
    @test BRM._brm_rk_binding_identity(rk, "brm-test") == identity_before
    @test keys(c.cells) == (Symbol("b_g.z"), Symbol("hsgp_t.beta_raw"))
    @test isempty(c.skipped)
    total = length(ReactiveKernelsPPL.coordinate_names(rk.model.layout))
    @test c.coverage == (; total, in_cells=8 + 4, outside_cells=total - 12)
    @test sort!(reduce(vcat, [d.rows for d in values(c.design)])) == 1:length(rows.cells)
    @test c.cells[Symbol("b_g.z")].target == 0.0
    @test c.cells[Symbol("hsgp_t.beta_raw")].location == 0.0
    # HSGP basis weights are coupled; a random-effect block's levels are not
    @test c.cells[Symbol("hsgp_t.beta_raw")].coupled === true
    @test !haskey(c.cells[Symbol("b_g.z")], :coupled)
    d = c.design[Symbol("b_g.z")]
    @test (d.family, d.grouping, d.level_index, d.levels, d.column, d.level_indices) ==
          (:ranef, :g, :g_level, :g_fit_levels, nothing, (:g_level,))
    h = c.design[Symbol("hsgp_t.beta_raw")]
    @test (h.family, h.term, h.axes, h.basis, h.spectral_scale) ==
          (:hsgp, :hsgp_t, (:t,), :hsgp_t_basis, Symbol("hsgp_t.spectral_scale"))
    # the appended definitions change no coordinate
    @test ReactiveKernelsPPL.coordinate_names(c.model.layout) ==
          ReactiveKernelsPPL.coordinate_names(rk.model.layout)
    # the endpoints, evaluated natively, are the rows' map
    names = Tuple(unique!(Symbol[v for cell in values(c.cells)
        for v in (cell.location, cell.log_scale) if v isa Symbol]))
    for x in centering_points(rk, rows)
        q = ReactiveKernelsPPL.prepare_query(c.model, c.plan, names; exemplars=(x,))
        # the query returns the values in `names`' order
        vals = Base.invokelatest(q, x)
        value(v) = v isa Symbol ? vals[findfirst(==(v), names)] : v
        check_endpoints(c, rows, x, key -> (value(c.cells[key].location),
                                            value(c.cells[key].log_scale)))
    end
end

@stestset "a slope block and its in-graph helpers" begin
    data = centering_data(; seed=8)
    rk = RKBRMI(@brm data begin
        mu ~ 1 + x + factor(h) + (0 + x | g)
        sigma ~ Exponential(1.0)
        y .~ Normal.(mu, sigma)
    end)
    c = rk_centering_cells(rk)
    rows = adaptive_centering_cells(rk)
    @test isempty(c.skipped)
    d = only(values(c.design))
    @test (d.level_index, d.column) == (:g_level, :x)
    cell = only(values(c.cells))
    names = String.(BRM._rk_layout_coordinate_names(rk))
    x = 0.3 .* randn(Xoshiro(4), length(names))
    q = ReactiveKernelsPPL.prepare_query(c.model, c.plan, (cell.location, cell.log_scale); exemplars=(x,))
    vals = Base.invokelatest(q, x)
    check_endpoints(c, rows, x, _ -> vals)
    # `h` varies within the levels: a level reads its shares of several of `h`'s levels
    @test any(r -> count(t -> startswith(names[t.coordinate], "mu_h"),
                         rows.cells[r].location.terms) > 1, d.rows)
    # the floor of the HSGP log scale is `_adaptive_hsgp_floor`'s, bit for bit
    s = exp.(range(-800, 50; length=400))
    @test BRM.brm_centering_log_scale.(s) ==
          [BRM._adaptive_hsgp_floor(log(max(v, floatmin(Float64)))) for v in s]
end

# The bytes a warmed evaluation of a cell's log scale and a warmed reverse sweep
# through it allocate, prepared over reused buffers as a chart's sampler does.
function log_scale_storage(c, name, x)
    q = ReactiveKernelsPPL.prepare_query(c.model, c.plan, (name,); exemplars=(x,))
    kernel = Base.invokelatest(ReactiveKernels.prepare_nonallocating, q, x)
    seed = ones_like(Base.invokelatest(kernel, x))
    ad = Base.invokelatest(ReactiveKernels.prepare_ad_pullback, kernel,
        AutoEnzyme(; mode=Enzyme.Reverse), seed, x; active=:unconstrained)
    Base.invokelatest(warmed_storage, kernel, ad, similar(x), seed, x)
end
function warmed_storage(kernel, ad, out, seed, x)
    sweep() = ReactiveKernels.ad_value_and_pullback!(ad, out, seed, x)
    for _ in 1:3
        kernel(x)
        sweep()
    end
    (value=minimum(@allocated(kernel(x)) for _ in 1:3),
     gradient=minimum(@allocated(sweep()) for _ in 1:3))
end
ones_like(v::AbstractArray{<:Real}) = one.(v)
ones_like(v) = map(ones_like, v)

@brm function storage_curve(record, amplitude)
    z ~ Normal(0, 1)
    f ~ 0 + hsgp(record.x; k=record.k, c=1.5)
    sd(f, hsgp(record.x)) = amplitude * exp(z)
    length_scale(f, hsgp(record.x)) = 1.0
    return sum(f)
end
@brm function storage_grouped_curve(record, amplitude)
    z ~ Normal(0, 1)
    f ~ 0 + hsgp(record.x; k=record.k, c=1.5, by=record.g)
    sd(f, hsgp(record.x)) = amplitude * exp(z)
    length_scale(f, hsgp(record.x)) = 1.0
    return sum(f)
end

# Snag `brm-centering-lo-fc27d0a0`: as a function of the whole vector, the log
# scale allocated its result and its intermediates on every chart gradient, and
# a grouped term's levels repeated it through views the reverse sweep allocated.
@stestset "HSGP log scales reuse their storage" begin
    data = centering_data(; seed=21)
    records = [(; id=:a, k=3, x=collect(0.0:5.0), g=[1, 1, 2, 2, 3, 3]),
               (; id=:b, k=4, x=collect(0.0:7.0), g=repeat(1:2, 4))]
    models = (
        ungrouped=RKBRMI(@brm data begin
            mu ~ 1 + hsgp(t; k=5)
            sigma ~ Exponential(1.0)
            y .~ Normal.(mu, sigma)
        end),
        grouped=RKBRMI(@brm data begin
            mu ~ 1 + hsgp(t; k=5, by=h)
            sigma ~ Exponential(1.0)
            y .~ Normal.(mu, sigma)
        end),
        members=RKBRMI((@brm begin
            s ~ LogNormal(0, 1)
            for record in records
                curves[record.id] ~ storage_curve(record, s)
            end
            y .~ Normal.(curves, 1.0)
        end)((; records, y=[0.1, -0.2]))),
        grouped_members=RKBRMI((@brm begin
            s ~ LogNormal(0, 1)
            for record in records
                curves[record.id] ~ storage_grouped_curve(record, s)
            end
            y .~ Normal.(curves, 1.0)
        end)((; records, y=[0.1, -0.2]))),
    )
    @testset "$label" for (label, rk) in pairs(models)
        c = rk_centering_cells(rk)
        @test isempty(c.skipped)
        name = only(values(c.cells)).log_scale
        x = 0.3 .* randn(Xoshiro(7), length(BRM._rk_layout_coordinate_names(rk)))
        @test log_scale_storage(c, name, x) == (value=0, gradient=0)
    end
end

@stestset "uncovered rows are listed, with a reason" begin
    data = centering_data(; seed=9)
    rk = RKBRMI(@brm data begin
        mu ~ 1 + x + (1 + x || g) + (1 | f) + hsgp(t; k=3, by=h)
        sigma ~ Exponential(1.0)
        y .~ Normal.(mu, sigma)
    end)
    rows = adaptive_centering_cells(rk)
    c = rk_centering_cells(rk)
    covered = reduce(vcat, [d.rows for d in values(c.design)]; init=Int[])
    @test sort!(vcat(covered, [s.cell for s in c.skipped])) == 1:length(rows.cells)
    @test all(s -> !isempty(s.reason), c.skipped)
    # `f` is constant within each level of `g`, so the intercept of `(1 + x ||
    # g)` is centred on `(1 | f)`'s cells (nested cells, not covered); its slope
    # block, located by the fit on `g`'s joint design `[1 x]`, `(1 | f)` and the
    # grouped HSGP term are covered.
    @test !isempty(c.skipped)
    @test all(s -> occursin("containing grouping", s.reason), c.skipped)
    total = length(ReactiveKernelsPPL.coordinate_names(rk.model.layout))
    in_cells = length(unique(rows.cells[id].effect for id in covered))
    @test c.coverage == (; total, in_cells, outside_cells=total - in_cells)
    @test any(d -> d.family === :ranef && d.grouping === :f, values(c.design))
    g = [d for d in values(c.design) if d.family === :ranef && d.grouping === :g]
    @test length(g) == 1 && only(g).column === :x
    @test count(d -> d.family === :hsgp && d.group === :h, values(c.design)) == 1
    # All covered random-effect blocks here have just one column.
    opt = rk_centering_cells(rk; cross_terms=true)
    @test opt.skipped == c.skipped && opt.coverage == c.coverage
    @test opt.cells == c.cells
    for (key, d) in pairs(c.design)
        @test opt.design[key] == (d.family === :ranef ? (; d..., cross_terms=(nothing,)) : d)
    end
    # a model with no covered cell gives the module without a chart: a grouped
    # term whose levels are correlated has level cells, which no chart covers
    none = RKBRMI(@brm data begin
        Omega ~ LKJCholesky(3, 2.0)
        mu ~ 1 + hsgp(t; k=3, by=h, cor=Omega)
        sigma ~ Exponential(1.0)
        y .~ Normal.(mu, sigma)
    end)
    c = rk_centering_cells(none; hsgp_levels=true)
    @test c.cells === nothing && c.model === none.model
    total = length(ReactiveKernelsPPL.coordinate_names(none.model.layout))
    @test c.coverage == (; total, in_cells=0, outside_cells=total)
    @test length(c.skipped) == length(adaptive_centering_cells(none; hsgp_levels=true).cells) > 0
    @test all(s -> occursin("level cells", s.reason), c.skipped)
    @test jax_source(c.model, c.plan; cells=c.cells).text ==
          jax_source(none.model, rk_bound_plan(none)).text
end

@stestset "scalar population intercepts and their level projections" begin
    for G in (1, 6)
        rng = Xoshiro(1)
        n = 10G
        data = (; y=randn(rng, n), x=collect(range(-1.0, 1.0; length=n)),
            g=repeat(1:G, 10), h=repeat(["a", "b"], n ÷ 2))
        for (label, rk) in pairs(scalar_intercept_models(data))
            rows = adaptive_centering_cells(rk)
            before = rkppl_source(rk)
            identity_before = BRM._brm_rk_binding_identity(rk, "scalar-test")
            c = rk_centering_cells(rk)
            @test c.cells !== nothing
            @test isempty(c.skipped)
            @test length(only(values(c.design)).rows) == G
            @test rkppl_source(rk) == before
            @test BRM._brm_rk_binding_identity(rk, "scalar-test") == identity_before
            @test ReactiveKernelsPPL.coordinate_names(c.model.layout) ==
                ReactiveKernelsPPL.coordinate_names(rk.model.layout)
            cell = only(values(c.cells))
            for x in centering_points(rk, rows)
                names = Tuple(v for v in (cell.location, cell.log_scale) if v isa Symbol)
                q = ReactiveKernelsPPL.prepare_query(c.model, c.plan, names; exemplars=(x,))
                vals = Base.invokelatest(q, x)
                value(v) = v isa Symbol ? vals[findfirst(==(v), names)] : v
                check_endpoints(c, rows, x, _ -> (value(cell.location), value(cell.log_scale)))
                if label in (:intercept, :renamed)
                    intercept = label === :renamed ? "eta_Intercept" : "mu_Intercept"
                    i = findfirst(==(intercept), String.(BRM._rk_layout_coordinate_names(rk)))
                    @test vec(value(cell.location)) ≈ fill(x[i], G)
                end
            end
        end
    end
end

# ---- the Python/JAX module ----------------------------------------------------

const _BRM_JAX_CHARTED_DRIVER = raw"""
import importlib.util, json, math, sys
import numpy as np
import jax
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
m = load(sys.argv[1], "charted")
p = load(sys.argv[2], "plain")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
exec(open(sys.argv[3]).read())  # DATA, POINTS, CHARTS

def enc(x):
    if isinstance(x, dict):
        return {str(k): enc(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [enc(v) for v in x]
    a = np.asarray(x)
    flat = [(v if math.isfinite(v) else repr(v)) for v in a.astype(np.float64).flatten(order="F").tolist()]
    return {"shape": list(a.shape), "data": flat, "dtype": str(a.dtype)}

def untranslated(u):
    pairs = u.items() if isinstance(u, dict) else ((x, "") for x in u)
    return sorted(str(k) for k, _ in pairs)

pm = m.prepare_data(**DATA)
pp = p.prepare_data(**DATA)
layout = m.parameters(pm) if hasattr(m, "parameters") else m.PARAMETERS
target = {c["name"]: float(c["target"]) for c in m.CELLS}
density = jax.jit(lambda q, c: m.log_density(q, c, **pm))
grad = jax.jit(jax.grad(lambda q, c: m.log_density(q, c, **pm)))
out = {"CELLS": [dict(c) for c in m.CELLS],
       "layout": {c["name"]: {"start": int(layout[c["name"]]["start"]),
                              "stop": int(layout[c["name"]]["stop"]),
                              "dims": [int(d) for d in layout[c["name"]]["dims"]]}
                  for c in m.CELLS},
       "DATA": [list(m.DATA), list(p.DATA)],
       "UNTRANSLATED": [untranslated(getattr(m, "UNTRANSLATED", {})),
                        untranslated(getattr(p, "UNTRANSLATED", {}))],
       "points": []}
for u in POINTS:
    u = jnp.asarray(u, dtype=jnp.float64)
    r = {"plain": float(p.log_density(u, **pp)),
         "at_target": float(m.log_density(u, target, **pm)),
         "endpoints": enc(m.endpoints(u, target, **pm)), "charts": []}
    for chart in CHARTS:
        c = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in chart.items()}
        q = m.from_model(u, c, **pm)
        back = m.to_model(q, c, **pm)
        # A centred HSGP weight can be as small as exp(-150). An absolute
        # step there would take the model coordinate far outside the prior.
        direction = jnp.cos(jnp.arange(q.size, dtype=q.dtype) + 1) * jnp.minimum(1., jnp.abs(q))
        directional = (density(q + 1e-5 * direction, c) - density(q - 1e-5 * direction, c)) / 2e-5
        r["charts"].append({"q": enc(q), "to_model": enc(back),
            "roundtrip": enc(m.from_model(back, c, **pm)),
            "log_density": float(m.log_density(q, c, **pm)),
            "jit": float(density(q, c)), "grad": enc(grad(q, c)),
            "directional": float(directional), "ad_directional": float(jnp.dot(grad(q, c), direction)),
            "endpoints": enc(m.endpoints(q, c, **pm))})
    out["points"].append(r)
print("BRM_JAX_RESULT " + json.dumps(out))
"""

_py_chart(v::Real) = _py(Float64(v))
_py_chart(v::AbstractArray) = _py(Float64.(v))

function brm_jax_charted_run(charted, plain, data, points, charts)
    dir = haskey(ENV, "BRM_JAX_WORKDIR") ?
        mktempdir(mkpath(ENV["BRM_JAX_WORKDIR"]); cleanup=false) : mktempdir()
    paths = map(("charted.py" => charted, "plain.py" => plain)) do (file, src)
        path = joinpath(dir, file)
        write(path, src)
        path
    end
    inputs = joinpath(dir, "inputs.py")
    write(inputs, "DATA = {" * join(("$(repr(String(k))): $(_py(v))" for (k, v) in pairs(data)), ", ") * "}\n" *
        "POINTS = [" * join(("[" * join(map(_py, u), ", ") * "]" for u in points), ", ") * "]\n" *
        "CHARTS = [" * join(("{" * join(("$(repr(String(k))): $(_py_chart(v))" for (k, v) in chart), ", ") * "}"
                              for chart in charts), ", ") * "]\n")
    driver = joinpath(dir, "driver.py")
    write(driver, _BRM_JAX_CHARTED_DRIVER)
    errors = joinpath(dir, "stderr.txt")
    output = try
        read(pipeline(`$BRM_JAX_PYTHON $driver $(paths[1]) $(paths[2]) $inputs`; stderr=errors), String)
    catch e
        e isa ProcessFailedException || rethrow()
        error("the charted module failed in Python (files in ", dir, "):\n",
            join(last(readlines(errors), 40), "\n"))
    end
    line = only(l for l in split(output, '\n') if startswith(l, "BRM_JAX_RESULT "))
    raw = JSON.parse(line[length("BRM_JAX_RESULT ")+1:end])
    merge(raw, Dict("points" => [Dict(k => _jax_decode(v) for (k, v) in r) for r in raw["points"]]))
end

@stestset "the charted Python/JAX module" begin
    if brm_jax_require_python()
        rk = RKBRMI(centering_model(centering_data()))
        rows = adaptive_centering_cells(rk)
        c = rk_centering_cells(rk)
        src = jax_source(c.model, c.plan; cells=c.cells)
        plain = jax_source(rk.model, rk_bound_plan(rk))
        # `prepare_data` takes the plain module's inputs: `rk_bound_data(rk, src)`
        data = rk_bound_data(rk, src)
        @test data == rk_bound_data(rk, plain)
        points = centering_points(rk, rows)
        rng = Xoshiro(17)
        charts = [Dict(String(k) => 0.6 for k in keys(c.cells)),
                  Dict(String(k) => rand(rng, (k === Symbol("b_g.z") ? (8, 1) : (4,))...)
                       for k in keys(c.cells))]
        out = brm_jax_charted_run(src.text, plain.text, data, points, charts)
        @test [cell["name"] for cell in out["CELLS"]] == String.(collect(keys(c.cells)))
        @test all(cell -> cell["level"] == 1 && cell["target"] == 0.0, out["CELLS"])
        @test out["DATA"][1] == out["DATA"][2]
        @test out["UNTRANSLATED"][1] == out["UNTRANSLATED"][2]
        for (u, r) in zip(points, out["points"])
            # at the chart equal to the cells' targets: the plain module's density
            @test r["at_target"] ≈ r["plain"] rtol=1e-12
            # the endpoints at the model point `u` are the rows' map
            check_endpoints(c, rows, u, key -> (r["endpoints"][String(key)]["location"],
                                                r["endpoints"][String(key)]["log_scale"]))
            for (chart, cr) in zip(charts, r["charts"])
                @test cr["to_model"] ≈ u rtol=1e-12 atol=1e-12
                @test cr["roundtrip"] ≈ cr["q"] rtol=1e-12 atol=1e-12
                # one model point, one set of endpoints whatever the chart
                for key in keys(c.cells), field in ("location", "log_scale")
                    @test flat(cr["endpoints"][String(key)][field], 1) ≈
                          flat(r["endpoints"][String(key)][field], 1) rtol=1e-12 atol=1e-12
                end
                # the chart's log-Jacobian: Σ (t − c) · s over each cell's elements
                jac = sum(keys(c.cells)) do key
                    n = length(c.design[key].rows)
                    s = flat(r["endpoints"][String(key)]["log_scale"], n)
                    cc = flat(chart[String(key)], n)
                    sum((c.cells[key].target .- cc) .* s)
                end
                @test cr["log_density"] ≈ r["plain"] + jac rtol=1e-10
                @test cr["jit"] ≈ cr["log_density"] rtol=1e-12
                @test all(isfinite, cr["grad"])
            end
        end
        # the cells' packed blocks are their latents' (charted_module's protocol)
        for (key, d) in pairs(c.design)
            entry = out["layout"][String(key)]
            @test entry["stop"] - entry["start"] == length(d.rows)
        end
    end
end

@stestset "computed HSGP scales in Python/JAX" begin
    if brm_jax_require_python()
        data = (; x=collect(0.:6.), y=zeros(7))
        rk = RKBRMI(@brm(data, begin
            z ~ Normal(0, 1)
            w ~ Normal(0, 1)
            f ~ 0 + hsgp(x; k=4, cov=:matern32)
            sd(f, hsgp(x)) = exp(z)
            length_scale(f, hsgp(x)) = exp(w)
            y .~ Normal.(f, 1)
        end))
        c = rk_centering_cells(rk)
        key, d = only(pairs(c.design))
        @test all(isnothing, d.rows)
        src = jax_source(c.model, c.plan; cells=c.cells)
        plain = jax_source(rk.model, rk_bound_plan(rk))
        read_scale = BRM._rk_value_reader(rk, (d.spectral_scale,))
        points = [zeros(rk.model.layout.total), collect(range(-0.2, 0.4; length=rk.model.layout.total))]
        fractions = collect(range(0.1, 0.8; length=length(d.effects)))
        out = brm_jax_charted_run(src.text, plain.text, rk_bound_data(rk, src),
            points, [Dict(String(key) => fractions)])
        for (u, r) in zip(points, out["points"])
            ls = BRM.brm_centering_log_scale.(read_scale(u)[d.spectral_scale])
            @test r["endpoints"][String(key)]["log_scale"] ≈ ls atol=1e-12
            @test r["at_target"] ≈ r["plain"] rtol=1e-12
            cr = only(r["charts"])
            @test cr["to_model"] ≈ u atol=1e-12
            @test cr["roundtrip"] ≈ cr["q"] atol=1e-12
            @test cr["jit"] ≈ r["plain"] - sum(fractions .* ls) atol=1e-10
            @test all(isfinite, cr["grad"])
            @test cr["ad_directional"] ≈ cr["directional"] rtol=1e-6 atol=1e-6
        end
    end
end

@stestset "scalar-intercept Python/JAX cells" begin
    if brm_jax_require_python()
        rng = Xoshiro(1)
        G, n = 6, 60
        g = repeat(1:G, 10)
        x = collect(range(-1.0, 1.0; length=n))
        x[g .== 1] .= 0.0 # a random-slope level with no design information
        data = (; y=randn(rng, n), x, g, h=repeat(["a", "b"], n ÷ 2))
        models = scalar_intercept_models(data)
        for rk in (models.intercept, models.slope)
            rows = adaptive_centering_cells(rk)
            c = rk_centering_cells(rk)
            @test c.cells !== nothing && isempty(c.skipped)
            src = jax_source(c.model, c.plan; cells=c.cells)
            plain = jax_source(rk.model, rk_bound_plan(rk))
            inputs = rk_bound_data(rk, src)
            @test inputs == rk_bound_data(rk, plain)
            points = centering_points(rk, rows)[1:2]
            key = only(keys(c.cells))
            charts = [Dict(String(key) => 0.0), Dict(String(key) => 1.0),
                Dict(String(key) => reshape(collect(range(0.1, 0.9; length=G)), G, 1))]
            out = brm_jax_charted_run(src.text, plain.text, inputs, points, charts)
            @test [cell["name"] for cell in out["CELLS"]] == [String(key)]
            @test all(isempty, out["UNTRANSLATED"])
            for (u, r) in zip(points, out["points"])
                @test r["at_target"] ≈ r["plain"] rtol=1e-12
                check_endpoints(c, rows, u, _ ->
                    (r["endpoints"][String(key)]["location"],
                     r["endpoints"][String(key)]["log_scale"]))
                for (chart, cr) in zip(charts, r["charts"])
                    @test cr["to_model"] ≈ u rtol=1e-12 atol=1e-12
                    @test cr["roundtrip"] ≈ cr["q"] rtol=1e-12 atol=1e-12
                    ls = flat(r["endpoints"][String(key)]["log_scale"], G)
                    jac = -sum(flat(chart[String(key)], G) .* ls)
                    @test cr["log_density"] ≈ r["plain"] + jac rtol=1e-10
                    @test cr["jit"] ≈ cr["log_density"] rtol=1e-12
                    @test all(isfinite, cr["grad"])
                end
            end
        end
    end
end

@stestset "walk innovations and bounded scales have shared endpoints" begin
    python = brm_jax_require_python()
    @testset "$label" for (label, rk) in pairs(walk_centering_models())
        rows = adaptive_centering_cells(rk)
        before = rkppl_source(rk)
        identity_before = BRM._brm_rk_binding_identity(rk, "walk-test")
        c = rk_centering_cells(rk)
        @test c.cells !== nothing
        c.cells === nothing && continue
        @test isempty(c.skipped)
        @test rkppl_source(rk) == before
        @test BRM._brm_rk_binding_identity(rk, "walk-test") == identity_before
        @test sort!(reduce(vcat, [d.rows for d in values(c.design)])) == 1:length(rows.cells)
        @test ReactiveKernelsPPL.coordinate_names(c.model.layout) ==
              ReactiveKernelsPPL.coordinate_names(rk.model.layout)
        for (key, design) in pairs(c.design)
            @test c.cells[key].target == 0.0
            @test get(c.cells[key], :coupled, false) == (design.family === :rw)
            if design.family === :rw
                @test c.cells[key].location == 0.0
                @test design.order == (label === :order2 ? 2 : 1)
                @test length(design.rows) == length(design.steps) - 1
            end
        end
        label === :mixed && @test Set(d.family for d in values(c.design)) == Set((:rw, :ranef))
        points = centering_points(rk, rows)[1:2]
        names = Tuple(unique!(Symbol[v for cell in values(c.cells)
            for v in (cell.location, cell.log_scale) if v isa Symbol]))
        query = ReactiveKernelsPPL.prepare_query(c.model, c.plan, names; exemplars=(points[1],))
        for x in points
            vals = Base.invokelatest(query, x)
            value(v) = v isa Symbol ? (length(names) == 1 ? vals : vals[findfirst(==(v), names)]) : v
            check_endpoints(c, rows, x, key -> (value(c.cells[key].location), value(c.cells[key].log_scale)))
            # Changing innovations/effects changes no endpoint: all their
            # dependencies belong to shared parameters, as Target requires.
            changed = copy(x)
            changed[[r.effect for r in rows.cells]] .+= 0.7
            @test Base.invokelatest(query, changed) == vals
        end
        python || continue
        src = jax_source(c.model, c.plan; cells=c.cells)
        plain = jax_source(rk.model, rk_bound_plan(rk))
        @test rk_bound_data(rk, src) == rk_bound_data(rk, plain)
        charts = [Dict(String(k) => control for k in keys(c.cells)) for control in (0.0, 0.4, 1.0)]
        out = brm_jax_charted_run(src.text, plain.text, rk_bound_data(rk, src), points, charts)
        # Walk positions already arrive through rk_bound_data in the plain
        # export. Adding cells must introduce no untranslated preparation.
        @test out["UNTRANSLATED"][1] == out["UNTRANSLATED"][2]
        for (x, result) in zip(points, out["points"])
            @test result["at_target"] ≈ result["plain"] rtol=1e-12
            check_endpoints(c, rows, x, key -> (result["endpoints"][String(key)]["location"],
                                                result["endpoints"][String(key)]["log_scale"]))
            for (chart, mapped) in zip(charts, result["charts"])
                @test mapped["to_model"] ≈ x rtol=1e-12 atol=1e-12
                @test mapped["roundtrip"] ≈ mapped["q"] rtol=1e-12 atol=1e-12
                jac = sum(keys(c.cells)) do key
                    n = length(c.design[key].rows)
                    -chart[String(key)] * sum(flat(result["endpoints"][String(key)]["log_scale"], n))
                end
                @test mapped["log_density"] ≈ result["plain"] + jac rtol=1e-10
                @test mapped["jit"] ≈ mapped["log_density"] rtol=1e-12
                @test all(isfinite, mapped["grad"])
                @test mapped["ad_directional"] ≈ mapped["directional"] rtol=1e-6 atol=1e-6
            end
            # A zero log-scale stand-in is an identity map for the walk.
            # The actual scale makes the centered and noncentered points differ.
            if label in (:walk, :order2)
                @test !isapprox(last(result["charts"])["q"], x; atol=1e-8, rtol=1e-8)
            end
        end
    end
end

# A single declaration also fits a one-week series with no scale and no innovations.
ReactiveKernels.@traceable function walk_scale_at(scales, index, fallback)
    index > 0 ? scales[index] : fallback
end
const optional_walk = @brm begin
    scales[1:count_sd] .~ restricted.(Normal.(0.0, prior_sd), 0.0, Inf)
    width = walk_scale_at(scales, count_sd, 1.0)
    mu ~ 0 + rw(week)
    sd(mu, rw(week)) = width
    y .~ Normal.(mu, 1.0)
end

@stestset "assigned walk scale follows the shared draw" begin
    data = (; week=collect(1:18), y=zeros(18), count_sd=1, prior_sd=0.5)
    rk = RKBRMI(optional_walk(data))
    source = rkppl_source(rk)
    names = ReactiveKernelsPPL.coordinate_names(rk.model.layout)
    c = rk_centering_cells(rk; hsgp=false)
    @test rkppl_source(rk) == source
    @test ReactiveKernelsPPL.coordinate_names(c.model.layout) == names
    @test isempty(adaptive_centering_cells(rk).cells)
    @test isempty(c.skipped)
    @test c.coverage == (total=18, in_cells=17, outside_cells=1)
    key, d = only(pairs(c.design))
    @test d.family === :rw && d.order == 1 && d.time === :week
    @test d.steps == data.week
    @test length(d.rows) == 17 && all(isnothing, d.rows)
    @test names[d.effects] == [Symbol(key, ".", i) for i in 1:17]
    @test c.cells[key].coupled && c.cells[key].location == c.cells[key].target == 0
    scale = only(findall(==(Symbol("scales.1")), names))
    prog = ReactiveKernelsPPL._chart_program(c.model, c.plan, c.cells)
    query(want) = ReactiveKernelsPPL._chart_query(prog, c.plan, want)
    endpoints = query(prog.wants.endpoints)
    to_model = query(prog.wants.to_model)
    from_model = query(prog.wants.from_model)
    density = query(prog.wants.log_density)
    plain = prepare_query(rk.model, rk_bound_plan(rk), :sampler)
    points = [collect(range(-0.2, 0.3; length=length(names))) for _ in 1:2]
    for (u, sd) in zip(points, (0.25, 1.5))
        u[scale] = log(sd)
        chart = NamedTuple{(key,)}((1.0,))
        @test Base.invokelatest(endpoints, u, chart)[key][:log_scale] ≈ log(sd)
        q = Base.invokelatest(from_model, u, chart)
        @test q[scale] == u[scale]
        @test q[d.effects] ≈ sd .* u[d.effects]
        @test Base.invokelatest(to_model, q, chart) ≈ u
        @test Base.invokelatest(density, q, chart) ≈
            Base.invokelatest(plain, u) - length(d.effects) * log(sd)
    end
    if brm_jax_require_python()
        src = jax_source(c.model, c.plan; cells=c.cells)
        original = jax_source(rk.model, rk_bound_plan(rk))
        @test rk_bound_data(rk, src) == rk_bound_data(rk, original)
        out = brm_jax_charted_run(src.text, original.text, rk_bound_data(rk, src),
            points, [Dict(String(key) => 0.4)])
        for (u, result) in zip(points, out["points"])
            @test result["at_target"] ≈ result["plain"]
            @test result["endpoints"][String(key)]["log_scale"] ≈ u[scale]
            mapped = only(result["charts"])
            @test mapped["q"][d.effects] ≈ u[d.effects] .* exp(0.4 * u[scale])
            @test mapped["to_model"] ≈ u
            @test mapped["jit"] ≈ result["plain"] - 0.4 * length(d.effects) * u[scale]
            @test mapped["ad_directional"] ≈ mapped["directional"] rtol=1e-6 atol=1e-6
        end
    end
end

@stestset "assigned walk scale with no innovations" begin
    rk = RKBRMI(optional_walk((; week=[1, 1], y=zeros(2), count_sd=0, prior_sd=0.5)))
    c = rk_centering_cells(rk)
    @test c.cells === nothing && isempty(c.design) && isempty(c.skipped)
    @test c.model === rk.model && c.plan === rk_bound_plan(rk)
    @test c.coverage == (total=0, in_cells=0, outside_cells=0)

    data = (; week=collect(1:5), y=zeros(5))
    intrinsic = RKBRMI(@brm data begin
        a ~ Normal(0, 1)
        mu ~ 0 + rw(week; sum_to_zero=true)
        sd(mu, rw(week)) = exp(a)
        y .~ Normal.(mu, 1.0)
    end)
    c = rk_centering_cells(intrinsic)
    @test c.cells === nothing && isempty(c.design) && isempty(c.skipped)
    @test c.coverage.outside_cells == c.coverage.total > 0
end

@stestset "assigned walk scale beside native rows" begin
    data = (; week=collect(1:5), y=zeros(5), g=[1, 2, 1, 2, 1])
    rk = RKBRMI(@brm data begin
        a ~ Normal(0, 1)
        u ~ 0 + (1 | g)
        mu ~ 0 + rw(week; order=2)
        sd(mu, rw(week)) = exp(a)
        y .~ Normal.(mu .+ u, 1.0)
    end)
    c = rk_centering_cells(rk)
    @test isempty(c.skipped)
    @test only(d.rows for d in c.design if d.family === :ranef) == [1, 2]
    key, d = only(kv for kv in pairs(c.design) if last(kv).family === :rw)
    @test d.order == 2 && length(d.effects) == 4 && all(isnothing, d.rows)
    x = zeros(rk.model.layout.total)
    x[only(findall(==(:a), ReactiveKernelsPPL.coordinate_names(rk.model.layout)))] = -0.7
    scale = prepare_query(c.model, c.plan, (c.cells[key].log_scale,))
    @test Base.invokelatest(scale, x) ≈ -0.7

    # This scale's derivative vanishes at zero but it still reads the group effects.
    dependent = RKBRMI(@brm data begin
        u ~ 0 + (1 | g)
        a = exp(sum(u)^2)
        mu ~ 0 + rw(week)
        sd(mu, rw(week)) = a
        y .~ Normal.(mu, 1.0)
    end)
    rejected = rk_centering_cells(dependent)
    @test only(values(rejected.design)).family === :ranef
    names = String.(ReactiveKernelsPPL.coordinate_names(dependent.model.layout))
    @test length(rejected.skipped) == 4
    @test [s.effect for s in rejected.skipped] == findall(contains("rw_mu_week.z."), names)
    @test all(s -> s.family === :rw && s.cell === s.block === nothing &&
        occursin("charted effect", s.reason), rejected.skipped)
end

# Correlated, Student-t and derived-scale blocks on toy data: a shared `|p|`
# block across two and three predictors (each term centred on its predictor's
# population summands), one centred on 0 with both terms on one predictor,
# Student-t blocks (correlated and one-term), R2D2-scaled blocks (which an
# RKBRMI builds again: its allocation's margins carry a factor level since BRM
# 0.2.543), known scales and correlation, and groupings with two columns on one
# predictor (`(1 + x | g)`, R2D2 and Student-t `(1 + x || g)`, a level's rows
# varying in `x` and `h`), whose locations are the fit on that joint design;
# and predictors sharing one population design, whose coefficients are one
# joint block's coefficients × predictors matrix, each term centred on its
# predictor's column of it.
function block_centering_models(data)
    # `M` is a numeric matrix column: its design states its width as `size(X, 2)`.
    matrix_data = merge(data, (; M=hcat(data.x, data.t)))
    (
        shared=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + x + (1 | p | g)
            b ~ 1 + factor(h) + (1 | p | g)
            y .~ Normal.(a + b, sigma)
        end),
        three=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + (1 | p | g)
            b ~ 1 + x + (1 | p | g)
            c ~ 1 + (1 | p | g)
            cor(:, p) ~ LKJCholesky(3, 2)
            y .~ Normal.(a + b + c, sigma)
        end),
        zero=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            mu ~ 0 + (1 + x | g)
            y .~ Normal.(mu, sigma)
        end),
        student=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + x + (1 | p | g)
            b ~ 1 + (1 | p | g)
            ranef(:, p) ~ TDist(4.0)
            y .~ Normal.(a + b, sigma)
        end),
        student1=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            mu ~ 1 + x + (1 | g)
            ranef(:, g) ~ TDist(4.0)
            y .~ Normal.(mu, sigma)
        end),
        r2d2=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + x + (1 | p | g)
            b ~ 1 + (1 | p | g)
            sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1, reference_scale=sigma)
            y .~ Normal.(a + b, sigma)
        end),
        # The two predictors share X but the budget gives each slope a
        # different prior scale. The rows use both slopes and the contrasts.
        r2d2joint=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + x + t + factor(h) + (1 | p | g)
            b ~ 1 + x + t + factor(h) + (1 | p | g)
            sd(:, p) ~ r2d2(mean_R2=0.4, prec_R2=3, concentration=1.2,
                            reference_scale=sigma, include=(:population, :contrasts))
            y .~ Normal.(a + b, sigma)
        end),
        # Without :contrasts, the factor still contributes its level shares.
        r2d2population=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + x + factor(h) + (1 | p | g)
            b ~ 1 + x + (1 | p | g)
            sd(:, p) ~ r2d2(reference_scale=sigma, include=:population)
            y .~ Normal.(a + b, sigma)
        end),
        # The budget over a matrix column's coefficients: the design's width
        # comes from the layout.
        r2d2matrix=RKBRMI(@brm matrix_data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + M + (1 | p | g)
            b ~ 1 + x + (1 | p | g)
            sd(:, p) ~ r2d2(reference_scale=sigma, include=:population)
            y .~ Normal.(a + b, sigma)
        end),
        r2d2slopes=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            mu ~ 1 + x + (1 + x | g)
            sd(:, g) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1, reference_scale=sigma)
            y .~ Normal.(mu, sigma)
        end),
        known=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + x + (1 | p | g)
            b ~ 1 + (1 | p | g)
            sd(:, p) = 0.5
            cor(:, p) = [1 0.3; 0.3 1]
            y .~ Normal.(a + b, sigma)
        end),
        slopes=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            mu ~ 1 + x + factor(h) + (1 + x | g)
            y .~ Normal.(mu, sigma)
        end),
        split=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            mu ~ 1 + x + factor(h) + (1 + x || g)
            ranef(:, g) ~ TDist(4.0)
            y .~ Normal.(mu, sigma)
        end),
        # `a` and `b` share the design `1 + x`, so their coefficients are one
        # joint block's coefficients × predictors matrix and each reads its
        # column (decision `1pj2p5j`); `c` keeps a component of its own.
        joint=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + x + (1 | p | g)
            b ~ 1 + x + (1 | p | g)
            c ~ 1 + factor(h) + (1 | p | g)
            y .~ Normal.(a + b + c, sigma)
        end),
        # Two predictors on one design, each with a one-term block of its own.
        joint1=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + x + (1 | g)
            b ~ 1 + x + (1 | g)
            y .~ Normal.(a + b, sigma)
        end),
    )
end

# Reconstruct the earlier-term contribution from the native rows. In this
# frame the innovations are exactly the packed draws (target zero).
function check_cross_terms(rk, rows, plain, points)
    c = rk_centering_cells(rk; cross_terms=true)
    @test keys(c.cells) == keys(plain.cells)
    @test isempty(c.skipped)
    @test c.coverage == plain.coverage
    @test ReactiveKernelsPPL.coordinate_names(c.model.layout) ==
          ReactiveKernelsPPL.coordinate_names(rk.model.layout)
    for (key, d) in pairs(c.design)
        @test d.effects == plain.design[key].effects
        @test d.rows == plain.design[key].rows
        @test !haskey(plain.cells[key], :columns)
        @test length(d.cross_terms) == d.n_terms
        @test first(d.cross_terms) === nothing
        if d.n_terms == 1
            @test c.cells[key] == plain.cells[key]
            continue
        end
        cell = c.cells[key]
        @test cell == (; plain.cells[key]..., columns=cell.columns)
        @test length(cell.columns) == d.n_terms
        @test first(cell.columns) == (;)
        b = rows.blocks[rows.cells[first(d.rows)].block]
        effects = reshape(d.effects, b.n_levels, b.n_terms)
        for k in 2:b.n_terms
            name = d.cross_terms[k]
            @test cell.columns[k] == (; centre_features=(name,))
            q = ReactiveKernelsPPL.prepare_query(c.model, c.plan, (name,))
            reads = ReactiveKernels.partition_footprint(q, zeros(c.coverage.total)).unconstrained
            @test reads !== :whole && intersect(d.effects, reads) == vec(effects[:, 1:k-1])
            for x in points
                partials = isempty(b.correlation.free) ? b.correlation.cpc : tanh.(x[b.correlation.free])
                L = BRM._adaptive_cholesky_from_cpc(identity, partials, b.n_terms)
                tau = exp(atoms_log_scale(b.log_scales[k], x))
                r = isempty(b.mixing) ? 1.0 : exp.(x[b.mixing] ./ 2)
                expected = r .* tau .* (x[effects[:, 1:k-1]] * L[k, 1:k-1])
                @test Base.invokelatest(q, x) ≈ expected atol=1e-12
            end
        end
    end
    c
end

# ---- population coefficients (snag identify-which-r-9a80767c) ----------------

# The rows of a chart's design, looked up in an inventory, are its effects.
rows_match(c, rows) = all(r === nothing || rows.cells[r].effect == i
    for d in values(c.design) for (r, i) in zip(d.rows, d.effects))

@stestset "design rows index the inventory read with the same population keyword" begin
    data = centering_data(; seed=21)
    rk = RKBRMI(@brm data begin
        sigma ~ Exponential(1.0)
        mu ~ 1 + x + t + (1 | g)
        effect(mu, Intercept) ~ Normal(0, 2)
        effect(mu, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
        y .~ Normal.(mu, sigma)
    end)
    inventory(population) =
        adaptive_centering_cells(rk; cdar_coordinates=:innovations, population)
    slopes = [r.effect for r in inventory(true).cells if r.family === :pop]
    @test length(slopes) == 2
    default = rk_centering_cells(rk)
    @test rows_match(default, inventory(false))
    # The slopes' rows come first in the native default inventory, so the ids of
    # a chart without them name other coordinates there.
    @test !rows_match(default, inventory(true))
    @test isdisjoint(slopes, only(values(default.design)).effects)
    charted = rk_centering_cells(rk; population=true)
    @test rows_match(charted, inventory(true))
    @test issubset(slopes, reduce(vcat, [d.effects for d in values(charted.design)]))
    @test isempty(default.skipped) && isempty(charted.skipped)
    @test charted.coverage.in_cells == default.coverage.in_cells + 3
end

# With `population = true` every population row is charted with its latent, the
# endpoints are the rows' map, and a random-effect term whose location reads a
# charted coefficient has that location as a centre feature. `constants` gives
# the location and log scale of the coefficients without a row, by name.
function check_population_cells(rk; constants=Dict{String,Tuple{Float64,Float64}}(),
                                cross_terms=false)
    rows = adaptive_centering_cells(rk)
    names = String.(BRM._rk_layout_coordinate_names(rk))
    before = rkppl_source(rk)
    plain = rk_centering_cells(rk; cross_terms)
    c = rk_centering_cells(rk; population=true, cross_terms)
    @test rkppl_source(rk) == before
    @test isempty(c.skipped)
    @test rows_match(c, rows)
    @test ReactiveKernelsPPL.coordinate_names(c.model.layout) ==
          ReactiveKernelsPPL.coordinate_names(rk.model.layout)
    @test sort!(Int[r for d in values(c.design) for r in d.rows if r !== nothing]) ==
          1:length(rows.cells)
    populations = Set(i for d in values(c.design) if d.family === :pop for i in d.effects)
    @test Set(names[i] for d in values(c.design) if d.family === :pop
              for (r, i) in zip(d.rows, d.effects) if r === nothing) == keys(constants)
    values_of(cell) = (cell.location, cell.log_scale, get(cell, :centre_features, ())...,
        (f for column in get(cell, :columns, ()) for f in get(column, :centre_features, ()))...)
    wanted = Tuple(unique!(Symbol[v for cell in values(c.cells) for v in values_of(cell)
                                  if v isa Symbol]))
    points = centering_points(rk, rows)[1:2]
    query = ReactiveKernelsPPL.prepare_query(c.model, c.plan, wanted; exemplars=(points[1],))
    evaluate(x) = (vals = Base.invokelatest(query, x); length(wanted) == 1 ? (vals,) : vals)
    for x in points
        expected = row_endpoints(rows, x)
        vals = evaluate(x)
        value(v) = v isa Symbol ? vals[findfirst(==(v), wanted)] : v
        # No endpoint moves with any charted effect.
        shifted = copy(x)
        for d in values(c.design)
            shifted[d.effects] .+= 0.7
        end
        moved = evaluate(shifted)
        for (key, d) in pairs(c.design)
            cell, n = c.cells[key], length(d.effects)
            loc, ls = flat(value(cell.location), n), flat(value(cell.log_scale), n)
            for v in (cell.location, cell.log_scale)
                v isa Symbol && @test moved[findfirst(==(v), wanted)] == value(v)
            end
            if d.family === :pop
                want = [r === nothing ? constants[names[i]] : expected[r]
                        for (r, i) in zip(d.rows, d.effects)]
                @test loc ≈ first.(want) atol=1e-12
                @test ls ≈ last.(want) atol=1e-12
                @test length(d.margins) == n
                @test get(cell, :coupled, false) == (n > 1)
                continue
            end
            G = n ÷ d.n_terms
            @test length(d.location_features) == d.n_terms
            for (k, name) in enumerate(d.location_features)
                at = (k - 1) * G .+ (1:G)
                reads = any(d.rows[at]) do r
                    l = rows.cells[r].location
                    l.coefficient in populations ||
                        any(t -> t.coordinate in populations, l.terms)
                end
                @test (name !== nothing) == reads
                name === nothing && continue
                @test iszero(loc[at])
                loc[at] = flat(value(name), G)
                declared = d.n_terms == 1 ? cell.centre_features :
                    cell.columns[k].centre_features
                @test first(declared) === name
                cross_terms && d.n_terms > 1 &&
                    @test declared == (name, (f for f in (d.cross_terms[k],) if f !== nothing)...)
            end
            @test loc ≈ [expected[r][1] for r in d.rows] rtol=1e-12 atol=1e-12
            @test ls ≈ [expected[r][2] for r in d.rows] rtol=1e-12 atol=1e-12
        end
    end
    # A random-effect cell keeps its rows and effects; only its spec changes.
    for (key, d) in pairs(plain.design)
        @test c.design[key].effects == d.effects
    end
    c
end

function population_cell_models(data)
    (
        # One term beside slopes under a whole-predictor budget.
        whole=(RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            mu ~ 1 + x + t + (1 | g)
            effect(mu, Intercept) ~ Normal(0, 2)
            effect(mu, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
            y .~ Normal.(mu, sigma)
        end), Dict("pop_mu.beta_pop.1" => (0.0, log(2.0)))),
        # Correlated terms, each with a feature of its own, and a constant prior
        # location in the latent.
        correlated=(RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            mu ~ 1 + x + t + (1 + x | p | g)
            effect(mu, Intercept) ~ Normal(0.5, 2)
            sd(:, p) ~ r2d2(R2=Beta(1, 1), include=(:population, :contrasts))
            y .~ Normal.(mu, sigma)
        end), Dict("pop_mu.beta_pop.1" => (0.5, log(2.0)))),
        # Contrasts are a latent of their own beside the design's coefficients.
        contrasts=(RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + x + t + factor(h) + (1 | p | g)
            b ~ 1 + x + (1 | p | g)
            effect(a, Intercept) ~ Normal(0, 2)
            effect(b, Intercept) ~ Normal(0, 2)
            sd(:, p) ~ r2d2(mean_R2=0.4, prec_R2=3, concentration=1.2,
                            reference_scale=sigma, include=(:population, :contrasts))
            y .~ Normal.(a + b, sigma)
        end), Dict("pop_a.beta_pop.1" => (0.0, log(2.0)),
                   "pop_b.beta_pop.1" => (0.0, log(2.0)))),
        # Standardized Horseshoe draws, compiled non-centred, and no groups.
        horseshoe=(RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            mu ~ 1 + x + t
            effect(mu, x) ~ Horseshoe()
            effect(mu, t) ~ Horseshoe()
            y .~ Normal.(mu, sigma)
        end), Dict{String,Tuple{Float64,Float64}}()),
    )
end

@stestset "population = true charts the coefficients with a sampled prior scale" begin
    for (label, (rk, constants)) in pairs(population_cell_models(centering_data(; seed=22)))
        @testset "$label" begin
            c = check_population_cells(rk; constants)
            label === :correlated && check_population_cells(rk; constants, cross_terms=true)
            for (key, d) in pairs(c.design)
                d.family === :pop &&
                    @test c.cells[key].target == (label === :horseshoe ? 0.0 : 1.0)
            end
        end
    end
end

# A chart cell covers a whole latent. The budget's scale of a column computed from
# parameters divides by that column's variance per draw, which gives no row, so
# the slope beside it stays outside too. Both are named with the reason.
@stestset "a coefficient left out of a population latent is reported" begin
    data = centering_data(; seed=23)
    rk = RKBRMI(@brm data begin
        a ~ Normal(0, 1)
        w = a .* x .+ t
        mu ~ 1 + x + w + (1 | g)
        effect(mu, Intercept) ~ Normal(0, 2)
        effect(mu, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
        sigma ~ Exponential(1.0)
        y .~ Normal.(mu, sigma)
    end)
    @test isempty(rk_centering_cells(rk).skipped)
    c = rk_centering_cells(rk; population=true)
    @test [d.family for d in values(c.design)] == [:ranef]
    @test all(isnothing, only(values(c.design)).location_features)
    slope, computed = sort(c.skipped; by=s -> s.effect)
    @test (slope.family, computed.family) == (:pop, :pop)
    @test (slope.name, computed.name) == ("pop_mu.beta_pop.2", "pop_mu.beta_pop.3")
    row = adaptive_centering_cells(rk).cells[slope.cell]
    @test (row.family, row.effect) == (:pop, slope.effect)
    @test occursin("also holds `pop_mu.beta_pop.3`", slope.reason)
    @test (computed.cell, computed.block) == (nothing, nothing)
    @test occursin("brm_covariate_var", computed.reason)
end

# Measure the same buffered feature and seeded pullback that a sampler uses.
# Keep preparation, compilation and the world-age boundary outside the counts.
function check_feature_storage(k::K, pullback, seed, points) where K
    g = similar(first(points))
    for x in points
        k(x)
        ReactiveKernels.ad_value_and_pullback!(pullback, g, seed, x)
        @test all(isfinite, g)
    end
    for x in points
        @test (@allocated k(x)) == 0
        @test (@allocations k(x)) == 0
        @test (@allocated ReactiveKernels.ad_value_and_pullback!(pullback, g, seed, x)) == 0
        @test (@allocations ReactiveKernels.ad_value_and_pullback!(pullback, g, seed, x)) == 0
    end
end

@stestset "column features preserve the shared block's density and gradient" begin
    data = (; g=[1, 2, 1, 3, 3, 2], y=[0.1, 0.3, -0.5, 0.0, -0.1, 0.8],
            v=[-0.1, 0.2, 0.2, 0.7, -0.4, 0.5])
    rk = RKBRMI(@brm data begin
        a ~ 1 + (1 | p | g)
        b ~ 1 + (1 | p | g)
        y .~ Normal.(a, 1)
        v .~ Normal.(b, 1)
    end)
    before = rkppl_source(rk)
    rows = adaptive_centering_cells(rk; population=false)
    points = centering_points(rk, rows)[1:2]
    c = check_cross_terms(rk, rows, rk_centering_cells(rk), points)
    @test only(values(c.design)).n_terms == 2
    @test rkppl_source(rk) == before
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    u = zeros(c.coverage.total)
    feature = only(values(c.design)).cross_terms[2]
    q = prepare_query(c.model, c.plan, (feature,); exemplars=(u,))
    k = Base.invokelatest(ReactiveKernels.prepare_nonallocating, q, u)
    @test k isa ReactiveKernels.NonAllocatingKernel
    seed = ones(3)
    pb = Base.invokelatest(ReactiveKernels.prepare_ad_pullback, k, backend, seed, u;
                           active=:unconstrained)
    Base.invokelatest(check_feature_storage, k, pb, seed, points)
    orig = prepare_sampler(rk.model, rk_bound_plan(rk), u; backend)
    aug = prepare_sampler(c.model, c.plan, u; backend)
    for x in (u, points...)
        a, ga = sampler_value_and_gradient!(orig, similar(x), x)
        b, gb = sampler_value_and_gradient!(aug, similar(x), x)
        @test isfinite(a) && all(isfinite, ga)
        @test a ≈ b atol=1e-12
        @test ga ≈ gb atol=1e-12
    end
end

function check_block_centering_models(models)
    python = brm_jax_require_python()
    @testset "$label" for (label, rk) in pairs(models)
        # The bridge charts the rows without population cells, which the
        # native wrapper adds for the R2D2 coefficients below.
        rows = adaptive_centering_cells(rk; population=false)
        label in (:r2d2joint, :r2d2population, :r2d2matrix) &&
            @test any(r -> r.family === :pop, adaptive_centering_cells(rk).cells)
        before = rkppl_source(rk)
        identity_before = BRM._brm_rk_binding_identity(rk, "block-test")
        c = rk_centering_cells(rk)
        @test c.cells !== nothing
        c.cells === nothing && continue
        @test isempty(c.skipped)
        foreach(s -> @info("skipped", s), c.skipped)
        @test rkppl_source(rk) == before
        @test BRM._brm_rk_binding_identity(rk, "block-test") == identity_before
        @test sort!(reduce(vcat, [d.rows for d in values(c.design)])) == 1:length(rows.cells)
        @test ReactiveKernelsPPL.coordinate_names(c.model.layout) ==
              ReactiveKernelsPPL.coordinate_names(rk.model.layout)
        shape = Dict{Symbol,Tuple{Int,Int}}()
        for (key, d) in pairs(c.design)
            b = rows.blocks[rows.cells[first(d.rows)].block]
            shape[key] = (b.n_levels, b.n_terms)
            @test d.family === :ranef && d.n_terms == b.n_terms && length(d.columns) == b.n_terms
            @test get(c.cells[key], :coupled, false) == false
            @test (d.mixing !== nothing) == !isempty(b.mixing)
            @test (d.correlation !== nothing) == !isempty(b.correlation.free)
            # the latent's packed order: levels within each term
            @test [rows.cells[r].effect for r in d.rows] ==
                  sort([r.effect for r in rows.cells if r.block == b.block])
        end
        terms = sort!([last(v) for v in values(shape)])
        # The joint models read a shared design's joint block, the form whose
        # coefficients the bridge reads column by column.
        label in (:joint, :joint1) && @test occursin("brm_joint_population_effects(", before)
        label in (:joint, :three) && @test terms == [3]
        label === :joint1 && @test sum(terms) == 2
        label in (:shared, :student, :r2d2, :r2d2slopes, :known, :slopes) && @test terms == [2]
        if label in (:r2d2joint, :r2d2population, :r2d2matrix)
            @test terms == [2]
            # Both predictors' terms at each of centering_data's 8 levels of g.
            @test length(rows.cells) == 2 * 8
            @test !occursin("brm_joint_population_effects(", before)
            @test all(r -> r.location.coefficient != 0, rows.cells)
            label === :r2d2matrix && @test occursin(r"size\(\w+, 2\)", before)
            @test all(r -> !isempty(r.location.terms), rows.cells)
            if label === :r2d2joint
                # Each predictor projects x and t, plus its own factor levels.
                cells = adaptive_centering_cells(rk).cells
                for p in (:a, :b)
                    projected = Set(t.coordinate for r in rows.cells for t in r.location.terms
                                    if r.margin.predictor === p)
                    budgeted = Set(c.effect for c in cells if c.family === :pop && c.binding === p)
                    @test length(budgeted) == 4
                    @test projected == budgeted
                end
            end
        end
        label in (:student1,) && @test terms == [1]
        label === :split && @test terms == [1, 1]
        label === :zero && @test only(values(c.cells)).location == 0.0
        if label in (:assigned, :linked, :unmatched)
            @test !haskey(rk.plan.columns, :w)
            @test length(c.cells) == 2
            d = only(d for d in values(c.design) if :w in d.columns)
            @test d.columns == (label === :linked ? (:w,) : (nothing, :w))
            for i in d.rows
                row = rows.cells[i]
                @test isempty(row.location.terms)
                @test iszero(row.location.coefficient) == (label === :unmatched && row.term == 2)
            end
        end
        label in (:slopes, :split) && @test all(d -> d.grouping === :g, values(c.design))
        names = Tuple(unique!(Symbol[v for cell in values(c.cells)
            for v in (cell.location, cell.log_scale) if v isa Symbol]))
        points = centering_points(rk, rows)[1:2]
        if label in (:three, :zero, :student, :known, :r2d2, :split, :joined, :joined_r2d2)
            check_cross_terms(rk, rows, c, points)
        end
        query = ReactiveKernelsPPL.prepare_query(c.model, c.plan, names; exemplars=(points[1],))
        for x in points
            vals = Base.invokelatest(query, x)
            value(v) = v isa Symbol ? (length(names) == 1 ? vals : vals[findfirst(==(v), names)]) : v
            check_endpoints(c, rows, x, key -> (value(c.cells[key].location),
                                                value(c.cells[key].log_scale)))
            # The endpoints read shared parameters only: changing the blocks'
            # effects changes none of them, as Target requires.
            changed = copy(x)
            changed[[r.effect for r in rows.cells]] .+= 0.7
            @test Base.invokelatest(query, changed) == vals
            # A correlated or Student-t block's log scales are levels × terms.
            for (key, d) in pairs(c.design)
                (last(shape[key]) > 1 || d.mixing !== nothing) &&
                    @test size(value(c.cells[key].log_scale)) == shape[key]
            end
        end
        python || continue
        src = jax_source(c.model, c.plan; cells=c.cells)
        plain = jax_source(rk.model, rk_bound_plan(rk))
        inputs = rk_bound_data(rk, src)
        @test inputs == rk_bound_data(rk, plain)
        charts = [Dict(String(k) => 0.0 for k in keys(c.cells)),
                  Dict(String(k) => 1.0 for k in keys(c.cells)),
                  Dict(String(k) => reshape(collect(range(0.1, 0.9; length=prod(shape[k]))),
                                           shape[k]...) for k in keys(c.cells))]
        out = brm_jax_charted_run(src.text, plain.text, inputs, points, charts)
        @test out["UNTRANSLATED"][1] == out["UNTRANSLATED"][2]
        for (x, r) in zip(points, out["points"])
            @test r["at_target"] ≈ r["plain"] rtol=1e-12
            check_endpoints(c, rows, x, key -> (r["endpoints"][String(key)]["location"],
                                                r["endpoints"][String(key)]["log_scale"]))
            for (chart, cr) in zip(charts, r["charts"])
                @test cr["to_model"] ≈ x rtol=1e-12 atol=1e-12
                @test cr["roundtrip"] ≈ cr["q"] rtol=1e-12 atol=1e-12
                jac = sum(keys(c.cells)) do key
                    n = prod(shape[key])
                    -sum(flat(chart[String(key)], n) .*
                         flat(r["endpoints"][String(key)]["log_scale"], n))
                end
                @test cr["log_density"] ≈ r["plain"] + jac rtol=1e-10
                @test cr["jit"] ≈ cr["log_density"] rtol=1e-12
                @test all(isfinite, cr["grad"])
                @test cr["ad_directional"] ≈ cr["directional"] rtol=1e-6 atol=1e-6
            end
        end
    end
end

@stestset "random slopes on model values" begin
    data = centering_data(; seed=11)
    check_block_centering_models((;
        # A slope can multiply another block's output. Its location must
        # still read only the matching population coefficient, even beside
        # other population terms. Exercise both ways of naming that output.
        assigned=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + t + (1 | source | g)
            w = exp.(a)
            mu ~ 1 + x + w + factor(h) + (1 + w | response | g)
            y .~ Normal.(mu, sigma)
        end),
        linked=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            log(w) ~ 1 + t + (1 | source | g)
            mu ~ 0 + w + (0 + w | response | g)
            y .~ Normal.(mu, sigma)
        end),
        # Only the intercept has a population coefficient.
        unmatched=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            a ~ 1 + t + (1 | source | g)
            w = exp.(a)
            mu ~ 1 + (1 + w | response | g)
            y .~ Normal.(mu, sigma)
        end),
    ))
end

@stestset "correlated, Student-t and derived-scale blocks" begin
    check_block_centering_models(block_centering_models(centering_data(; seed=11)))
end

# One `|p|` block over predictors on different row sets, each reading its
# levels through its own grouping column with the same labels: one block over
# the columns' joint labels (snag rk-centering-cel-c3d0e188). Before, the chart
# skipped every cell ("its terms read different level indices"). `b_g` names
# fewer labels than `a_g` and `c_g`, and `b` has no intercept. The native rows
# project nothing on a joined block's levels, so every term is centred on its
# matched coefficient at every level: the intercept, the slope of `(1 + x | …)`,
# or 0 for `b`.
function joined_centering_data(; seed=7)
    rng = Xoshiro(seed)
    labels = string.("p", 1:6)
    na, nb, nc = 30, 18, 24
    (; a_g=rand(rng, labels, na), b_g=rand(rng, labels[1:4], nb), c_g=rand(rng, labels, nc),
       xa=randn(rng, na), xb=randn(rng, nb), xc=randn(rng, nc),
       ya=Int.(rand(rng, na) .< 0.5), yb=randn(rng, nb), yc=randn(rng, nc))
end

function joined_centering_models(data)
    (
        joined=RKBRMI(@brm data begin
            sb ~ Exponential(1.0)
            sc ~ Exponential(1.0)
            a ~ 1 + xa + (1 | p | a_g)
            b ~ 0 + xb + (1 | p | b_g)
            c ~ 1 + xc + (1 | p | c_g)
            cor(:, p) ~ LKJCholesky(3, 4.0)
            ya .~ BernoulliLogit.(a)
            yb .~ Normal.(b, sb)
            yc .~ Normal.(c, sc)
        end),
        joined_slopes=RKBRMI(@brm data begin
            sb ~ Exponential(1.0)
            a ~ 1 + xa + (1 + xa | p | a_g)
            b ~ 1 + xb + (1 | p | b_g)
            ya .~ BernoulliLogit.(a)
            yb .~ Normal.(b, sb)
        end),
        joined_student=RKBRMI(@brm data begin
            sb ~ Exponential(1.0)
            a ~ 1 + xa + (1 | p | a_g)
            b ~ 1 + xb + (1 | p | b_g)
            ranef(:, p) ~ TDist(4.0)
            ya .~ BernoulliLogit.(a)
            yb .~ Normal.(b, sb)
        end),
        joined_r2d2=RKBRMI(@brm data begin
            sb ~ Exponential(1.0)
            sc ~ Exponential(1.0)
            a ~ 1 + xa + (1 | p | a_g)
            b ~ 1 + xb + (1 | p | b_g)
            c ~ 1 + xc + (1 | p | c_g)
            effect(a, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
            effect(b, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
            effect(c, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
            ya .~ BernoulliLogit.(a)
            yb .~ Normal.(b, sb)
            yc .~ Normal.(c, sc)
        end),
    )
end

@stestset "a shared block over predictors on different row sets" begin
    data = joined_centering_data()
    models = joined_centering_models(data)
    for (label, rk) in pairs(models)
        # The rows the bridge charts: without the population cells the native
        # wrapper adds for `joined_r2d2`'s R2D2 slopes.
        rows = adaptive_centering_cells(rk; population=false)
        c = rk_centering_cells(rk)
        @test c.cells !== nothing
        c.cells === nothing && continue
        d = only(values(c.design))
        # Each term reads its own predictor's level index into the joint table.
        group_of = (; a=:a_g, b=:b_g, c=:c_g)
        @test d.level_indices ==
              Tuple(Symbol(group_of[m.predictor], "_level") for m in d.margins)
        @test d.level_index === nothing
        # A whole-predictor budget leaves each population intercept outside
        # the allocation. Only `b` of `joined` lacks a matching intercept.
        @test all(r -> isempty(r.location.terms), rows.cells)
        centred_on_zero = label === :joined ? [:b] : Symbol[]
        if label === :joined_r2d2
            names = String.(BRM._rk_layout_coordinate_names(rk))
            @test all(r -> names[r.location.coefficient] ==
                      "pop_$(r.margin.predictor).beta_pop.1", rows.cells)
        end
        @test sort!(unique([r.margin.predictor for r in rows.cells
                            if r.location.coefficient == 0])) == centred_on_zero
    end
    check_block_centering_models(models)
end

# Grouped HSGP terms (`hsgp(t; by = h)`) on toy data. A term's levels share its
# `sd` and length scale, so its weights, levels × basis functions, are one cell
# centred on 0 whose log scale in every level is the term's spectral scales:
# a named predictor with stated priors beside a random-effect block, beside an
# ungrouped term, an anchored and clamped basis with a stated boundary factor,
# two axes with a length scale each, and two independent grouped terms.
function grouped_hsgp_models(data)
    (
        named=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            eta ~ 1 + x + (1 | g)
            curve ~ 0 + hsgp(t; k=4, by=h)
            length_scale(curve, hsgp(t)) ~ Uniform(0.2, 4.0)
            sd(curve, hsgp(t)) ~ Normal(0.0, 1.0)
            y .~ Normal.(eta + curve, sigma)
        end),
        beside=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            mu ~ 1 + hsgp(x; k=3) + hsgp(t; k=4, by=h)
            y .~ Normal.(mu, sigma)
        end),
        anchored=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            curve ~ 0 + hsgp(t; k=4, c=1.5, by=h, extrapolate=:clamp, anchor=0.0)
            mu ~ 1
            y .~ Normal.(mu .+ curve, sigma)
        end),
        two_axes=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            mu ~ 1 + hsgp(t, x; k=(3, 2), c=(1.5, 1.5), iso=false, by=h)
            y .~ Normal.(mu, sigma)
        end),
        paired=RKBRMI(@brm data begin
            sigma ~ Exponential(1.0)
            mu ~ 1 + hsgp(x; k=3, by=g) + hsgp(t; k=4, by=h)
            y .~ Normal.(mu, sigma)
        end),
    )
end

# A covered latent's shape: levels × terms for a block, levels × basis
# functions for a grouped HSGP term, one entry per row otherwise.
function latent_shape(c, rows, key)
    d = c.design[key]
    d.family === :ranef &&
        return (rows.blocks[rows.cells[first(d.rows)].block].n_levels, d.n_terms)
    G = d.family === :hsgp && d.group !== nothing ?
        length(unique(rows.cells[r].level_index for r in d.rows)) : 0
    G == 0 ? (length(d.rows),) : (G, length(d.rows) ÷ G)
end

@stestset "grouped HSGP basis weights" begin
    data = centering_data(; seed=13)
    python = brm_jax_require_python()
    @testset "$label" for (label, rk) in pairs(grouped_hsgp_models(data))
        rows = adaptive_centering_cells(rk)
        before = rkppl_source(rk)
        identity_before = BRM._brm_rk_binding_identity(rk, "grouped-hsgp-test")
        c = rk_centering_cells(rk)
        @test c.cells !== nothing
        c.cells === nothing && continue
        @test isempty(c.skipped)
        foreach(s -> @info("skipped", s), c.skipped)
        @test rkppl_source(rk) == before
        @test BRM._brm_rk_binding_identity(rk, "grouped-hsgp-test") == identity_before
        @test sort!(reduce(vcat, [d.rows for d in values(c.design)])) == 1:length(rows.cells)
        @test ReactiveKernelsPPL.coordinate_names(c.model.layout) ==
              ReactiveKernelsPPL.coordinate_names(rk.model.layout)
        shape = Dict(key => latent_shape(c, rows, key) for key in keys(c.design))
        grouped = [key for (key, d) in pairs(c.design) if d.family === :hsgp && d.group !== nothing]
        groups = label === :paired ? [:g, :h] : [:h]
        @test sort([c.design[key].group for key in grouped]) == groups
        for key in grouped
            d = c.design[key]
            cells = rows.cells[d.rows]
            G = length(unique(data[d.group]))
            B = last(shape[key])
            @test first(shape[key]) == G && G * B == length(d.rows)
            @test d.levels isa Symbol
            @test all(r -> rows.blocks[r.block].term == d.term, cells)
            @test startswith(String(key), string(d.term, "."))
            @test c.cells[key].location == 0.0 && c.cells[key].target == 0.0
            # a grouped term's weights are coupled within each level, as an
            # ungrouped term's are
            @test c.cells[key].coupled === true
            # one basis block per level; the rows in the latent's packed
            # order, levels within each basis function
            @test length(unique(r.block for r in cells)) == G
            @test [r.effect for r in cells] == sort([r.effect for r in cells])
            @test [r.level_index for r in cells] == repeat(1:G, B)
            @test [r.term for r in cells] == repeat(1:B; inner=G)
        end
        label === :beside && @test count(d -> d.family === :hsgp, values(c.design)) == 2
        label === :named && @test Set(d.family for d in values(c.design)) == Set((:hsgp, :ranef))
        names = Tuple(unique!(Symbol[v for cell in values(c.cells)
            for v in (cell.location, cell.log_scale) if v isa Symbol]))
        points = centering_points(rk, rows)
        query = ReactiveKernelsPPL.prepare_query(c.model, c.plan, names; exemplars=(points[1],))
        for x in points
            vals = Base.invokelatest(query, x)
            value(v) = v isa Symbol ? (length(names) == 1 ? vals : vals[findfirst(==(v), names)]) : v
            check_endpoints(c, rows, x, key -> (value(c.cells[key].location),
                                                value(c.cells[key].log_scale)))
            for key in grouped
                ls = value(c.cells[key].log_scale)
                @test size(ls) == shape[key]
                @test all(ls[g, :] == ls[1, :] for g in 2:size(ls, 1))
            end
            # The endpoints read shared parameters only: changing the weights
            # and effects changes none of them, as Target requires.
            changed = copy(x)
            changed[[r.effect for r in rows.cells]] .+= 0.7
            @test Base.invokelatest(query, changed) == vals
        end
        python || continue
        src = jax_source(c.model, c.plan; cells=c.cells)
        plain = jax_source(rk.model, rk_bound_plan(rk))
        inputs = rk_bound_data(rk, src)
        @test inputs == rk_bound_data(rk, plain)
        charts = [Dict(String(k) => 0.0 for k in keys(c.cells)),
                  Dict(String(k) => 1.0 for k in keys(c.cells)),
                  Dict(String(k) => reshape(collect(range(0.1, 0.9; length=prod(shape[k]))),
                                           shape[k]...) for k in keys(c.cells))]
        out = brm_jax_charted_run(src.text, plain.text, inputs, points, charts)
        @test out["UNTRANSLATED"][1] == out["UNTRANSLATED"][2]
        for key in keys(c.cells)
            @test out["layout"][String(key)]["dims"] == collect(shape[key])
        end
        for (x, r) in zip(points, out["points"])
            @test r["at_target"] ≈ r["plain"] rtol=1e-12
            check_endpoints(c, rows, x, key -> (r["endpoints"][String(key)]["location"],
                                                r["endpoints"][String(key)]["log_scale"]))
            for (chart, cr) in zip(charts, r["charts"])
                @test cr["to_model"] ≈ x rtol=1e-12 atol=1e-12
                @test cr["roundtrip"] ≈ cr["q"] rtol=1e-12 atol=1e-12
                jac = sum(keys(c.cells)) do key
                    n = prod(shape[key])
                    -sum(flat(chart[String(key)], n) .*
                         flat(r["endpoints"][String(key)]["log_scale"], n))
                end
                @test cr["log_density"] ≈ r["plain"] + jac rtol=1e-10
                @test cr["jit"] ≈ cr["log_density"] rtol=1e-12
                @test all(isfinite, cr["grad"])
                @test cr["ad_directional"] ≈ cr["directional"] rtol=1e-6 atol=1e-6
            end
        end
    end
end

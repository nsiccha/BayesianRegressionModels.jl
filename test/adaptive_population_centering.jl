# Population-coefficient cells of `adaptive_centering_problem` (snag
# adaptive-centrin-fe1c24fa, decision 0ff037u): a population coefficient whose
# prior scale is a parameter (an R2D2 budget, `Normal(m, s)` with a sampled `s`,
# a Horseshoe `lambda * tau`) is one adaptive cell on SBBRMI and RKBRMI, on by
# default; `population = false` keeps the emitted frame.
#
# Checked here:
# - which coefficients get a cell, with which location, frame and label, and
#   that a constant or data scale gets none;
# - each compiled scale against the scale the backend's own model computes
#   (Stan's transformed parameters on SBBRMI; on RKBRMI the SBBRMI scale of the
#   same model at the same coordinate values, both layouts naming them alike);
# - the wrapped map against an independent reference: the `population = false`
#   wrapper at the coordinates the cells' own pair maps
#   `t*m + (u - c*m) * s^(t - c)` produce, so a random-effect cell centred on a
#   coefficient that is itself a cell reads its model value; its log density,
#   Enzyme gradient (against finite differences) and inverse;
# - the learned order, the controls report, `:midpoint`, the pair order, and a
#   short checkpointed and resumed WarmupHMC run on each backend;
# - beside a model-valued column (a gathered latent field under the same R2D2
#   budget) the data column's slope stays a cell and the field's loading keeps
#   its emitted frame with its reason; a predictor whose coefficients' prior
#   families differ is named in the warning.
#
#     julia --project=test test/adaptive_population_centering.jl [testset filter...]
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, Distributions, Random
using StanBlocks, BridgeStan
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems, WarmupHMC
using DifferentiationInterface: AutoEnzyme
using Serialization: deserialize
const BRM = BayesianRegressionModels
const AC_EXT = Base.get_extension(BRM, :BayesianRegressionModelsWarmupHMCExt)
include(joinpath(@__DIR__, "testset_filter.jl"))

const AD = AutoEnzyme(; mode=Enzyme.Reverse)

function population_data(; G=12, n=240, seed=20261219)
    rng = Xoshiro(seed)
    g = rand(rng, 1:G, n)
    x1, x2, x3, x4, x5 = (randn(rng, n) for _ in 1:5)
    z = randn(rng, G)[g]
    f = rand(rng, ["a", "b", "c", "d"], n)
    (; g, x1, x2, x3, x4, x5, z, f, ya=rand(rng, 0:1, n), yc=rand(rng, 0:1, n),
       yb=randn(rng, n))
end
const DATA = population_data()

# The reporter's shape (SBBRMI only: RKBRMI takes a literal or data scale in
# `Normal(m, s)`): two predictors whose R2D2 slopes sit beside a shared
# correlated block, and a third whose slopes share a sampled scale.
reporter(d) = @brm d begin
    a_lp ~ 1 + x1 + x2 + x3 + (1 | p | g)
    effect(a_lp, :) ~ r2d2(R2 = Beta(1, 1), alpha = 0.5)
    c_lp ~ 1 + x1 + x3 + (1 | p | g)
    effect(c_lp, :) ~ r2d2(R2 = Beta(1, 1), alpha = 0.5)
    cor(:, p) ~ LKJCholesky(2, 4)
    s ~ Exponential(1)
    b_lp ~ 1 + x4 + x5 + (1 | g)
    effect(b_lp, x4) ~ Normal(0, s)
    effect(b_lp, x5) ~ Normal(0, s)
    sigma ~ Exponential(1)
    ya .~ BernoulliLogit.(a_lp)
    yc .~ BernoulliLogit.(c_lp)
    yb .~ Normal.(b_lp, sigma)
end

# Both backends: R2D2 slopes, and Horseshoe slopes (non-centred, `t = 0`).
r2d2_horseshoe(d) = @brm d begin
    a_lp ~ 1 + x1 + x2 + x3 + (1 | p | g)
    effect(a_lp, :) ~ r2d2(R2 = Beta(1, 1), alpha = 0.5)
    c_lp ~ 1 + x1 + x3 + (1 | p | g)
    effect(c_lp, :) ~ r2d2(R2 = Beta(1, 1), alpha = 0.5)
    cor(:, p) ~ LKJCholesky(2, 4)
    b_lp ~ 1 + x4 + x5
    effect(b_lp, x4) ~ Horseshoe()
    effect(b_lp, x5) ~ Horseshoe()
    sigma ~ Exponential(1)
    ya .~ BernoulliLogit.(a_lp)
    yc .~ BernoulliLogit.(c_lp)
    yb .~ Normal.(b_lp, sigma)
end

# Both backends: a whole-predictor budget over a numeric column, a group-level
# column (which the random intercept's location projects) and a factor.
whole(d) = @brm d begin
    mu ~ 1 + x1 + z + f + (1 | g)
    effect(mu, :) ~ r2d2(R2 = Beta(1, 1), alpha = 0.5)
    sigma ~ Exponential(1)
    yb .~ Normal.(mu, sigma)
end

# Both backends: one joint budget over a correlated block and the coefficients,
# whose slope cell centres the block's slope cells.
joint(d) = @brm d begin
    mu ~ 1 + x1 + z + (1 + x1 | p | g)
    sd(:, p) ~ r2d2(R2 = Beta(1, 1), include = (:population, :contrasts))
    sigma ~ Exponential(1)
    yb .~ Normal.(mu, sigma)
end

# SBBRMI only: `Normal(m, s)` with a sampled `s`, a prior location the slope
# cell (and through it the random slopes) is centred on, a quotient scale and a
# `factor(f)` categorical (its own coefficient block on SBBRMI).
normal_scale(d) = @brm d begin
    s ~ Exponential(1)
    mu ~ 1 + x1 + z + factor(f) + (1 + x1 | g)
    effect(mu, x1) ~ Normal(0.3, s)
    effect(mu, z) ~ Normal(0, s / 2)
    effect(mu, f) ~ Normal(0, s)
    sigma ~ Exponential(1)
    yb .~ Normal.(mu, sigma)
end

# A scale with other bounds (`Uniform(0.1, 2)`: a bounded atom), and a power of
# sampled positives (SBBRMI only).
bounded_scale(d) = @brm d begin
    s ~ Uniform(0.1, 2)
    t ~ Exponential(1)
    mu ~ 1 + x1 + x2 + (1 | g)
    effect(mu, x1) ~ Normal(0, s)
    effect(mu, x2) ~ Normal(0, s * t^2)
    sigma ~ Exponential(1)
    yb .~ Normal.(mu, sigma)
end

# No sampled scale: no population cell.
constant(d) = @brm d begin
    mu ~ 1 + x1 + (1 | g)
    effect(mu, x1) ~ Normal(0, 2)
    sigma ~ Exponential(1)
    yb .~ Normal.(mu, sigma)
end

# A whole-predictor R2D2 budget over a data column and a gathered latent field
# (a grouped HSGP with no likelihood, read as a term; brm-use: shared latent
# fields). The field's scale divides by its variance over the rows, computed per
# draw, so its loading keeps its emitted frame; the data column's slope is a
# cell, and the random intercepts read it.
function field_data(; seed=20261220)
    rng = Xoshiro(seed)
    G, D = 4, 8
    grid_g = repeat(string.("g", 1:G); inner=D)
    grid_day = repeat(collect(range(-1.0, 1.0; length=D)), G)
    pos = sort(randperm(rng, G * D)[1:24])
    (; grid_g, grid_day, pos, g=grid_g[pos], x=randn(rng, 24), y=randn(rng, 24))
end
const FIELD_DATA = field_data()
field_r2d2(d) = @brm d begin
    f ~ 0 + hsgp(grid_day; k=4, c=1.5, by=grid_g)
    sd(f, hsgp(grid_day)) = 1.0
    f_g = f[pos]
    mu ~ 1 + x + f_g + (1 | g)
    effect(mu, :) ~ r2d2(R2=Beta(1, 1), tau_bsv=0.5, alpha=1)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end

# One bounded coefficient beside sampled-scale ones (SBBRMI only; RKBRMI takes
# a literal or data scale in `Normal(m, s)`): the families differ, so SBBRMI
# emits one prior model over the coefficients, which gives no cells and is named
# in the warning.
partly_bounded(d) = @brm d begin
    s ~ Exponential(1)
    mu ~ 1 + x1 + x2 + x3 + (1 | g)
    effect(mu, x1) ~ Normal(0, s)
    effect(mu, x2) ~ Normal(0, s)
    effect(mu, x3) ~ restricted(Normal(0, 1); lower=0)
    sigma ~ Exponential(1)
    yb .~ Normal.(mu, sigma)
end
fixture_data(name) = name === :field_r2d2 ? FIELD_DATA : DATA

const SB_CACHE = Dict{Symbol,Any}()
function sb_fixture(name)
    get!(SB_CACHE, name) do
        sb = SBBRMI(getfield(@__MODULE__, name)(fixture_data(name)); total_groups=(),
                    mod=@__MODULE__)
        problem = StanBlocks.stan_instantiate(sb)
        names = BRM._brm_stan_param_unc_names(problem.model)
        (; sb, problem, names, cells=BRM._adaptive_population_cells(sb, names))
    end
end
const RK_CACHE = Dict{Symbol,Any}()
function rk_fixture(name)
    get!(RK_CACHE, name) do
        rk = RKBRMI(getfield(@__MODULE__, name)(fixture_data(name)))
        problem = rk_logdensity_problem(rk; ad_backend=AD)
        layout = BRM._rk_adaptive_layout(rk, BRM._rk_layout_coordinate_names(rk))
        (; rk, problem, names=layout.names,
           cells=BRM._rk_adaptive_population_cells(rk, layout))
    end
end

cell_summary(cells, names) = [(b.ranef.binding, only(b.ranef.levels),
    names[only(b.effects)], b.target_c, only(b.offset)) for b in cells.blocks]
cell_scale(x, b) = exp(BRM._adaptive_log_scale(x, b.table, 1))

# Controls set by coordinate, so wrappers with different pair sets agree.
control_of(i) = 0.15 + 0.7 * mod(i * 0.6180339887, 1.0)
function set_controls!(wrapped, f)
    ir = WarmupHMC.reparametrizer(wrapped)
    state = first(ir.pairs).second.args[1].state
    ir.pairs .= [i => WarmupHMC.Reparametrization(v.target,
        WarmupHMC.PartiallyCentered(f(i)), v.args...) for (i, v) in ir.pairs]
    AC_EXT._sync_sources!(state, ir)
    ir
end
fd_gradient(problem, x; h=1e-5) = [begin
    p, m = copy(x), copy(x); p[i] += h; m[i] -= h
    (LogDensityProblems.logdensity(problem, p) - LogDensityProblems.logdensity(problem, m)) / 2h
end for i in eachindex(x)]
start_point(n; shift=0.0) = 0.6 .* sin.((1:n) .+ shift) .+ 0.1 .* cos.(3 .* (1:n))

# The wrapper with cells against the one without at each cell's mapped value.
function check_against_reference(model, problem, blocks, n)
    with = adaptive_centering_problem(model, problem, AD; block_means=false)
    without = adaptive_centering_problem(model, problem, AD; block_means=false, population=false)
    pop = [only(b.effects) for b in blocks]
    ir = WarmupHMC.reparametrizer(with)
    @test first.(ir.pairs)[1:length(pop)] == pop
    @test first.(WarmupHMC.reparametrizer(without).pairs) == first.(ir.pairs)[length(pop)+1:end]
    # At the compiled frame (every control at its target) the wrapper is the
    # plain density.
    x = start_point(n)
    @test LogDensityProblems.logdensity_and_gradient(with, x) ==
        LogDensityProblems.logdensity_and_gradient(problem, x)
    for shift in (0.0, 1.7)
        x = start_point(n; shift)
        f = i -> control_of(i + 7 * shift)
        set_controls!(with, f)
        ir_without = set_controls!(without, f)
        mapped = copy(x)
        logjac = 0.0
        for b in blocks
            i = only(b.effects)
            log_s, m, t, c = log(cell_scale(x, b)), only(b.offset), b.target_c, f(i)
            mapped[i] = t * m + (x[i] - c * m) * exp(log_s * (t - c))
            logjac += log_s * (t - c)
        end
        ljac, y = ir(x)
        reference_ljac, reference = ir_without(mapped)
        @test y ≈ reference atol=1e-12
        @test ljac ≈ reference_ljac + logjac atol=1e-10
        lp, gradient = LogDensityProblems.logdensity_and_gradient(with, x)
        @test lp ≈ ljac + LogDensityProblems.logdensity(problem, y) atol=1e-10
        @test gradient ≈ fd_gradient(with, x) rtol=1e-6 atol=1e-6
        inverse_ljac, back = WarmupHMC._inverse_with_logabsdet_jacobian(ir, y)
        @test back ≈ x atol=1e-12
        @test inverse_ljac ≈ -ljac atol=1e-10
    end
    with
end

# The learned order with cells: the per-pair wrapper's map in the declared
# order, and an exact inverse, density and gradient in a permuted one.
function check_learned(model, problem, n)
    declared = adaptive_centering_problem(model, problem, AD; block_means=false)
    learned = adaptive_centering_problem(model, problem, AD; block_means=false, ranef_order=:learned)
    il = WarmupHMC.reparametrizer(learned)
    @test il isa AC_EXT.BRMOrderedCenteringReparametrization
    x = start_point(n)
    ir = set_controls!(declared, i -> 0.4)
    WarmupHMC.restore_reparam_controls!(il, fill(0.4, length(ir.pairs)))
    @test all(o -> all(==(1:size(o, 1)), eachcol(o)), il.orders)
    ljac, y = il(x)
    declared_ljac, declared_y = ir(x)
    @test y ≈ declared_y atol=1e-12
    @test ljac ≈ declared_ljac atol=1e-10
    ir = set_controls!(declared, control_of)
    WarmupHMC.restore_reparam_controls!(il, [last(p).source.c for p in ir.pairs])
    @test any(o -> any(col -> col != 1:length(col), eachcol(o)), il.orders)
    ljac, y = il(x)
    inverse_ljac, back = WarmupHMC.InverseFunctions.inverse(il)(y)
    @test back ≈ x atol=1e-12
    @test inverse_ljac ≈ -ljac atol=1e-10
    lp, gradient = LogDensityProblems.logdensity_and_gradient(learned, x)
    @test lp ≈ ljac + LogDensityProblems.logdensity(problem, y) atol=1e-10
    @test gradient ≈ fd_gradient(learned, x) rtol=1e-6 atol=1e-6
    # In the declared order, the same frame and so the same per-cell scores.
    WarmupHMC.restore_reparam_controls!(il, fill(0.4, length(ir.pairs)))
    set_controls!(declared, i -> 0.4)
    frame = AC_EXT._ordered_frame(il, x, -x)
    declared_frame = AC_EXT._centering_frame(first(ir.pairs).second.args[1].state, x, -x)
    for field in fieldnames(typeof(frame))
        @test getfield(frame, field) ≈ getfield(declared_frame, field) atol=1e-12
    end
end

@stestset "SBBRMI: which coefficients get a cell" begin
    f = sb_fixture(:reporter)
    @test isempty(f.cells.unsupported)
    @test cell_summary(f.cells, f.names) == [
        (:a_lp, :x1, "pop_a_lp_beta_pop.2", 1.0, 0.0),
        (:a_lp, :x2, "pop_a_lp_beta_pop.3", 1.0, 0.0),
        (:a_lp, :x3, "pop_a_lp_beta_pop.4", 1.0, 0.0),
        (:c_lp, :x1, "pop_c_lp_beta_pop.2", 1.0, 0.0),
        (:c_lp, :x3, "pop_c_lp_beta_pop.3", 1.0, 0.0),
        (:b_lp, :x4, "pop_b_lp_beta_pop.2", 1.0, 0.0),
        (:b_lp, :x5, "pop_b_lp_beta_pop.3", 1.0, 0.0)]
    f = sb_fixture(:normal_scale)
    @test isempty(f.cells.unsupported)
    summary = cell_summary(f.cells, f.names)
    @test [s[2] for s in summary] == [:x1, :z, Symbol("f[b]"), Symbol("f[c]"), Symbol("f[d]")]
    @test [s[5] for s in summary] == [0.3, 0.0, 0.0, 0.0, 0.0]
    @test all(s -> s[4] == 1.0, summary)
    f = sb_fixture(:r2d2_horseshoe)
    summary = cell_summary(f.cells, f.names)
    hs = filter(s -> s[1] === :b_lp, summary)
    @test [s[2] for s in hs] == [:x4, :x5]
    @test all(s -> s[4] == 0.0 && endswith(s[3], "_raw"), hs)
    f = sb_fixture(:whole)
    @test [s[2] for s in cell_summary(f.cells, f.names)] ==
        [:x1, :z, :f_lvl_2, :f_lvl_3, :f_lvl_4]
    f = sb_fixture(:joint)
    @test [s[2] for s in cell_summary(f.cells, f.names)] == [:x1, :z]
    f = sb_fixture(:bounded_scale)
    @test [s[2] for s in cell_summary(f.cells, f.names)] == [:x1, :x2]
    s1, s2 = (only(b.scales) for b in f.cells.blocks)
    @test isempty(s1.linear) && only(s1.bounded)[3:4] == (0.1, 2.0)
    @test length(s2.linear) == 1 && only(s2.bounded)[1] == 1.0
    @test isempty(sb_fixture(:constant).cells.blocks)
end

@stestset "SBBRMI: compiled scales are the scales Stan computes" begin
    rng = Xoshiro(3)
    # Stan's value of each cell's prior scale: `v(name)` reads a constrained or
    # transformed parameter, `k(b)` the cell's column of its predictor's design.
    r2d2(b, v, k) = v("r2d2_$(b.ranef.binding)_beta_scale.$(k(b))")
    # The predictor's two Horseshoe coefficients share one global scale.
    horseshoe(b, v, raw) = v(replace(raw, r"_raw$" => "_lambda")) *
                           v("pop_$(b.ranef.binding)_hs_tau")
    for (name, expected) in (
            (:reporter, (b, v, k, raw) -> b.ranef.binding === :b_lp ? v("s") : r2d2(b, v, k)),
            (:whole, (b, v, k, raw) -> r2d2(b, v, k)),
            (:normal_scale, (b, v, k, raw) -> only(b.ranef.levels) === :z ? v("s") / 2 : v("s")),
            (:bounded_scale, (b, v, k, raw) -> only(b.ranef.levels) === :x1 ? v("s") :
                v("s") * v("t")^2),
            (:r2d2_horseshoe, (b, v, k, raw) -> b.ranef.binding === :b_lp ?
                horseshoe(b, v, raw) : r2d2(b, v, k)))
        f = sb_fixture(name)
        names = BridgeStan.param_names(f.problem.model; include_tp=true)
        columns = Dict(lp => BRM.popcoefnames(f.sb.parent, lp)
                       for lp in unique(b.ranef.binding for b in f.cells.blocks))
        k(b) = only(findall(==(only(b.ranef.levels)), columns[b.ranef.binding]))
        for _ in 1:4
            x = 0.8 .* randn(rng, length(f.names))
            constrained = BridgeStan.param_constrain(f.problem.model, x; include_tp=true)
            v(n) = constrained[only(findall(==(n), names))]
            for b in f.cells.blocks
                @test cell_scale(x, b) ≈ expected(b, v, k, f.names[only(b.effects)]) rtol=1e-12
            end
        end
    end
end

# A provider can implement the same reference scale through several kernels.
# The depth of its definitions must not change which coefficients get cells.
scale_eight(s) = s
scale_nine(s) = s
function BRM._rk_callable_source!(definitions, bindings, entry,
        f::Union{typeof(scale_eight),typeof(scale_nine)})
    depth = f === scale_eight ? 8 : 9
    helper(i) = i == 1 ? entry : Symbol(entry, "_h", i)
    for i in depth:-1:1
        rhs = i == depth ? :(t * 1.0) : Expr(:call, helper(i + 1), :t)
        push!(definitions, :(ReactiveKernels.@kernel $(helper(i))(t) = begin
            return $rhs
        end))
    end
    :done
end

function reference_model(f)
    data = (; x=[-0.8, 0.2, 0.4, 0.7, 1.3, -1.0], g=[1, 1, 2, 2, 3, 3],
            y=[0.1, 0.2, -0.5, 0.4, -0.2, 0.3])
    reference = isnothing(f) ? :sigma : :refscale
    assignment = isnothing(f) ? () : (:(refscale = $f(sigma)),)
    RKBRMI(brm(data, quote
        sigma ~ Exponential(1.0)
        $(assignment...)
        mu ~ 1 + x + (1 | p | g)
        effect(mu, Intercept) ~ Normal(0.0, 2.0)
        sd(:, p) ~ r2d2(mean_R2=0.4, prec_R2=3.0, concentration=1.2,
                        reference_scale=$reference, include=(:population, :contrasts))
        y .~ Normal.(mu, sigma)
    end; mod=@__MODULE__))
end

function reference_result(f)
    rk = reference_model(f)
    layout = BRM._rk_adaptive_layout(rk, BRM._rk_layout_coordinate_names(rk))
    cells = BRM._rk_adaptive_population_cells(rk, layout)
    @test isempty(cells.unsupported)
    @test length(cells.blocks) == 1
    block = only(cells.blocks)
    xs = (zeros(length(layout.names)), collect(range(-0.2, 0.3; length=length(layout.names))))
    log_scales = [BRM._adaptive_log_scale(x, block.table, 1) for x in xs]
    queries = map((:prior, :likelihood, :sampler)) do preset
        q = ReactiveKernelsPPL.prepare_query(rk.model, rk_bound_plan(rk), preset)
        [q(x) for x in xs]
    end
    chart = rk_centering_cells(rk; population=true)
    @test isempty(chart.skipped)
    @test count(d -> d.family === :pop, values(chart.design)) == 1
    (; layout.names, inventory=cell_summary(cells, layout.names), log_scales, queries,
       rows=adaptive_centering_cells(rk), chart.cells)
end

@stestset "RKBRMI: helper depth preserves the joint budget's cells and model" begin
    direct = reference_result(nothing)
    @test direct.inventory == [(:mu, :x, "pop_mu.beta_pop.2", 1.0, 0.0)]
    for f in (scale_eight, scale_nine)
        result = reference_result(f)
        @test result.names == direct.names
        @test result.inventory == direct.inventory
        @test result.rows == direct.rows
        @test result.cells == direct.cells
        @test result.log_scales ≈ direct.log_scales
        for (observed, expected) in zip(result.queries, direct.queries)
            @test observed ≈ expected
        end
    end
end

@stestset "RKBRMI: shared scale expressions and refused helpers" begin
    definitions = Dict{Symbol,Tuple{Vector{Symbol},Vector{Any}}}()
    ctx = BRM._RKScaleContext(Dict("sigma" => 1), [:exp], [(0.0, Inf)],
        Dict{Symbol,Any}(), Dict{Symbol,Any}(), Set{Symbol}())
    source = BRM._RKScaleSource(ctx, definitions)
    compile_scale(expr) = BRM._adaptive_log_scale_program(expr, source, :mu)
    # Each helper calls the same child twice. Both the resolver and the
    # compiler need to share it: a tree would make 2^63 leaf visits.
    depth = 64
    for i in depth:-1:1
        child = Symbol(:scale, i + 1)
        rhs = i == depth ? :(t * 2.0) : :(sqrt($child(t) * $child(t)))
        definitions[Symbol(:scale, i)] = ([:t], Any[Expr(:return, rhs)])
    end
    program = compile_scale(:(scale1(sigma)))
    @test length(BRM._rk_scale_graph(:(scale1(sigma)), source, :mu).nodes) == 2depth - 1
    @test program.linear == [(1.0, 1)]
    @test program.constant ≈ log(2.0)
    # Repeated calls at different arguments are distinct. A nested call in
    # an argument is not recursion through the body.
    definitions[:twice] = ([:x], Any[:(return x * 2)])
    ratio = compile_scale(:(twice(twice(sigma)) / twice(2.0)))
    @test ratio.linear == [(1.0, 1)]
    @test ratio.constant ≈ 0.0 atol=1e-14

    definitions[:a] = ([:x], Any[:(return b(2 * x))])
    definitions[:b] = ([:x], Any[:(return a(x))])
    @test_throws "recursive" compile_scale(:(a(sigma)))
    definitions[:b] = ([:x], Any[:(return x), :(return x)])
    @test_throws "one return" compile_scale(:(a(sigma)))
    @test_throws "arguments" compile_scale(:(twice(sigma, 1)))
    @test_throws "not supported" compile_scale(:(exp(twice(sigma))))
    @test_throws "not supported" compile_scale(:(exp(sigma) / exp(sigma)))

    # Aliases can lead to helpers and back to the same assignment.
    ctx.assignments[:s] = :(twice(r))
    ctx.assignments[:r] = :s
    @test_throws "cyclic" compile_scale(:s)
    ctx.assignments[:r] = :sigma
    @test compile_scale(:s).constant ≈ log(2.0)
end

@stestset "RKBRMI: the same cells and scales as SBBRMI" begin
    rng = Xoshiro(5)
    for name in (:r2d2_horseshoe, :whole, :joint)
        sb, rk = sb_fixture(name), rk_fixture(name)
        @test isempty(rk.cells.unsupported)
        if name === :r2d2_horseshoe
            # Horseshoe: the coordinates have other names on each backend.
            hs = filter(b -> b.ranef.binding === :b_lp, rk.cells.blocks)
            @test [only(b.ranef.levels) for b in hs] == [:x4, :x5]
            @test all(b -> b.target_c == 0.0, hs)
            @test [rk.names[only(b.effects)] for b in hs] == ["b_lp_x4.raw", "b_lp_x5.raw"]
            sb_hs = filter(b -> b.ranef.binding === :b_lp, sb.cells.blocks)
            @test only.(getproperty.(getproperty.(sb_hs, :ranef), :levels)) == [:x4, :x5]
            for (a, b) in zip(sb_hs, hs)
                stem(names, c) = replace(names[only(c.effects)], r"raw$" => "lambda")
                xs, xr = zeros(length(sb.names)), zeros(length(rk.names))
                tau, lambda = randn(rng, 2)
                xs[findfirst(==("pop_b_lp_hs_tau"), sb.names)] = tau
                xr[findfirst(==("b_lp_tau"), rk.names)] = tau
                xs[findfirst(==(stem(sb.names, a)), sb.names)] = lambda
                xr[findfirst(==(stem(rk.names, b)), rk.names)] = lambda
                @test cell_scale(xs, a) ≈ exp(tau + lambda) rtol=1e-12
                @test cell_scale(xr, b) ≈ exp(tau + lambda) rtol=1e-12
            end
        end
        sb_blocks = filter(b -> b.target_c == 1.0, sb.cells.blocks)
        rk_blocks = filter(b -> b.target_c == 1.0, rk.cells.blocks)
        key(b) = (b.ranef.binding, only(b.ranef.levels), only(b.offset))
        @test sort(key.(sb_blocks)) == sort(key.(rk_blocks))
        for _ in 1:3
            value = Dict{String,Float64}()
            read(names, b) = names[BRM._adaptive_scale_coordinates(only(b.scales))]
            for b in sb_blocks, n in read(sb.names, b)
                get!(value, n, randn(rng))
            end
            xs = [get(value, n, 0.0) for n in sb.names]
            xr = [get(value, n, 0.0) for n in rk.names]
            for a in sb_blocks
                b = only(filter(b -> key(b) == key(a), rk_blocks))
                @test read(sb.names, a) == read(rk.names, b)
                @test cell_scale(xr, b) ≈ cell_scale(xs, a) rtol=1e-12
            end
        end
    end
end

@stestset "SBBRMI: the wrapped map is exact against the cells' pair maps" begin
    for name in (:reporter, :normal_scale, :bounded_scale, :r2d2_horseshoe, :whole, :joint)
        f = sb_fixture(name)
        check_against_reference(f.sb, f.problem, f.cells.blocks, length(f.names))
    end
end

@stestset "RKBRMI: the wrapped map is exact against the cells' pair maps" begin
    for name in (:r2d2_horseshoe, :whole, :joint)
        f = rk_fixture(name)
        check_against_reference(f.rk, f.problem, f.cells.blocks, length(f.names))
    end
end

@stestset "RKBRMI: joint R2D2 random-effect locations agree with SBBRMI" begin
    sb, rk = sb_fixture(:joint), rk_fixture(:joint)
    # Replay and coordinate transport still pair only the ordinary intercept.
    @test only(keys(BRM._rk_population_slots(rk.rk))) == (:mu, :Intercept)
    @test only(r.coefficient for r in BRM._rk_coordinate_records(rk.rk)
               if r.kind === :population) === :Intercept
    # Match by group and term. The two layouts use different offsets and spell
    # the same population component with a different separator.
    stan_name(s) = isnothing(s) ? nothing : replace(s, "pop_mu.beta_pop" => "pop_mu_beta_pop")
    function locations(model, f, population)
        cells = adaptive_centering_cells(model, f.names; population).cells
        wrapped = adaptive_centering_problem(model, f.problem, AD; block_means=false, population)
        controls = adaptive_centering_controls(wrapped, model)
        name(i) = iszero(i) ? nothing : stan_name(f.names[i])
        matched = Dict((r.level, r.term) => name(r.location.coefficient)
                       for r in cells if r.family === :ranef)
        projected = Dict((r.level, r.term) =>
            [(name(t.coordinate), t.weight, t.log_scale) for t in r.location.terms]
            for r in cells if r.family === :ranef)
        labels = Dict((r.level, r.term) => stan_name(r.location)
                      for r in controls if r.family === :ranef)
        (; matched, projected, labels)
    end
    ref = locations(sb.sb, sb, true)
    @test length(ref.matched) == length(ref.labels) == 24
    @test all(v == "pop_mu_beta_pop.$k" for ((_, k), v) in ref.matched)
    # z is constant within each group, so only the intercept projects it.
    @test all(k == 1 ? ts == [("pop_mu_beta_pop.3", DATA.z[findfirst(==(g), DATA.g)], 0)] :
              isempty(ts) for ((g, k), ts) in ref.projected)
    for population in (true, false)
        rows = locations(rk.rk, rk, population)
        @test rows.matched == ref.matched
        @test rows.projected == ref.projected
        @test rows.labels == ref.labels
    end
end

@stestset "random-effect cells read a population cell's model value" begin
    # `(1 + x1 | g)`'s slope cells are centred on `x1`'s coefficient, itself a
    # cell with prior location 0.3; the random intercepts' locations project the
    # group-level `z` coefficient and the factor's, also cells.
    f = sb_fixture(:normal_scale)
    rows = adaptive_centering_controls(adaptive_centering_problem(f.sb, f.problem, AD; block_means=false), f.sb)
    pop = Dict(r.term => r.name for r in rows if r.family === :pop)
    reads(r, name) = r.location !== nothing && name in strip.(last.(split.(
        split(r.location, " + "), "*"; limit=2)))
    slopes = filter(r -> r.family === :ranef && r.term == 2, rows)
    intercepts = filter(r -> r.family === :ranef && r.term == 1, rows)
    @test !isempty(slopes) && all(r -> reads(r, pop[:x1]), slopes)
    @test !isempty(intercepts) && all(r -> reads(r, pop[:z]), intercepts)
    # A level absent from a group has no weight there.
    @test all(r -> any(l -> reads(r, pop[l]), (Symbol("f[b]"), Symbol("f[c]"), Symbol("f[d]"))),
              intercepts)
    for name in (:joint, :whole), f in (sb_fixture(name), rk_fixture(name))
        model = haskey(f, :rk) ? f.rk : f.sb
        rows = adaptive_centering_controls(adaptive_centering_problem(model, f.problem, AD; block_means=false), model)
        pop = [r.name for r in rows if r.family === :pop]
        ranef = filter(r -> r.family === :ranef, rows)
        @test all(r -> any(p -> reads(r, p), pop), ranef)
    end
end

@stestset "the learned order with population cells" begin
    for name in (:reporter, :normal_scale)
        f = sb_fixture(name)
        check_learned(f.sb, f.problem, length(f.names))
    end
    f = rk_fixture(:joint)
    check_learned(f.rk, f.problem, length(f.names))
end

@stestset "controls report, :midpoint and population = false" begin
    f = sb_fixture(:normal_scale)
    adaptive = adaptive_centering_problem(f.sb, f.problem, AD; block_means=false)
    rows = adaptive_centering_controls(adaptive, f.sb)
    pop = filter(r -> r.family === :pop, rows)
    @test [r.term for r in pop] == [:x1, :z, Symbol("f[b]"), Symbol("f[c]"), Symbol("f[d]")]
    @test all(r -> r.binding === :mu && r.c == 1.0 && r.target == 1.0, pop)
    @test [r.location for r in pop] == ["0.3", nothing, nothing, nothing, nothing]
    @test [r.index for r in pop] == [only(b.effects) for b in f.cells.blocks]
    @test findfirst(r -> r.family !== :pop, rows) == length(pop) + 1
    # `:midpoint` starts random-effect cells at 0.5 and leaves population cells
    # at the compiled frame.
    midpoint = adaptive_centering_controls(
        adaptive_centering_problem(f.sb, f.problem, AD; block_means=false, centeredness=:midpoint), f.sb)
    @test all(r -> r.c == r.target, filter(r -> r.family === :pop, midpoint))
    @test all(r -> r.c == 0.5, filter(r -> r.family === :ranef, midpoint))
    without = adaptive_centering_controls(
        adaptive_centering_problem(f.sb, f.problem, AD; block_means=false, population=false), f.sb)
    @test !any(r -> r.family === :pop, without)
    @test [r.name for r in without] == [r.name for r in rows if r.family !== :pop]
    @test_throws ArgumentError adaptive_centering_problem(f.sb, f.problem, AD; block_means=false,
                                                          population=:yes)
    # RKBRMI rows name its layout.
    r = rk_fixture(:r2d2_horseshoe)
    rows = adaptive_centering_controls(adaptive_centering_problem(r.rk, r.problem, AD; block_means=false), r.rk)
    @test [(x.binding, x.term, x.name, x.target) for x in rows if x.family === :pop] ==
        [(b.ranef.binding, only(b.ranef.levels), r.names[only(b.effects)], b.target_c)
         for b in r.cells.blocks]
    # A model whose coefficients all have constant scales has no population row.
    c = sb_fixture(:constant)
    rows = adaptive_centering_controls(adaptive_centering_problem(c.sb, c.problem, AD; block_means=false), c.sb)
    @test !any(r -> r.family === :pop, rows)
end

@stestset "WarmupHMC runs, checkpoints and resumes with population cells" begin
    settings(dir) = (; n_evaluations=150, stepsize_adaptation_limit=20, max_tree_depth=7,
                     progress=nothing, monitor_ess=false, checkpoint_dir=dir)
    for (backend, fixture, name) in (("SBBRMI", sb_fixture, :reporter),
                                     ("RKBRMI", rk_fixture, :r2d2_horseshoe))
        f = fixture(name)
        model = backend == "SBBRMI" ? f.sb : f.rk
        dir = mktempdir()
        online = adaptive_centering_problem(model, f.problem, AD; block_means=false)
        fit = adaptive_warmup_mcmc(Xoshiro(0xfe1c24fa), online; n_draws=20, settings(dir)...)
        controls = WarmupHMC.reparam_controls(WarmupHMC.reparametrizer(online))
        @test all(c -> 0 <= last(c).c <= 1, controls)
        # Warmup moved some population cell off its compiled frame.
        @test any(c -> last(c).c != 1.0, controls[1:count(b -> b.target_c == 1.0,
                                                          f.cells.blocks)])
        @test all(isfinite, fit.posterior_position)
        payload = deserialize(joinpath(dir, "cp_latest.jls"))
        @test payload.reparam_sources == controls
        resumed = adaptive_centering_problem(model, f.problem, AD; block_means=false)
        refit = adaptive_warmup_mcmc(Xoshiro(1), resumed; n_draws=30, resume=true,
                                     settings(dir)...)
        @test size(refit.posterior_position, 2) >= 30
        rows = adaptive_centering_controls(resumed, model)
        @test count(r -> r.family === :pop, rows) == length(f.cells.blocks)
        @test [r.c for r in rows] ==
            [last(c).c for c in WarmupHMC.reparam_controls(WarmupHMC.reparametrizer(resumed))]
        # A checkpoint without the population cells does not resume into a
        # wrapper with them: the pair order differs.
        other = mktempdir()
        plain = adaptive_centering_problem(model, f.problem, AD; block_means=false, population=false)
        adaptive_warmup_mcmc(Xoshiro(2), plain; n_draws=5, settings(other)...)
        @test_throws ArgumentError adaptive_warmup_mcmc(Xoshiro(3),
            adaptive_centering_problem(model, f.problem, AD; block_means=false); n_draws=5, resume=true,
            settings(other)...)
    end
end

@stestset "beside a gathered latent field and a bounded coefficient" begin
    sb, rk = sb_fixture(:field_r2d2), rk_fixture(:field_r2d2)
    @test cell_summary(sb.cells, sb.names) == [(:mu, :x, "pop_mu_beta_pop.2", 1.0, 0.0)]
    @test [(u.predictor, u.coefficient) for u in sb.cells.unsupported] == [(:mu, :f_g)]
    @test occursin("computed from parameters", only(sb.cells.unsupported).reason)
    @test [(b.ranef.binding, only(b.ranef.levels), rk.names[only(b.effects)], b.target_c)
           for b in rk.cells.blocks] == [(:mu, :x, "pop_mu.beta_pop.2", 1.0)]
    @test [(u.predictor, u.coefficient) for u in rk.cells.unsupported] == [(:mu, :f_g)]
    @test occursin("brm_covariate_var", only(rk.cells.unsupported).reason)
    # One scale on both backends: the share, R2 and the column's variance.
    a, b = only(sb.cells.blocks), only(rk.cells.blocks)
    read(names, b) = names[BRM._adaptive_scale_coordinates(only(b.scales))]
    @test read(sb.names, a) == read(rk.names, b)
    rng = Xoshiro(11)
    for _ in 1:3
        value = Dict(n => randn(rng) for n in read(sb.names, a))
        xs = [get(value, n, 0.0) for n in sb.names]
        xr = [get(value, n, 0.0) for n in rk.names]
        @test cell_scale(xr, b) ≈ cell_scale(xs, a) rtol=1e-12
    end
    # Stan's scale of the slope's column.
    names = BridgeStan.param_names(sb.problem.model; include_tp=true)
    k = only(findall(==(:x), BRM.popcoefnames(sb.sb.parent, :mu)))
    for _ in 1:3
        x = 0.8 .* randn(rng, length(sb.names))
        constrained = BridgeStan.param_constrain(sb.problem.model, x; include_tp=true)
        @test cell_scale(x, a) ≈
            constrained[only(findall(==("r2d2_mu_beta_scale.$k"), names))] rtol=1e-12
    end
    check_against_reference(sb.sb, sb.problem, sb.cells.blocks, length(sb.names))
    check_against_reference(rk.rk, rk.problem, rk.cells.blocks, length(rk.names))
    # The random intercepts are centred on the intercept plus the slope times
    # each group's mean of `x`, so they read the slope cell.
    for (model, problem) in ((sb.sb, sb.problem), (rk.rk, rk.problem))
        rows = adaptive_centering_controls(adaptive_centering_problem(model, problem, AD; block_means=false), model)
        slope = only(r.name for r in rows if r.family === :pop)
        intercepts = filter(r -> r.family === :ranef, rows)
        @test !isempty(intercepts) &&
            all(r -> r.location !== nothing && occursin(slope, r.location), intercepts)
    end

    f = sb_fixture(:partly_bounded)
    @test isempty(f.cells.blocks)
    @test [(u.predictor, u.coefficient) for u in f.cells.unsupported] == [(:mu, :*)]
    @test occursin("sampled `s`", only(f.cells.unsupported).reason)
    @test_logs (:warn, r"mu\.\*: its coefficients' prior reads the sampled `s`") match_mode=:any adaptive_centering_problem(f.sb, f.problem, AD; block_means=false)
end

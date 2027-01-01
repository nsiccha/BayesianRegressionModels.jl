# test/rk_marginal_ranef.jl — the RK half of likelihood-inactive |ID| margins.
#
# Run: julia --project=test test/rk_marginal_ranef.jl
#
# RKBRMI states a shared `|ID|` block once per role: the margins a likelihood
# term reads, as RKPPL's activity analysis finds them, are the block the sampler
# fits, and the others are its completion, which RKPPL draws after the fit. The
# fitted block must carry the exact marginal law, LKJ(a, eta + (K - a)/2) and
# the kept margins' own scale priors, exactly as SBBRMI samples it
# (test/marginal_ranef.jl).
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random: Xoshiro
using LinearAlgebra: cholesky, Symmetric
using Statistics: mean, std

module RKMarginalRanef
using BayesianRegressionModels, Distributions, StanBlocks

const DF = (;
    subject = [1, 1, 2, 2, 3, 3, 4, 4],
    x = [-1.0, 0.5, -0.5, 1.0, 0.0, 1.5, -1.5, 0.25],
    ya = [0.3, 0.9, -0.2, 0.4, 0.1, 1.2, -0.8, 0.0],
    yb = [1.1, 0.7, 0.2, 0.5, -0.3, 0.6, 0.9, 1.4],
    yc = [-0.4, -0.1, 0.8, 0.3, 0.5, 0.2, -0.6, 0.1],
)
const OMIT_B = (; DF.subject, DF.x, DF.ya, DF.yc)

conditional(data) = @brm data begin
    a ~ Normal(0.0, 1.0)
    sigma ~ LogNormal(a, 0.3)
    b ~ Normal(a, sigma)
    y .~ Normal.(a, 0.2)
    z ~ Normal(b, 1.0)
end

plain(data) = @brm data begin
    a_loc ~ 1 + x + (1 + x | p | subject)
    b_loc ~ 1 + (1 | p | subject)
    c_loc ~ 1 + (1 | p | subject)
    ya .~ Normal.(a_loc, 0.5)
    yb .~ Normal.(b_loc, 0.5)
    yc .~ Normal.(c_loc, 0.5)
end

configured(data) = @brm data begin
    a_loc ~ 1 + x + (1 + x | p | subject)
    b_loc ~ 1 + (1 | p | subject)
    c_loc ~ 1 + (1 | p | subject)
    sd(:, p) ~ Exponential(0.5)
    sd(b_loc, p) ~ Exponential(0.2)
    cor(:, p) ~ LKJCholesky(4, 2.0)
    ya .~ Normal.(a_loc, 0.5)
    yb .~ Normal.(b_loc, 0.5)
    yc .~ Normal.(c_loc, 0.5)
end

# One row per subject; a `@plate` cell observes `ya` (reading `a_loc` and
# `b_loc`) and `yc` (reading only `c_loc`). Without `yc`, `c_loc` is read only
# by an omitted in-cell observation (todo `1784wd0`).
const CELL = (; subject=[1, 2, 3, 4], x=[-1.0, 0.5, 0.0, 1.5],
    ya=[[0.3, 0.9], [-0.2], [0.1, 1.2], [-0.8, 0.0]],
    yc=[[-0.4], [0.8, 0.3], [0.5], [-0.6, 0.1]])
const CELL_OMIT_C = (; CELL.subject, CELL.x, CELL.ya)
direct_series(data) = @brm data begin
    level ~ 1 + (1 | subject)
    slope ~ Normal(0.0, 1.0)
    @plate for i in eachindex(level)
        location = level[i] .+ slope .* times[i]
        yc[i] .~ Normal.(location, 0.4)
        ya[i] .~ Normal.(level[i], 0.5)
    end
end
cell(data) = @brm data begin
    a_loc ~ 1 + x + (1 | p | subject)
    b_loc ~ 1 + (1 | p | subject)
    c_loc ~ 1 + (1 | p | subject)
    @plate for i in eachindex(a_loc)
        ya[i] .~ Normal.(a_loc[i] .+ b_loc[i], 0.5)
        yc[i] .~ Normal.(c_loc[i], 0.5)
    end
end

# The kept statements of a cell read what only an omitted observation needs: a
# local computed for it, an indexed output reporting that local, a scale, a
# population prior reading a constant, and a flat data column through a grouped
# read. `kept_out` reports only what the kept likelihood reaches. Each option
# below is one of the block laws SBBRMI keeps whole.
# `t` is read by the omitted branch and by a reported output, by no kept likelihood.
reported_data(data) = @brm data begin
    a_loc ~ 1 + x + (1 | p | subject)
    b_loc ~ 1 + (1 | p | subject)
    c_loc ~ 1 + x + (1 | p | subject)
    c_scale ~ LogNormal(0.0, 1.0)
    rows = groups(obs_subject => subject)
    @plate for i in eachindex(a_loc)
        shared = a_loc[i] .+ b_loc[i]
        c_mu = shared .+ c_loc[i] .* t[rows[i]]
        c_out[i] = c_mu
        yc[rows[i]] .~ Normal.(c_mu, c_scale)
        kept_data[i] = shared .+ t[rows[i]]
        kept_out[i] = shared .* 2.0
        ya[i] .~ Normal.(shared, 0.5)
    end
end
const LONG = (; subject=[1, 2, 3, 4], x=[-1.0, 0.5, 0.0, 1.5],
    obs_subject=[1, 1, 2, 3, 3, 4, 4], t=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    ya=[[0.3, 0.9], [-0.2], [0.1, 1.2], [-0.8, 0.0]],
    yc=[0.4, 0.8, 0.5, -0.6, 0.1, 0.2, 0.3])
const LONG_OMIT_C = (; LONG.subject, LONG.x, LONG.obs_subject, LONG.t, LONG.ya)
reported(data) = @brm data begin
    a_loc ~ 1 + x + (1 | p | subject)
    b_loc ~ 1 + (1 | p | subject)
    c_loc ~ 1 + x + (1 | p | subject)
    d_loc ~ 1 + (1 + x | p | subject)
    c_scale ~ LogNormal(0.0, 1.0)
    c_prior = constant(0.7)
    effect(c_loc, Intercept) ~ Normal(0.0, c_prior)
    rows = groups(obs_subject => subject)
    @plate for i in eachindex(a_loc)
        shared = a_loc[i] .+ b_loc[i]
        c_mu = shared .+ c_loc[i] .* t[rows[i]] .+ d_loc[i]
        c_out[i] = c_mu
        yc[rows[i]] .~ Normal.(c_mu, c_scale)
        kept_out[i] = shared .* 2.0
        ya_loc[i] = shared
        ya[i] .~ Normal.(shared, 0.5)
    end
end

# The plate iterates a predictor only the omitted response reads.
inactive_axis(data) = @brm data begin
    a_loc ~ 1 + x + (1 | p | subject)
    c_loc ~ 1 + (1 | p | subject)
    rows = groups(obs_subject => subject)
    @plate for i in eachindex(c_loc)
        c_mu = c_loc[i] .+ t[rows[i]]
        yc[rows[i]] .~ Normal.(c_mu, 1.0)
        ya[i] .~ Normal.(a_loc[i], 0.5)
    end
end

# A cell latent only the omitted response reads.
inactive_latent(data) = @brm data begin
    a_loc ~ 1 + x + (1 | p | subject)
    c_loc ~ 1 + (1 | p | subject)
    rows = groups(obs_subject => subject)
    @plate for i in eachindex(a_loc)
        zc ~ Normal(0.0, 1.0)
        yc[rows[i]] .~ Normal.(c_loc[i] .+ zc, 1.0)
        ya[i] .~ Normal.(a_loc[i], 0.5)
    end
end

# A top-level omitted response reading a cell of its own.
inactive_cell(data) = @brm data begin
    a_loc ~ 1 + x + (1 | p | subject)
    c_loc ~ 1 + (1 | p | subject)
    rows = groups(obs_subject => subject)
    @plate for i in eachindex(c_loc)
        c_cell[i] = c_loc[i] .+ t[rows[i]]
    end
    @plate for i in eachindex(a_loc)
        ya[i] .~ Normal.(a_loc[i], 0.5)
    end
    yc .~ Normal.(reduce(vcat, c_cell), 1.0)
end

rk_marginal_helper(x) = 2.0 * x
helper_cell(data) = @brm data begin
    a_loc ~ 1 + x + (1 | p | subject)
    @plate for i in eachindex(a_loc)
        ya[i] ~ Normal(rk_marginal_helper(a_loc[i]), 0.5)
    end
end

const WHOLE = (; CELL.subject, CELL.x, arm=[1, 1, 2, 2], CELL.ya, CELL.yc)
const WHOLE_OMIT_C = (; WHOLE.subject, WHOLE.x, WHOLE.arm, WHOLE.ya)
macro whole_block(fname, statements...)
    esc(quote
        $fname(data) = @brm data begin
            a_loc ~ 1 + x + (1 | p | subject)
            b_loc ~ 1 + (1 | p | subject)
            c_loc ~ 1 + x + (1 | p | subject)
            $(statements...)
            @plate for i in eachindex(a_loc)
                c_mu = a_loc[i] .+ c_loc[i]
                c_out[i] = c_mu
                yc[i] .~ Normal.(c_mu, 1.0)
                ya[i] .~ Normal.(a_loc[i] .+ b_loc[i], 0.5)
            end
        end
    end)
end
@whole_block student_t ranef(:, p) ~ TDist(4.0)
@whole_block known_scales sd(a_loc, p, Intercept) = 0.5 sd(b_loc, p, Intercept) = 0.6 sd(c_loc, p, Intercept) = 0.7
@whole_block r2d2_scales sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2.0, reference_scale=0.5)
@whole_block r2d2_reference sc ~ Exponential(1.0) sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2.0, reference_scale=0.5) sd(c_loc, p) ~ r2d2(reference_scale=sc)
stratified(data) = @brm data begin
    a_loc ~ 1 + x + (1 | p | gr(subject, by=arm))
    c_loc ~ 1 + x + (1 | p | gr(subject, by=arm))
    @plate for i in eachindex(a_loc)
        c_mu = a_loc[i] .+ c_loc[i]
        c_out[i] = c_mu
        yc[i] .~ Normal.(c_mu, 1.0)
        ya[i] .~ Normal.(a_loc[i], 0.5)
    end
end
end

const RKM = RKMarginalRanef

rk_buckets(plan) = plan.ranef_buckets
rk_buckets(plan::BRM._RKValuePlan) = rk_buckets(plan.regression)
# The buckets of block `p` in the backend's plan: the one the sampler fits, and
# the completion of its other margins when a likelihood term reads only some.
rk_blocks(brmi) = [b for b in rk_buckets(RKBRMI(brmi).plan) if b.id === :p]
rk_bucket(brmi) = only(b for b in rk_blocks(brmi) if b.completes === nothing)
rk_completion(brmi) = only(b for b in rk_blocks(brmi) if b.completes !== nothing)
rk_margins(bucket) = [(m.predictor, m.coefficient) for m in bucket.margins]

@stestset "RK plans the exact marginal of an omitted response's shared block" begin
    full = rk_bucket(RKM.plain(RKM.DF))
    @test rk_margins(full) == [(:a_loc, :Intercept), (:a_loc, :x),
                               (:b_loc, :Intercept), (:c_loc, :Intercept)]
    @test full.lkj_eta == 1.0
    omitted = rk_bucket(RKM.plain(RKM.OMIT_B))
    @test rk_margins(omitted) == [(:a_loc, :Intercept), (:a_loc, :x), (:c_loc, :Intercept)]
    @test omitted.lkj_eta == 1.5
    # The omitted response's margin completes the block under the block's own eta.
    rest = rk_completion(RKM.plain(RKM.OMIT_B))
    @test rk_margins(rest) == [(:b_loc, :Intercept)]
    @test rest.completes == (; active=3, dimension=4)
    @test rest.lkj_eta == 1.0
    # Without a backend there is no activity analysis: the plan states one block.
    @test rk_margins(only(rk_buckets(BRM._brm_rk_plan(RKM.plain(RKM.OMIT_B))))) == rk_margins(full)

    # `cor(:, p) ~ LKJCholesky(4, ...)` sizes the shared block, not the
    # narrowed one; `sd(b_loc, p)` addresses the omitted margin.
    full = rk_bucket(RKM.configured(RKM.DF))
    @test full.lkj_eta == 2.0
    @test length(full.sd_priors) == 4
    omitted = rk_bucket(RKM.configured(RKM.OMIT_B))
    @test omitted.lkj_eta == 2.5
    @test omitted.sd_priors == full.sd_priors[[1, 2, 4]]
    @test omitted.sd_priors != full.sd_priors[1:3]
    rest = rk_completion(RKM.configured(RKM.OMIT_B))
    @test rest.lkj_eta == 2.0
    @test rest.sd_priors == full.sd_priors[[3]]
end

@stestset "RK omits entire random-effect blocks with their responses" begin
    separate = @brm begin
        a_loc ~ 1 + (1 | p | subject)
        b_loc ~ 1 + x + (1 + x | q | subject)
        c_loc ~ 1 + (1 | subject)
        sd(:, p) ~ Exponential(0.7)
        sd(:, q) ~ Exponential(0.2)
        cor(:, q) ~ LKJCholesky(2, 2.0)
        scale_c ~ Exponential(0.3)
        sd(c_loc, subject) ~ Exponential(scale_c)
        ya .~ Normal.(a_loc, 0.5)
        yb .~ Normal.(b_loc, 0.5)
        yc .~ Normal.(c_loc, 0.5)
    end
    data = (; RKM.DF.subject, RKM.DF.x, RKM.DF.ya)
    fit = RKBRMI(separate(data))
    # The plan states every block of the model; the fit samples block `p` alone.
    @test length(rk_buckets(fit.plan)) == 3
    kept = only(b for b in rk_buckets(fit.plan) if b.id === :p)
    # One intercept, its group scale and one draw per level. Even scale_c
    # (read only by the omitted grouping-column prior) is absent.
    @test fit.model.layout.total == 2 + length(unique(data.subject))
    chart = rk_centering_cells(fit)
    @test length(chart.cells) == 1
    @test isempty(chart.skipped)

    # All three blocks share the subject table. Only p needs new effects.
    binder = rk_design_binder(fit; resample_groups=:subject)
    @test keys(binder.level_inputs) == (:b_p_subject,)
    U = randn(Xoshiro(7), fit.model.layout.total, 2)
    effects = rk_new_population_effects(binder, (; subject=[9, 8, 9]), U; seed=41)
    @test size(effects.b_p_subject) == (2, 1, 2)

    # Both the explicit ID and the grouping-column address still configure
    # their blocks when the other responses are observed.
    full = rk_buckets(BRM._brm_rk_plan(separate(RKM.DF)))
    @test length(full) == 3
    @test only(b for b in full if b.id === :q).lkj_eta == 2.0
    @test all(b -> all(!isnothing, b.sd_priors), full)
    @test kept.sd_priors == only(b for b in full if b.id === :p).sd_priors

    # The partial fit's program holds the omitted responses' blocks too, and
    # states `scale_c` above the `c_loc` block, whose scale prior reads it. With
    # every response observed it is a coordinate.
    main = sprint(Base.show_unquoted, BRM._rk_emit_ast(fit.plan).main)
    @test occursin(r"scale_c ~ Exponential\(0\.3\).*~ brm_\w+\([^\n]*\bscale_c\b"s, main)
    whole = RKBRMI(separate(RKM.DF))
    @test :scale_c in coordinate_names(whole.model.layout)
    @test !(:scale_c in coordinate_names(fit.model.layout))

    # An undeclared ID must still fail, even when no random effect is fitted.
    misspelled = @brm data begin
        a_loc ~ 1 + x
        b_loc ~ 1 + (1 | q | subject)
        sd(:, typo) ~ Exponential(0.2)
        ya .~ Normal.(a_loc, 0.5)
        yb .~ Normal.(b_loc, 0.5)
    end
    @test_throws "matches no shared `|typo|`" BRM._brm_rk_plan(misspelled)
end

@stestset "RK and Stan sample the same reduced block" begin
    for (name, builder) in (("plain", RKM.plain), ("configured", RKM.configured))
        brmi = builder(RKM.OMIT_B)
        # Which groups Stan centers does not change the RK model.
        rk, problem = consumer_problem(brmi)
        for centered_groups in ((), [:subject])
            sb = SBBRMI(brmi; mod=RKM, total_groups=(), centered_groups)
            stan = build_stan(sb, "marginal-ranef-" * name *
                (isempty(centered_groups) ? "" : "-centered"))
            names = BridgeStan.param_unc_names(stan.model)
            @test any(startswith(isempty(centered_groups) ? "b_p_subject_active_z_flat." :
                "b_p_subject_active_b_cols_bc."), names)
            transport = brm_coordinate_transport(rk, sb, names)
            @test length(transport) == length(names) ==
                  length(coordinate_names(rk.model.layout))
            @test length(transport.centered) == length(centered_groups)
            for u in (zeros(length(transport)),
                      collect(range(-0.43, 0.51; length=length(transport))),
                      [0.37sin(i) for i in 1:length(transport)])
                stan_u = brm_rk_point_to_stan(transport, u)
                @test brm_check_coordinate_transport(transport, rk, stan.model, u).max_error <=
                    1e-12
                value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
                stan_gradient = similar(stan_u)
                stan_value, _ = BridgeStan.log_density_gradient!(stan.model, stan_u,
                    stan_gradient; propto=false, jacobian=true)
                @test value ≈ brm_stan_logdensity_to_rk(transport, u, stan_value) atol=2e-11 rtol=2e-11
                @test gradient ≈ brm_stan_gradient_to_rk(transport, u, stan_gradient) atol=2e-10 rtol=2e-10
            end
        end
    end
end

# RK and Stan sample one target on paired coordinates. `check_gradient=false` keeps a
# case to the density: each Enzyme pass of a new model compiles for minutes.
function same_rk_stan_target(brmi, name; check_gradient=false)
    rk, problem = consumer_problem(brmi;
        ad_backend=check_gradient ? AutoEnzyme(; mode=Enzyme.Reverse) : nothing)
    sb = SBBRMI(brmi; mod=RKM, total_groups=())
    stan = build_stan(sb, "marginal-ranef-" * name)
    names = BridgeStan.param_unc_names(stan.model)
    transport = brm_coordinate_transport(rk, sb, names)
    @test length(transport) == length(names) == length(coordinate_names(rk.model.layout))
    for u in (zeros(length(transport)), collect(range(-0.43, 0.51; length=length(transport))))
        stan_u = brm_rk_point_to_stan(transport, u)
        if check_gradient
            value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
            stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model, stan_u;
                propto=false, jacobian=true)
            @test gradient ≈ brm_stan_gradient_to_rk(transport, u, stan_gradient) atol=2e-10 rtol=2e-10
        else
            value = LogDensityProblems.logdensity(problem, u)
            stan_value = BridgeStan.log_density(stan.model, stan_u; propto=false, jacobian=true)
        end
        @test value ≈ brm_stan_logdensity_to_rk(transport, u, stan_value) atol=2e-11 rtol=2e-11
    end
    rk, sb
end

@stestset "an omitted in-cell response narrows the shared block" begin
    @test rk_margins(rk_bucket(RKM.cell(RKM.CELL))) ==
        [(:a_loc, :Intercept), (:b_loc, :Intercept), (:c_loc, :Intercept)]
    omitted = rk_bucket(RKM.cell(RKM.CELL_OMIT_C))
    @test rk_margins(omitted) == [(:a_loc, :Intercept), (:b_loc, :Intercept)]
    @test omitted.lkj_eta == 1.5
    rk, _ = same_rk_stan_target(RKM.cell(RKM.CELL_OMIT_C), "cell_omit_c"; check_gradient=true)
    @test !any(n -> startswith(string(n), "c_loc"), coordinate_names(rk.model.layout))
end

@stestset "a cell keeps every statement; what only an omitted response needs is generated" begin
    # Bound, the model keeps every margin and output.
    full = RKM.reported(RKM.LONG)
    @test rk_margins(rk_bucket(full)) == [(:a_loc, :Intercept), (:b_loc, :Intercept),
        (:c_loc, :Intercept), (:d_loc, :Intercept), (:d_loc, :x)]
    brmi = RKM.reported(RKM.LONG_OMIT_C)
    bucket = rk_bucket(brmi)
    @test rk_margins(bucket) == [(:a_loc, :Intercept), (:b_loc, :Intercept)]
    @test bucket.lkj_eta == 1.0 + 3 / 2
    rk, _ = same_rk_stan_target(brmi, "reported"; check_gradient=true)
    names = string.(coordinate_names(rk.model.layout))
    @test !any(n -> occursin("c_scale", n) || occursin("c_loc", n) || occursin("d_loc", n), names)
    # The cell is planned whole. What no likelihood reaches but adds no
    # coordinate is a graph value, and the reported output of the omitted
    # branch is a generated quantity (RKPPL's roles).
    kernel = only(a for a in BRM._brm_rk_plan(brmi).assignments
                  if a isa BRM._RKPreparedKernelAssignment)
    @test issubset((:kept_out, :c_out), kernel.outputs)
    generated = BRM._rk_draw_sources(rk, (:kept_out, :c_out), nothing).drawn
    @test haskey(generated, :c_out)
    @test !haskey(generated, :kept_out)
end

@stestset "an output reading data no kept likelihood reads stays readable" begin
    brmi = RKM.reported_data(RKM.LONG_OMIT_C)
    rk, _ = same_rk_stan_target(brmi, "reported_data"; check_gradient=true)
    @test rk_margins(rk_bucket(brmi)) == [(:a_loc, :Intercept), (:b_loc, :Intercept)]
    names = string.(coordinate_names(rk.model.layout))
    @test !any(n -> occursin("c_scale", n) || occursin("c_loc", n), names)
    kernel = only(a for a in BRM._brm_rk_plan(brmi).assignments
                  if a isa BRM._RKPreparedKernelAssignment)
    @test issubset((:kept_data, :c_out), kernel.outputs)
    # Oracle: each cell recomputed from the draw's own predictors and the data.
    n = rk.model.layout.total
    U = hcat(zeros(n), fill(0.2, n), fill(-0.1, n))
    v = rk_draw_values(rk, U, (:a_loc, :b_loc, :kept_data, :kept_out))
    rows = [[1, 2], [3], [4, 5], [6, 7]]
    for k in axes(U, 2)
        shared = v.a_loc[k] .+ v.b_loc[k]
        @test v.kept_out[k] ≈ 2 .* shared atol=1e-12
        @test v.kept_data[k] isa Vector{Vector{Float64}}
        @test length.(v.kept_data[k]) == length.(rows)
        @test all(v.kept_data[k][i] ≈ shared[i] .+ RKM.LONG.t[rows[i]] for i in eachindex(rows))
    end
    # The output that reads the omitted branch is a generated quantity: fitted
    # draws do not determine it, and a generated batch reads it.
    @test_throws "c_out is a generated quantity" rk_draw_values(rk, U, (:c_out,))
    batch = rk_generated_draws(rk, U; seed=7)
    w = rk_draw_values(rk, batch, (:a_loc, :b_loc, :c_loc, :c_out))
    for k in axes(U, 2)
        @test w.a_loc[k] ≈ v.a_loc[k]
        @test all(w.c_out[k][i] ≈ w.a_loc[k][i] .+ w.b_loc[k][i] .+
            w.c_loc[k][i] .* RKM.LONG.t[rows[i]] for i in eachindex(rows))
    end
end

@stestset "an omitted response's plate axis, cell latent and cell add no coordinate" begin
    for (name, builder) in (("inactive_axis", RKM.inactive_axis),
            ("inactive_latent", RKM.inactive_latent), ("inactive_cell", RKM.inactive_cell))
        @test rk_margins(rk_bucket(builder(RKM.LONG))) ==
            [(:a_loc, :Intercept), (:c_loc, :Intercept)]
        brmi = builder(RKM.LONG_OMIT_C)
        @test rk_margins(rk_bucket(brmi)) == [(:a_loc, :Intercept)]
        same_rk_stan_target(brmi, name)
    end
end

# Whole, the block is the one of the fully observed model: the same law on the same
# coordinates, on both backends. The law itself is compared with Stan by density and
# gradient in rk_coordinate_transport.jl (Student-t and stratified blocks). Here two of
# the three are compared by density, without `yc`: no other test compares a block over
# several margins with every SD known and the correlation sampled.
same_law(a, b) = isequal(a, b) || (typeof(a) == typeof(b) && (a isa AbstractArray || a isa Tuple ?
    length(a) == length(b) && all(same_law.(a, b)) :
    fieldcount(typeof(a)) > 0 && all(f -> same_law(getfield(a, f), getfield(b, f)), 1:fieldcount(typeof(a)))))
stan_parameters(brmi) = match(r"(?ms)^parameters \{(.*?)^\}",
    StanBlocks.stan_code(SBBRMI(brmi; mod=RKM, total_groups=())))[1]
@stestset "a block SBBRMI keeps whole stays whole on RK" begin
    for (name, builder) in (("student_t", RKM.student_t), ("known_scales", RKM.known_scales),
            ("stratified", RKM.stratified))
        @testset "$name" begin
            omitted, full = builder(RKM.WHOLE_OMIT_C), builder(RKM.WHOLE)
            block = rk_bucket(omitted)
            @test any(m -> m.predictor === :c_loc, block.margins)
            @test same_law(block, rk_bucket(full))
            # Without `yc` nothing else about `c_loc` is fitted.
            block_names(brmi) = filter(startswith("b_p_"),
                string.(coordinate_names(RKBRMI(brmi).model.layout)))
            @test !isempty(block_names(omitted)) && block_names(omitted) == block_names(full)
            @test filter(contains("b_p_"), split(stan_parameters(omitted), '\n')) ==
                filter(contains("b_p_"), split(stan_parameters(full), '\n'))
        end
    end
    @test !same_law(rk_bucket(RKM.student_t(RKM.WHOLE)), rk_bucket(RKM.known_scales(RKM.WHOLE)))
    same_rk_stan_target(RKM.student_t(RKM.WHOLE_OMIT_C), "student_t")
    same_rk_stan_target(RKM.known_scales(RKM.WHOLE_OMIT_C), "known_scales")
end

# The coordinates are matched by name here, apart from `brm_coordinate_transport`,
# which has to give the same map. The allocation is a simplex, which both backends
# sample under Stan's transform (ReactiveKernelsPPL 0.1.377 and later), so its free
# coordinates pair by name too and the densities agree.
@stestset "an R2D2 block SBBRMI keeps whole has the same target on RK" begin
    for (name, builder) in (("r2d2_scales", RKM.r2d2_scales), ("r2d2_reference", RKM.r2d2_reference))
        brmi = builder(RKM.WHOLE_OMIT_C)
        K = length(rk_bucket(brmi).margins)
        @test K == 3
        rk, problem = consumer_problem(brmi; ad_backend=nothing)
        sb = SBBRMI(brmi; mod=RKM, total_groups=())
        stan = build_stan(sb, "marginal-ranef-" * name)
        names = BridgeStan.param_unc_names(stan.model)
        transport = brm_coordinate_transport(rk, sb, names)
        function stan_name(rk_name)
            z = match(r"^b_p_subject\.z\.(\d+)\.(\d+)$", rk_name)
            z === nothing || return "b_p_subject_z_flat.$((parse(Int, z[1]) - 1) * K + parse(Int, z[2]))"
            rk_name == "b_loc_Intercept" && return "pop_b_loc_beta_pop.1"
            replace(rk_name, "b_p_subject.L." => "b_p_subject_L.",
                "pop_a_loc.beta_pop." => "pop_a_loc_beta_pop.")
        end
        rk_names = string.(coordinate_names(rk.model.layout))
        @test length(rk_names) == length(names)
        positions = [findfirst(==(stan_name(n)), names) for n in rk_names]
        @test !any(isnothing, positions)
        simplex = findall(n -> occursin("_phi.", n), rk_names)
        @test length(simplex) == K - 1
        for u in (zeros(length(names)), collect(range(-0.43, 0.51; length=length(names))))
            stan_u = zeros(length(names))
            stan_u[Int.(positions)] = u
            @test brm_rk_to_stan(transport, u) ≈ stan_u atol=1e-12
            @test LogDensityProblems.logdensity(problem, u) ≈
                BridgeStan.log_density(stan.model, stan_u; propto=false, jacobian=true) atol=1e-10 rtol=1e-10
        end
    end
end

# Every response omitted: the prior program is built from the cells' own module,
# which holds the functions they call (here, one `Main` does not see).
@stestset "a prior program finds the functions its cells call" begin
    prior = RKBRMI(RKM.helper_cell((; RKM.LONG.subject, RKM.LONG.x)))
    @test isempty(BRM._rk_conditioned_names(prior.plan))
    # `ya` is drawn around the function's value, twice its predictor.
    (; backend, points) = rk_generated_replay(prior, rk_prior_draws(prior, 500; seed=1))
    a_loc = rk_draw_values(backend, points, (:a_loc,)).a_loc
    predict = prepare_predictive(backend.model, rk_bound_plan(backend))
    rng = Xoshiro(2)
    residuals = reduce(vcat, (predict(points[:, k], rng).ya .- 2 .* a_loc[k]) ./ 0.5
        for k in axes(points, 2))
    @test length(residuals) == 2000
    @test abs(mean(residuals)) < 0.1 && abs(std(residuals) - 1) < 0.08
end

# Fully observed programs keep their cell statements: a replay design without
# responses reads them, and `reprocess` compares programs (test/rk_reprocess.jl).
@stestset "a fully observed program is unchanged" begin
    kernel = only(a for a in BRM._brm_rk_plan(RKM.reported(RKM.LONG)).assignments
                  if a isa BRM._RKPreparedKernelAssignment)
    @test :c_out in kernel.outputs
    @test any(s -> Meta.isexpr(s, :(=)) && first(s.args) === :c_mu, kernel.body)
end

@stestset "conditional RK replay restores omitted plate outputs on dense designs" begin
    fit = RKBRMI(RKM.reported_data(RKM.LONG_OMIT_C))
    full = RKBRMI(RKM.reported_data(RKM.LONG))
    U = randn(Xoshiro(12), fit.model.layout.total, 5)
    saved = copy(U)
    batch = rk_generated_draws(fit, U; seed=19)
    (; backend, points) = rk_generated_replay(fit, batch)
    @test (size(U, 1), size(points)) == (14, (24, 5))
    @test coordinate_names(backend.model.layout) == coordinate_names(full.model.layout)
    @test U == saved
    @test rk_generated_replay(fit, rk_generated_draws(fit, U; seed=19)).points == points
    @test rk_generated_replay(fit, rk_generated_draws(fit, U; seed=11)).points != points
    @test_throws ArgumentError rk_generated_replay(full, batch)
    fitted = rk_draw_values(fit, U, (:a_loc, :b_loc))
    restored = rk_draw_values(fit, batch, (:a_loc, :b_loc, :c_loc, :c_out))
    @test fitted.a_loc ≈ restored.a_loc
    @test fitted.b_loc ≈ restored.b_loc
    @test restored.c_out == rk_draw_values(full, points, (:c_out,)).c_out
    dense = (; RKM.LONG.subject, RKM.LONG.x, obs_subject=repeat(RKM.LONG.subject; inner=3),
        t=repeat([0.2, 0.4, 0.6]; outer=4))
    design = reprocess(fit, dense)
    target = rk_generated_replay(design, batch)
    @test target.points == points
    dense_values = rk_draw_values(design, batch, (:c_out,)).c_out
    for k in axes(U, 2), i in eachindex(dense.subject)
        @test dense_values[k][i] ≈ fitted.a_loc[k][i] .+ fitted.b_loc[k][i] .+
            restored.c_loc[k][i] .* [0.2, 0.4, 0.6]
    end
    @test haskey(rk_design_binder(backend)(dense), :subject)
    new = (; subject=[10, 11], x=[-0.4, 0.4], obs_subject=[10, 11, 11], t=[0.1, 0.2, 0.3])
    binder = rk_design_binder(backend; resample_groups=[:subject])
    effects = rk_new_population_effects(binder, new, points; seed=41)
    @test size(effects.b_p_subject) == (2, 3, size(U, 2))
end

# A design omitting a response the fit observed in cells (`ya`, one vector per
# subject) binds it absent in those cells: the replay prepares on the fit's
# graph, whose `ya` port is declared from them, and ReactiveKernels checks each
# bound value against that declaration (snag rk-marginal-rane-62ec60c5).
@stestset "a replay binds an omitted response in the cells its fit observed" begin
    fit = RKBRMI(RKM.reported_data(RKM.LONG_OMIT_C))
    U = randn(Xoshiro(5), fit.model.layout.total, 3)
    dense = (; RKM.LONG.subject, RKM.LONG.x, obs_subject=repeat(RKM.LONG.subject; inner=3),
        t=repeat([0.2, 0.4, 0.6]; outer=4))
    kept = rk_draw_values(fit, U, (:kept_out,)).kept_out
    data_free = RKBRMI(RKM.reported_data(RKM.LONG_OMIT_C), brm_fitted_state(fit))
    for rk in (fit, data_free)
        design = reprocess(rk, dense)
        @test design.model === rk.model
        @test rk_bound_data(design).ya isa AbstractVector{Vector{Float64}}
        @test rk_draw_values(design, U, (:kept_out,)).kept_out ≈ kept
    end
end

@stestset "conditional RK replay draws interleaved LKJ margins under the configured priors" begin
    fit = RKBRMI(RKM.configured(RKM.OMIT_B))
    u = collect(range(-0.7, 0.8; length=fit.model.layout.total))
    U = repeat(u, 1, 512)
    batch = rk_generated_draws(fit, U; seed=8)
    target = rk_generated_replay(fit, batch)
    pred = prepare_predictive(target.backend.model, rk_bound_plan(target.backend))
    loc = only(rk_draw_values(target.backend, target.points[:, 1:1], (:b_loc,)).b_loc)
    @test mean.(predictive_laws(pred, target.points[:, 1]).yb) ≈ loc
    @test size(pred(target.points[:, 1], Xoshiro(42)).yb) == size(loc)
    active = constrain(fit.model.layout, u).b_p_subject
    active_cor = active.L * active.L'
    order = [1, 2, 4, 3]
    radii, scales, innovations = Float64[], Float64[], Float64[]
    for point in eachcol(target.points)
        all = constrain(target.backend.model.layout, point).b_p_subject
        cor = all.L * all.L'
        @test cor[order[1:3], order[1:3]] ≈ active_cor
        standardized = all.z * all.L'
        @test standardized[:, order[1:3]] ≈ active.z * active.L'
        L = cholesky(Symmetric(cor[order, order])).L
        push!(radii, sum(abs2, L[4, 1:3]))
        push!(scales, all.tau_3)
        append!(innovations, (L \ transpose(standardized[:, order]))[4, :])
    end
    @test mean(radii) ≈ mean(Beta(1.5, 2.0)) atol=0.04
    @test mean(scales) ≈ mean(Exponential(0.2)) atol=0.035
    @test abs(mean(innovations)) < 0.08
    @test std(innovations) ≈ 1.0 atol=0.08
end

@stestset "conditional RK replay uses completed ancestors in downstream priors" begin
    fit = RKBRMI(RKM.conditional((; y=[0.1, 0.3])))
    U = reshape([-0.4, 0.3, 1.2], 1, :)
    function read_at(points)
        batch = rk_generated_draws(fit, points; seed=28)
        rk_draw_values(fit, batch, (:a, :sigma, :b))
    end
    first = read_at(U)
    shifted = read_at(U .+ 1.0)
    @test first.a == vec(U)
    @test log.(shifted.sigma) ≈ log.(first.sigma) .+ 1
    @test (shifted.b .- shifted.a) ./ shifted.sigma ≈ (first.b .- first.a) ./ first.sigma
end

@stestset "ragged RK prediction after first-binding response omission" begin
    fit = RKBRMI(RKM.reported_data(RKM.LONG_OMIT_C))
    observed = RKBRMI(RKM.reported_data(RKM.LONG))
    U = randn(Xoshiro(63), fit.model.layout.total, 2)
    batch = rk_generated_draws(fit, U; seed=8)
    dense = (; RKM.LONG.subject, RKM.LONG.x, obs_subject=[1, 2, 2, 4, 4, 4],
        t=[0.1, 0.3, 0.8, 0.2, 0.5, 0.9])
    @test_throws ArgumentError rk_generated_replay(fit, batch; response_cell_ranks=(yc=2,))
    for data in (RKM.LONG_OMIT_C, dense)
        target = rk_generated_replay(reprocess(fit, data), batch)
        control = reprocess(observed, data)
        plan = rk_bound_plan(target.backend)
        @test predictive_targets(target.backend.model, plan).yc.kind === :cells
        pred = prepare_predictive(target.backend.model, plan)
        reference = prepare_predictive(control.model, rk_bound_plan(control))
        locs = rk_draw_values(target.backend, target.points, (:c_out,)).c_out
        for (k, u) in enumerate(eachcol(target.points))
            actual = pred(u, Xoshiro(17)).yc
            @test length.(actual) == length.(locs[k])
            @test actual == reference(u, Xoshiro(17)).yc
            @test all(mean.(cell) ≈ loc for (cell, loc) in zip(predictive_laws(pred, u).yc, locs[k]))
        end
    end
end

@stestset "direct vector RK prediction after first-binding response omission" begin
    data = (; RKM.CELL.subject, RKM.CELL.ya, times=[[0.1], Float64[], [0.2, 0.3], [0.4]])
    fit = RKBRMI(RKM.direct_series(data))
    observed = RKBRMI(RKM.direct_series(merge(data, (; yc=zero.(data.times)))))
    U = randn(Xoshiro(18), fit.model.layout.total, 2)
    batch = rk_generated_draws(fit, U; seed=21)
    for times in (data.times, reverse(data.times))
        design = merge(data, (; times))
        target = rk_generated_replay(reprocess(fit, design), batch; response_cell_ranks=(yc=1,))
        plan = rk_bound_plan(target.backend)
        @test predictive_targets(target.backend.model, plan).yc.rank == 1
        predict = prepare_predictive(target.backend.model, plan)
        control = reprocess(observed, design)
        reference = prepare_predictive(control.model, rk_bound_plan(control))
        for u in eachcol(target.points)
            actual = predict(u, Xoshiro(42)).yc
            @test length.(actual) == length.(times)
            @test actual == reference(u, Xoshiro(42)).yc
        end
    end
end

@stestset "scalar RK plate prediction after first-binding response omission" begin
    data = (; RKM.CELL.subject, RKM.CELL.x, ya=first.(RKM.CELL.ya))
    fit = RKBRMI(RKM.cell(data))
    observed = RKBRMI(RKM.cell(merge(data, (; yc=first.(RKM.CELL.yc)))))
    U = randn(Xoshiro(33), fit.model.layout.total, 2)
    target = rk_generated_replay(fit, rk_generated_draws(fit, U; seed=8))
    model, plan = target.backend.model, rk_bound_plan(target.backend)
    @test predictive_targets(model, plan).yc.kind === :array
    predict = prepare_predictive(model, plan)
    control = reprocess(observed, data)
    reference = prepare_predictive(control.model, rk_bound_plan(control))
    for u in eachcol(target.points)
        actual = predict(u, Xoshiro(17)).yc
        @test size(actual) == size(data.subject)
        @test mean.(predictive_laws(predict, u).yc) ≈ mean.(predictive_laws(reference, u).yc)
    end
end

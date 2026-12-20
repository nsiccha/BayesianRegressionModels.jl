# test/shared_latent_fields.jl — smooth per-group fields shared, and
# correlated, across predictors of different families (snag
# latent-gp-shared-fd07b491): a linear model of coregionalisation as latent
# fields with loadings.
#
# Run: julia --project=test test/shared_latent_fields.jl [testset filter...]
#
# A grouped HSGP `f ~ 0 + hsgp(day; by=person)` with no likelihood of its own
# is gathered onto each outcome's rows (`f_on = f[pos_on]`) and read there as a
# formula term; its population coefficient is that outcome's loading. Its
# amplitude is known (`sd(f, hsgp(day)) = 1.0`), so the loadings carry the
# scale; a positive bound on the diagonal loadings of a lower-triangular layout
# identifies Q fields' signs and rotation.
#
# - Both backends give the same density; RKBRMI's equals the same model with the
#   loading written as model-scope arithmetic.
# - Adaptive centring (native rows on both backends, RK chart cells): a
#   predictor's data columns keep their projection beside a model-valued column
#   (the gathered field, or a covariate computed from parameters), and its
#   unbounded coefficients keep theirs beside a bounded one. Before, a
#   model-valued column left the native rows without any projection and made
#   `rk_centering_cells` throw (it froze the design, which reads a parameter);
#   one bounded coefficient left SBBRMI's rows without any location and the
#   chart without the predictor's random-effect cells. Two fields' `|p|` block
#   over `person_on` and `person_st` is one chart cell (BRM 0.3.76; before,
#   "its terms read different level indices" skipped it).
# - A whole-predictor R2D2 budget over a model-valued column divides by its
#   variance per draw, as SBBRMI's `brm_col_variances`. Before, RKBRMI refused
#   to build it; an override keeps the loading out of the budget.
# - A tuple `by=` is refused with its reason and this route.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random, Statistics

module SharedLatentFields
using BayesianRegressionModels, Distributions, Random
using StanBlocks

function data(; seed=1)
    rng = Xoshiro(seed)
    P, D = 3, 8
    grid_person = repeat(string.("p", 1:P); inner=D)
    grid_day = repeat(collect(range(-1.0, 1.0; length=D)), P)
    n = P * D
    pos_on = sort(randperm(rng, n)[1:20])
    pos_st = sort(randperm(rng, n)[1:16])
    (; grid_person, grid_day, pos_on, pos_st, x_on=randn(rng, 20), x_st=randn(rng, 16),
       y_on=rand(rng, 0:1, 20), y_st=randn(rng, 16),
       person_on=grid_person[pos_on], person_st=grid_person[pos_st])
end

# One shared field read by a logistic and a normal outcome.
one_field(d) = @brm d begin
    f ~ 0 + hsgp(grid_day; k=4, c=1.5, by=grid_person)
    sd(f, hsgp(grid_day)) = 1.0
    f_on = f[pos_on]
    f_st = f[pos_st]
    on_lp ~ 1 + x_on + f_on
    st_lp ~ 1 + x_st + f_st
    effect(on_lp, :) ~ Normal(0, 1)
    effect(st_lp, :) ~ Normal(0, 1)
    effect(on_lp, f_on) ~ restricted(Normal(0, 1); lower=0)
    sigma ~ Exponential(1)
    y_on .~ BernoulliLogit.(on_lp)
    y_st .~ Normal.(st_lp, sigma)
end

# The same model, the loadings written as model-scope arithmetic.
by_hand(d) = @brm d begin
    f ~ 0 + hsgp(grid_day; k=4, c=1.5, by=grid_person)
    sd(f, hsgp(grid_day)) = 1.0
    on_base ~ 1 + x_on
    st_base ~ 1 + x_st
    effect(on_base, :) ~ Normal(0, 1)
    effect(st_base, :) ~ Normal(0, 1)
    lam_on ~ restricted(Normal(0, 1); lower=0)
    lam_st ~ Normal(0, 1)
    on_lp = on_base .+ lam_on .* f[pos_on]
    st_lp = st_base .+ lam_st .* f[pos_st]
    sigma ~ Exponential(1)
    y_on .~ BernoulliLogit.(on_lp)
    y_st .~ Normal.(st_lp, sigma)
end

# Q = 2 fields, lower-triangular loadings with a positive diagonal, beside the
# outcomes' correlated random intercepts.
two_fields(d) = @brm d begin
    f1 ~ 0 + hsgp(grid_day; k=4, c=1.5, by=grid_person)
    f2 ~ 0 + hsgp(grid_day; k=4, c=1.5, by=grid_person)
    sd(f1, hsgp(grid_day)) = 1.0
    sd(f2, hsgp(grid_day)) = 1.0
    f1_on = f1[pos_on]
    f1_st = f1[pos_st]
    f2_st = f2[pos_st]
    on_lp ~ 1 + x_on + f1_on + (1 | p | person_on)
    st_lp ~ 1 + x_st + f1_st + f2_st + (1 | p | person_st)
    effect(on_lp, :) ~ Normal(0, 1)
    effect(st_lp, :) ~ Normal(0, 1)
    effect(on_lp, f1_on) ~ restricted(Normal(0, 1); lower=0)
    effect(st_lp, f2_st) ~ restricted(Normal(0, 1); lower=0)
    sigma ~ Exponential(1)
    y_on .~ BernoulliLogit.(on_lp)
    y_st .~ Normal.(st_lp, sigma)
end

# A random intercept beside the field; `bound` puts the loading's positive bound on.
field_ranef(d; bound) = bound ? @brm(d, begin
    f ~ 0 + hsgp(grid_day; k=4, c=1.5, by=grid_person)
    sd(f, hsgp(grid_day)) = 1.0
    f_on = f[pos_on]
    on_lp ~ 1 + x_on + f_on + (1 | person_on)
    effect(on_lp, :) ~ Normal(0, 1)
    effect(on_lp, f_on) ~ restricted(Normal(0, 1); lower=0)
    y_on .~ BernoulliLogit.(on_lp)
end) : @brm(d, begin
    f ~ 0 + hsgp(grid_day; k=4, c=1.5, by=grid_person)
    sd(f, hsgp(grid_day)) = 1.0
    f_on = f[pos_on]
    on_lp ~ 1 + x_on + f_on + (1 | person_on)
    effect(on_lp, :) ~ Normal(0, 1)
    y_on .~ BernoulliLogit.(on_lp)
end)

# The same predictor without the field: the reference projection.
no_field(d) = @brm d begin
    on_lp ~ 1 + x_on + (1 | person_on)
    effect(on_lp, :) ~ Normal(0, 1)
    y_on .~ BernoulliLogit.(on_lp)
end

# A covariate computed from a parameter, beside a data column.
param_covariate(d) = @brm d begin
    log_w ~ Normal(0, 1)
    c_on = log.(1 .+ exp(log_w) .* abs.(x_on))
    on_lp ~ 1 + x_on + c_on + (1 | person_on)
    effect(on_lp, :) ~ Normal(0, 1)
    y_on .~ BernoulliLogit.(on_lp)
end

# An R2D2 budget over the predictor's columns, the field's among them.
r2d2_field(d; override) = override ? @brm(d, begin
    f ~ 0 + hsgp(grid_day; k=4, c=1.5, by=grid_person)
    sd(f, hsgp(grid_day)) = 1.0
    f_on = f[pos_on]
    on_lp ~ 1 + x_on + f_on
    effect(on_lp, :) ~ r2d2(R2=Beta(2, 5), tau_bsv=0.5, alpha=0.5)
    effect(on_lp, f_on) ~ Normal(0, 1)
    y_on .~ BernoulliLogit.(on_lp)
end) : @brm(d, begin
    f ~ 0 + hsgp(grid_day; k=4, c=1.5, by=grid_person)
    sd(f, hsgp(grid_day)) = 1.0
    f_on = f[pos_on]
    on_lp ~ 1 + x_on + f_on
    effect(on_lp, :) ~ r2d2(R2=Beta(2, 5), tau_bsv=0.5, alpha=0.5)
    y_on .~ BernoulliLogit.(on_lp)
end)

tuple_by(d) = @brm d begin
    f ~ 0 + hsgp(grid_day; k=4, c=1.5, by=(grid_person, grid_person))
    on_lp ~ 1 + x_on + f[pos_on]
    y_on .~ BernoulliLogit.(on_lp)
end
end

const SL = SharedLatentFields
const DATA = SL.data()
const AD = AutoEnzyme(; mode=Enzyme.Reverse)

# Stan's and RK's full densities and gradients through the coordinate transport.
function sb_rk_difference(brmi, name)
    sb = SBBRMI(brmi; mod=SL, total_groups=())
    rk = RKBRMI(brmi)
    problem = rk_logdensity_problem(rk; ad_backend=AD)
    folder = joinpath(tempdir(), "brm-shared-latent-fields"); mkpath(folder)
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(folder, name * ".stan"))
    transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
    rng = Xoshiro(3); dv = 0.0; dg = 0.0
    for k in 1:5
        u = k == 1 ? zeros(length(transport)) : 0.5 .* randn(rng, length(transport))
        su = brm_rk_point_to_stan(transport, u)
        v, g = LogDensityProblems.logdensity_and_gradient(problem, u)
        sg = similar(su)
        sv, _ = BridgeStan.log_density_gradient!(stan.model, su, sg; propto=false, jacobian=true)
        dv = max(dv, abs(v - (sv + transport.logdensity_offset)))
        dg = max(dg, maximum(abs.(g .- brm_stan_gradient_to_rk(transport, u, sg))))
    end
    dv, dg
end

layout_names(rk) = String.(coordinate_names(rk.model.layout))

# The native random-effect cells' location, by coordinate name: the coefficient
# and each projected term's weight.
function ranef_location(names, rows)
    c = first(c for c in rows.cells if c.family === :ranef)
    (c.location.coefficient == 0 ? nothing : names[c.location.coefficient],
     Dict(names[t.coordinate] => t.weight for t in c.location.terms))
end

function stan_names(brmi, name)
    sb = SBBRMI(brmi; mod=SL, total_groups=())
    folder = joinpath(tempdir(), "brm-shared-latent-fields"); mkpath(folder)
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(folder, name * ".stan"))
    sb, BridgeStan.param_unc_names(stan.model)
end

# Each chart cell's location, evaluated in the program at `x`, against the
# native rows' map `x[coefficient] + Σ weight * x[term]`.
function chart_location_difference(rk; seed=4)
    c = rk_centering_cells(rk)
    rows = adaptive_centering_cells(rk; hsgp=true)
    keys_with_location = [k for k in keys(c.cells) if c.cells[k].location isa Symbol]
    names = Tuple(c.cells[k].location for k in keys_with_location)
    worst = 0.0
    isempty(names) && return c, worst
    for s in 1:3
        x = 0.4 .* randn(Xoshiro(seed + s), length(layout_names(rk)))
        q = ReactiveKernelsPPL.prepare_query(c.model, c.plan, names; exemplars=(x,))
        vals = Base.invokelatest(q, x)
        for (i, key) in enumerate(keys_with_location)
            got = vec(Float64.(length(names) == 1 ? vals : vals[i]))
            want = map(c.design[key].rows) do r
                l = rows.cells[r].location
                (l.coefficient == 0 ? 0.0 : x[l.coefficient]) +
                    sum((t.weight * x[t.coordinate] for t in l.terms); init=0.0)
            end
            worst = max(worst, maximum(abs.(got .- want)))
        end
    end
    c, worst
end

@stestset "SBBRMI and RKBRMI give one density" begin
    for (name, model) in (("one_field", SL.one_field), ("two_fields", SL.two_fields))
        dv, dg = sb_rk_difference(model(DATA), name)
        @test dv < 1e-11
        @test dg < 1e-11
    end
end

@stestset "RK: the field term equals the loading written by hand" begin
    rk, rkh = RKBRMI(SL.one_field(DATA)), RKBRMI(SL.by_hand(DATA))
    na, nb = layout_names(rk), layout_names(rkh)
    # The bounded loading splits the coefficients into scalars.
    rename = Dict("pop_on_lp.beta_pop_1" => "pop_on_base.beta_pop.1",
        "pop_on_lp.beta_pop_2" => "pop_on_base.beta_pop.2", "pop_on_lp.beta_pop_3" => "lam_on",
        "pop_st_lp.beta_pop.1" => "pop_st_base.beta_pop.1",
        "pop_st_lp.beta_pop.2" => "pop_st_base.beta_pop.2", "pop_st_lp.beta_pop.3" => "lam_st")
    perm = [findfirst(==(get(rename, n, n)), nb) for n in na]
    @test all(!isnothing, perm) && sort(perm) == 1:length(nb)
    pa, pb = rk_logdensity_problem(rk; ad_backend=AD), rk_logdensity_problem(rkh; ad_backend=AD)
    rng = Xoshiro(7)
    for k in 1:5
        u = k == 1 ? zeros(length(na)) : 0.6 .* randn(rng, length(na))
        ub = similar(u); ub[perm] = u
        la, ga = LogDensityProblems.logdensity_and_gradient(pa, u)
        lb, gb = LogDensityProblems.logdensity_and_gradient(pb, ub)
        @test la ≈ lb atol=1e-12 rtol=1e-12
        @test ga ≈ gb[perm] atol=1e-12 rtol=1e-12
    end
end

@stestset "native cells: data columns keep their projection beside a model value" begin
    rk_ref = RKBRMI(SL.no_field(DATA))
    coefficient, terms = ranef_location(layout_names(rk_ref), adaptive_centering_cells(rk_ref))
    @test coefficient == "pop_on_lp.beta_pop.1"
    @test only(keys(terms)) == "pop_on_lp.beta_pop.2"
    w = terms["pop_on_lp.beta_pop.2"]
    @test w != 0
    # the field (free or bounded loading) and a parameter covariate project
    # nothing of their own; the data column keeps the reference weight
    for (model, intercept, slope) in (
            (SL.field_ranef(DATA; bound=false), "pop_on_lp.beta_pop.1", "pop_on_lp.beta_pop.2"),
            (SL.field_ranef(DATA; bound=true), "pop_on_lp.beta_pop_1", "pop_on_lp.beta_pop_2"),
            (SL.param_covariate(DATA), "pop_on_lp.beta_pop.1", "pop_on_lp.beta_pop.2"))
        rk = RKBRMI(model)
        got = ranef_location(layout_names(rk), adaptive_centering_cells(rk; hsgp=true))
        @test got[1] == intercept
        @test collect(keys(got[2])) == [slope]
        @test got[2][slope] ≈ w rtol=1e-12
    end
    # SBBRMI's rows: the same weights, and a bounded loading keeps the others
    for (bound, name) in ((false, "field_ranef_free"), (true, "field_ranef_bound"))
        sb, names = stan_names(SL.field_ranef(DATA; bound), name)
        got = ranef_location(names, adaptive_centering_cells(sb, names))
        @test got[1] == "pop_on_lp_beta_pop.1"
        @test collect(keys(got[2])) == ["pop_on_lp_beta_pop.2"]
        @test got[2]["pop_on_lp_beta_pop.2"] ≈ w rtol=1e-12
    end
end

@stestset "chart cells: the field and the random intercepts, locations as native" begin
    for (model, cells) in (
            (SL.field_ranef(DATA; bound=false), (Symbol("b_person_on.z"), Symbol("f.z"))),
            (SL.field_ranef(DATA; bound=true), (Symbol("b_person_on.z"), Symbol("f.z"))),
            (SL.param_covariate(DATA), (Symbol("b_person_on.z"),)),
            (SL.one_field(DATA), (Symbol("f.z"),)),
            (SL.two_fields(DATA), (Symbol("b_p_person_on.z"), Symbol("f1.z"), Symbol("f2.z"))))
        c, worst = chart_location_difference(RKBRMI(model))
        @test Set(keys(c.cells)) == Set(cells)
        @test isempty(c.skipped)
        @test worst < 1e-12
    end
end

@stestset "R2D2 over a field: its variance per draw" begin
    for override in (false, true)
        rk = RKBRMI(SL.r2d2_field(DATA; override))
        names = layout_names(rk)
        layout = rk.model.layout
        plan = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)._rk_translated_plan(rk.plan)
        prior(u) = Base.invokelatest(ReactiveKernelsPPL.prepare_query(rk.model, plan, :prior), u)
        # the prior terms that read R2, the shares, the coefficients and `f_on`
        function budget(u)
            nt = ReactiveKernelsPPL.constrain(layout, u)
            R2, beta = nt.r2d2_on_lp_R2, collect(nt.pop_on_lp.beta_pop)
            f_on = rk_draw_values(rk, reshape(u, :, 1), (:f_on,)).f_on[1]
            lp = logpdf(Beta(2, 5), R2) + logpdf(Normal(0, 1), beta[1])
            if override
                lp + logpdf(Normal(0, 0.5 * sqrt(R2 / var(DATA.x_on))), beta[2]) +
                    logpdf(Normal(0, 1), beta[3])
            else
                phi = nt.r2d2_on_lp_phi
                lp + logpdf(Dirichlet([0.5, 0.5]), phi) +
                    logpdf(Normal(0, 0.5 * sqrt(phi[1] * R2 / var(DATA.x_on))), beta[2]) +
                    logpdf(Normal(0, 0.5 * sqrt(phi[2] * R2 / var(f_on))), beta[3])
            end
        end
        rng = Xoshiro(5)
        u1 = 0.5 .* randn(rng, layout.total)
        # moving the budget alone: the field's terms cancel
        u2 = copy(u1)
        for (i, n) in enumerate(names)
            (startswith(n, "pop_on_lp.") || startswith(n, "r2d2_")) && (u2[i] += 0.3 * randn(rng))
        end
        @test prior(u2) - prior(u1) ≈ budget(u2) - budget(u1) atol=1e-12 rtol=1e-12
        # moving the field alone: its standard normal weights, and the loading's
        # scale through `Var(f_on)` unless the override takes it out
        fz = [i for (i, n) in enumerate(names) if startswith(n, "f.z.")]
        u3 = copy(u1); u3[fz] .+= 0.4 .* randn(rng, length(fz))
        dz = -(sum(abs2, u3[fz]) - sum(abs2, u1[fz])) / 2
        @test prior(u3) - prior(u1) ≈ dz + budget(u3) - budget(u1) atol=1e-12 rtol=1e-12
        override || @test budget(u3) != budget(u1)
    end
end

@stestset "a tuple `by=` is refused with its reason" begin
    reason = "`by=` takes one grouping column"
    @test_throws reason RKBRMI(SL.tuple_by(DATA))
    @test_throws reason SBBRMI(SL.tuple_by(DATA); mod=SL, total_groups=())
    @test_throws "brm-use: shared latent fields" RKBRMI(SL.tuple_by(DATA))
end

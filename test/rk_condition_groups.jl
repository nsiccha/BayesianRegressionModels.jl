# julia --project=test test/rk_condition_groups.jl
#
# `rk_design_binder(rk; condition_groups)`: `rk_new_population_effects` draws a
# conditioned grouping's new levels from their conditional given the design's
# readings. Checked against the conditional's inputs computed independently
# from the constrained fitted draw (the draws themselves are
# test/conditional_levels.jl's), and against SBBRMI's replay of the same draw.
module TestRKConditionGroups
using BayesianRegressionModels, ReactiveKernelsPPL, StanBlocks, BridgeStan, Random, Statistics, Test
const BRM = BayesianRegressionModels

const model = @brm begin
    level ~ 0 + factor(kind) + (1 | prof) + (1 | site)
    log(m_prev) ~ 0 + offset(level) + offset(log_n_prev)
    phi ~ Exponential(1.)
    prev_total .~ NegativeBinomial2.(m_prev, n_prev .* phi)
    log(mu) ~ 0 + offset(level) + (1 | batch)
    count .~ NegativeBinomial2.(mu, 3.)
end
const train = (; kind=["a","b","a","b"], prof=[1,1,2,2], site=1:4, batch=[1,1,2,2],
               n_prev=[3.,4.,5.,6.], log_n_prev=log.([3.,4.,5.,6.]), prev_total=[3,0,7,2],
               count=[3,2,4,1])
# New sites; site 41 is read twice. Profiles 1 and 2 are fitted levels.
const future = (; kind=["a","b","b","a"], prof=[1,1,2,1], site=[41,41,42,43], batch=[7,7,7,8],
                n_prev=[2.,3.,4.,1.], log_n_prev=log.([2.,3.,4.,1.]), prev_total=[1,5,0,9])
const seed = 23
const rk = RKBRMI(model(train))
const U = randn(Xoshiro(3), rk.model.layout.total, 5) ./ 2

# Level positions: the binder's level sets are sorted.
positions(v) = Int.(indexin(v, sort(unique(v))))
const ext = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
draw_rng(group, z, d) = Xoshiro(UInt128(ext._rk_population_key(seed, (group,), Symbol(:condition_, z))) << 64 | UInt128(d))
const z_site = Symbol("b_site.z")

# The log mean of each reading at a zero effect of the new sites (and, with
# `fitted_prof=false`, of new profiles), and its log shape.
function reading_inputs(c, rows; fitted_prof=true)
    kind = Dict("a" => c.level_kind[1], "b" => c.level_kind[2])
    prof = fitted_prof ? c.b_prof.tau[1] .* c.b_prof.z[rows.prof, 1] : zeros(length(rows.kind))
    shift = [kind[k] for k in rows.kind] .+ prof .+ rows.log_n_prev
    shift, log.(rows.n_prev .* c.phi)
end

@testset "a count reading's new levels, from the fitted draw's conditional" begin
    binder = rk_design_binder(rk; resample_groups=(:batch,), condition_groups=(site=:prev_total,))
    @test binder.resample_groups == (:batch, :site)
    @test occursin("condition_groups=(site = :prev_total,)", sprint(show, binder))
    effects = rk_new_population_effects(binder, future, U; seed)
    @test size(effects.b_site) == (3, 1, 5)
    for d in axes(U, 2)
        c = constrain(rk.model.layout, U[:, d])
        shift, aux = reading_inputs(c, future)
        x = BRM._brm_conditional_levels(draw_rng(:site, z_site, d), 3, future.prev_total, shift,
            aux, positions(future.site), c.b_site.tau[1], 3)
        @test effects.b_site[:, 1, d] ≈ c.b_site.tau[1] .* x rtol=1e-8
    end
    # Other groupings draw as they do without the condition.
    plain = rk_new_population_effects(rk_design_binder(rk; resample_groups=(:batch, :site)),
        future, U; seed)
    @test effects.b_batch == plain.b_batch
    @test effects.b_site != plain.b_site
    # Draw positions select the same draws.
    @test rk_new_population_effects(binder, future, U[:, [4, 2]]; seed,
        draw_positions=[4, 2]).b_site == effects.b_site[:, :, [4, 2]]
    @test_throws "does not supply" rk_new_population_effects(binder,
        Base.structdiff(future, (; prev_total=0)), U; seed)
end

@testset "a redrawn profile read by the reading, jointly with the sites in it" begin
    binder = rk_design_binder(rk; resample_groups=(:batch, :prof), condition_groups=(site=:prev_total,))
    nested = merge(future, (; prof=[8,8,8,9]))
    effects = rk_new_population_effects(binder, nested, U; seed)
    for d in axes(U, 2)
        c = constrain(rk.model.layout, U[:, d])
        shift, aux = reading_inputs(c, nested; fitted_prof=false)
        ξ, x = BRM._brm_joint_conditional_levels(draw_rng(:site, z_site, d), 3, nested.prev_total,
            shift, aux, positions(nested.site), c.b_site.tau[1], 3, [1, 1, 2], c.b_prof.tau[1], 2)
        @test effects.b_site[:, 1, d] ≈ c.b_site.tau[1] .* x rtol=1e-8
        @test effects.b_prof[:, 1, d] ≈ c.b_prof.tau[1] .* ξ rtol=1e-8
    end
    # Site 41 is read in profiles 8 and 9.
    @test_throws "must nest it" rk_new_population_effects(binder,
        merge(future, (; prof=[8,9,8,9])), U; seed)
end

@testset "a reading the binder cannot condition on is refused, naming it" begin
    @test_throws "not a data column" rk_design_binder(rk; condition_groups=(nope=:prev_total,))
    @test_throws "one observed model-scope response named `missing_reading`" rk_design_binder(rk;
        condition_groups=(site=:missing_reading,))
    # `count`'s log mean reads both redrawn profiles and redrawn batches.
    @test_throws "at most one, nesting `site`" rk_design_binder(rk; resample_groups=(:prof, :batch),
        condition_groups=(site=:count,))
end

const gaussian = @brm begin
    level ~ 0 + factor(kind) + (1 | area) + (1 | site)
    sd(level, site) ~ Exponential(1.)
    extra_sd ~ Exponential(1.)
    noise = sqrt.(se .* se .+ coarse .* extra_sd .* extra_sd)
    reading .~ Normal.(level, noise)
    log(mu) ~ 0 + offset(level) + coarse + (1 | batch) + offset(log_n)
    count .~ NegativeBinomial2.(mu, 4.)
end

@testset "a Normal reading's new levels, in closed form" begin
    data = (; kind=["a","b","a","b"], area=[1,2,1,2], site=1:4, batch=[1,1,2,2],
            se=fill(.5,4), coarse=[0.,1.,0.,0.], log_n=fill(log(3.),4),
            reading=[1.,0.,2.,1.], count=[3,2,4,1])
    rows = (; kind=["a","b","b","a"], area=[1,2,2,1], site=[17,4,17,39], batch=[3,3,3,4],
            se=[.5,.5,1.,2.], coarse=[0.,1.,0.,0.], log_n=[0.,1.,0.,1.], reading=[-2.,2.,1.,3.])
    g = RKBRMI(gaussian(data))
    V = randn(Xoshiro(8), g.model.layout.total, 3) ./ 2
    binder = rk_design_binder(g; resample_groups=(:batch,), condition_groups=(site=:reading,))
    effects = rk_new_population_effects(binder, rows, V; seed)
    # `sd(level, site)` names the site block after its scale's prior.
    site = only(binder.conditions)
    @test site.block === :b_level__site_site
    @test_throws "b_level__site_site" rk_new_population_query(binder, rows)
    @test_throws "condition_groups" rk_new_population_keys(binder, seed)
    for d in axes(V, 2)
        c = constrain(g.model.layout, V[:, d])
        shift = [c.level_kind[k == "a" ? 1 : 2] for k in rows.kind] .+
            c.b_area.tau[1] .* c.b_area.z[rows.area, 1]
        noise = sqrt.(rows.se .^ 2 .+ rows.coarse .* c.extra_sd^2)
        tau = getproperty(c, site.block).tau[1]
        x = BRM._brm_conditional_levels(draw_rng(:site, site.z, d), 0, rows.reading, shift, noise,
            positions(rows.site), tau, 3)
        @test getproperty(effects, site.block)[:, 1, d] ≈ tau .* x rtol=1e-8
    end
end

@testset "RK and SBBRMI draw the same conditional at one fitted draw" begin
    sb = SBBRMI(model(train); mod=@__MODULE__, total_groups=())
    replay = reprocess(sb, future; condition_groups=(site=:prev_total,), resample_groups=[:batch])
    n = 4000
    mktempdir() do dir
        fit_model = StanBlocks.stan_instantiate(sb; path=joinpath(dir, "fit.stan")).model
        fit_names = BridgeStan.param_unc_names(fit_model)
        transport = brm_coordinate_transport(rk, sb, fit_names)
        point = brm_rk_point_to_stan(transport, U[:, 1])
        target = StanBlocks.stan_instantiate(replay; path=joinpath(dir, "forecast.stan")).model
        v = vec(transport_draws(sb, replay, permutedims(point), fit_names,
            BridgeStan.param_unc_names(target)))
        names = string.(BridgeStan.param_names(target; include_tp=true, include_gq=true))
        index = [only(findall(==("level.$i"), names)) for i in 1:4]
        levels = reduce(hcat, [BridgeStan.param_constrain(target, v; include_tp=true,
            include_gq=true, rng=BridgeStan.StanRNG(target, 900 + i))[index] for i in 1:n])
        c = constrain(rk.model.layout, U[:, 1])
        shift, _ = reading_inputs(c, future)
        stan = levels .- (shift .- future.log_n_prev)
        @test stan[1, :] ≈ stan[2, :]
        binder = rk_design_binder(rk; resample_groups=(:batch,), condition_groups=(site=:prev_total,))
        ours = rk_new_population_effects(binder, future, repeat(U[:, 1:1], 1, n); seed,
            draw_positions=1:n).b_site[:, 1, :]
        for (row, level) in ((1, 1), (3, 2), (4, 3))
            a, b = stan[row, :], ours[level, :]
            @test abs(mean(a) - mean(b)) < 5 * std(b) * sqrt(2 / n)
            @test std(a) ≈ std(b) rtol=.08
        end
    end
end
end

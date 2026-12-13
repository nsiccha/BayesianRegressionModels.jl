# julia --project=test test/condition_groups.jl
module TestConditionGroups
using BayesianRegressionModels, StanBlocks, BridgeStan, Random, Test, Statistics
const BRM = BayesianRegressionModels

const model = @brm begin
    level ~ 0 + factor(kind) + (1 | area) + (1 | site)
    sd(level, site) ~ Exponential(1.)
    extra_sd ~ Exponential(1.)
    noise = sqrt.(se .* se .+ coarse .* extra_sd .* extra_sd)
    reading .~ Normal.(level, noise)
    log(mu) ~ 0 + offset(level) + coarse + (1 | batch) + offset(log_n)
    count .~ NegativeBinomial2.(mu, 4.)
end
const train = (; kind=["a","b","a","b"], area=[1,2,1,2], site=1:4, batch=[1,1,2,2],
               se=fill(.5,4), coarse=[0.,1.,0.,0.], log_n=fill(log(3.),4),
               reading=[1.,0.,2.,1.], count=[3,2,4,1])
const future = (; kind=["a","b","b","a"], area=[1,2,2,1], site=[17,4,17,39], batch=[3,3,3,4],
                se=[.5,.5,1.,2.], coarse=[0.,1.,0.,0.], log_n=[0.,1.,0.,1.],
                reading=[-2.,2.,1.,3.])

@testset "Gaussian measurement conditions each replayed intercept" begin
    joint = model(train)
    context = BRM._brm_backend_context(joint)
    projected = BRM._adaptive_numeric_columns(joint, context, :mu, length(train.site),
                                               name -> name === :coarse ? 1 : 0)
    @test only(projected).label === :coarse
    @test only(projected).values == train.coarse
    sb = SBBRMI(joint; mod=@__MODULE__, total_groups=())
    selection = (; site=:reading)
    replay = reprocess(sb, future; condition_groups=selection, resample_groups=:batch)
    plan = reprocess(generative_plan(sb), future; condition_groups=selection, resample_groups=:batch)
    @test Set(plan.cv_groups) == Set([:site,:batch])
    @test StanBlocks.stan_code(plan) == StanBlocks.stan_code(replay)
    @test restan_data(sb, future; condition_groups=selection, resample_groups=:batch) == BRM.stan_data(plan)
    @test only(filter(b -> b.group === :site, ranef_blocks(replay))).generated
    @test length(brm_outputs(brm_descriptor(replay); component=:conditional_moments)) == 1
    @test_throws ArgumentError reprocess(sb, future; condition_groups=selection, resample_groups=:site)
    @test_throws ArgumentError reprocess(sb, future; condition_groups=(site=:count,), resample_groups=:batch)
    # `count`'s log mean also reads the redrawn `batch` effect, whose new levels
    # nest the sites: they are drawn jointly with them. With the redrawn `area`
    # too, the sites' readings read two redrawn groupings.
    @test occursin("brm_joint_outer_rng", StanBlocks.stan_code(reprocess(sb,
        merge(future,(;count=ones(Int,4))); condition_groups=(site=:count,), resample_groups=:batch)))
    @test_throws "at most one, nesting `site`" reprocess(sb, merge(future,(;count=ones(Int,4)));
        condition_groups=(site=:count,), resample_groups=[:batch, :area])
    @test_throws ArgumentError reprocess(sb, future; condition_groups=(batch=:reading,), resample_groups=:site)
    # The reading reads two conditioned groupings, neither drawn given the other.
    @test_throws "conditioned on a reading of their own" reprocess(sb, future;
        condition_groups=(site=:reading, area=:reading), resample_groups=:batch)

    rebound = reprocess(replay, merge(future,(; reading=-future.reading)))
    @test StanBlocks.stan_code(rebound) == StanBlocks.stan_code(replay)
    @test_throws ArgumentError reprocess(replay, Base.structdiff(future, (; reading=nothing)))
    @test_throws ArgumentError reprocess(sb, merge(future,(;count=ones(Int,4)));
        condition_groups=selection, resample_groups=:batch, held_out=:reading)

    mktempdir() do dir
        from = StanBlocks.stan_instantiate(sb; path=joinpath(dir,"training.stan")).model
        to = StanBlocks.stan_instantiate(replay; path=joinpath(dir,"forecast.stan")).model
        training_names = string.(BridgeStan.param_unc_names(from))
        forecast_names = string.(BridgeStan.param_unc_names(to))
        u = zeros(1, length(training_names))
        u[1, only(findall(==("cat_level_kind_beta.1"),training_names))] = .7
        u[1, only(findall(==("cat_level_kind_beta.2"),training_names))] = -.4
        v = vec(BRM.transport_draws(sb,replay,u,training_names,forecast_names))
        names = string.(BridgeStan.param_names(to; include_tp=true,include_gq=true))
        col(key) = only(findall(==(key),names))
        cols = [col("level.$i") for i in 1:4]
        mus = [col("mu.$i") for i in 1:4]
        rng = BridgeStan.StanRNG(to, 925)
        draws = reduce(hcat, [BridgeStan.param_constrain(to,v; include_tp=true,include_gq=true,rng)
                              for _ in 1:4000])
        profile = [.7,-.4,-.4,.7]
        effects = draws[cols,:] .- profile
        @test effects[1,:] ≈ effects[3,:]
        @test log.(draws[mus[1],:] ./ draws[mus[3],:]) ≈ fill(profile[1]-profile[3],4000)
        for site in unique(future.site)
            rows = findall(==(site),future.site)
            weights = inv.(future.se[rows].^2 .+ future.coarse[rows])
            variance = inv(1 + sum(weights))
            location = variance * sum(weights .* (future.reading[rows] .- profile[rows]))
            b = effects[first(rows),:]
            @test mean(b) ≈ location atol=5sqrt(variance/length(b))
            @test var(b) ≈ variance rtol=.09
        end
        @test abs(cor(effects[1,:],effects[2,:])) < .06
    end
end

@testset "single observation with a scalar sampling error and default group scale" begin
    direct = @brm begin
        level ~ 0 + (1 | site)
        reading .~ Normal.(level, 0.5)
        log(mu) ~ 0 + offset(level)
        count .~ NegativeBinomial2.(mu, 3.)
    end
    sb = SBBRMI(direct(train); mod=@__MODULE__, total_groups=())
    replay(x) = reprocess(sb, (; site=[42], reading=[x]); condition_groups=(site=:reading,))
    mktempdir() do dir
        function samples(x)
            target = StanBlocks.stan_instantiate(replay(x); path=joinpath(dir,"one.stan")).model
            v = zeros(length(BridgeStan.param_unc_names(target)))
            names = string.(BridgeStan.param_names(target; include_tp=true,include_gq=true))
            k = only(findall(==("level.1"),names))
            # Discrete outcome draws consume a variable number of random bits.
            # Pair seeds per replication so subsequent draws stay aligned.
            [BridgeStan.param_constrain(target,v; include_tp=true,include_gq=true,
                rng=BridgeStan.StanRNG(target, 109+i))[k] for i in 1:3000]
        end
        a, b = samples(-2.), samples(2.)
        @test b .- a ≈ fill(3.2,length(a))
        @test mean(a) ≈ -1.6 atol=.04
        @test var(b) ≈ .2 atol=.02

        # One observed zero count at the first of two visits sharing this site.
        # The second visit's expected count integrates exp(level) against the
        # joint Normal prior, measurement density and one NB2 probability.
        pzero(t) = (3 / (3 + exp(t)))^3
        grid = -3:.005:5
        mass = @. exp(-grid^2/2 - (2-grid)^2/(2*.5^2)) * pzero(grid)
        expected = sum(exp.(grid) .* mass) / sum(mass)
        w = pzero.(b)
        w ./= sum(w)
        rate = exp.(b)
        estimate = sum(w .* rate)
        @test estimate ≈ expected atol=5sqrt(sum(abs2, w .* (rate .- estimate)))
    end
end

# A count reading of a new level: last season's total `prev_total` over
# `n_prev` sampled trips, `log(m_prev) = level + log(n_prev)`. Its conditional
# given the count is log-concave but not Gaussian; the replay draws it exactly.
const count_readings = (
    poisson = @brm(begin
        level ~ 0 + factor(kind) + (1 | site)
        log(m_prev) ~ 0 + offset(level) + offset(log_n_prev)
        prev_total .~ Poisson.(m_prev)
        log(mu) ~ 0 + offset(level)
        count .~ NegativeBinomial2.(mu, 3.)
    end),
    nb2 = @brm(begin
        level ~ 0 + factor(kind) + (1 | site)
        log(m_prev) ~ 0 + offset(level) + offset(log_n_prev)
        prev_total .~ NegativeBinomial2.(m_prev, 2.)
        log(mu) ~ 0 + offset(level)
        count .~ NegativeBinomial2.(mu, 3.)
    end),
    # The shape grows with the effort, through a fitted parameter.
    nb2_effort = @brm(begin
        level ~ 0 + factor(kind) + (1 | site)
        log(m_prev) ~ 0 + offset(level) + offset(log_n_prev)
        phi ~ Exponential(1.)
        prev_total .~ NegativeBinomial2.(m_prev, n_prev .* phi)
        log(mu) ~ 0 + offset(level)
        count .~ NegativeBinomial2.(mu, 3.)
    end),
)
const count_train = (; kind=["a","b","a","b"], site=1:4, n_prev=[3.,4.,5.,6.],
                     log_n_prev=log.([3.,4.,5.,6.]), prev_total=[3,0,7,2], count=[3,2,4,1])

# The standardized intercept's exact posterior by quadrature: prior N(0, 1),
# each reading `y` at log mean `a + x` (Poisson, or NB2 with shape `phi`).
function count_posterior(ys, as; phi=Inf, f=identity)
    grid = -12:1e-3:12
    loglik(y, eta) = phi == Inf ? y * eta - exp(eta) : y * eta - (y + phi) * log(phi + exp(eta))
    lw = [-x^2 / 2 + sum(loglik(y, a + x) for (y, a) in zip(ys, as); init=0.) for x in grid]
    w = exp.(lw .- maximum(lw)); w ./= sum(w)
    m = sum(w .* grid)
    (; mean=m, sd=sqrt(sum(w .* (grid .- m) .^ 2)), expect=sum(w .* f.(grid)))
end

function replay_draws(replay, dir, file, cols; n=4000, seed=0, v=nothing)
    target = StanBlocks.stan_instantiate(replay; path=joinpath(dir, file)).model
    names = string.(BridgeStan.param_names(target; include_tp=true, include_gq=true))
    v = something(v, zeros(length(BridgeStan.param_unc_names(target))))
    idx = [only(findall(==(c), names)) for c in cols]
    reduce(hcat, [BridgeStan.param_constrain(target, v; include_tp=true, include_gq=true,
        rng=BridgeStan.StanRNG(target, seed + i))[idx] for i in 1:n])
end

@testset "a count reading conditions each replayed intercept exactly" begin
    mktempdir() do dir
        for family in keys(count_readings)
            sb = SBBRMI(count_readings[family](count_train); mod=@__MODULE__, total_groups=())
            for y in (0, 3, 40)
                rows = (; kind=["a"], site=[42], n_prev=[10.], log_n_prev=[log(10.)], prev_total=[y])
                replay = reprocess(sb, rows; condition_groups=(site=:prev_total,))
                @test occursin("brm_count_conditional_rng", StanBlocks.stan_code(replay))
                @test only(filter(b -> b.group === :site, ranef_blocks(replay))).generated
                @test isempty(brm_outputs(brm_descriptor(replay); component=:conditional_moments))
                # At the zero point every fitted coordinate is 0: profile 0, site SD 1.
                if family === :nb2_effort
                    draws = replay_draws(replay, dir, "$(family)_$y.stan", ["level.1", "phi"]; seed=100y)
                    x = draws[1, :]
                    # The shape is evaluated at the transported draw: 10 phi.
                    phi = 10 * only(unique(draws[2, :]))
                else
                    x = vec(replay_draws(replay, dir, "$(family)_$y.stan", ["level.1"]; seed=100y))
                    phi = family === :nb2 ? 2. : Inf
                end
                exact = count_posterior([y], [log(10.)]; phi)
                @test mean(x) ≈ exact.mean atol=5exact.sd/sqrt(length(x))
                @test std(x) ≈ exact.sd rtol=.06
            end
        end
    end
end

@testset "several count readings of one level, at the fitted profile" begin
    sb = SBBRMI(count_readings.poisson(count_train); mod=@__MODULE__, total_groups=())
    # Site 42 is read twice (0 and 7 at different efforts); site 43 once.
    rows = (; kind=["a","b","a"], site=[42,42,43], log_n_prev=[0.,1.,log(3.)], prev_total=[0,7,2])
    replay = reprocess(sb, rows; condition_groups=(site=:prev_total,))
    mktempdir() do dir
        from = StanBlocks.stan_instantiate(sb; path=joinpath(dir, "training.stan")).model
        to = StanBlocks.stan_instantiate(replay; path=joinpath(dir, "forecast.stan")).model
        training_names = string.(BridgeStan.param_unc_names(from))
        u = zeros(1, length(training_names))
        u[1, only(findall(==("cat_level_kind_beta.1"), training_names))] = .7
        u[1, only(findall(==("cat_level_kind_beta.2"), training_names))] = -.4
        v = vec(BRM.transport_draws(sb, replay, u, training_names,
                                    string.(BridgeStan.param_unc_names(to))))
        levels = replay_draws(replay, dir, "forecast.stan", ["level.1", "level.2", "level.3"]; v)
        profile = [.7, -.4, .7]
        effects = levels .- profile
        # One draw per level, shared by its rows.
        @test effects[1, :] ≈ effects[2, :]
        site42 = count_posterior([0, 7], [.7, -.4 + 1.])
        site43 = count_posterior([2], [.7 + log(3.)])
        n = size(effects, 2)
        @test mean(effects[1, :]) ≈ site42.mean atol=5site42.sd/sqrt(n)
        @test std(effects[1, :]) ≈ site42.sd rtol=.06
        @test mean(effects[3, :]) ≈ site43.mean atol=5site43.sd/sqrt(n)
        @test std(effects[3, :]) ≈ site43.sd rtol=.06
        @test abs(cor(effects[1, :], effects[3, :])) < .06
    end
end

# Draws of `cols` from `replay` at the fitted point whose training coordinates
# `at` sets (all others 0).
function replay_at(sb, replay, dir, at, cols; kwargs...)
    from = StanBlocks.stan_instantiate(sb; path=joinpath(dir, "training.stan")).model
    to = StanBlocks.stan_instantiate(replay; path=joinpath(dir, "forecast.stan")).model
    names = string.(BridgeStan.param_unc_names(from))
    u = zeros(1, length(names))
    for (name, value) in at
        u[1, only(findall(==(name), names))] = value
    end
    v = vec(BRM.transport_draws(sb, replay, u, names, string.(BridgeStan.param_unc_names(to))))
    replay_draws(replay, dir, "forecast.stan", cols; v, kwargs...)
end

# `stan` (rows × draws) against draws of the same law from the plain-Julia
# reference, which test/conditional_levels.jl checks against quadrature.
function same_law(stan, ref, rows)
    n = size(stan, 2)
    for i in rows
        @test abs(mean(stan[i, :]) - mean(ref[i, :])) < 5 * std(ref[i, :]) * sqrt(2 / n)
        @test std(stan[i, :]) ≈ std(ref[i, :]) rtol=.08
    end
end

@testset "a redrawn profile read by count readings, drawn jointly with its sites" begin
    profiled = @brm begin
        level ~ 0 + factor(kind) + (1 | prof) + (1 | site)
        log(m_prev) ~ 0 + offset(level) + offset(log_n_prev)
        prev_total .~ Poisson.(m_prev)
        log(mu) ~ 0 + offset(level)
        count .~ NegativeBinomial2.(mu, 3.)
    end
    sb = SBBRMI(profiled(merge(count_train, (; prof=[1,1,2,2]))); mod=@__MODULE__,
                total_groups=())
    # New profile 8 holds site 41 (read twice) and site 42; new profile 9, site 43.
    rows = (; kind=["a","b","a","a"], prof=[8,8,8,9], site=[41,41,42,43],
            log_n_prev=[0., 1., log(3.), log(2.)], prev_total=[0, 7, 2, 9])
    replay = reprocess(sb, rows; condition_groups=(site=:prev_total,), resample_groups=:prof)
    @test occursin("brm_joint_outer_rng", StanBlocks.stan_code(replay))
    at = ("cat_level_kind_beta.1" => .3, "cat_level_kind_beta.2" => -.2,
          "r_level_site_log_scale" => log(1.5), "r_level_prof_log_scale" => log(.6))
    cols = ["level.$i" for i in 1:4]
    n = 4000
    stan = mktempdir(dir -> replay_at(sb, replay, dir, at, cols; n, seed=700))
    kind = [.3, -.2, .3, .3]
    # Rows 1 and 2 read one site.
    @test stan[1, :] .- kind[1] ≈ stan[2, :] .- kind[2]
    index, outer = [1, 1, 2, 3], [1, 1, 2]
    ref = reduce(hcat, map(1:n) do d
        ξ, x = BRM._brm_joint_conditional_levels(Xoshiro(d), 1, rows.prev_total,
            kind .+ rows.log_n_prev, zeros(4), index, 1.5, 3, outer, .6, 2)
        kind .+ .6 .* ξ[outer[index]] .+ 1.5 .* x[index]
    end)
    same_law(stan, ref, (1, 3, 4))
    # Sites 41 and 42 share their profile's draw; site 43 does not.
    @test cor(stan[1, :], stan[3, :]) ≈ cor(ref[1, :], ref[3, :]) atol=.08
    @test abs(cor(stan[1, :], stan[4, :])) < .06
    # Site 41 is read in both profiles, which therefore do not nest it.
    crossed = reprocess(sb, merge(rows, (; prof=[8,9,8,9])); condition_groups=(site=:prev_total,),
                        resample_groups=:prof)
    @test_throws "must nest it" mktempdir(dir -> replay_draws(crossed, dir, "crossed.stan", cols; n=1))
end

@testset "deviated count readings: the level, then each deviation given it" begin
    deviated = @brm begin
        level ~ 0 + factor(kind) + (1 | prof) + (1 | site)
        log(m_prev) ~ 0 + offset(level) + offset(log_n_prev) + (0 + near | reading) +
            (0 + coarse | reading)
        prev_total .~ Poisson.(m_prev)
        log(mu) ~ 0 + offset(level)
        count .~ NegativeBinomial2.(mu, 3.)
    end
    sb = SBBRMI(deviated(merge(count_train, (; prof=[1,1,2,2], reading=1:4, near=[0.,1.,0.,0.],
        coarse=[0.,0.,1.,0.]))); mod=@__MODULE__, total_groups=())
    # Each reading's own deviation level; new profile 8 holds sites 41-43, 9 holds 44.
    rows = (; kind=["a","b","a","a"], prof=[8,8,8,9], site=[41,42,43,44], reading=[51,52,53,54],
            near=[0.,1.,0.,1.], coarse=[0.,0.,1.,1.], log_n_prev=[0., 1., log(3.), log(2.)],
            prev_total=[0, 7, 2, 9])
    at = ("cat_level_kind_beta.1" => .3, "cat_level_kind_beta.2" => -.2,
          "r_level_site_log_scale" => log(1.5), "r_level_prof_log_scale" => log(.6),
          "b_m_prev__reading_reading_tau.1" => log(.5),
          "b_m_prev__reading__block__2_reading_tau.1" => log(.9))
    cols = vcat(["level.$i" for i in 1:4], ["log_m_prev.$i" for i in 1:4])
    kind = [.3, -.2, .3, .3]
    n = 4000
    Z = [rows.near rows.coarse]
    split(D) = vcat(D[1:4, :], D[5:8, :] .- D[1:4, :] .- rows.log_n_prev)
    function reference(rows, index, groups; kw...)
        reduce(hcat, map(1:n) do d
            ξ, x, z = BRM._brm_deviated_conditional_levels(Xoshiro(d), 1, rows.prev_total,
                kind .+ rows.log_n_prev, zeros(4), index, 1.5, groups, Z, [.5, .9], 1:4, 4; kw...)
            outer = isempty(ξ) ? zeros(4) : .6 .* ξ[[1, 1, 1, 2]]
            vcat(kind .+ outer .+ 1.5 .* x[index], [.5 * Z[i, 1] * z[1, i] + .9 * Z[i, 2] * z[2, i] for i in 1:4])
        end)
    end
    # With the profile redrawn: profile, then each site, then each deviation.
    replay = reprocess(sb, rows; condition_groups=(site=:prev_total,), resample_groups=[:prof, :reading])
    code = StanBlocks.stan_code(replay)
    @test occursin("brm_deviated_level_scale", code) && occursin("brm_reading_rows", code)
    stan = split(mktempdir(dir -> replay_at(sb, replay, dir, at, cols; n, seed=700)))
    ref = reference(rows, 1:4, 4; outer=[1, 1, 1, 2], outer_scale=.6, outer_groups=2)
    @test all(iszero, stan[5, :])
    same_law(stan, ref, (1, 2, 3, 4, 6, 7, 8))
    @test cor(stan[1, :], stan[3, :]) ≈ cor(ref[1, :], ref[3, :]) atol=.08
    @test cor(stan[2, :], stan[6, :]) ≈ cor(ref[2, :], ref[6, :]) atol=.08
    # Without it, a site read twice, once deviated, at the fitted profile 1.
    twice = merge(rows, (; prof=[1,1,1,1], site=[41,41,42,43]))
    replay = reprocess(sb, twice; condition_groups=(site=:prev_total,), resample_groups=[:reading])
    stan = split(mktempdir(dir -> replay_at(sb, replay, dir, at, cols; n, seed=800)))
    ref = reference(twice, [1, 1, 2, 3], 3)
    same_law(stan, ref, (1, 3, 4, 6, 7, 8))
    # A redrawn profile cannot integrate a site with a deviated reading among
    # several one reading at a time; a deviation belongs to one reading.
    crowded = reprocess(sb, merge(rows, (; site=[41,41,42,43])); condition_groups=(site=:prev_total,),
                        resample_groups=[:prof, :reading])
    @test_throws "deviated count reading among 2" mktempdir(dir ->
        replay_draws(crowded, dir, "crowded.stan", cols; n=1))
    shared = reprocess(sb, merge(rows, (; reading=[51,51,53,54])); condition_groups=(site=:prev_total,),
                       resample_groups=[:prof, :reading])
    @test_throws "each deviation must belong to one reading" mktempdir(dir ->
        replay_draws(shared, dir, "shared.stan", cols; n=1))
end

@testset "deviated NB2 readings whose shape grows with the effort" begin
    # A total over `n_prev` trips with a fitted per-trip shape, and two deviation
    # blocks with their own priors (block IDs), as in a forecast that reads last
    # year's total from the nearest trip or a coarser level.
    nb2dev = @brm begin
        level ~ 0 + factor(kind) + (1 | prof) + (1 | site)
        log(m_prev) ~ 0 + offset(level) + offset(log_n_prev) + (0 + near | n | reading) +
            (0 + coarse | c | reading)
        sd(m_prev, n) ~ Gamma(2, 0.15)
        sd(m_prev, c) ~ Gamma(2, 0.5)
        phi ~ Exponential(1.)
        prev_total .~ NegativeBinomial2.(m_prev, phi .* n_prev)
        log(mu) ~ 0 + offset(level)
        count .~ NegativeBinomial2.(mu, 3.)
    end
    sb = SBBRMI(nb2dev((; kind=["a","b","a","b"], prof=[1,1,2,2], site=1:4, reading=1:4,
        near=[0.,1.,0.,0.], coarse=[0.,0.,1.,0.], n_prev=[3.,4.,5.,6.],
        log_n_prev=log.([3.,4.,5.,6.]), prev_total=[30,0,70,20], count=[3,2,4,1]));
        mod=@__MODULE__, total_groups=())
    n_prev = [4., 10., 3., 6.]
    rows = (; kind=["a","b","a","a"], site=[41,42,43,44], reading=[51,52,53,54],
            near=[0.,1.,0.,1.], coarse=[0.,0.,1.,1.], n_prev, log_n_prev=log.(n_prev),
            prev_total=[40, 210, 15, 90])
    at = ("cat_level_kind_beta.1" => 2.1, "cat_level_kind_beta.2" => 2.6,
          "r_level_site_log_scale" => log(1.2), "r_level_prof_log_scale" => log(.6),
          "b_n_reading_tau.1" => log(.3), "b_c_reading_tau.1" => log(.7), "phi" => log(2.5))
    cols = vcat(["level.$i" for i in 1:4], ["log_m_prev.$i" for i in 1:4], ["phi"])
    kind = [2.1, 2.6, 2.1, 2.1]
    n = 4000
    Z = [rows.near rows.coarse]
    split(D) = vcat(D[1:4, :], D[5:8, :] .- D[1:4, :] .- rows.log_n_prev)
    function reference(rows, phi; kw...)
        aux = log.(phi .* rows.n_prev)
        reduce(hcat, map(1:n) do d
            ξ, x, z = BRM._brm_deviated_conditional_levels(Xoshiro(d), 3, rows.prev_total,
                kind .+ rows.log_n_prev, aux, 1:4, 1.2, 4, Z, [.3, .7], 1:4, 4; kw...)
            outer = isempty(ξ) ? zeros(4) : .6 .* ξ[[1, 1, 1, 2]]
            vcat(kind .+ outer .+ 1.2 .* x,
                 [.3 * Z[i, 1] * z[1, i] + .7 * Z[i, 2] * z[2, i] for i in 1:4])
        end)
    end
    # New profiles 8 (sites 41-43) and 9 (site 44) redrawn; then the fitted
    # profiles 1 and 2, which are 0 at this point.
    for (prof, resample, kw) in (([8,8,8,9], [:prof, :reading],
                                  (; outer=[1, 1, 1, 2], outer_scale=.6, outer_groups=2)),
                                 ([1,1,2,2], [:reading], (;)))
        r = merge(rows, (; prof))
        replay = reprocess(sb, r; condition_groups=(site=:prev_total,), resample_groups=resample)
        raw = mktempdir(dir -> replay_at(sb, replay, dir, at, cols; n, seed=900))
        # The shape is evaluated at the transported draw.
        phi = only(unique(raw[9, :]))
        @test phi ≈ 2.5
        stan = split(raw[1:8, :])
        @test all(d -> abs(d) < 1e-10, stan[5, :])
        same_law(stan, reference(r, phi; kw...), (1, 2, 3, 4, 6, 7, 8))
    end
end

@testset "a redrawn area read by Normal readings, drawn jointly with its sites" begin
    sb = SBBRMI(model(train); mod=@__MODULE__, total_groups=())
    # New area 5 holds site 17 (read twice) and site 39; new area 6, site 4.
    rows = merge(future, (; area=[5,6,5,5]))
    replay = reprocess(sb, rows; condition_groups=(site=:reading,), resample_groups=[:area, :batch])
    @test occursin("brm_joint_outer_posterior", StanBlocks.stan_code(replay))
    # Both blocks' Gaussian moments are carriers.
    @test length(brm_outputs(brm_descriptor(replay); component=:conditional_moments)) == 2
    # The site block is a one-margin correlated block (`sd(level, site)`): its
    # scale is `tau`, unconstrained on the log scale, as are `extra_sd`'s.
    at = ("cat_level_kind_beta.1" => .3, "cat_level_kind_beta.2" => -.2,
          "b_level__site_site_tau.1" => log(.8), "r_level_area_log_scale" => log(1.4),
          "extra_sd" => log(.5))
    cols = ["level.$i" for i in 1:4]
    n = 4000
    stan = mktempdir(dir -> replay_at(sb, replay, dir, at, cols; n, seed=900))
    kind = [.3, -.2, -.2, .3]
    # Rows 1 and 3 read one site.
    @test stan[1, :] .- kind[1] ≈ stan[3, :] .- kind[3]
    noise = sqrt.(rows.se .^ 2 .+ rows.coarse .* .5^2)
    # Sites 4, 17, 39 are levels 1, 2, 3; areas 5 and 6 are 1 and 2.
    index, outer = [2, 1, 2, 3], [2, 1, 1]
    ref = reduce(hcat, map(1:n) do d
        ξ, x = BRM._brm_joint_conditional_levels(Xoshiro(d), 0, rows.reading, kind, noise,
            index, .8, 3, outer, 1.4, 2)
        kind .+ 1.4 .* ξ[outer[index]] .+ .8 .* x[index]
    end)
    same_law(stan, ref, (1, 2, 4))
    @test cor(stan[1, :], stan[4, :]) ≈ cor(ref[1, :], ref[4, :]) atol=.08
    @test abs(cor(stan[1, :], stan[2, :])) < .06
end

@testset "in-trip: passed counts reweight count-conditioned draws" begin
    sb = SBBRMI(count_readings.poisson(count_train); mod=@__MODULE__, total_groups=())
    # A new site read as 5 over 2 trips; its first visit is passed with count 0.
    # The second visit's expected count integrates exp(level) against the prior,
    # the Poisson reading and one NB2 probability of the passed zero.
    rows = (; kind=["a"], site=[42], log_n_prev=[log(2.)], prev_total=[5])
    replay = reprocess(sb, rows; condition_groups=(site=:prev_total,))
    mktempdir() do dir
        x = vec(replay_draws(replay, dir, "intrip.stan", ["level.1"]; n=6000, seed=500))
        pzero(t) = (3 / (3 + exp(t)))^3
        grid = -12:1e-3:12
        lw = [-t^2/2 + 5 * (t + log(2.)) - exp(t + log(2.)) + log(pzero(t)) for t in grid]
        mass = exp.(lw .- maximum(lw))
        expected = sum(exp.(grid) .* mass) / sum(mass)
        w = pzero.(x); w ./= sum(w)
        rate = exp.(x)
        estimate = sum(w .* rate)
        @test estimate ≈ expected atol=5sqrt(sum(abs2, w .* (rate .- estimate)))
    end
end

@testset "count readings that cannot be conditioned alone are refused" begin
    # The level enters the reading's log mean through a fitted slope.
    sloped = @brm begin
        level ~ 0 + (1 | site)
        log(m_prev) ~ 0 + level + offset(log_n_prev)
        prev_total .~ Poisson.(m_prev)
        log(mu) ~ 0 + offset(level)
        count .~ NegativeBinomial2.(mu, 3.)
    end
    sb = SBBRMI(sloped(count_train); mod=@__MODULE__, total_groups=())
    rows = (; site=[42], log_n_prev=[0.], prev_total=[3])
    @test_throws "unit `offset`" reprocess(sb, rows; condition_groups=(site=:prev_total,))
    # A family whose conditional this replay does not draw.
    binomial = @brm begin
        level ~ 0 + (1 | site)
        logit(p_prev) ~ 0 + offset(level)
        prev_total .~ Binomial.(trials, p_prev)
        log(mu) ~ 0 + offset(level)
        count .~ NegativeBinomial2.(mu, 3.)
    end
    sb = SBBRMI(binomial(merge(count_train, (; trials=fill(9, 4)))); mod=@__MODULE__, total_groups=())
    @test_throws "is not supported" reprocess(sb, (; site=[42], trials=[9], prev_total=[3]);
        condition_groups=(site=:prev_total,))
end
end

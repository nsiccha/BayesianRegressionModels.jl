# test/backend_source.jl — `brm_source(backend)` is the BRMI the backend was
# built from, exactly as passed (snag `backend-parent-i-d62d9ac7`, user design
# decision `0qcv4yj`).
#
# `parent(backend)` is the model the backend lowered: the source after BRM
# resolved its relative prior addresses (`optional(...)` priors,
# grouping-column `sd`/`cor`/`ranef` addresses), so `parent(backend) === brmi`
# fails for exactly those models. `constant(...)` declarations never change
# `parent`. Two backends built from one BRMI have `===` parents.
#
# Run: julia --startup-file=no --project=test test/backend_source.jl

using Test
using BayesianRegressionModels, StanBlocks, ReactiveKernels, ReactiveKernelsPPL,
      ReactiveKernelsDistributionKernels
using Distributions: Exponential, Normal
using Statistics: mean
const BRM = BayesianRegressionModels

const DF = (;
    x=[-1.0, -0.6, -0.2, 0.2, 0.6, 1.0, -0.9, -0.3, 0.1, 0.5, 0.8, 1.2],
    subject=repeat(1:4, inner=3),
    y=[0.3, 0.9, 1.6, 0.4, 1.2, 2.0, 0.1, 0.8, 1.7, 0.6, 1.1, 1.5],
)

# label => (BRMI, whether prior-address resolution leaves it unchanged)
const MODELS = [
    "plain" => (@brm(DF, begin
        mu ~ 1 + x + (1 | p | subject)
        effect(mu, Intercept) ~ Normal(0.0, 1.0)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end), true),
    "constant" => (@brm(DF, begin
        loc = constant(mean(y))
        mu ~ 1 + x + (1 | p | subject)
        effect(mu, Intercept) ~ Normal(loc, 1.0)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end), true),
    "optional" => (@brm(DF, begin
        mu ~ 1 + x + (1 | p | subject)
        effect(mu, Intercept) ~ Normal(0.0, 1.0)
        optional(effect(mu, weight)) ~ Normal(0.0, 0.1)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end), false),
    "constant + optional" => (@brm(DF, begin
        loc = constant(mean(y))
        mu ~ 1 + x + (1 | p | subject)
        effect(mu, Intercept) ~ Normal(loc, 1.0)
        optional(effect(mu, weight)) ~ Normal(0.0, 0.1)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end), false),
    "grouping-column sd" => (@brm(DF, begin
        mu ~ 1 + x + (1 | subject)
        effect(mu, Intercept) ~ Normal(0.0, 1.0)
        sd(mu, subject) ~ Exponential(1)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end), false),
]

@testset "brm_source is exported" begin
    @test Base.isexported(BayesianRegressionModels, :brm_source)
end

@testset "brm_source is the passed BRMI: $label" for (label, (brmi, unchanged)) in MODELS
    sb = SBBRMI(brmi; mod=@__MODULE__)
    rk = RKBRMI(brmi)
    @test brm_source(sb) === brmi
    @test brm_source(rk) === brmi
    # `parent` is the lowered model; it equals the source only when nothing
    # needed resolving.
    @test (parent(sb) === brmi) == unchanged
    @test (parent(rk) === brmi) == unchanged
    @test parent(sb) === BRM._brm_resolve_prior_addresses(brmi)
    @test parent(rk) === parent(sb)
end

@testset "a retained RK build keeps the passed BRMI" begin
    brmi = first(MODELS[4].second)
    artifact = BRM.emit_rk_artifact(brmi; case_id="backend-source")
    built = build_kernel(rk_translate_artifact(artifact))
    backend = RKBRMI(brmi, artifact.plan, built)
    @test brm_source(backend) === brmi
    @test parent(backend) === parent(SBBRMI(brmi; mod=@__MODULE__))
    @test backend.plan === artifact.plan && backend.model === built
end

@testset "derived backends keep the source with their parent" begin
    brmi = first(MODELS[4].second)
    sb = SBBRMI(brmi; mod=@__MODULE__)
    # Frozen replays keep the fit's parent, so they keep its source.
    replay = reprocess(sb, DF)
    @test parent(replay) === parent(sb)
    @test brm_source(replay) === brmi
    rk = RKBRMI(brmi)
    rk_replay = reprocess(rk, DF)
    @test parent(rk_replay) === parent(rk)
    @test brm_source(rk_replay) === brmi
    # A fresh-constants RK replay rebuilds the model on the new data: its
    # source is that rebound model, whose resolution is its parent.
    changed = merge(DF, (; y=DF.y .+ 2))
    fresh = reprocess(rk, changed; freeze_constants=false)
    @test BRM._rk_fitted_constants(fresh)[:loc] == mean(changed.y)
    @test brm_source(fresh) !== brmi
    @test parent(fresh) === BRM._brm_resolve_prior_addresses(brm_source(fresh))
end

@testset "an omitted response's inactive |ID| margins keep the source" begin
    data = (; DF.x, DF.subject, ya=DF.y)
    brmi = @brm data begin
        a ~ 1 + x + (1 | p | subject)
        b ~ 1 + (1 | p | subject)
        optional(effect(a, weight)) ~ Normal(0.0, 0.1)
        ya .~ Normal.(a, 0.5)
        yb .~ Normal.(b, 0.5)
    end
    sb = @test_logs (:warn, r"`yb` bind\(s\) no data column") match_mode=:any SBBRMI(
        brmi; mod=@__MODULE__, total_groups=())
    # Positive control: the constructor's integrated-margin rebuild ran.
    @test haskey(sb.data, :b_p_subject_inactive_margins)
    @test brm_source(sb) === brmi
    @test parent(sb) === BRM._brm_resolve_prior_addresses(brmi)
end

@brm function cell_rate_parentblock(entry)
    if entry.per_subject
        log_rate ~ 1 + (1 | parentblock(:p) | entry.subject)
        effect(log_rate, Intercept) ~ Normal(entry.loc, 0.5)
    else
        log_rate ~ Normal(entry.loc, 0.5)
    end
    return (; log_rate)
end

@brm function cell_rate_own(entry)
    if entry.per_subject
        log_rate ~ 1 + (1 | entry.subject)
        effect(log_rate, Intercept) ~ Normal(entry.loc, 0.5)
    else
        log_rate ~ Normal(entry.loc, 0.5)
    end
    return (; log_rate)
end

@testset "cell-marked record collections keep identical parents" begin
    subject = ["s1", "s2", "s3", "s4"]
    base_data = (;
        subject,
        x=[-0.5, 0.2, 0.8, -0.1],
        z=[0.3, -0.4, 0.1, 0.6],
        y=[1.2, 0.8, 1.5, 1.0],
        delay_entries=[(; id=:d1, per_subject=true, subject, loc=-0.2)],
    )
    cases = [
        "single per-subject member" => (@brm(base_data, begin
            base ~ 1 + (1 | p | subject)
            for delay in delay_entries
                delays[delay.id] ~ cell_rate_parentblock(delay)
            end
            log_rates = delays.log_rate
            n_delays = constant(length(delay_entries))
            @plate for i in eachindex(base)
                rate = exp.([brm_subject_value(log_rates[j], i) for j in 1:n_delays])
                mu[i] = base[i] + sum(rate)
                y[i] ~ Normal(mu[i], 0.5)
            end
        end), true),
        "optional priors + cell-marked collection" => (@brm(base_data, begin
            base ~ 1 + x + (1 | p | subject)
            optional(effect(base, Intercept)) ~ Normal(0.0, 1.0)
            optional(effect(base, missing_cov)) ~ Normal(0.0, 0.2)
            for delay in delay_entries
                delays[delay.id] ~ cell_rate_parentblock(delay)
            end
            log_rates = delays.log_rate
            n_delays = constant(length(delay_entries))
            @plate for i in eachindex(base)
                rate = exp.([brm_subject_value(log_rates[j], i) for j in 1:n_delays])
                mu[i] = base[i] + sum(rate)
                y[i] ~ Normal(mu[i], 0.5)
            end
        end), false),
        "grouping sd + optional + product + cell-marked collection" => (@brm(base_data, begin
            base ~ 1 + x * z + (1 | subject)
            sd(base, subject) ~ Exponential(1.0)
            optional(effect(base, x)) ~ Normal(0.0, 1.0)
            optional(effect(base, missing_cov)) ~ Normal(0.0, 0.2)
            for delay in delay_entries
                delays[delay.id] ~ cell_rate_own(delay)
            end
            log_rates = delays.log_rate
            n_delays = constant(length(delay_entries))
            @plate for i in eachindex(base)
                rate = exp.([brm_subject_value(log_rates[j], i) for j in 1:n_delays])
                mu[i] = base[i] + sum(rate)
                y[i] ~ Normal(mu[i], 0.5)
            end
        end), false),
    ]

    for (label, (brmi, unchanged)) in cases
        @testset "$label" begin
            # Positive control: Stan's cell-marking pass actually respells this BRMI.
            @test BRM._brm_julia_values(brmi; final=true, backend=:stan) !== brmi
            sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
            rk = RKBRMI(brmi)
            @test brm_source(sb) === brmi
            @test brm_source(rk) === brmi
            @test (parent(sb) === brmi) == unchanged
            @test parent(sb) === BRM._brm_resolve_prior_addresses(brmi)
            @test parent(rk) === parent(sb)
        end
    end

    # Retained artifact build, frozen replays and omitted-response rebuilds
    # preserve the same parent and source on a cell-marked collection.
    brmi_opt = first(cases[2].second)
    sb_opt = SBBRMI(brmi_opt; mod=@__MODULE__, total_groups=())
    rk_opt = RKBRMI(brmi_opt)
    artifact = BRM.emit_rk_artifact(brmi_opt; case_id="backend-source-cell-marked")
    built = build_kernel(rk_translate_artifact(artifact))
    retained = RKBRMI(brmi_opt, artifact.plan, built)
    @test brm_source(retained) === brmi_opt
    @test parent(retained) === parent(sb_opt)
    sb_rep = reprocess(sb_opt, base_data)
    rk_rep = reprocess(rk_opt, base_data)
    @test parent(rk_rep) === parent(sb_rep)
    @test brm_source(rk_rep) === brm_source(sb_rep) === brmi_opt

    # The member has its own random effect: a component that reads `|p|` itself
    # would keep that block whole.
    omitted_brmi = @brm base_data begin
        base ~ 1 + x + (1 | p | subject)
        unused ~ 1 + (1 | p | subject)
        optional(effect(base, missing_cov)) ~ Normal(0.0, 0.2)
        for delay in delay_entries
            delays[delay.id] ~ cell_rate_own(delay)
        end
        log_rates = delays.log_rate
        n_delays = constant(length(delay_entries))
        @plate for i in eachindex(base)
            rate = exp.([brm_subject_value(log_rates[j], i) for j in 1:n_delays])
            mu[i] = base[i] + sum(rate)
            y[i] ~ Normal(mu[i], 0.5)
        end
        y_omitted .~ Normal.(unused, 0.5)
    end
    @test BRM._brm_julia_values(omitted_brmi; final=true, backend=:stan) !== omitted_brmi
    sb_omitted = @test_logs (:warn, r"`y_omitted` bind\(s\) no data column") match_mode=:any SBBRMI(
        omitted_brmi; mod=@__MODULE__, total_groups=())
    rk_omitted = RKBRMI(omitted_brmi)
    # Positive control: the constructor's integrated-margin rebuild ran.
    @test haskey(sb_omitted.data, :b_p_subject_inactive_margins)
    @test brm_source(sb_omitted) === brm_source(rk_omitted) === omitted_brmi
    @test parent(rk_omitted) === parent(sb_omitted)
end

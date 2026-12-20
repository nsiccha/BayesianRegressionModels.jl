# `nothing` in a component is Julia's value, as at model scope: an open bound.
# The component's check that it reads only its inputs formerly exempted `Inf`
# alone, so the positional `double_interval_censored.(law, primary, nothing,
# upper, interval)` was refused as "reads undeclared input `nothing`" (snag
# `write-a-delay-la-4a6730f3`).
#
# Oracles: the density and gradient of each model from Distributions alone on
# RKBRMI, and compiled Stan against the same density on SBBRMI.
#
# Run: julia --startup-file=no --project=test test/component_open_bounds.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module ComponentOpenBounds
using BayesianRegressionModels, Distributions
# The observation stands in a guard, as one only some records have does.
@brm function delayed(entry)
    a ~ Normal(0, 1)
    if entry.observed
        entry.delay .~ weighted.(double_interval_censored.(Gamma(exp(a) + 1, 1.5),
            Uniform.(0, entry.pwindow), nothing, entry.obs_time, entry.swindow), fweights(entry.n))
    end
    return a
end
# An Exponential, because ReactiveKernels before 0.2.139 cannot evaluate the tail
# of a Normal here, however the open bound is written.
@brm function right_censored(entry)
    a ~ Normal(0, 1)
    if entry.observed
        entry.y .~ censored.(Exponential(exp(a)), nothing, entry.hi)
    end
    return a
end
@brm function right_truncated(entry)
    a ~ Normal(0, 1)
    if entry.observed
        entry.y .~ truncated.(Normal(a, 1), nothing, entry.hi)
    end
    return a
end
members(component) = brm(:(for entry in records
    blocks[entry.id] ~ $component(entry)
end); mod=@__MODULE__)

# A member's SD prior, which the parent samples in its own block.
sd_prior(upper) = brm(:(function margin(entry)
    base ~ 1 + (1 | parentblock(:p) | entry.site)
    sd(base, parentblock(:p)) ~ truncated(Normal(0, entry.sd), 0, $upper)
    return sum(base)
end); mod=@__MODULE__)
blocked(component) = brm(quote
    root ~ 1 + (1 | p | site)
    sd(root, p) ~ Exponential(1)
    for entry in records
        blocks[entry.id] ~ $component(entry)
    end
    primary .~ Normal.(root, 1)
    y .~ Normal.(blocks, 1)
end; mod=@__MODULE__)
end
const COB = ComponentOpenBounds

const RECORDS = [
    (; id=:a, observed=true, delay=[2.0, 4.0], pwindow=[1.0, 2.0], obs_time=[30.0, 10.0], swindow=[1.0, 1.0],
        n=[2, 1], y=[0.2, 0.9], hi=[1.0, 0.9]),
    (; id=:b, observed=true, delay=[1.0, 3.0, 6.0], pwindow=[1.0, 1.0, 2.0], obs_time=[12.0, Inf, 9.0],
        swindow=[2.0, 1.0, 1.0], n=[1, 3, 1], y=[0.4, 0.1, 1.5], hi=[0.5, 2.0, 1.5])]

delayed(a, r) = sum(r.n[i] * logpdf(double_interval_censored(Gamma(exp(a) + 1, 1.5);
    primary_event=Uniform(0, r.pwindow[i]), upper=r.obs_time[i], interval=r.swindow[i]),
    r.delay[i]) for i in eachindex(r.delay))
right_censored(a, r) = sum(logpdf.(censored.(Exponential(exp(a)), nothing, r.hi), r.y))
right_truncated(a, r) = sum(logpdf.(truncated.(Normal(a, 1), nothing, r.hi), r.y))

@stestset "a component's `nothing` is an open bound on both backends" begin
    for (form, likelihood) in pairs((; delayed, right_censored, right_truncated))
        @testset "$form" begin
            model = COB.members(getproperty(COB, form))((; records=RECORDS))
            oracle(u) = sum(logpdf(Normal(0, 1), a) + likelihood(a, r) for (a, r) in zip(u, RECORDS))
            _, problem = consumer_problem(model)
            stan = consumer_stan(model, "component-open-bounds-$form").model
            for u in ([0.3, -0.4], [-0.7, 0.9])
                check_consumer_point(problem, u, oracle)
                @test BridgeStan.log_density(stan, u; propto=false) ≈ oracle(u) rtol=1e-9
            end
        end
    end
end

@stestset "a member's SD prior moved to the parent's block keeps `nothing`" begin
    data = (; site=[1, 2, 1], primary=[0.3, -0.4, 0.1], y=[0.2, -0.5],
        records=[(; id=:a, sd=0.7, site=[1, 2]), (; id=:b, sd=1.4, site=[2, 1])])
    models = map(upper -> COB.blocked(COB.sd_prior(upper))(data), (:nothing, :Inf))
    (open, opened), (inf, infinite) = map(consumer_problem, models)
    @test coordinate_names(open.model.layout) == coordinate_names(inf.model.layout)
    for u in (fill(0.2, open.model.layout.total),
            collect(range(-0.5, 0.6; length=open.model.layout.total)))
        value, gradient = LogDensityProblems.logdensity_and_gradient(opened, u)
        reference, slope = LogDensityProblems.logdensity_and_gradient(infinite, u)
        @test isfinite(value)
        @test value ≈ reference rtol=1e-12
        @test gradient ≈ slope rtol=1e-12
    end
    # The Stan program reads both spellings as the same half line.
    @test allequal(stan_code(SBBRMI(m; mod=COB, total_groups=())) for m in models)
end

# At model scope the Stan backend refused `nothing` in a group SD's prior:
# "prior references `nothing`, a extension".
@stestset "a model's group SD prior reads `nothing` as it reads `Inf`" begin
    data = (; g=[1, 2, 1, 2], y=[0.2, -0.5, 0.4, 0.1])
    models = map((:nothing, :Inf)) do upper
        brm(quote
            mu ~ 1 + (1 | g)
            sd(mu, g) ~ truncated(Normal(0, 1), 0, $upper)
            y .~ Normal.(mu, 1)
        end; mod=COB)(data)
    end
    @test allequal(stan_code(SBBRMI(m; mod=COB, total_groups=())) for m in models)
    (_, open), (_, infinite) = map(consumer_problem, models)
    u = [0.3, -0.2, 0.5, -0.6]
    @test LogDensityProblems.logdensity(open, u) ≈ LogDensityProblems.logdensity(infinite, u) rtol=1e-12
end

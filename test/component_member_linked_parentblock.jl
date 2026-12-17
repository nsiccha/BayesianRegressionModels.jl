module MemberLinkedParentBlockTest

# A record member's linked predictor `logit(share) ~ ... + (1 | parentblock(:p) | g)`
# puts its margin in the parent's correlation block and binds `share` on the
# response scale, as the identity spelling `logit_share ~ ...` followed by
# `share = logistic.(logit_share)` does (snag member-linked-lp-39f85b56). The
# two spellings name the same coordinates, so their densities and gradients
# agree at every point, in compiled Stan and in RK, and RK agrees with Stan
# through the coordinate transport. The readers of the block report each member
# margin on the scale of the member's own predictor (snag
# member-ranef-sd-224eb2f2).

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using ReactiveKernelsDistributionKernels
import InverseFunctions

# The member's own terms come from the record: an intercept, or an intercept
# and a covariate, beside its margin in the parent's block.
@brm function linked_share(settings)
    logit(share) ~ rhs(settings.formula) + (1 | parentblock(:p) | settings.site)
    effect(share, Intercept) ~ Logistic(0.0, 1.0)
    optional(effect(share, :settings_dose)) ~ Normal(0.0, 1.0)
    return sum(share)
end

@brm function identity_share(settings)
    logit_share ~ rhs(settings.formula) + (1 | parentblock(:p) | settings.site)
    effect(logit_share, Intercept) ~ Logistic(0.0, 1.0)
    optional(effect(logit_share, :settings_dose)) ~ Normal(0.0, 1.0)
    share = logistic.(logit_share)
    return sum(share)
end

# No terms of its own: the margin is the whole predictor.
@brm function linked_margin(settings)
    log(rate) ~ 0 + (1 | parentblock(:p) | settings.site)
    return sum(rate)
end

@brm function identity_margin(settings)
    log_rate ~ 0 + (1 | parentblock(:p) | settings.site)
    rate = exp.(log_rate)
    return sum(rate)
end

panels(component) = brm(quote
    root ~ 0 + (1 | p | site)
    for entry in records
        readings[entry.id] ~ $component(entry)
    end
    primary .~ Normal.(root, 1)
    y .~ Normal.(readings, 1)
end; mod=@__MODULE__)

const site = ["x", "y"]
const records = [(id=:b, formula="1", site=["y", "y", "x"], dose=[0.2, 0.9, 0.4]),
                 (id=:a, formula="1 + dose", site=["x", "y"], dose=[0.7, 0.1])]
const input = (; records, site, primary=[0.1, -0.1], y=[0.4, 0.2])

points(n) = (zeros(n), collect(range(-0.32, 0.41; length=n)), [0.3sin(i) for i in 1:n])

function check_spellings(linked, identity_spelled, name)
    m, twin = panels(linked)(input), panels(identity_spelled)(input)
    sb = SBBRMI(m; mod=@__MODULE__, total_groups=())
    # The member margins join the parent's block: one block, three terms.
    @test only(ranef_blocks(sb)).n_terms == 3
    stan = consumer_stan(m, "member-linked-" * name; mod=@__MODULE__).model
    ref = consumer_stan(twin, "member-identity-" * name; mod=@__MODULE__).model
    names = BridgeStan.param_unc_names(stan)
    @test names == BridgeStan.param_unc_names(ref)
    for u in points(length(names))
        value, grad = BridgeStan.log_density_gradient(stan, u; propto=false)
        expected, ref_grad = BridgeStan.log_density_gradient(ref, u; propto=false)
        @test value ≈ expected
        @test grad ≈ ref_grad
    end
    rk, problem = consumer_problem(m)
    ref_rk, ref_problem = consumer_problem(twin)
    # RK names an intercept-only member's scalar coefficient after the name the
    # predictor binds, `share` rather than the twin's `logit_share`. The
    # coordinates are otherwise named and ordered alike.
    bound(n) = replace(string(n), r"\.share_Intercept\." => ".logit_share_Intercept.")
    @test bound.(coordinate_names(rk.model.layout)) == string.(coordinate_names(ref_rk.model.layout))
    for x in points(rk.model.layout.total)
        value, grad = LogDensityProblems.logdensity_and_gradient(problem, x)
        expected, ref_grad = LogDensityProblems.logdensity_and_gradient(ref_problem, x)
        @test value ≈ expected
        @test grad ≈ ref_grad
    end
    transport = brm_coordinate_transport(rk, sb, names)
    for u in points(length(names))
        value, grad = BridgeStan.log_density_gradient(stan, u; propto=false)
        x = brm_stan_point_to_rk(transport, u)
        rk_value, rk_grad = LogDensityProblems.logdensity_and_gradient(problem, x)
        @test rk_value ≈ brm_stan_logdensity_to_rk(transport, u, value)
        @test rk_grad ≈ brm_stan_gradient_to_rk(transport, u, grad)
    end
    (; m, sb, stan, names)
end

# The link pair of each member margin, by the member's address and in the
# block's per-draw entry. `root` keeps its own identity link.
function check_margin_links((; sb, stan), logical, link)
    d = brm_descriptor(sb)
    cnames = BridgeStan.param_names(stan; include_tp=true, include_gq=true)
    u = last(points(BridgeStan.param_unc_num(stan)))
    draws = permutedims(BridgeStan.param_constrain(stan, u; include_tp=true,
        include_gq=true, rng=BridgeStan.StanRNG(stan, 1)))
    block = only(brm_ranef_draws(d, draws, cnames; id=:p))
    @test block.link == [identity, link, link]
    @test block.inverse_link == InverseFunctions.inverse.(block.link)
    taus = map((:a, :b)) do key
        tau = brm_ranef_sd_coordinates(d, logical, cnames; id=:p, submodel=(:readings, key))
        @test tau.logical === logical
        @test tau.link === link
        @test tau.inverse_link === InverseFunctions.inverse(link)
        tau
    end
    (; d, cnames, draws, block, taus)
end

@stestset "A member's linked predictor puts its margin in the parent's block" begin
    fit = check_spellings(linked_share, identity_share, "share")
    (; sb, names) = fit
    # Each member's coefficients keep their linked predictor's address.
    d = brm_descriptor(sb)
    for (key, coefficients) in ((:a, (:Intercept, :settings_dose)), (:b, (:Intercept,)))
        for coefficient in coefficients
            r = brm_population_effect_coordinates(d, :share, names; coefficient,
                submodel=(:readings, key))
            @test length(r.coordinates) == 1
            @test r.link === logit
        end
    end
    (; cnames, draws, block, taus) = check_margin_links(fit, :share, logit)
    # The population value and the effect add on that link, so its inverse gives
    # each reading's `share`, here as the model computes it.
    tau = last(taus)
    margin = only(findall(==(draws[1, only(tau.coordinates)]), block.sd[1, :]))
    mu = brm_population_effect_coordinates(d, :share, cnames; submodel=(:readings, :b))
    eta = draws[1, only(mu.coordinates)] .+ block.effects[1, :, margin]
    share = draws[1, brm_output_coordinates(d, :share, cnames; submodel=(:readings, :b))]
    rows = indexin(first(records).site, block.levels)
    @test tau.inverse_link.(eta)[rows] ≈ share
    @test block.inverse_link[margin].(eta)[rows] ≈ share
end

@stestset "A linked member predictor that is only its parent-block margin" begin
    check_margin_links(check_spellings(linked_margin, identity_margin, "margin"), :rate, log)
end

# Unlinked member predictors: one that keeps its own intercept, and one that is
# only its margin, which the member assigns instead of fitting.
@brm function intercept_margin(settings)
    shift ~ 1 + (1 | parentblock(:p) | settings.site)
    return sum(shift)
end
@brm function assigned_margin(settings)
    shift ~ 0 + (1 | parentblock(:p) | settings.site)
    return sum(shift)
end

@stestset "An unlinked member predictor reports the identity link" begin
    for (component, name) in ((intercept_margin, "intercept"), (assigned_margin, "assigned"))
        m = panels(component)(input)
        sb = SBBRMI(m; mod=@__MODULE__, total_groups=())
        stan = consumer_stan(m, "member-unlinked-" * name; mod=@__MODULE__).model
        check_margin_links((; sb, stan), :shift, identity)
    end
end

end

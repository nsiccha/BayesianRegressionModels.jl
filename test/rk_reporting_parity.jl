include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using Distributions: Normal, Exponential, Beta, Gamma, LocationScale, LogNormal, TDist,
    censored, truncated
using StanBlocks
import BridgeStan as BS

# No fitting. Each Stan point is the transport of the same RK point,
# including the scale and Cholesky coordinates of grouped effects.
function paired(brmi)
    rk = RKBRMI(brmi)
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    d = brm_descriptor(sb)
    model = brm_execute(d, :fit).model
    unc = BS.param_unc_names(model)
    transport = brm_coordinate_transport(rk, sb, unc)
    labels = coordinate_names(rk.model.layout)
    U = reshape(range(-0.55, 0.6; length=4 * length(labels)), :, 4)
    to_stan(u) = brm_rk_point_to_stan(transport, collect(u))
    q = stack(to_stan, eachcol(U); dims=1)
    names = BS.param_names(model; include_tp=true, include_gq=true)
    constrained = stack(enumerate(eachrow(q)); dims=1) do (i, row)
        BS.param_constrain(model, collect(row); include_tp=true, include_gq=true,
            rng=BS.new_rng(model, 12+i))
    end
    (; rk, sb, d, q, unc, names, constrained, labels, draws=permutedims(U), to_stan)
end

data = (; x=[-1.0, 0.0, 1.0, 2.0, 2.5, 3.0], y=[1.0, 1.4, 1.9, 2.1, 2.5, 2.8])
regression = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x
    effect(mu, x) ~ Normal(0, 2)
    y .~ Normal.(mu, sigma)
end
(; rk, sb, d, q, unc, names, constrained, labels, draws, to_stan) = paired(regression(data))

@testset "RK reporting at matched Stan points" begin
    @testset "joint density and default variable selection" begin
        r = brm_powerscale_inputs(rk, draws, labels)
        s = brm_powerscale_inputs(sb, constrained, names)
        @test r.log_prior ≈ s.log_prior
        @test r.log_lik ≈ s.log_lik
        @test r.variables == labels
        @test :sigma in r.variables && :sigma in s.variables
        for coefficient in (:Intercept, :x)
            positions = brm_population_effect_coordinates(d, :mu, names; coefficient).coordinates
            @test Symbol(names[only(positions)]) in s.variables
            zeroed = term_draws(rk, draws, labels; predictor=:mu, term=coefficient)
            changed = findall(j -> draws[:,j] != zeroed[:,j], axes(draws,2))
            @test labels[only(changed)] in r.variables
        end
    end

    @testset "logical inventory, text and label overrides" begin
        options = (; labels=Dict(:x => (; meaning="dose", unit="mg")),
            prior_anchors=Dict((:population,:mu,:x) => "dose-prior"))
        r, s = brm_description(rk; options...), brm_description(d; options...)
        @test r.complete && s.complete
        @test r.prose == s.prose
        @test r.equations == s.equations
        @test Set(p.id for p in r.priors) == Set(p.id for p in s.priors)
        for label in (:Intercept, :x)
            rp, sp = map(report -> only(p for p in report.priors if p.id == (:population,:mu,label)), (r,s))
            @test rp.source == sp.source
            @test rp.distribution.arguments == sp.distribution.arguments
        end
        @test only(n for n in r.notation if n.name === :x) ==
              only(n for n in s.notation if n.name === :x)
        @test only(p for p in r.priors if p.id == (:parameter,:sigma)).support.lower == 0
    end

    @testset "conditional effects, contrasts and slopes" begin
        grid = brm_prediction_grid(rk; focal=:x, n=4)
        @test grid == brm_prediction_grid(d; focal=:x, n=4)
        r = brm_conditional_draws(rk, draws, grid)
        s = brm_conditional_draws(d, q, grid)
        @test (r.logical, r.response, r.scale) == (s.logical, s.response, s.scale)
        @test r.draws ≈ s.draws
        a, b = map(c -> brm_contrast_draws(c; by=:x, pairs=:sequential), (r, s))
        @test a.labels == b.labels && a.pairs == b.pairs
        @test a.draws ≈ b.draws
        @test brm_slope_draws(rk, draws, grid; wrt=:x).draws ≈
              brm_slope_draws(d, q, grid; wrt=:x).draws atol=1e-9
    end

    @testset "named interventions preserve transported coordinates and predictions" begin
        grid = brm_prediction_grid(rk; focal=:x, n=4)
        for (change, opts) in ((term_draws, (; predictor=:mu, term=:x)),
                               (parameter_draws, (; parameter=:sigma, to=1.6)))
            r = change(rk, draws, labels; opts...)
            s = change(d, q, unc; opts...)
            @test stack(to_stan, eachrow(r); dims=1) ≈ s
            @test brm_conditional_draws(rk, r, grid).draws ≈ brm_conditional_draws(d, s, grid).draws
            if change === parameter_draws
                @test rk_restore_draws(rk, permutedims(r)).sigma ≈ fill(1.6, size(r,1))
            end
        end
    end

    @testset "correlated random intercept and slope" begin
        grouped = @brm begin
            mu ~ 1 + x + (1 + x | p | g)
            y .~ Normal.(mu, 1)
        end
        fit = paired(grouped(merge(data, (; g=["b","a","a","c","b","c"]))))
        r = only(brm_ranef_draws(fit.rk, fit.draws, fit.labels; id=:p))
        s = only(brm_ranef_draws(fit.d, fit.constrained, fit.names; id=:p))
        for k in (:group, :id, :by, :stratum, :levels, :margins, :link, :inverse_link, :level_cor)
            @test r[k] == s[k]
        end
        @test r.sd ≈ s.sd
        @test r.cor ≈ s.cor
        @test r.effects ≈ s.effects
        rk_report = brm_description(fit.rk)
        @test rk_report.prose == brm_description(fit.d).prose
        @test all(p.source.kind == :default for p in rk_report.priors
            if first(p.id) === :random_effect && p.id[4] in (:sd, :correlation))
    end
end

# A structured term's own parameters are part of its description: both routes
# list them under one set of ids, with one law and support each. Building a
# description compiles no Stan program.
const TERM_DATA = (; x=collect(range(-1.0, 2.0; length=12)),
    z=[0.3, -0.2, 1.1, 0.8, -1.0, 0.5, 1.4, -0.6, 0.1, 0.9, -0.3, 0.7],
    t=collect(1.0:12), g=repeat(["a", "b", "c"], 4), c=repeat([1, 2, 3, 4], 3),
    step=repeat(1:4; inner=3),
    area=["a", "b", "c", "d", "e", "f", "g", "a", "e", "b", "c", "d"],
    from=["a", "b", "c", "a", "d", "e"], to=["b", "c", "d", "c", "h", "f"],
    y=collect(range(1.0, 2.0; length=12)))
described(builder) = (brmi = builder(TERM_DATA);
    (brm_description(RKBRMI(brmi)), brm_description(brm_descriptor(SBBRMI(brmi; mod=@__MODULE__)))))

@testset "structured terms: one description on both routes" begin
    areal = @brm begin
        mu ~ 1 + x + car(area; edges=(from, to), type=:bym2)
        log(sigma) ~ 1 + factor(g; ref="a")
        sd(mu, car(area)) ~ Exponential(5)
        mixing(mu, car(area)) ~ Beta(2, 2)
        nu ~ Gamma(2, 10)
        y .~ LocationScale.(mu, sigma, TDist(nu))
    end
    report, stan = described(areal)
    @test report.complete && stan.complete
    # Also with a factor beside the field: each level is in the equation once.
    @test report.prose == stan.prose
    @test report.equations == stan.equations
    @test Set(p.id for p in report.priors) == Set(p.id for p in stan.priors)
    prior(d, name) = only(p for p in d.priors if p.id == (:parameter, :car_mu_area, name))
    for name in (:sigma, :rho, :phi, :theta)
        @test prior(report, name).support == prior(stan, name).support
    end
    # The stated priors, not the defaults.
    @test prior(report, :sigma).distribution.callable <: Exponential
    @test only(prior(report, :sigma).distribution.arguments) == 5
    @test prior(report, :rho).distribution.callable <: Beta
    # The page names distributions, not BRM's internal prior markers.
    @test !occursin("_BRMD", brm_description_markdown(report))

    # One term each; `log(sigma)` names its terms by the link-scale name, and a
    # value held fixed is a point mass.
    location(term) = brm(quote
        mu ~ 1 + $term
        y .~ Normal.(mu, 1.0)
    end; mod=@__MODULE__)
    fixed = @brm begin
        mu ~ 1 + s(x)
        log(sigma) ~ 1 + s(x) + car(area; edges=(from, to), type=:icar)
        sd(sigma, car(area)) = 0.5
        y .~ Normal.(mu, sigma)
    end
    builders = (; fixed,
        scaled=location(:(car(area; edges=(from, to), type=:icar, scaled=true))),
        tensor=location(:(t2(x, z))), process=location(:(gp(x, z; iso=false))),
        hilbert=location(:(hsgp(x; k=3))), axes=location(:(hsgp(x, z; k=3, iso=false))),
        differenced=location(:(dar(t))), walk=location(:(rw(t; order=2))),
        damped=location(:(cdar(step; by=g))), monotonic=location(:(mo1(c))))
    # Innovations of appended steps or redrawn levels: a fit has none.
    replayed = (:z_new, :eta_new, :eta_lev)
    @testset "$name" for (name, builder) in pairs(builders)
        report, stan = described(builder)
        @test report.complete
        @test report.prose == stan.prose
        @test report.equations == stan.equations
        fitted = filter(p -> !(last(p.id) in replayed), collect(stan.priors))
        @test [p.id for p in report.priors] == [p.id for p in fitted]
        @test [p.support for p in report.priors] == [p.support for p in fitted]
        @test !any(d -> occursin("_BRMD", brm_description_markdown(d)), (report, stan))
    end

    # A description that left out a term's parameters would be wrong.
    for (term, name) in (:(hsgp(x; k=3, by=g)) => "hsgp with by=",
            :(rw(t; sum_to_zero=true)) => "rw with sum_to_zero=true",
            :(mo(c)) => "monotonic", :(me(x, 0.1)) => "me")
        @test_throws "brm_description: unsupported RK term $name in mu" brm_description(
            RKBRMI(location(term)(TERM_DATA)))
    end
end

# `nothing`, `Inf` and `length_scale_floor` stand in a formula like the names of
# columns, but the model declares none of them.
@testset "a formula's constants are no declarations" begin
    undeclared(d) = isdisjoint((n.name for n in d.notation),
        (:nothing, :Inf, :length_scale_floor))
    ids(d) = [p.id for p in d.priors]
    same = (;
        censored_below=(@brm begin
            mu ~ 1 + x
            y .~ censored.(Normal.(mu, 1.0), 1.0, nothing)
        end),
        truncated_above=(@brm begin
            mu ~ 1 + x
            y .~ truncated.(Normal.(mu, 1.0), nothing, 3.0)
        end),
        truncated_below=(@brm begin
            mu ~ 1 + x
            y .~ truncated.(Normal.(mu, 1.0), 0.5, nothing)
        end),
        truncated_below_inf=(@brm begin
            mu ~ 1 + x
            y .~ truncated.(Normal.(mu, 1.0), 0.5, Inf)
        end),
        half_normal_effect=(@brm begin
            mu ~ 1 + x
            effect(mu, x) ~ truncated(Normal(0, 2), 0, Inf)
            y .~ Normal.(mu, 1.0)
        end))
    @testset "$name" for (name, builder) in pairs(same)
        report, stan = described(builder)
        @test report.complete && stan.complete
        @test report.prose == stan.prose
        @test report.equations == stan.equations
        @test ids(report) == ids(stan)
        @test [p.support for p in report.priors] == [p.support for p in stan.priors]
        @test undeclared(report)
    end

    @testset "half_normal" begin
        report, stan = described(@brm begin
            sigma ~ truncated(Normal(0, 1), 0, Inf)
            mu ~ 1 + x
            y .~ Normal.(mu, sigma)
        end)
        @test report.complete && undeclared(report)
        @test report.prose == stan.prose
        @test report.equations == stan.equations
        @test count(contains(raw"\mathbf1\{0\le y\le "), report.equations) == 1
        @test ids(report) == ids(stan)
        @test [p.support for p in report.priors] == [p.support for p in stan.priors]
        @test only(p.support for p in report.priors if p.id == (:parameter, :sigma)) == (; lower=0)
    end

    # On Stan the prior of an addressed length scale is its emitted call
    # (`lower_conditioning`), which has no description, and its lower bound is the
    # emitted `fmax(...)`. RK states the law as written.
    report, stan = described(@brm begin
        mu ~ 1 + hsgp(x; k=3)
        length_scale(mu, hsgp(x)) ~ truncated(LogNormal(0, 1); lower=length_scale_floor)
        y .~ Normal.(mu, 1.0)
    end)
    @test report.complete && undeclared(report)
    @test issubset(stan.equations, report.equations)
    @test count(contains(raw"\mathbf1\{\mathrm{length\_scale\_floor}\le y\le "),
        report.equations) == 1
    @test ids(report) == ids(stan)
    floor = only(p.support for p in report.priors if last(p.id) === :rho_iso)
    @test keys(floor) == (:lower,) && string(floor.lower) == "length_scale_floor"
end

# A truncation is stated once, and the support has its bounds however they are
# written. An open side is no bound.
@testset "the bounds of a truncated prior" begin
    declared(law) = brm(quote
        sigma ~ $law
        mu ~ 1 + x
        y .~ Normal.(mu, sigma)
    end; mod=@__MODULE__)
    effect_prior(law) = brm(quote
        mu ~ 1 + x
        effect(mu, x) ~ $law
        y .~ Normal.(mu, 1.0)
    end; mod=@__MODULE__)
    deviation(law) = brm(quote
        mu ~ 1 + x + (1 | g)
        sd(mu, g) ~ $law
        y .~ Normal.(mu, 1.0)
    end; mod=@__MODULE__)
    length_scale_prior(law) = brm(quote
        mu ~ 1 + hsgp(x; k=3)
        length_scale(mu, hsgp(x)) ~ $law
        y .~ Normal.(mu, 1.0)
    end; mod=@__MODULE__)
    support(d, id) = only(p.support for p in d.priors if p.id == id)
    truncations(d) = count(contains(raw"\mathbf1\{"), d.equations)

    @testset "declared parameter: $law" for (law, bounds) in (
            :(truncated(Normal(0, 1), 0, 5)) => (; lower=0, upper=5),
            :(truncated(Normal(0, 1); lower=0, upper=5)) => (; lower=0, upper=5),
            :(truncated(Normal(0, 1); lower=0, upper=Inf)) => (; lower=0),
            :(truncated(Normal(0, 1), 0.5, nothing)) => (; lower=0.5),
            :(truncated(LogNormal(0, 1), nothing, 3)) => (; upper=3))
        report, stan = described(declared(law))
        @test report.complete
        @test report.prose == stan.prose
        @test report.equations == stan.equations
        @test truncations(report) == 1
        @test support(report, (:parameter, :sigma)) == bounds
        @test support(stan, (:parameter, :sigma)) == bounds
    end

    # A bound that is another quantity is stated by its name.
    report, stan = described(@brm begin
        tau ~ Exponential(1)
        sigma ~ truncated(Normal(0, 1), tau, 5)
        mu ~ 1 + x
        y .~ Normal.(mu, sigma)
    end)
    @test report.equations == stan.equations && truncations(report) == 1
    @test support(report, (:parameter, :sigma)).lower.name === :tau
    @test support(report, (:parameter, :sigma)).upper == 5

    @testset "addressed prior: $id" for (id, builder, bounds) in (
            ((:population, :mu, :x), effect_prior(:(truncated(Normal(0, 2), -1, 3))),
                (; lower=-1, upper=3)),
            ((:population, :mu, :x), effect_prior(:(truncated(Normal(0, 2); lower=0, upper=Inf))),
                (; lower=0)),
            ((:random_effect, :mu__g, :g, :sd, 1), deviation(:(truncated(Normal(0, 1), 0.1, 2))),
                (; lower=0.1, upper=2)),
            ((:parameter, :hsgp_x, :rho_iso), length_scale_prior(:(truncated(LogNormal(0, 1), 2.5, 9))),
                (; lower=2.5, upper=9)))
        report, stan = described(builder)
        @test report.complete
        @test truncations(report) == 1
        @test support(report, id) == support(stan, id) == bounds
    end

    # An open side of a term's prior is no bound either, and no input of its submodel.
    term_prior(term, address, law) = brm(TERM_DATA, quote
        mu ~ 1 + $term
        $address ~ $law
        y .~ Normal.(mu, 1.0)
    end; mod=@__MODULE__)
    @testset "open side: $address" for (term, address) in (
            (:(hsgp(x; k=3)), :(length_scale(mu, hsgp(x)))),
            (:(hsgp(x; k=3)), :(sd(mu, hsgp(x)))),
            (:(hsgp(x, z; k=(3, 3), iso=false)), :(length_scale(mu, hsgp(x, z)))),
            (:(gp(x)), :(length_scale(mu, gp(x)))))
        program(law) = StanBlocks.stan_code(SBBRMI(term_prior(term, address, law); mod=@__MODULE__))
        # A positional bound is emitted as a real number, a keyword one as written.
        for (open, one_sided) in (
                :(truncated(LogNormal(0, 1), nothing, 3)) => :(truncated(LogNormal(0, 1); upper=3.0)),
                :(truncated(Normal(0, 1), -Inf, 3)) => :(truncated(Normal(0, 1); upper=3.0)),
                :(truncated(Normal(0, 1); lower=0.5, upper=Inf)) => :(truncated(Normal(0, 1); lower=0.5)))
            @test program(open) == program(one_sided)
        end
    end
end

using Test, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using Distributions: Normal, Exponential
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

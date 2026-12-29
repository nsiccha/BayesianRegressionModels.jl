# Staged operands must retain the shared population labels: those labels select
# coefficient priors and pair RK coordinates with the same BRMI's compiled Stan.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Statistics: mean, std

const INTERACTION_DATA = (; x=[-0.8, -0.2, 0.3, 1.1],
    x2=[0.6, 1.4, 0.9, 1.8],
    g=[2, 1, 4, 3], y=[-0.1, 0.3, 0.2, 0.8], slope=0.7)
const INTERACTION_FORMS = (
    (label="scalar product", term=:((slope * x) & x2),
        values=d -> d.slope .* d.x .* d.x2),
    (label="right staged operand", term=:(x2 & (slope * x)),
        values=d -> d.x2 .* d.slope .* d.x),
    (label="log product", term=:(protect(log(x2) * x) & x2),
        values=d -> log.(d.x2) .* d.x .* d.x2),
    (label="centered operand", term=:(center(x) & x2),
        values=d -> (d.x .- mean(d.x)) .* d.x2),
    (label="standardized form", term=:(standardize(slope * x) & x2)),
    (label="two staged operands", term=:((slope * x) & log(x2)),
        values=d -> d.slope .* d.x .* log.(d.x2)),
    (label="indexed operand", term=:(x[g] & x2)),
    (label="indexed transform", term=:(center(x)[g] & x2)),
    (label="zscaled operand", term=:(x & zscale(x2)),
        values=d -> d.x .* ((d.x2 .- mean(d.x2)) ./ std(d.x2))),
    (label="centered log operand", term=:(x & center(log(x2))),
        values=d -> d.x .* (log.(d.x2) .- mean(log.(d.x2)))),
)

interaction_builder(term, priors...) = brm(Expr(:block,
    :(mu ~ 1 + $term), priors..., :(y .~ Normal.(mu, 0.8))); mod=@__MODULE__)

function interaction_case(term, prior_kind, data=INTERACTION_DATA)
    seed = interaction_builder(term)(data)
    label = only(filter(!=(:Intercept), popcoefnames(seed, :mu)))
    priors = Expr[]
    if prior_kind in (:wildcard, :override)
        push!(priors, :(effect(mu, :) ~ Normal(0, 2)))
    end
    if prior_kind in (:named, :override)
        push!(priors, :(effect(mu, $label) ~ Normal(0.7, 1.3)))
    end
    brmi = interaction_builder(term, priors...)(data)
    intercept_prior = prior_kind in (:wildcard, :override) ? (0.0, 2.0) : (0.0, 1.0)
    coefficient_prior = prior_kind in (:named, :override) ? (0.7, 1.3) : intercept_prior
    (; brmi, label, intercept_prior, coefficient_prior)
end

@testset "RK staged interaction coefficient priors" begin

@stestset "staged interactions retain shared labels and prior addresses" begin
    for form in INTERACTION_FORMS, kind in (:default, :wildcard, :named, :override)
        @testset "$(form.label), $kind" begin
            case = interaction_case(form.term, kind)
            plan = BRM._brm_rk_plan(case.brmi)
            terms = only(plan.predictors).terms
            labels = popcoefnames(case.brmi, :mu)
            @test [t.label for t in terms] == labels
            @test [t.addressee for t in terms] == labels
            @test length(plan.population_priors) == length(labels)
            @test all(p -> p.predictor === :mu && p.family === :Normal,
                plan.population_priors)
            @test Dict(p.addressee => p.args for p in plan.population_priors) ==
                Dict(:Intercept => case.intercept_prior, case.label => case.coefficient_prior)
        end
    end

    # Reusing a staged operand as a separate term retains both coefficient addresses.
    model = @brm begin
        mu ~ 1 + center(slope * x) + center(slope * x) & x2
        effect(mu, :) ~ Normal(0, 2)
        y .~ Normal.(mu, 0.8)
    end
    brmi = model(INTERACTION_DATA)
    plan = BRM._brm_rk_plan(brmi)
    @test [t.label for t in only(plan.predictors).terms] == popcoefnames(brmi, :mu)
    @test all(p -> p.args == (0.0, 2.0), plan.population_priors)
end

@stestset "staged interaction transforms expose their fitted constants" begin
    for term in (:(zscale(x2)), :(center(log(x2)))), repeated in (false, true)
        @testset "$term, standalone=$repeated" begin
            rhs = repeated ? :(1 + $term + x & $term) : :(1 + x & $term)
            builder = brm(Expr(:block, :(mu ~ $rhs),
                :(effect(mu, :) ~ Normal(0, 2)), :(y .~ Normal.(mu, 0.8))); mod=@__MODULE__)
            brmi = builder(INTERACTION_DATA)
            rk, sb = RKBRMI(brmi), SBBRMI(brmi; mod=@__MODULE__)
            @test [t.label for t in only(rk.plan.predictors).terms] == popcoefnames(brmi, :mu)
            rk_constants, sb_constants = brm_transform_constants(rk), brm_transform_constants(sb)
            @test length(rk_constants) == length(sb_constants) == 1
            for expected in sb_constants
                actual = brm_transform_constants(rk, expected.name)
                for field in (:name, :kind, :column, :source, :observed_only)
                    @test getproperty(actual, field) == getproperty(expected, field)
                end
                @test actual.center ≈ expected.center atol=1e-14 rtol=1e-14
                @test actual.scale ≈ expected.scale atol=1e-14 rtol=1e-14
            end
        end
    end
end

@stestset "staged interaction priors agree with normalized Stan and native Reverse" begin
    reverse = AutoEnzyme(; mode=Enzyme.Reverse)
    folder = joinpath(tempdir(), "brm-rk-interaction-priors")
    mkpath(folder)
    # The scalar-product wildcard case also runs at two scalar values in
    # rk_data_expression_scalars.jl. These cover non-scalar and fitted forms
    # with both a named prior alone and a named override of the wildcard.
    for (index, kind) in ((3, :wildcard), (3, :override), (10, :named),
            (6, :override), (9, :wildcard))
        form = INTERACTION_FORMS[index]
        @testset "$(form.label), $kind" begin
            case = interaction_case(form.term, kind)
            rk = check_rk_source_roundtrip(RKBRMI(case.brmi); ad_backend=reverse)
            problem = rk_logdensity_problem(rk; ad_backend=reverse)
            sb = SBBRMI(case.brmi; mod=@__MODULE__)
            code = StanBlocks.stan_code(sb)
            stan = StanBlocks.stan_instantiate(sb; path=joinpath(folder,
                "interaction_$(index)_$(kind)_$(string(hash(code); base=16)).stan"))
            transport = brm_coordinate_transport(rk, sb,
                String.(BridgeStan.param_unc_names(stan.model)))
            @test length(transport.pairs) == LogDensityProblems.dimension(problem) == 2
            @test all(p -> p.address.kind === :population &&
                p.address.predictor === :mu, transport.pairs)
            positions = Dict(p.address.coefficient => coordinate(transport.rk_names, p.rk)
                for p in transport.pairs)
            @test Set(keys(positions)) == Set(popcoefnames(case.brmi, :mu))
            oracle = u -> begin
                intercept = u[positions[:Intercept]]
                coefficient = u[positions[case.label]]
                mu = intercept .+ coefficient .* form.values(INTERACTION_DATA)
                sum(logpdf.(Normal.(mu, 0.8), INTERACTION_DATA.y)) +
                    logpdf(Normal(case.intercept_prior...), intercept) +
                    logpdf(Normal(case.coefficient_prior...), coefficient)
            end
            for u in (zeros(2), [-0.3, 0.4], [0.2, -0.5])
                value, gradient = check_consumer_point(problem, u, oracle)
                stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model,
                    brm_rk_to_stan(transport, u); propto=false, jacobian=true)
                @test value ≈ stan_value atol=1e-10 rtol=1e-11
                @test gradient ≈ brm_stan_to_rk(transport, stan_gradient) atol=1e-9 rtol=1e-10
            end
        end
    end
end

end

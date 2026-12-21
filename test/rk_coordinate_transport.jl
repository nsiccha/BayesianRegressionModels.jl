# Public synthetic controls for complete semantic RK/Stan correspondence.
include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module PublicCoordinateTransport
using BayesianRegressionModels, Distributions

function residual_budgets(data)
    @brm data begin
        a ~ 1 + x + z + (1 | shared | g)
        b ~ 1 + w + (1 | shared | h)
        effect(a, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
        effect(b, :) ~ r2d2(R2=Beta(2, 3), tau_bsv=0.7, alpha=1.0)
        cor(:, shared) ~ LKJCholesky(2, 4.0)
        sigma ~ Exponential(1.0)
        y .~ Normal.(a, sigma)
        y2 .~ Normal.(b, sigma)
    end
end

function residual_data()
    (; g=[3, 1, 2, 3, 2, 1], h=[2, 2, 1, 1],
        x=[0.1, 0.4, -0.5, 0.2, 0.7, 0.3], z=[1.0, -0.2, -0.8, 0.5, 1.1, 1.4],
        w=[0.1, 0.3, -0.5, 0.2], y=[0.5, 1.3, 0.6, 0.3, -0.2, 0.1],
        y2=[1.2, 0.4, -0.2, 0.6])
end

function correlated(data)
    @brm data begin
        eta ~ 1 + g + (1 | subject)
        mu ~ 1 + x + w + (1 + x + w | effect | subject)
        sd(mu, effect, x) ~ Exponential(0.8)
        sd(mu, effect, w) ~ Exponential(1.1)
        sigma ~ Exponential(0.7)
        y .~ Normal.(mu, sigma)
        y2 .~ Normal.(eta, sigma)
    end
end

# Student-t blocks: one inverse-gamma mixing weight per level, with a
# declared and a fixed degrees of freedom (decision 0d59ktf).
function student_t(data)
    @brm data begin
        nu ~ Gamma(2, 10; lower=1.0)
        mu ~ 1 + x + (1 + x | effect | subject)
        sd(:, effect) ~ Exponential(0.8)
        ranef(:, effect) ~ TDist(nu)
        eta ~ 1 + (1 | site_block | site)
        ranef(:, site_block) ~ TDist(4)
        sigma ~ Exponential(0.7)
        y .~ Normal.(mu, sigma)
        y2 .~ Normal.(eta, sigma)
    end
end

# The same declared df, plus a declared scale hyperparameter, on the value
# routes: an assignment location and an indexed `@plate for` cell. Only the
# block law reads `nu`, and only the sd prior reads `sd_rate`.
function student_t_value(data)
    @brm data begin
        nu ~ Gamma(2, 10; lower=1.0)
        sd_rate ~ Gamma(2, 2)
        sigma ~ Exponential(0.7)
        log(rate) ~ 1 + x + (1 + x | effect | subject)
        sd(:, effect) ~ Exponential(sd_rate)
        ranef(:, effect) ~ TDist(nu)
        m = rate .* t
        y .~ Normal.(m, sigma)
    end
end

function student_t_plate(data)
    @brm data begin
        nu ~ Gamma(2, 10; lower=1.0)
        sigma ~ Exponential(0.7)
        mu ~ 1 + x + (1 | effect | subject)
        ranef(:, effect) ~ TDist(nu)
        @plate for i in eachindex(mu)
            y[i] ~ normal(mu[i], sigma)
        end
    end
end

function linked(data)
    @brm data begin
        log(rate) ~ 1 + x + g + (1 + x | subject)
        eta ~ 1 + (0 + x | site) + (1 + x | subject)
        sigma ~ Exponential(0.7)
        y .~ Poisson.(rate)
        y2 .~ Normal.(eta, sigma)
    end
end

function reference(data)
    @brm data begin
        mu ~ 1 + factor(g; ref=3)
        y .~ Normal.(mu, 1)
    end
end

function cellmeans(data)
    @brm data begin
        mu ~ 0 + factor(g)
        y .~ Normal.(mu, 1)
    end
end

function mixed(data)
    @brm data begin
        mu ~ 1 + x
        # Keep all comparison points away from the Laplace cusp.
        effect(mu, x) ~ Laplace(0.17, 0.8)
        y .~ Normal.(mu, 1)
    end
end

function smooth(data)
    @brm data begin
        mu ~ 0 + hsgp(x; k=3, domain=(-2.0, 2.0))
        y .~ Normal.(mu, 1)
    end
end

function ordinal(data)
    @brm data begin
        mu ~ 1 + mo(r) + mo1(q) + hsgp(x; k=3) + hsgp(x, z; k=(2, 2), iso=false)
        simplex(mu, mo(r)) ~ Dirichlet(1, 2, 1.5)
        log(rate) ~ 1 + mo(r) + hsgp(x; k=2)
        sigma ~ Exponential(0.7)
        y .~ Normal.(mu, sigma)
        n .~ Poisson.(rate)
    end
end

# One monotonic column in several predictors: a joint `mo_r` block with one
# simplex column and coefficient per predictor, and a joint coefficient-free
# `mo1_q` block. `mixed` gives one predictor's coefficients a Cauchy prior.
function joint_monotonic(data)
    @brm data begin
        mu ~ 1 + mo(r) + mo1(q)
        log(rate) ~ 1 + mo(r) + mo1(q)
        sigma ~ Exponential(0.7)
        y .~ Normal.(mu, sigma)
        n .~ Poisson.(rate)
    end
end

# Predictors sharing a design read one joint population block. Their priors
# differ per predictor (a coefficients x predictors argument matrix); in the
# mixed fixture one predictor's Cauchy coefficients keep the predictors on
# their own components.
function joint_population(data)
    @brm data begin
        mu ~ 1 + x + z
        log(rate) ~ 1 + x + z
        effect(rate, Intercept) ~ Normal(1.0, 0.5)
        sigma ~ Exponential(0.7)
        y .~ Normal.(mu, sigma)
        n .~ Poisson.(rate)
    end
end

function joint_population_mixed(data)
    @brm data begin
        mu ~ 1 + x + z
        nu ~ 1 + x + z
        effect(nu, :) ~ Cauchy(0, 2)
        sigma ~ Exponential(0.7)
        y .~ Normal.(mu, sigma)
        y2 .~ Normal.(nu, sigma)
    end
end

function joint_monotonic_mixed(data)
    @brm data begin
        mu ~ 1 + mo(r)
        nu ~ 0 + x + mo(r)
        effect(nu, :) ~ Cauchy(0, 2)
        sigma ~ Exponential(0.7)
        y .~ Normal.(mu, sigma)
        y2 .~ Normal.(nu, sigma)
    end
end

# Response threshold vectors: implicit cutpoints for an authored and a
# formula location, cumulative and stopping-ratio thresholds.
function authored_cutpoints(data)
    @brm data begin
        slope ~ 0 + x
        bias ~ Normal(0, 1)
        loc = slope .+ bias
        y .~ OrderedLogistic.(loc)
    end
end

function formula_cutpoints(data)
    @brm data begin
        eta ~ 0 + x + (1 | g)
        y .~ OrderedLogistic.(eta)
    end
end

function cumulative_thresholds(data)
    @brm data begin
        slope ~ 0 + x
        bias ~ Normal(0, 1)
        loc = slope .+ bias
        # Logit: compiled Stan's `normal_lcdf` gradient is a known
        # StanBlocks boundary (issue 59) that a probit link would compare.
        y .~ Ordinal.(Cumulative(), LogitLink(), loc; discrimination=2.0)
    end
end

function stopping_thresholds(data)
    @brm data begin
        eta ~ 0 + x
        y .~ Ordinal.(StoppingRatio(), LogitLink(), eta)
    end
end

# Stopping-ratio per-threshold coefficients: several terms over several
# stages, on the formula and the authored-location routes.
function formula_threshold_effects(data)
    @brm data begin
        eta ~ 0 + x
        y .~ Ordinal.(StoppingRatio(), LogitLink(), eta; per_threshold=(z, w, v))
    end
end

function authored_threshold_effects(data)
    @brm data begin
        slope ~ 0 + x
        bias ~ Normal(0, 1)
        loc = slope .+ bias
        y .~ Ordinal.(StoppingRatio(), LogitLink(), loc; per_threshold=(w, z))
    end
end

# An authored simplex parameter read by an authored location.
function authored_simplex(data)
    @brm data begin
        s ~ Dirichlet([1.0, 2.0, 1.5])
        mu ~ 1 + x
        loc = mu .+ 0.8 * s[1] .- s[3]
        y .~ Normal.(loc, 1)
    end
end

# A share effect over a cyclic factor, as EpiNow2's day of the week (snag
# day-of-week-effe-b5c8a901): `week_effect` levels whose shares form a simplex,
# times `week_effect` so the factor averages one. `week_effect` is data, and 1
# switches the effect off (`simplex[1] == [1]`). Once at model scope, once
# inside an indexed `@plate` cell.
function weekly_shares(data)
    @brm data begin
        week_simplex ~ Dirichlet(week_effect, 1.0)
        log(rate) ~ 1 + x
        mu = rate .* (week_effect .* week_simplex[day_of_week])
        n .~ Poisson.(mu)
    end
end
function weekly_shares_alone(data)
    @brm data begin
        week_simplex ~ Dirichlet(week_effect, 1.0)
        mu = base .* (week_effect .* week_simplex[day_of_week])
        n .~ Poisson.(mu)
    end
end
function weekly_shares_plate(data)
    @brm data begin
        week_simplex ~ Dirichlet(week_effect, 1.0)
        log(rate) ~ 1 + x
        @plate for i in eachindex(rate)
            n[i] ~ Poisson(rate[i] * week_effect * week_simplex[day_of_week[i]])
        end
    end
end

# Under `centered_groups=[:subject, :cohort, :site]`: a centered scalar
# intercept, correlated block, single slope and shared `|p|` block, beside a
# monotonic simplex block.
function centered_blocks(data)
    @brm data begin
        eta ~ 1 + (1 | subject)
        mu ~ 1 + x + mo(r) + (1 + x | subject) + (0 + w | cohort) + (1 | p | site)
        nu ~ 1 + (1 + x | p | site)
        sigma ~ Exponential(0.7)
        y .~ Normal.(mu, sigma)
        y2 .~ Normal.(eta, sigma)
        y3 .~ Normal.(nu, sigma)
    end
end

# Stratified `gr(subject, by=arm)` blocks (snag stratified-block-7a992e61): a
# one-margin block with an `|ID|` and the default scale law, one without an
# `|ID|` under a configured `sd(...)` law, and a three-margin block whose
# margins' laws differ, so RK holds one scale vector per margin and each
# stratum's factor has three packed coordinates.
# A block or HSGP prior reading a numeric data scalar, directly, inside an
# expression, or through a literal assignment (snag rk-sd-prior-data-fecc0c41:
# the regression route left the name undefined, so binding failed with
# "references unknown name").
data_scale_one(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | p | subject)
    sd(:, p) ~ Exponential(prior_sd_scale)
    y .~ Normal.(mu, sigma)
end
data_scale_named(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | subject)
    sd(mu, subject) ~ Exponential(prior_sd_scale)
    y .~ Normal.(mu, sigma)
end
data_scale_correlated(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 + x | p | subject)
    sd(:, p) ~ Exponential(prior_sd_scale)
    y .~ Normal.(mu, sigma)
end
data_scale_margin(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 + x | p | subject)
    sd(mu, p, x) ~ Exponential(2 * prior_sd_scale)
    y .~ Normal.(mu, sigma)
end
data_scale_truncated(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | p | subject)
    sd(:, p) ~ truncated(Normal(0, prior_sd_scale); lower=0)
    y .~ Normal.(mu, sigma)
end
data_scale_assigned(data) = @brm data begin
    sigma ~ Exponential(1)
    rate = 1.7
    other = rate
    mu ~ 1 + x + (1 | p | subject)
    sd(:, p) ~ Exponential(other)
    y .~ Normal.(mu, sigma)
end
data_scale_constant(data) = @brm data begin
    sigma ~ Exponential(1)
    rate = constant(prior_sd_scale)
    mu ~ 1 + x + (1 | p | subject)
    sd(:, p) ~ Exponential(rate)
    y .~ Normal.(mu, sigma)
end
data_scale_alias_parameter(data) = @brm data begin
    sigma ~ Exponential(1)
    tau ~ Exponential(prior_sd_scale)
    other = tau
    mu ~ 1 + x + (1 | p | subject)
    sd(:, p) ~ Exponential(other)
    y .~ Normal.(mu, sigma)
end
data_scale_student_t(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | p | subject)
    ranef(:, p) ~ TDist(nu0)
    y .~ Normal.(mu, sigma)
end
data_scale_stratified(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | p | gr(subject, by = arm))
    sd(:, p) ~ Exponential(prior_sd_scale)
    y .~ Normal.(mu, sigma)
end
data_scale_gmrf(data) = @brm data begin
    field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
    sd(field, gmrf((east, north), time)) ~ Exponential(prior_sd_scale)
    length_scale(field, gmrf((east, north), time), space) ~ LogNormal(0.5, prior_sd_scale)
    y .~ Normal.(field, 0.2)
end
data_scale_hsgp(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=3)
    sd(:, hsgp(x)) ~ Exponential(prior_sd_scale)
    length_scale(:, hsgp(x)) ~ LogNormal(0, prior_sd_scale)
    y .~ Normal.(mu, sigma)
end

function stratified_one(data)
    @brm data begin
        sigma ~ Exponential(1)
        mu ~ 1 + x + (1 | p | gr(subject, by = arm))
        y .~ Normal.(mu, sigma)
    end
end

function stratified_configured(data)
    @brm data begin
        sigma ~ Exponential(1)
        mu ~ 1 + x + (1 | gr(subject, by = arm))
        sd(mu, subject) ~ LogNormal(-1, 0.75)
        y .~ Normal.(mu, sigma)
    end
end

function stratified_three(data)
    @brm data begin
        sigma ~ Exponential(1)
        mu ~ 1 + x + w + (1 + x + w | p | gr(subject, by = arm))
        sd(mu, p, x) ~ Exponential(0.8)
        y .~ Normal.(mu, sigma)
    end
end

# `c` reaches only `z`, an in-cell response that binds no data column.
function generated_cell_prior(data)
    @brm data begin
        sigma ~ Exponential(1)
        c ~ Normal(-1.0, 1.0; upper=0.0)
        log_k ~ 1 + x + (1 | subject)
        @plate for i in eachindex(log_k)
            level[i] = exp(log_k[i]) .* t[i]
            y[i] ~ normal(level[i], sigma)
            z[i] ~ normal(log.(level[i]) .+ c, 1.0)
        end
    end
end
end

# A downstream submodel provider supplying its own mathematics to both
# backends under the same declaration names.
module PublicSubmodelTransport
using BayesianRegressionModels, Distributions, StanBlocks
import BayesianRegressionModels: _rk_submodel_rhs!, _sb_submodel_rhs!

function shifted end
function renamed end
const ALPHA = [1.0, 2.0, 1.5, 0.8]

stan_inner = StanBlocks.@slic begin
    slope ~ normal(0, 1)
    return slope * x
end
stan_shifted = StanBlocks.@slic begin
    scale ~ lognormal(0, 1)
    offset ~ normal(0, 1)
    w::vector[3] ~ normal(0, 1)
    p::simplex[dims(alpha)[1]] ~ dirichlet(alpha)
    L::cholesky_factor_corr[3] ~ lkj_corr_cholesky(2.0)
    inner ~ stan_inner(; x=x)
    return location + offset + scale * x + inner +
        (w[1] + 2 * w[2] - w[3]) * p[1] + p[2] - p[4] + L[2, 1] + L[3, 2]
end

function stan_source!(statements, data, target, rhs)
    x = only(getargs(rhs))
    key, alpha = Symbol(target, :_source_x), Symbol(target, :_alpha)
    data[key] = copy(parent(parent(x)))
    data[alpha] = copy(ALPHA)
    location = name(getkwargs(rhs).location)
    push!(statements, :($target ~ stan_shifted(; x=$key, location=$location,
        alpha=$alpha)))
    :done
end
_sb_submodel_rhs!(statements, data, target::Symbol, ::typeof(shifted), rhs) =
    stan_source!(statements, data, target, rhs)
_sb_submodel_rhs!(statements, data, target::Symbol, ::typeof(renamed), rhs) =
    stan_source!(statements, data, target, rhs)

function native_source!(definitions, statements, data, target, rhs, offset)
    x = only(getargs(rhs))
    key, alpha = Symbol(target, :_source_x), Symbol(target, :_alpha)
    data[key] = copy(parent(parent(x)))
    data[alpha] = copy(ALPHA)
    location = name(getkwargs(rhs).location)
    inner, outer = Symbol(target, :_inner), Symbol(target, :_shifted)
    push!(definitions, :($inner(x) = begin
        slope ~ Normal(0, 1)
        return slope .* x
    end))
    push!(definitions, :($outer(x, location, alpha) = begin
        scale ~ LogNormal(0, 1)
        $offset ~ Normal(0, 1)
        w[1:3] .~ Normal(0, 1)
        p ~ Dirichlet(alpha)
        L ~ LKJCholesky(3, 2.0)
        inner ~ $inner(x)
        return location .+ $offset .+ scale .* x .+ inner .+
            (w[1] + 2 * w[2] - w[3]) * p[1] .+ p[2] .- p[4] .+ L[2, 1] .+ L[3, 2]
    end))
    push!(statements, :($target ~ $outer($key, $location, $alpha)))
    :done
end
_rk_submodel_rhs!(definitions, statements, data, bindings, target::Symbol,
    ::typeof(shifted), rhs) =
    native_source!(definitions, statements, data, target, rhs, :offset)
_rk_submodel_rhs!(definitions, statements, data, bindings, target::Symbol,
    ::typeof(renamed), rhs) =
    native_source!(definitions, statements, data, target, rhs, :shift)

build(data) = @brm data begin
    a ~ 0 + x
    effect(a, :) ~ Normal(0, 0.7)
    loc ~ shifted(x; location=a)
    y .~ Normal.(loc, 0.8)
end
build_renamed(data) = @brm data begin
    a ~ 0 + x
    effect(a, :) ~ Normal(0, 0.7)
    loc ~ renamed(x; location=a)
    y .~ Normal.(loc, 0.8)
end
end

function coordinate_transport_fixture(brmi, name; mod=PublicCoordinateTransport,
        centered_groups=())
    rk, problem = consumer_problem(brmi)
    sb = SBBRMI(brmi; mod, total_groups=(), centered_groups)
    path = joinpath(tempdir(), "brm-coordinate-transport", name * ".stan")
    mkpath(dirname(path))
    stan = StanBlocks.stan_instantiate(sb; path)
    stan_names = BridgeStan.param_unc_names(stan.model)
    saved_names = copy(stan_names)
    transport = brm_coordinate_transport(rk, sb, stan_names)
    @test isequal(stan_names, saved_names)
    @test length(transport) == length(coordinate_names(rk.model.layout)) == length(stan_names)
    @test Set(p.rk for p in transport.pairs) == Set(transport.rk_names)
    @test Set(p.stan for p in transport.pairs) == Set(transport.stan_names)
    @test length(unique(p.address for p in transport.pairs)) == length(transport)
    @test sort(transport.permutation) == collect(1:length(transport))
    (; rk, problem, sb, stan, transport)
end

function check_coordinate_transport(fixture; offset=0.0)
    (; rk, problem, stan, transport) = fixture
    # Distinct nonzero values expose matrix flattening and factor packing bugs
    # that a zero point or a repeated scalar cannot detect.
    for u in (zeros(length(transport)),
            collect(range(-0.43, 0.51; length=length(transport))),
            [0.37sin(i) for i in 1:length(transport)])
        saved = copy(u)
        stan_u = brm_rk_point_to_stan(transport, u)
        back = brm_stan_point_to_rk(transport, stan_u)
        # Simplex blocks move by the permutation too: both backends sample
        # Stan's simplex transform (ReactiveKernelsPPL 0.1.377 and later).
        if isempty(transport.centered)
            @test transport.logdensity_offset == offset
            @test isequal(brm_rk_to_stan(transport, u), stan_u)
            @test isequal(brm_stan_to_rk(transport, stan_u), u)
            @test isequal(back, u)
            @test isequal(brm_rk_to_stan(transport, brm_stan_to_rk(transport, stan_u)), stan_u)
        else
            @test back ≈ u atol=1e-12 rtol=1e-12
            @test brm_rk_point_to_stan(transport, back) ≈ stan_u atol=1e-12 rtol=1e-12
            # refused: centered blocks move by nonlinear maps, so the point
            # permutation would silently mis-map a gradient.
            @test_throws "do not move by one permutation" brm_rk_to_stan(transport, u)
            @test_throws "do not move by one permutation" brm_stan_to_rk(transport, stan_u)
        end
        @test isequal(u, saved)
        checked = brm_check_coordinate_transport(transport, rk, stan.model, u)
        @test keys(checked) == (:pairs, :factors, :simplexes, :centered, :completions, :fields, :max_error)
        @test checked.pairs == count(p -> p.relation ∉ (:cholesky, :simplex, :centered),
            transport.pairs)
        @test checked.factors == length(transport.correlations)
        @test checked.simplexes == length(transport.simplexes)
        @test checked.centered == length(transport.centered)
        @test checked.max_error <= 1e-12
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        stan_gradient = similar(stan_u)
        stan_value, _ = BridgeStan.log_density_gradient!(stan.model, stan_u,
            stan_gradient; propto=false, jacobian=true)
        rk_value = brm_stan_logdensity_to_rk(transport, u, stan_value)
        isempty(transport.centered) &&
            @test rk_value == stan_value + transport.logdensity_offset
        @test value ≈ rk_value atol=2e-11 rtol=2e-11
        @test gradient ≈ brm_stan_gradient_to_rk(transport, u, stan_gradient) atol=2e-10 rtol=2e-10
        @test isequal(u, saved)
    end
end

@stestset "whole-predictor R2D2 residual groups" begin
    data = PublicCoordinateTransport.residual_data()
    fixture = coordinate_transport_fixture(PublicCoordinateTransport.residual_budgets(data),
        "r2d2_residual")
    (; rk, transport) = fixture
    # Two distinct row sets and one correlation factor. Only a's budget
    # samples its total scale, and only its simplex has a free coordinate.
    @test count(p -> p.address.kind === :ranef_z, transport.pairs) == 6
    @test count(p -> p.address.kind === :ranef_scale, transport.pairs) == 0
    @test count(p -> p.relation === :simplex, transport.pairs) == 1
    @test length(transport.correlations) == 1
    check_coordinate_transport(fixture; offset=log(2))

    block = only(adaptive_centering_blocks(rk))
    u = collect(range(-0.4, 0.6; length=length(transport)))
    constrained = constrain(rk.model.layout, u)
    @test exp(BRM._adaptive_log_scale(u, block.table, 1)) ≈
        constrained.r2d2_a_tau_bsv * sqrt(1 - constrained.r2d2_a_R2)
    @test exp(BRM._adaptive_log_scale(u, block.table, 2)) ≈
        0.7 * sqrt(1 - constrained.r2d2_b_R2)
    @test length(adaptive_centering_cells(rk; population=false).cells) == 6
    @test rk_centering_cells(rk).cells !== nothing

    plain = @brm data begin
        mu ~ 1 + x + (1 | g)
        effect(mu, :) ~ r2d2(R2=Beta(1, 1), tau_bsv=1.2, alpha=0.5)
        y .~ Normal.(mu, 1.0)
    end
    check_coordinate_transport(coordinate_transport_fixture(plain, "r2d2_plain";
        mod=@__MODULE__))
end

@stestset "whole-predictor R2D2 residual allocation boundaries" begin
    data = PublicCoordinateTransport.residual_data()
    slopes = @brm data begin
        mu ~ 1 + x + z + (1 + x | g)
        effect(mu, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
        y .~ Normal.(mu, 1.0)
    end
    @test_throws "single" RKBRMI(slopes)
    @test_throws "single" SBBRMI(slopes; mod=@__MODULE__)
    partial = @brm data begin
        a ~ 1 + x + (1 | shared | g)
        b ~ 1 + w + (1 | shared | h)
        effect(a, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
        y .~ Normal.(a, 1.0)
        y2 .~ Normal.(b, 1.0)
    end
    @test_throws "all-or-nothing" RKBRMI(partial)
    @test_throws "all-or-nothing" SBBRMI(partial; mod=@__MODULE__)
    conflict = @brm data begin
        mu ~ 1 + x + (1 | p | g)
        effect(mu, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
        sd(:, p) ~ Exponential(1.0)
        y .~ Normal.(mu, 1.0)
    end
    @test_throws "sd(...)" RKBRMI(conflict)
    @test_throws "sd(...)" SBBRMI(conflict; mod=@__MODULE__)
end

@stestset "coordinate records retain fresh block-local declarations" begin
    definitions, records, taken = Expr[], Any[], Set{Symbol}()
    address = (; kind=:ranef, group=:subject, id=nothing, bucket_kind=:intercept1,
        margins=((:mu, :Intercept),))
    BRM._rk_ast_varying_draws!(definitions, taken, 1, 1.0, nothing;
        group=:subject, scale_priors=:(Exponential(z)), coordinates=records,
        coordinate_record=address, scope=:draws)
    record = only(records)
    @test record.z !== Symbol("draws.z")
    definition = sprint(Base.show_unquoted, only(definitions))
    local_z = last(split(String(record.z), '.'))
    @test occursin("$(local_z)[levels(g), 1:1]", definition)
    nested = (; draws=NamedTuple{(Symbol(local_z),)}((reshape([.2, .3], 2, 1),)))
    @test BRM._brm_rk_declaration_value(nested, record.z) == reshape([.2, .3], 2, 1)
end

@stestset "allocating blocks retain caller-side hyperparameter priors" begin
    definitions, records, taken = Expr[], Any[], Set{Symbol}([:z])
    address = (; kind=:ranef, group=:subject, id=nothing, bucket_kind=:intercept1,
        margins=((:mu, :Intercept),))
    call = BRM._rk_ast_varying_draws!(definitions, taken, 1, 1.0, nothing;
        group=:subject, scale_priors=:(Exponential(z)), coordinates=records,
        coordinate_record=address, scope=:draws)
    emitted = BRM._RKEmittedProgram(definitions, Base.remove_linenums!(quote
        z ~ Exponential(.8)
        draws ~ $call
        mu = draws[subject, 1]
        y .~ Normal.(mu, 1)
    end))
    parsed = BRM._RKEmittedProgram(
        [Meta.parse(sprint(Base.show_unquoted, definition)) for definition in emitted.defs],
        Meta.parse(sprint(Base.show_unquoted, emitted.main)))
    data = Dict(:subject => [1, 2], :y => [.2, -.3])
    ext = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
    record = only(records)
    for program in (emitted, parsed)
        captured = ext._rk_captured_model(ext._RKProgram(program))
        translated = bind_data(lower_rkppl(captured, data; conditioned=(:y,)), data)
        model = build_kernel(translated)
        names = coordinate_names(model.layout)
        index(name) = only(findall(==(Symbol(name)), names))
        hyper = index(:z)
        scale = index(string(record.scale, ".1"))
        innovations = [index(string(record.z, ".", j, ".1")) for j in 1:2]
        @test length(names) == 4
        query = prepare_sampler(model, translated, zeros(4);
            backend=AutoEnzyme(; mode=Enzyme.Reverse))
        for u in (zeros(4), fill(.13, 4), collect(range(-.2, .3; length=4)))
            saved = copy(u)
            z, sd, v = exp(u[hyper]), exp(u[scale]), u[innovations]
            residual = data[:y] .- sd .* v
            oracle = logpdf(Exponential(.8), z) + u[hyper] +
                logpdf(Exponential(z), sd) + u[scale] +
                sum(logpdf.(Normal(), v)) + sum(logpdf.(Normal.(sd .* v, 1), data[:y]))
            expected = zeros(4)
            expected[hyper] = -z/.8 + sd/z
            expected[scale] = 1 - sd/z + sum(residual .* sd .* v)
            expected[innovations] = -v .+ sd .* residual
            gradient = similar(u)
            value, _ = sampler_value_and_gradient!(query, gradient, u)
            @test value ≈ oracle atol=2e-11 rtol=2e-11
            @test gradient ≈ expected atol=2e-10 rtol=2e-10
            @test isequal(u, saved)
        end
    end
end

@stestset "public random-effect scale hyperprior remains a fitted draw" begin
    data = (; g=[1, 1, 2, 2], y=[.2, -.1, .4, .3])
    brmi = @brm data begin
        tau ~ Exponential(1)
        mu ~ 1 + (1 | p | g)
        sd(:, p) ~ Exponential(tau)
        y .~ Normal.(mu, 1)
    end
    # consumer_problem independently reparses every emitted definition and
    # the complete main program before preparing the ordinary Reverse query.
    backend, problem = consumer_problem(brmi)
    names = coordinate_names(backend.model.layout)
    index(name) = only(findall(==(Symbol(name)), names))
    record = only(filter(r -> r.kind === :ranef,
        BRM._rk_coordinate_records(backend.plan)))
    hyper, scale, population = index(:tau), index(string(record.scale, ".1")),
        index("mu_Intercept")
    innovations = [index(string(record.z, ".", j, ".1")) for j in 1:2]
    @test length(names) == 5
    for u in (zeros(5), fill(.13, 5), collect(range(-.2, .3; length=5)))
        saved = copy(u)
        tau, sd, beta, z = exp(u[hyper]), exp(u[scale]), u[population], u[innovations]
        means = beta .+ sd .* z[data.g]
        residual = data.y .- means
        oracle = logpdf(Exponential(1), tau) + u[hyper] +
            logpdf(Exponential(tau), sd) + u[scale] + logpdf(Normal(), beta) +
            sum(logpdf.(Normal(), z)) + sum(logpdf.(Normal.(means, 1), data.y))
        expected = zeros(5)
        expected[hyper] = -tau + sd / tau
        expected[scale] = 1 - sd / tau + sum(residual .* sd .* z[data.g])
        expected[population] = -beta + sum(residual)
        expected[innovations] = [-z[j] + sd * sum(residual[data.g .== j]) for j in 1:2]
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test value ≈ oracle atol=2e-11 rtol=2e-11
        @test gradient ≈ expected atol=2e-10 rtol=2e-10
        @test isequal(u, saved)
    end
end

@stestset "overridden scale hyperprior remains outside fitted coordinates" begin
    data = (; g=[1, 1, 2, 2], y=[.2, -.1, .4, .3])
    brmi = @brm data begin
        unused ~ Exponential(1)
        mu ~ 1 + (1 | p | g)
        sd(:, p) ~ Exponential(unused)
        sd(mu, p, Intercept) ~ Exponential(.7)
        y .~ Normal.(mu, 1)
    end
    backend, problem = consumer_problem(brmi)
    names = coordinate_names(backend.model.layout)
    index(name) = only(findall(==(Symbol(name)), names))
    record = only(filter(r -> r.kind === :ranef,
        BRM._rk_coordinate_records(backend.plan)))
    scale, population = index(string(record.scale, ".1")), index("mu_Intercept")
    innovations = [index(string(record.z, ".", j, ".1")) for j in 1:2]
    @test length(names) == 4
    @test :unused ∉ names
    for u in (zeros(4), fill(.13, 4), collect(range(-.2, .3; length=4)))
        saved = copy(u)
        sd, beta, z = exp(u[scale]), u[population], u[innovations]
        means = beta .+ sd .* z[data.g]
        residual = data.y .- means
        oracle = logpdf(Exponential(.7), sd) + u[scale] +
            logpdf(Normal(), beta) + sum(logpdf.(Normal(), z)) +
            sum(logpdf.(Normal.(means, 1), data.y))
        expected = zeros(4)
        expected[scale] = 1 - sd / .7 + sum(residual .* sd .* z[data.g])
        expected[population] = -beta + sum(residual)
        expected[innovations] = [-z[j] + sd * sum(residual[data.g .== j]) for j in 1:2]
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test value ≈ oracle atol=2e-11 rtol=2e-11
        @test gradient ≈ expected atol=2e-10 rtol=2e-10
        @test isequal(u, saved)
    end
end

@stestset "coordinate transport matches fitted categorical random slopes" begin
    data = (; category=["b", "a", "a", "b"], group=["x", "x", "y", "y"],
        y=[0.2, 0.3, 0.2, 0.6], eta=2.0, K=2)
    configured = @brm begin
        mu ~ 0 + category + (0 + category | group)
        sd(mu, group) ~ Exponential(1)
        cor(mu, group) ~ LKJCholesky(K, eta)
        y .~ Normal.(mu, 1)
    end
    plain = @brm begin
        mu ~ 1 + (0 + category | group)
        y .~ Normal.(mu, 1)
    end
    # Both spellings occur on both backends here, but the fitted order is
    # the reverse of the suffixes on Stan's columns and of first appearance.
    pool = categorical(["1", "2", "2", "1"]; levels=["2", "1"])
    for (model, tag, expected) in (
            (configured(data), "configured", ["a", "b"]),
            (plain(merge(data, (; category=pool))), "plain", ["2", "1"]))
        fixture = coordinate_transport_fixture(model, "category_" * tag)
        (; rk, sb, transport, stan) = fixture
        check_coordinate_transport(fixture)
        record = only(r for r in BRM._rk_coordinate_records(rk) if r.kind === :ranef)
        (; block, margins) = BRM._brm_sb_ranef_block(brm_descriptor(sb), record)
        @test isnothing(block.id) == (tag == "plain")
        @test [m.level for m in margins] == expected
        @test length(transport.correlations) == 1
        @test count(p -> p.address.kind === :ranef_z, transport.pairs) == 4
        scales = filter(p -> p.address.kind === :ranef_scale, transport.pairs)
        @test length(scales) == 2
        u = collect(range(-0.4, 0.6; length=length(transport)))
        moved = brm_rk_point_to_stan(transport, u)
        draws = permutedims(BridgeStan.param_constrain(stan.model, moved; include_tp=true))
        entry = only(brm_ranef_draws(brm_descriptor(sb), draws,
            BridgeStan.param_names(stan.model; include_tp=true)))
        for (j, label) in enumerate(expected)
            p = only(p for p in scales if p.address.margin == (:mu, Symbol(:category_dummy_, label)))
            @test entry.margins[j].level == label
            @test entry.sd[1, j] ≈ exp(u[coordinate(transport.rk_names, p.rk)])
        end
        # A reordered factor is not a permutation of its packed coordinates.
        positions(ms) = BRM._brm_transport_sb_margins(record, block, ms)
        @test_throws "reordered correlation factor" positions(reverse(margins))
        @test_throws "duplicate fitted margins" positions(fill(first(margins), 2))
        @test_throws "no fitted margin" positions([first(margins),
            merge(last(margins), (; source=:other))])
        duplicate = merge(record, (; margin_keys=fill(first(record.margin_keys), 2)))
        @test_throws "duplicate requested margins" BRM._brm_transport_sb_margins(
            duplicate, block, margins)
    end
end

@stestset "categorical random slopes in a stratified shared block and its starts" begin
    data = (; category=repeat([30, 10, 20], 4), group=repeat(1:4; inner=3),
        arm=repeat(["b", "a"]; inner=6), y=sin.(1:12))
    model = @brm data begin
        mu ~ 1 + (1 + category | p | gr(group, by=arm))
        y .~ Normal.(mu, 1)
    end
    fixture = coordinate_transport_fixture(model, "category_strata")
    (; rk, sb, transport, stan) = fixture
    check_coordinate_transport(fixture)
    @test [m.level for m in ranefcoefnames(model, :p)] == [nothing, 20, 30]
    @test length(transport.correlations) == 2
    inits = (; p=(; sd=["a" => [0.2, 0.5, 0.9], "b" => [0.3, 0.6, 0.7]],
        effects=[1 => [0.1, -0.3, 0.2], 4 => [-0.5, 0.4, 0.6]]))
    u = brm_start(rk, inits)
    @test brm_rk_point_to_stan(transport, u) ≈ brm_start(sb, stan.model, inits) atol=1e-12
end

@stestset "categorical random slopes in the active part of a shared block" begin
    data = (; category=["b", "a", "a", "b"], group=[1, 1, 2, 2], y=[0.1, 0.3, -0.2, 0.7])
    model = @brm data begin
        other ~ 1 + (1 | p | group)
        mu ~ 1 + (0 + category | p | group)
        sd(mu, p, category_dummy_2) ~ Exponential(0.7)
        y .~ Normal.(mu, 1)
        absent .~ Normal.(other, 1)
    end
    fixture = coordinate_transport_fixture(model, "category_active")
    (; rk, sb, transport, stan) = fixture
    check_coordinate_transport(fixture)
    @test only(transport.correlations).margins == ((:mu, :category_dummy_a), (:mu, :category_dummy_b))
    inits = (; p=(; sd=[0.4, 0.6, 0.9], effects=[1 => [0.2, -0.1, 0.3]]))
    @test brm_rk_point_to_stan(transport, brm_start(rk, inits)) ≈
        brm_start(sb, stan.model, inits) atol=1e-12
end

@stestset "coordinate transport correlated factors and categorical pool levels" begin
    groups = categorical(["b","b","a","a","c","c","d","d"])
    levels!(groups, ["d","b","a","c"])
    data = (; subject=groups, g=categorical(["a","b","c","a","b","c","a","b"]),
        x=[0.1,0.4,-0.2,0.3,0.7,0.5,0.2,-0.1],
        w=[1.0,0.5,0.2,0.3,0.1,0.9,0.4,0.6],
        y=[0.1,0.4,-0.2,0.3,0.7,0.5,0.0,1.0],
        y2=[0.3,0.2,0.1,-0.4,0.6,0.8,0.1,0.0])
    saved = deepcopy(data)
    brmi = PublicCoordinateTransport.correlated(data)
    fixture = coordinate_transport_fixture(brmi, "correlated")
    @test only(fixture.transport.correlations).K == 3
    @test count(p -> p.relation === :exp, fixture.transport.pairs) == 1
    @test Set(p.address.level for p in fixture.transport.pairs
        if p.address.kind === :ranef_z) == Set(levels(groups))
    check_coordinate_transport(fixture)
    @test isequal(data, saved)

    # Refused inputs: correspondence requires one scientific BRMI and every
    # coordinate exactly once (snag brm-rk-stan-comp-6abf68f7's explicit contract).
    names = fixture.transport.stan_names
    @test_throws "same BRMI instance" brm_coordinate_transport(fixture.rk,
        SBBRMI(PublicCoordinateTransport.correlated(merge(data, (; x=data.x .+ 1)));
            mod=PublicCoordinateTransport,
            total_groups=()), names)
    @test_throws "not unique" brm_coordinate_transport(fixture.rk, fixture.sb,
        vcat(names, first(names)))
    @test_throws "no semantic RK counterpart" brm_coordinate_transport(fixture.rk,
        fixture.sb, vcat(names, "unclaimed"))
    @test_throws "absent" brm_coordinate_transport(fixture.rk, fixture.sb, names[2:end])
    @test_throws "values for" brm_rk_to_stan(fixture.transport, zeros(length(names)-1))
    @test_throws "values for" brm_stan_to_rk(fixture.transport, zeros(length(names)+1))
end

@stestset "coordinate transport Student-t random-effect blocks" begin
    data = (; subject=[1,1,2,2,3,3,4,4],
        site=["s1","s2","s1","s2","s3","s3","s1","s2"],
        x=[0.1,0.4,-0.2,0.3,0.7,0.5,0.2,-0.1],
        y=[0.4,1.1,-0.3,0.6,1.7,1.2,0.2,-0.5], y2=[0.3,0.2,0.1,-0.4,0.6,0.8,0.1,0.0])
    saved = deepcopy(data)
    fixture = coordinate_transport_fixture(PublicCoordinateTransport.student_t(data),
        "student_t")
    weights = [p for p in fixture.transport.pairs if p.address.kind === :ranef_mixing]
    @test Set((p.address.group, p.address.level) for p in weights) ==
        Set([((:subject), l) for l in 1:4]) ∪ Set([(:site, l) for l in ("s1","s2","s3")])
    @test all(p -> p.relation === :identity, weights)
    check_coordinate_transport(fixture)
    @test isequal(data, saved)
end

@stestset "coordinate transport Student-t blocks with a declared df on value routes" begin
    # A declared df read only by the block law, and a scale hyperparameter read
    # only by the sd prior, are planned like the formula route's
    # (snag rk-student-t-ran-1fcee8f7: the value routes pruned them, so binding
    # failed with "prior arg1 references unknown name nu").
    value_data = (; subject=[1,1,2,2,3,3,4,4],
        x=[0.1,0.4,-0.2,0.3,0.7,0.5,0.2,-0.1],
        t=[0.5,1.0,0.5,1.5,0.5,2.0,1.0,2.5],
        y=[1.4,0.9,1.6,0.7,1.2,0.5,1.1,0.4])
    plate_data = (; subject=["a","b","c","d"], x=[0.2,-0.1,0.4,0.0],
        y=[[0.1,0.3],[-0.2],[0.5,0.6,0.2],[0.0,-0.4]])
    for (build, data, name, n, declared) in (
            (PublicCoordinateTransport.student_t_value, value_data,
                "student_t_value", 4, (:nu, :sd_rate)),
            (PublicCoordinateTransport.student_t_plate, plate_data,
                "student_t_plate", 4, (:nu,)))
        saved = deepcopy(data)
        fixture = coordinate_transport_fixture(build(data), name)
        weights = [p for p in fixture.transport.pairs
            if p.address.kind === :ranef_mixing]
        @test length(weights) == n
        @test all(p -> p.relation === :identity, weights)
        for parameter in declared
            @test count(p -> p.rk === parameter, fixture.transport.pairs) == 1
        end
        check_coordinate_transport(fixture)
        @test isequal(data, saved)
    end
end

@stestset "coordinate transport block and term priors that read data scalars" begin
    data = (; subject=[1,1,2,2,3,3,4,4], arm=["a","a","a","a","b","b","b","b"],
        x=[0.1,0.4,-0.2,0.3,0.7,0.5,0.2,-0.1],
        y=[1.4,0.9,1.6,0.7,1.2,0.5,1.1,0.4], prior_sd_scale=1.7, nu0=4.0)
    saved = deepcopy(data)
    for (build, name) in (
            (PublicCoordinateTransport.data_scale_one, "data_scale_one"),
            (PublicCoordinateTransport.data_scale_named, "data_scale_named"),
            (PublicCoordinateTransport.data_scale_correlated, "data_scale_correlated"),
            (PublicCoordinateTransport.data_scale_margin, "data_scale_margin"),
            (PublicCoordinateTransport.data_scale_truncated, "data_scale_truncated"),
            (PublicCoordinateTransport.data_scale_assigned, "data_scale_assigned"),
            (PublicCoordinateTransport.data_scale_constant, "data_scale_constant"),
            (PublicCoordinateTransport.data_scale_alias_parameter, "data_scale_alias_parameter"),
            (PublicCoordinateTransport.data_scale_student_t, "data_scale_student_t"),
            (PublicCoordinateTransport.data_scale_stratified, "data_scale_stratified"),
            (PublicCoordinateTransport.data_scale_hsgp, "data_scale_hsgp"))
        fixture = coordinate_transport_fixture(build(data), name)
        check_coordinate_transport(fixture)
        # The value is a bound input of the program, which no statement defines.
        @test !any(s -> Meta.isexpr(s, :(=)) && first(s.args) === :prior_sd_scale,
            BRM._rk_emit_ast(fixture.rk.plan).main.args)
        @test isequal(data, saved)
    end
end

@stestset "coordinate transport gmrf priors that read a data scalar" begin
    data = (; east=[0.1, 0.9, 0.7, 0.3], north=[0.2, 0.4, 0.8, 0.5],
        time=[0.0, 0.3, 0.3, 1.7], y=[0.4, -0.3, 0.2, 0.1],
        xy=[0.0 0.0; 1 0; 1 1; 0 1; 0.5 0.5], triangles=[1 2 5; 2 3 5; 3 4 5; 4 1 5],
        prior_sd_scale=1.7)
    saved = deepcopy(data)
    fixture = coordinate_transport_fixture(PublicCoordinateTransport.data_scale_gmrf(data),
        "data_scale_gmrf")
    check_coordinate_transport(fixture)
    @test :prior_sd_scale in keys(rk_bound_data(fixture.rk))
    @test isequal(data, saved)
end

@stestset "coordinate transport linked shared-design factor and plain slope" begin
    data = (; subject=[1,1,2,2,3,3,4,4],
        site=["s1","s2","s1","s2","s3","s3","s1","s2"],
        g=["b","a","c","a","b","c","a","b"],
        x=[0.1,0.4,-0.2,0.3,0.7,0.5,0.2,-0.1],
        y=[1,4,0,3,7,5,0,2], y2=[0.3,0.2,0.1,-0.4,0.6,0.8,0.1,0.0])
    saved = deepcopy(data)
    fixture = coordinate_transport_fixture(PublicCoordinateTransport.linked(data), "linked")
    @test sort([c.K for c in fixture.transport.correlations]) == [2, 2]
    @test Set(p.address.margins for p in fixture.transport.pairs
        if p.address.kind === :ranef_correlation) ==
        Set([((:rate, :Intercept), (:rate, :x)), ((:eta, :Intercept), (:eta, :x))])
    @test count(p -> p.address.kind === :ranef_z && p.address.group === :site,
        fixture.transport.pairs) == 3
    check_coordinate_transport(fixture)
    @test isequal(data, saved)
end

@stestset "coordinate transport explicit reference and full-rank factors" begin
    data = (; g=[2,1,3,1,2,3], y=[0.1,-0.2,0.3,0.5,-0.4,0.2])
    for (build, name) in ((PublicCoordinateTransport.reference, "reference"),
            (PublicCoordinateTransport.cellmeans, "cellmeans"))
        fixture = coordinate_transport_fixture(build(data), name)
        check_coordinate_transport(fixture)
    end
end

@stestset "coordinate transport mixed-family population components" begin
    data = (; x=[-0.4,0.1,0.3,0.6], y=[0.2,-0.1,0.4,0.3])
    fixture = coordinate_transport_fixture(PublicCoordinateTransport.mixed(data), "mixed")
    check_coordinate_transport(fixture)
end

@stestset "coordinate transport fixed-domain HSGP internals" begin
    data = (; x=[-0.7,0.0,0.6], y=[0.2,-0.1,0.4])
    fixture = coordinate_transport_fixture(PublicCoordinateTransport.smooth(data), "hsgp")
    @test Set(p.address.parameter for p in fixture.transport.pairs) ==
        Set([:length_scale, :sd, :basis_weights])
    @test count(p -> p.address.parameter === :basis_weights, fixture.transport.pairs) == 3
    check_coordinate_transport(fixture)
end

@stestset "coordinate transport monotonic and HSGP terms across linked predictors" begin
    data = (; r=[1,4,2,3,1,4,2,3], q=[2,1,3,3,1,2,2,1],
        x=[-0.7,0.0,0.6,0.9,0.2,-0.4,0.5,-0.1], z=[0.3,-0.2,0.5,0.1,-0.4,0.6,0.0,0.2],
        y=[0.2,-0.1,0.4,0.3,0.1,-0.3,0.5,0.0], n=[1,4,0,3,2,5,1,2])
    saved = deepcopy(data)
    fixture = coordinate_transport_fixture(PublicCoordinateTransport.ordinal(data), "ordinal")
    (; transport) = fixture
    # Three monotonic simplexes: `mo(r)` on each predictor (4 levels, 3
    # increments) and `mo1(q)` (3 levels, 2 increments).
    @test sort([b.K for b in transport.simplexes]) == [2, 3, 3]
    # Both backends sample Stan's simplex, so the simplexes add no offset.
    @test transport.logdensity_offset == 0
    @test Set(b.address.predictor for b in transport.simplexes) == Set([:mu, :rate])
    @test count(p -> p.address.kind === :population &&
        p.address.coefficient === :mo_r, transport.pairs) == 2
    # The repeated terms keep their semantic addresses whatever each
    # backend's collision-free carrier names are.
    hsgp_pairs = filter(p -> p.address.kind === :hsgp, transport.pairs)
    @test Set((p.address.predictor, p.address.term) for p in hsgp_pairs) ==
        Set([(:mu, :hsgp_x), (:mu, :hsgp_x_z), (:rate, :hsgp_x)])
    @test count(p -> p.address.term === :hsgp_x_z &&
        p.address.parameter === :length_scale, hsgp_pairs) == 2
    check_coordinate_transport(fixture)
    @test isequal(data, saved)
end

@stestset "coordinate transport joint monotonic blocks" begin
    data = (; r=[1,4,2,3,1,4,2,3], q=[2,1,3,3,1,2,2,1],
        x=[-0.7,0.0,0.6,0.9,0.2,-0.4,0.5,-0.1],
        y=[0.2,-0.1,0.4,0.3,0.1,-0.3,0.5,0.0], y2=[0.1,0.3,-0.2,0.4,0.0,-0.1,0.2,0.3],
        n=[1,4,0,3,2,5,1,2])
    saved = deepcopy(data)
    for (build, name, beta, columns) in (
            (PublicCoordinateTransport.joint_monotonic, "joint-monotonic",
                ["mo_r.beta.1", "mo_r.beta.2"], [:mu, :rate]),
            (PublicCoordinateTransport.joint_monotonic_mixed, "joint-monotonic-mixed",
                ["mo_r.beta_1", "mo_r.beta_2"], [:mu, :nu]))
        brmi = build(data)
        main = string(BRM._rk_emit_ast(BRM._brm_rk_plan(brmi)).main)
        @test count("mo_r ~ brm_joint_monotonic_", main) == 1
        @test !occursin("brm_monotonic_effect(", main)
        fixture = coordinate_transport_fixture(brmi, name)
        (; transport) = fixture
        names = string.(transport.rk_names)
        # `r` has 4 levels: 3 increments, 2 free coordinates per column.
        for j in 1:2, t in 1:2
            @test "mo_r.simplex_incr.$j.$t" in names
        end
        @test issubset(beta, names)
        monotonic = filter(b -> b.address.term === :mo_r, transport.simplexes)
        @test [b.address.predictor for b in sort(monotonic; by=b -> b.column)] == columns
        @test all(b -> b.K == 3, monotonic)
        @test count(p -> p.address.kind === :population &&
            p.address.coefficient === :mo_r, transport.pairs) == 2
        check_coordinate_transport(fixture)
    end
    # The coefficient-free `mo1(q)` effects are one joint value block too.
    main = string(BRM._rk_emit_ast(BRM._brm_rk_plan(
        PublicCoordinateTransport.joint_monotonic(data))).main)
    # The concentration and increment count are generated inputs (BRM 0.2.233).
    @test occursin("mo1_q ~ brm_joint_monotonic_values(mo1_q_alpha, mo1_q_nincr, 2)", main)
    @test isequal(data, saved)
end

@stestset "coordinate transport joint population blocks" begin
    data = (; x=[-0.7,0.0,0.6,0.9,0.2,-0.4,0.5,-0.1], z=[0.3,-0.2,0.5,0.1,-0.4,0.6,0.0,0.2],
        y=[0.2,-0.1,0.4,0.3,0.1,-0.3,0.5,0.0], y2=[0.1,0.3,-0.2,0.4,0.0,-0.1,0.2,0.3],
        n=[1,4,0,3,2,5,1,2])
    saved = deepcopy(data)
    brmi = PublicCoordinateTransport.joint_population(data)
    main = string(BRM._rk_emit_ast(BRM._brm_rk_plan(brmi)).main)
    # The rate intercept's own prior makes the location argument a matrix.
    @test occursin("pop_Intercept_x_z ~ brm_joint_population_effects(X_Intercept_x_z, 3, 2, " *
        "hcat([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), hcat([1.0, 1.0, 1.0], [0.5, 1.0, 1.0]))", main)
    @test occursin("pop_mu = pop_Intercept_x_z[:, 1]", main)
    @test occursin("pop_log_rate = pop_Intercept_x_z[:, 2]", main)
    fixture = coordinate_transport_fixture(brmi, "joint-population")
    names = string.(fixture.transport.rk_names)
    @test all(n -> n in names, ["pop_Intercept_x_z.beta_pop.$j.$t" for j in 1:3, t in 1:2])
    population = filter(p -> p.address.kind === :population, fixture.transport.pairs)
    @test Set((p.address.predictor, p.address.coefficient) for p in population) ==
        Set([(:mu, :Intercept), (:mu, :x), (:mu, :z), (:rate, :Intercept), (:rate, :x), (:rate, :z)])
    check_coordinate_transport(fixture)
    # Mixed families stay one component per predictor over the shared design.
    mixed = PublicCoordinateTransport.joint_population_mixed(data)
    main = string(BRM._rk_emit_ast(BRM._brm_rk_plan(mixed)).main)
    @test !occursin("brm_joint_population_effects", main)
    @test occursin("pop_mu ~ brm_population_effects(X_Intercept_x_z", main)
    @test occursin("pop_nu ~ brm_population_effects_cauchy(X_Intercept_x_z", main)
    check_coordinate_transport(coordinate_transport_fixture(mixed, "joint-population-mixed"))
    @test isequal(data, saved)
end

@stestset "coordinate transport custom submodel provider declarations" begin
    data = (; x=[-0.4, 0.2, 0.7, 0.1], y=[0.1, -0.2, 0.3, 0.4])
    saved = deepcopy(data)
    fixture = coordinate_transport_fixture(PublicSubmodelTransport.build(data),
        "provider"; mod=PublicSubmodelTransport)
    (; transport) = fixture
    provider = filter(p -> p.address.kind === :submodel, transport.pairs)
    @test Set(p.address.declaration for p in provider) == Set(Symbol.(
        ["loc.scale", "loc.offset", "loc.w", "loc.p", "loc.L", "loc.inner.slope"]))
    @test only(transport.simplexes).K == 4
    @test only(transport.correlations).K == 3
    @test only(p.stan for p in provider
        if p.address.declaration === Symbol("loc.inner.slope")) == "loc_inner_slope"
    check_coordinate_transport(fixture)
    @test isequal(data, saved)

    # A provider pair that spells one declaration differently on the two
    # backends has no shared address: both coordinates are named, no map.
    brmi = PublicSubmodelTransport.build_renamed(data)
    rk = RKBRMI(brmi)
    sb = SBBRMI(brmi; mod=PublicSubmodelTransport, total_groups=())
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(tempdir(),
        "brm-coordinate-transport", "provider-renamed.stan"))
    err = try
        brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
    catch e
        e
    end
    @test err isa BRMCoordinateTransportError
    @test err.reason === :unsupported_coverage
    @test occursin("loc.shift", sprint(showerror, err))
    @test occursin("loc_offset", sprint(showerror, err))
end

# The transport pairs simplex coordinates by name, which holds only while RK's
# simplex is Stan's (2.37+) transform: the softmax `x` of the isometric
# sum-to-zero vector `z[j] = Σ_{i ≥ j} u[i] / sqrt(i(i+1)) - (j-1) u[j-1] /
# sqrt((j-1)j)`, with log-Jacobian `Σ log(x) + log(K) / 2`. Derived here, not
# imported, so a change of RK's transform fails this test by name.
@stestset "RK's simplex is Stan's transform" begin
    for K in (2, 3, 5)
        for u in (zeros(K - 1), [-0.8 + 0.47j for j in 1:(K - 1)],
                [0.6cos(3j) for j in 1:(K - 1)])
            saved = copy(u)
            z = [sum((u[i] / sqrt(i * (i + 1)) for i in j:(K - 1)); init=0.0) -
                 (j > 1 ? (j - 1) * u[j - 1] / sqrt((j - 1) * j) : 0.0) for j in 1:K]
            x = exp.(z) ./ sum(exp.(z))
            @test ReactiveKernelsPPL.simplex_constrain(u) ≈ x atol=1e-14
            @test ReactiveKernelsPPL.simplex_unconstrain(x) ≈ u atol=1e-12
            @test ReactiveKernelsPPL.simplex_logjac(u) ≈ sum(log, x) + log(K) / 2 atol=1e-12
            @test isequal(u, saved)
        end
    end
end

@stestset "correlation-factor pullback matches central differences" begin
    for K in (2, 3, 4)
        M = K * (K - 1) ÷ 2
        raw = [0.9sin(2.3m) for m in 1:M]
        GL = [0.4cos(i + 2.1j) for i in 1:K, j in 1:K]
        saved = (copy(raw), copy(GL))
        step = 1e-6
        expected = map(1:M) do m
            plus, minus = copy(raw), copy(raw)
            plus[m] += step; minus[m] -= step
            sum(GL .* (BRM._adaptive_cholesky_corr(plus, K) .-
                       BRM._adaptive_cholesky_corr(minus, K))) / (2step)
        end
        @test BRM._brm_cholesky_corr_pullback(raw, K, GL) ≈ expected atol=1e-8
        @test isequal((raw, GL), saved)
    end
end

@stestset "coordinate transport centered random-effect blocks" begin
    data = (; subject=[1,1,2,2,3,3,4,4,1,2,3,4],
        site=["a","b","c","a","b","c","a","b","c","a","b","c"],
        cohort=[1,2,1,2,1,2,1,2,1,2,1,2],
        x=[0.1,0.4,-0.2,0.3,0.7,0.5,0.2,-0.1,0.6,-0.4,0.8,0.0],
        w=[1.0,0.5,0.2,0.3,0.1,0.9,0.4,0.6,0.7,0.2,0.5,0.8],
        r=[1,2,3,1,2,3,2,3,1,1,2,3],
        y=[0.4,1.1,-0.3,0.6,1.7,1.2,0.2,-0.5,0.9,-0.2,1.4,0.3],
        y2=[0.3,0.2,0.1,-0.4,0.6,0.8,0.1,0.0,0.5,-0.1,0.4,0.2],
        y3=[-0.2,0.5,0.3,0.1,0.9,0.6,-0.4,0.2,0.7,0.0,1.0,0.4])
    saved = deepcopy(data)
    brmi = PublicCoordinateTransport.centered_blocks(data)
    fixture = coordinate_transport_fixture(brmi, "centered_blocks";
        centered_groups=[:subject, :cohort, :site])
    (; sb, transport) = fixture
    @test Set(b.family for b in ranef_blocks(sb)) == Set([:ranef_intercept_centered,
        :ranef_correlated_centered, :ranef_correlated_draws_centered])
    @test all(b -> !b.noncentered, ranef_blocks(sb))
    @test length(transport.centered) == length(ranef_blocks(sb)) == 4
    @test Set((b.group, b.K, b.G) for b in transport.centered) ==
        Set([(:subject, 1, 4), (:subject, 2, 4), (:cohort, 1, 2), (:site, 3, 3)])
    @test count(p -> p.relation === :centered, transport.pairs) ==
        sum(b.K * b.G for b in transport.centered)
    @test length(transport.simplexes) == 1
    @test occursin("4 centered blocks", sprint(show, transport))
    # refused: the density offset depends on the point here, so the constant
    # field would silently mis-state it.
    @test_throws "brm_stan_logdensity_to_rk" transport.logdensity_offset
    check_coordinate_transport(fixture)
    @test isequal(data, saved)
end

@stestset "coordinate transport stratified random-effect blocks" begin
    # Each subject lies in one arm. The subjects (a…f) are in another order
    # than their arms (r, r, p, q, q, p), so pairing levels or strata by
    # position instead of by label would cross them.
    data = (; subject=repeat(["a", "b", "c", "d", "e", "f"], inner=3),
        arm=repeat(["r", "r", "p", "q", "q", "p"], inner=3),
        x=collect(range(-1, 1; length=18)),
        w=[0.37sin(2.3i) for i in 1:18],
        y=[0.1, 0.4, -0.2, 0.3, 0.7, 0.5, 0.2, -0.1, 0.6, -0.4, 0.8, 0.0,
           0.3, 0.2, -0.5, 0.9, 1.1, -0.3])
    saved = deepcopy(data)
    # Integer arm codes that are not their positions among the arms (2, 5, 7):
    # each arm's scales must be read by its code, not at row `code`.
    coded = merge(data, (; arm=[Dict("p" => 2, "q" => 5, "r" => 7)[a] for a in data.arm]))
    for (f, K, d, tag) in ((PublicCoordinateTransport.stratified_one, 1, data, "one"),
            (PublicCoordinateTransport.stratified_configured, 1, data, "configured"),
            (PublicCoordinateTransport.stratified_three, 3, data, "three"),
            (PublicCoordinateTransport.stratified_three, 3, coded, "three_coded"))
        labels = d === coded ? [2, 5, 7] : ["p", "q", "r"]
        fixture = coordinate_transport_fixture(f(d), "stratified_" * tag)
        (; rk, sb, transport) = fixture
        block = only(ranef_blocks(sb))
        @test block.by === :arm
        scales = [p for p in transport.pairs if p.address.kind === :ranef_scale]
        @test length(scales) == 3K
        @test Set(p.address.stratum for p in scales) == Set(labels)
        @test count(p -> p.address.kind === :ranef_z, transport.pairs) == 6K
        @test length(transport.correlations) == (K == 1 ? 0 : 3)
        @test Set(get(c, :stratum, nothing) for c in transport.correlations) ==
            (K == 1 ? Set() : Set(labels))
        # Each stratum's scale is Stan's `tau_s_tau` entry of that stratum.
        strata = BRM._brm_ranef_strata(brm_descriptor(sb), block, "test").strata
        for p in scales
            s = findfirst(==(p.address.stratum), strata)
            @test endswith(p.stan, ".$s")
        end
        check_coordinate_transport(fixture)
        # Stan's per-stratum SDs and per-level effects (`brm_ranef_draws`)
        # equal `diag(tau_s) L_s z_g` from RK's own values, matched by label.
        model = fixture.stan.model
        u = [0.37sin(i) for i in 1:length(transport)]
        constrained = BridgeStan.param_constrain(model,
            brm_rk_point_to_stan(transport, u); include_tp=true)
        entries = brm_ranef_draws(brm_descriptor(sb), reshape(constrained, 1, :),
            BridgeStan.param_names(model; include_tp=true))
        record = only(r for r in BRM._rk_coordinate_records(rk.plan)
            if r.kind === :stratified_ranef)
        rk_values = BRM._rk_constrained_values(rk, u)
        value(name) = BRM._brm_rk_declaration_value(rk_values, name)
        rk_strata = BRM._rk_grouping_levels(rk.plan.columns[:arm])
        rk_levels = BRM._rk_ranef_record_levels(rk, record)
        z = value(record.z)
        @test length(entries) == 3
        for entry in entries
            s = findfirst(==(entry.stratum), rk_strata)
            tau = isnothing(record.scales) ? value(record.scale)[s, :] :
                [value(name)[s] for name in record.scales]
            L = K == 1 ? ones(1, 1) : value(record.L)[:, :, s]
            @test vec(entry.sd) ≈ tau atol=1e-12 rtol=1e-12
            for (h, level) in enumerate(entry.levels)
                g = findfirst(==(level), rk_levels)
                @test vec(entry.effects[1, h, :]) ≈ tau .* (L * z[g, :]) atol=1e-12 rtol=1e-12
            end
        end
    end
    @test isequal(data, saved)
end

@stestset "coordinate transport centered blocks with configured scale priors" begin
    data = (; subject=[1,1,2,2,3,3,4,4], g=categorical(["a","b","c","a","b","c","a","b"]),
        x=[0.1,0.4,-0.2,0.3,0.7,0.5,0.2,-0.1],
        w=[1.0,0.5,0.2,0.3,0.1,0.9,0.4,0.6],
        y=[0.1,0.4,-0.2,0.3,0.7,0.5,0.0,1.0],
        y2=[0.3,0.2,0.1,-0.4,0.6,0.8,0.1,0.0])
    saved = deepcopy(data)
    fixture = coordinate_transport_fixture(PublicCoordinateTransport.correlated(data),
        "correlated_centered"; centered_groups=[:subject])
    @test Set(b.family for b in ranef_blocks(fixture.sb)) == Set([
        :ranef_intercept_centered, :ranef_correlated_draws_centered_generic])
    @test sort([b.K for b in fixture.transport.centered]) == [1, 3]
    check_coordinate_transport(fixture)
    @test isequal(data, saved)
end

@stestset "coordinate transport centered Student-t blocks" begin
    # A centered Student-t level's effect is `sqrt(w) * diag(tau) * L * z`
    # (snag fit-dbsvergleich-c1bb7586): a configured-scale K=2 block with a
    # declared df and a default K=1 block with a fixed df, both centered.
    data = (; subject=[1,1,2,2,3,3,4,4],
        site=["s1","s2","s1","s2","s3","s3","s1","s2"],
        x=[0.1,0.4,-0.2,0.3,0.7,0.5,0.2,-0.1],
        y=[0.4,1.1,-0.3,0.6,1.7,1.2,0.2,-0.5], y2=[0.3,0.2,0.1,-0.4,0.6,0.8,0.1,0.0])
    saved = deepcopy(data)
    fixture = coordinate_transport_fixture(PublicCoordinateTransport.student_t(data),
        "student_t_centered"; centered_groups=[:subject, :site])
    (; sb, transport) = fixture
    @test Set(b.family for b in ranef_blocks(sb)) == Set([
        :ranef_correlated_draws_centered_generic_student_t,
        :ranef_correlated_draws_centered_student_t])
    @test Set((b.group, b.K, b.G, length(b.mixing_positions)) for b in transport.centered) ==
        Set([(:subject, 2, 4, 4), (:site, 1, 3, 3)])
    weights = [p for p in transport.pairs if p.address.kind === :ranef_mixing]
    @test length(weights) == 7 && all(p -> p.relation === :identity, weights)
    check_coordinate_transport(fixture)
    @test isequal(data, saved)
end

@stestset "coordinate transport response threshold vectors" begin
    # Gappy raw codes for OrderedLogistic on an authored location (K = max = 4,
    # as SBBRMI); contiguous codes on the formula route; fitted 1:3 levels for
    # Ordinal.
    data = (; x=[-1.2, -0.4, 0.1, 0.5, 0.9, 1.4, -0.8, 0.3],
        g=[1, 1, 2, 2, 3, 3, 1, 2],
        y=[1, 2, 2, 4, 4, 4, 1, 2])
    contiguous = merge(data, (; y=[1, 2, 2, 3, 3, 3, 1, 2]))
    saved = deepcopy(data)
    cases = (
        (PublicCoordinateTransport.authored_cutpoints, data, :y_cutpoints, 3, :ordered),
        (PublicCoordinateTransport.formula_cutpoints, contiguous, :y_cutpoints, 2, :ordered),
        (PublicCoordinateTransport.cumulative_thresholds, data, :y_thresholds, 2, :ordered),
        (PublicCoordinateTransport.stopping_thresholds, data, :y_thresholds, 2, :identity))
    for (build, input, declaration, n, transform) in cases
        @testset "$(nameof(build))" begin
            fixture = coordinate_transport_fixture(build(input), String(nameof(build)))
            (; rk, transport) = fixture
            vector = filter(p -> p.address.kind === :vector, transport.pairs)
            @test [p.address for p in vector] ==
                [(; kind=:vector, declaration, index=j) for j in 1:n]
            @test [p.stan for p in vector] == ["$declaration.$j" for j in 1:n]
            @test all(p -> p.relation === :identity, vector)
            positions = [only(findall(==(p.rk), transport.rk_names)) for p in vector]
            @test all(==(transform), BRM._rk_layout_coordinate_transforms(rk)[positions])
            @test isempty(transport.simplexes)
            check_coordinate_transport(fixture)
        end
    end
    @test isequal(data, saved)
end

@stestset "coordinate transport authored simplex parameter" begin
    data = (; x=[-0.4, 0.1, 0.3, 0.6, -0.2], y=[0.2, -0.1, 0.4, 0.3, 0.0])
    saved = deepcopy(data)
    fixture = coordinate_transport_fixture(
        PublicCoordinateTransport.authored_simplex(data), "authored-simplex")
    (; transport) = fixture
    block = only(transport.simplexes)
    @test block.address == (; kind=:vector, declaration=:s)
    @test block.K == 3
    @test transport.logdensity_offset == 0
    # The simplex pairs by name: RK `s.<j>` with Stan `s.<j>`.
    @test all(p -> p.relation !== :simplex || p.rk === Symbol(p.stan), transport.pairs)
    check_coordinate_transport(fixture)
    @test isequal(data, saved)
end

@stestset "coordinate transport day-of-week share effect" begin
    x = collect(range(-1.0, 1.0; length=14))
    n = [12, 9, 8, 7, 6, 5, 8, 13, 10, 9, 8, 7, 6, 9]
    for build in (PublicCoordinateTransport.weekly_shares,
            PublicCoordinateTransport.weekly_shares_plate)
        programs = map((7, 1)) do K
            day_of_week = K == 1 ? fill(1, length(n)) : mod1.(eachindex(n), K)
            data = (; x, n, day_of_week, week_effect=K)
            saved = deepcopy(data)
            name = "$(nameof(build))-$K"
            fixture = coordinate_transport_fixture(build(data), name)
            (; rk, stan, transport) = fixture
            # K - 1 free simplex coordinates, the same on both backends;
            # none at K = 1.
            if K == 1
                @test isempty(transport.simplexes)
            else
                block = only(transport.simplexes)
                @test block.address == (; kind=:vector, declaration=:week_simplex)
                @test block.K == K
            end
            @test length(transport) == K - 1 + 2
            check_coordinate_transport(fixture)
            # Stan's density without the Jacobian is the Poisson likelihood
            # with mean rate * week_effect * share[day], plus the Dirichlet and
            # the coefficients' standard-normal priors; at K = 1 the factor is
            # exactly one.
            u = [0.37sin(i) for i in 1:length(transport)]
            stan_u = brm_rk_point_to_stan(transport, u)
            values = Dict(zip(BridgeStan.param_names(stan.model),
                BridgeStan.param_constrain(stan.model, stan_u)))
            share = [values["week_simplex.$j"] for j in 1:K]
            beta = [values["pop_log_rate_beta_pop.$j"] for j in 1:2]
            mu = exp.(beta[1] .+ beta[2] .* x) .* (K .* share[day_of_week])
            K == 1 && @test share == [1.0]
            reference = sum(logpdf.(Poisson.(mu), n)) + sum(logpdf.(Normal(), beta)) +
                (K == 1 ? 0.0 : logpdf(Dirichlet(K, 1.0), share))
            @test BridgeStan.log_density(stan.model, stan_u;
                propto=false, jacobian=false) ≈ reference atol=1e-11 rtol=1e-12
            @test isequal(data, saved)
            (; rk=rkppl_source(rk),
                stan=read(joinpath(tempdir(), "brm-coordinate-transport", name * ".stan"), String))
        end
        # `week_effect` is a run-time input: one program serves 7 levels and 1.
        @test programs[1].rk == programs[2].rk
        @test occursin("Dirichlet(fill(1.0, week_effect))", programs[1].rk)
        @test programs[1].stan == programs[2].stan
    end
    # Switched off and alone, the simplex leaves no coordinate. BridgeStan then
    # names its unconstrained coordinates `[""]`; the transport and its check
    # both read that as none.
    base = [10.0, 8.0, 12.0, 9.0]
    data = (; n=[11, 7, 12, 10], base, day_of_week=fill(1, 4), week_effect=1)
    rk, problem = consumer_problem(PublicCoordinateTransport.weekly_shares_alone(data))
    sb = SBBRMI(PublicCoordinateTransport.weekly_shares_alone(data);
        mod=PublicCoordinateTransport, total_groups=())
    path = joinpath(tempdir(), "brm-coordinate-transport", "weekly-shares-alone.stan")
    stan = StanBlocks.stan_instantiate(sb; path)
    @test BridgeStan.param_unc_names(stan.model) == [""]
    transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
    @test length(transport) == 0
    @test isempty(transport.stan_names) && isempty(transport.rk_names)
    checked = brm_check_coordinate_transport(transport, rk, stan.model, Float64[])
    @test checked.simplexes == 0 && checked.max_error == 0
    reference = sum(logpdf.(Poisson.(base), data.n))
    @test BridgeStan.log_density(stan.model, Float64[]; propto=false, jacobian=true) ≈
        reference atol=1e-11 rtol=1e-12
    @test LogDensityProblems.logdensity(problem, Float64[]) ≈ reference atol=1e-11 rtol=1e-12
end

@stestset "coordinate transport omits a prior only a generated cell response reads" begin
    # The Stan route forward-simulates `z` and therefore `c`; RKPPL's roles
    # call both generated. Neither backend packs `c`, and the fit's records
    # hold no entry for it, so the two inventories still pair completely.
    data = (; subject=["a", "b", "c"], x=[0.1, -0.2, 0.3],
        t=[[0.5, 1.0, 2.0], [0.5, 3.0], [1.0, 2.0, 4.0, 8.0]],
        y=[[0.6, 1.1, 2.3], [0.4, 2.9], [1.2, 1.8, 4.5, 7.6]])
    saved = deepcopy(data)
    brmi = PublicCoordinateTransport.generated_cell_prior(data)
    fixture = coordinate_transport_fixture(brmi, "generated-cell-prior")
    (; rk, sb, transport) = fixture
    @test :c ∉ coordinate_names(rk.model.layout)
    @test "c" ∉ transport.stan_names
    @test only(o.kind for o in brm_descriptor(sb).outputs if o.name === :c) ===
        :generated_quantity
    @test !any(r -> get(r, :declaration, nothing) === :c, BRM._rk_coordinate_records(rk))
    check_coordinate_transport(fixture)
    @test isequal(data, saved)
end

@stestset "coordinate transport per-threshold ordinal coefficients" begin
    data = (; x=[-1.2, -0.4, 0.1, 0.5, 0.9, 1.4, -0.8, 0.3],
        z=[0.3, -0.2, 0.5, 0.1, -0.7, 0.9, 0.2, -0.4],
        w=[1.0, 0.5, -0.3, 0.2, 0.8, -1.1, 0.4, 0.0],
        v=[0.1, 0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8],
        y=[1, 2, 2, 4, 4, 4, 1, 2])
    saved = deepcopy(data)
    for (build, terms) in ((PublicCoordinateTransport.formula_threshold_effects, (:z, :w, :v)),
            (PublicCoordinateTransport.authored_threshold_effects, (:w, :z)))
        @testset "$(nameof(build))" begin
            fixture = coordinate_transport_fixture(build(data), String(nameof(build)))
            (; transport) = fixture
            coefficients = filter(p -> p.address.kind === :threshold_coefficient,
                transport.pairs)
            # Fitted levels 1:3 give two stages; RK's `terms x stages` matrix
            # element (t, s) is Stan's `y_threshold_beta[s][t]`.
            @test Set((p.address.stage, p.address.term) for p in coefficients) ==
                Set((s, t) for s in 1:2 for t in terms)
            for p in coefficients
                t = findfirst(==(p.address.term), terms)
                @test p.address.response === :y
                @test p.rk === Symbol("y_threshold_beta.$t.$(p.address.stage)")
                @test p.rk_index == (t, p.address.stage)
                @test p.stan_value == "y_threshold_beta.$(p.address.stage).$t"
            end
            # BridgeStan lists this array of vectors stage-fastest, so with
            # several terms some names differ from the element they hold.
            @test any(p -> p.stan != p.stan_value, coefficients)
            check_coordinate_transport(fixture)
        end
    end
    @test isequal(data, saved)
end

# Five public inventory models RKBRMI once refused at binding (FlatPPL RB-6):
# each now binds, and its full density and gradient are SBBRMI's at every
# compared point, by the same coordinate transport as every other binding.
const RB6_DATA = (;
    x=[-1.0, -0.4, 0.1, 0.7, 1.2, 1.8, -0.6, 0.3],
    g=[1, 1, 2, 2, 3, 3, 1, 2], h=[1, 2, 1, 2, 1, 2, 2, 1],
    cat=[1, 2, 3, 1, 2, 3, 2, 1],
    c=["b", "a", "c", "a", "c", "b", "a", "b"],
    k=[1.0, 2.5, 0.5, 4.0, 1.0, 3.0, 2.0, 0.25],
    y=[-0.8, -0.2, 0.1, 0.7, 1.0, 1.4, 0.3, -0.1],
    t=[0.4, 1.3, 0.6, 2.1, 0.9, 1.7, 0.5, 3.2])

@stestset "coordinate transport modeled LogNormal and Weibull scales" begin
    saved = deepcopy(RB6_DATA)
    # The historical inventory's spellings: an intercept-only `log(sigma) ~ 1`
    # (LogNormal) and `log(shape) ~ 1` (Weibull), and a covariate on each.
    lognormal_intercept = @brm RB6_DATA begin
        loc ~ 1 + x
        log(sigma) ~ 1
        t .~ LogNormal.(loc, sigma)
    end
    lognormal_covariate = @brm RB6_DATA begin
        loc ~ 1 + x + (1 | g)
        log(sigma) ~ 1 + x
        effect(sigma, x) ~ Normal(0, 0.5)
        t .~ LogNormal.(loc, sigma)
    end
    weibull_intercept = @brm RB6_DATA begin
        log(scale) ~ 1 + x
        log(shape) ~ 1
        t .~ Weibull.(shape, scale)
    end
    weibull_covariate = @brm RB6_DATA begin
        log(scale) ~ 1 + x
        log(shape) ~ 1 + x
        effect(shape, x) ~ Normal(0, 0.5)
        t .~ Weibull.(shape, scale)
    end
    for (model, name, scale) in (
            (lognormal_intercept, "lognormal_scale_intercept", :sigma),
            (lognormal_covariate, "lognormal_scale_covariate", :sigma),
            (weibull_intercept, "weibull_shape_intercept", :shape),
            (weibull_covariate, "weibull_shape_covariate", :shape))
        @testset "$name" begin
            fixture = coordinate_transport_fixture(model, name)
            @test any(p -> p.address.kind === :population &&
                p.address.predictor === scale, fixture.transport.pairs)
            check_coordinate_transport(fixture)
        end
    end
    # Only the log link inverts to a positive scale: an identity-link scale
    # predictor would reach the family as a negative value.
    @test_throws "must be log-link" RKBRMI(@brm RB6_DATA begin
        loc ~ 1 + x
        sigma ~ 1 + x
        t .~ LogNormal.(loc, sigma)
    end)
    @test_throws "must be log-link" RKBRMI(@brm RB6_DATA begin
        log(scale) ~ 1 + x
        shape ~ 1 + x
        t .~ Weibull.(shape, scale)
    end)
    @test isequal(RB6_DATA, saved)
end

@stestset "coordinate transport Normal precision weights" begin
    saved = deepcopy(RB6_DATA)
    data = merge(RB6_DATA, (; s=0.6))
    # The inventory's `analytic_weights`: a data-scalar scale, a runtime input
    # of the reader (value) route.
    inventory = @brm data begin
        mu ~ 1 + x
        y .~ weighted.(Normal.(mu, s), aweights(k))
    end
    sampled = @brm data begin
        mu ~ 1 + x + (1 | g)
        sigma ~ Exponential(1)
        y .~ weighted.(Normal.(mu, sigma), aweights(k))
    end
    # A location read through an assignment takes the reader route too; a
    # sampled scale and a predictor location take the regression route.
    reader = @brm data begin
        mu ~ 1 + x
        sigma ~ Exponential(1)
        loc = 2 .* mu
        y .~ weighted.(Normal.(loc, sigma), aweights(k))
    end
    # Todo `0msenjm`'s cell summaries: each cell's mean under `aweights(n)`, and
    # its sum of squares, `sigma^2` times a chi-square with `n - 1` degrees of
    # freedom, as a Gamma whose shape is a data column.
    cells = @brm (; g=[1, 1, 2, 2, 3, 3], n=[3, 5, 4, 6, 2, 7],
            mittel=[0.4, 0.1, -0.3, 0.6, 0.2, -0.1], streuung=[0.8, 2.1, 1.3, 3.0, 0.4, 2.6],
            halb_fg=[1.0, 2.0, 1.5, 2.5, 0.5, 3.0]) begin
        mu ~ 1 + (1 | g)
        log(sigma) ~ 1 + (1 | g)
        mittel .~ weighted.(Normal.(mu, sigma), aweights(n))
        streuung .~ Gamma.(halb_fg, 2 .* sigma .^ 2)
    end
    for (model, name, route) in ((inventory, "aweights_inventory", :value),
            (sampled, "aweights_sampled", :regression), (reader, "aweights_reader", :value),
            (cells, "aweights_cell_summaries", :value))
        @testset "$name" begin
            fixture = coordinate_transport_fixture(model, name)
            @test (fixture.rk.plan isa BRM._RKValuePlan) == (route === :value)
            check_coordinate_transport(fixture)
        end
    end
    # A precision is a Normal's: SBBRMI refuses other families too.
    @test_throws "support only Normal observations" RKBRMI(@brm data begin
        mu ~ 1 + x
        sigma ~ Exponential(1)
        loc = 2 .* mu
        t .~ weighted.(LogNormal.(loc, sigma), aweights(k))
    end)
    @test isequal(RB6_DATA, saved)
end

@stestset "coordinate transport releveled factor random slopes" begin
    saved = deepcopy(RB6_DATA)
    # The preservation corpus's `categorical_zerocorr`, a cell-means block, a
    # string reference and the default reference.
    corpus = @brm RB6_DATA begin
        mu ~ 1 + factor(cat; ref=2) + (1 + factor(cat; ref=2) | g) + (0 + x || h)
        y .~ Normal.(mu, 1.0)
    end
    cells = @brm RB6_DATA begin
        mu ~ 1 + (0 + factor(cat; ref=3) | g)
        y .~ Normal.(mu, 1.0)
    end
    strings = @brm RB6_DATA begin
        mu ~ 1 + (1 + factor(c; ref="c") | g)
        y .~ Normal.(mu, 1.0)
    end
    default = @brm RB6_DATA begin
        mu ~ 1 + (1 + factor(cat) | g)
        y .~ Normal.(mu, 1.0)
    end
    # SBBRMI's level order: the reference first, then the coded levels, each
    # reported by its own value (test/ranef_margin_levels.jl).
    for (model, name, levels) in ((corpus, "factor_ref_corpus", [1, 3]),
            (cells, "factor_ref_cells", [3, 2, 1]), (strings, "factor_ref_string", ["b", "a"]),
            (default, "factor_default", [2, 3]))
        @testset "$name" begin
            fixture = coordinate_transport_fixture(model, name)
            (; rk, sb, transport) = fixture
            record = first(r for r in BRM._rk_coordinate_records(rk)
                if r.kind === :ranef && r.group === :g)
            (; margins) = BRM._brm_sb_ranef_block(brm_descriptor(sb), record)
            @test [m.level for m in margins if m.level !== nothing] == levels
            check_coordinate_transport(fixture)
        end
    end
    # The program reads the raw column, so a replay design binds as written.
    rk = RKBRMI(corpus)
    design = merge(RB6_DATA, (; cat=[3, 1, 2, 2, 1, 3, 3, 2], y=reverse(RB6_DATA.y)))
    replayed = rk_logdensity_problem(reprocess(rk, design);
        ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    fresh = rk_logdensity_problem(RKBRMI(@brm design begin
            mu ~ 1 + factor(cat; ref=2) + (1 + factor(cat; ref=2) | g) + (0 + x || h)
            y .~ Normal.(mu, 1.0)
        end); ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    for u in (zeros(LogDensityProblems.dimension(fresh)),
            [0.3sin(i) for i in 1:LogDensityProblems.dimension(fresh)])
        @test LogDensityProblems.logdensity(replayed, u) ≈
            LogDensityProblems.logdensity(fresh, u) atol=1e-12
    end
    @test isequal(RB6_DATA, saved)
end

@brm function shrunken_slopes(x, w)
    value ~ 1 + x + w
    effect(value, x) ~ Horseshoe()
    effect(value, w) ~ Horseshoe()
    return value
end

@stestset "coordinate transport Horseshoe coefficients" begin
    data = merge(RB6_DATA, (; w=reverse(RB6_DATA.x), global_s=0.2))
    # Two and three coefficients share their predictor's global scale, beside a
    # Normal intercept and slope; one coefficient has the predictor's own.
    equal = @brm data begin
        sigma ~ Exponential(2)
        mu ~ 1 + x + w
        effect(mu, x) ~ Horseshoe(local_scale=0.5, global_scale=global_s)
        effect(mu, w) ~ Horseshoe(global_scale=global_s)
        y .~ Normal.(mu, sigma)
    end
    unequal = @brm data begin
        sigma ~ Exponential(2)
        mu ~ 1 + x + w + x & w
        effect(mu, x) ~ Horseshoe(global_scale=0.1)
        effect(mu, w) ~ Horseshoe(global_scale=0.3)
        y .~ Normal.(mu, sigma)
    end
    single = @brm data begin
        sigma ~ Exponential(2)
        mu ~ 1 + x + w
        effect(mu, w) ~ Horseshoe(local_scale=0.25, global_scale=0.1)
        y .~ Normal.(mu, sigma)
    end
    # The predictor's only coefficient.
    alone = @brm data begin
        mu ~ 0 + x
        effect(mu, x) ~ Horseshoe()
        y .~ Normal.(mu, 1.0)
    end
    for (model, name, shrunk) in ((equal, "horseshoe_equal", (:x, :w)),
            (unequal, "horseshoe_unequal", (:x, :w)), (single, "horseshoe_single", (:w,)),
            (alone, "horseshoe_alone", (:x,)))
        @testset "$name" begin
            fixture = coordinate_transport_fixture(model, name)
            paired = filter(p -> p.address.kind === :horseshoe, fixture.transport.pairs)
            @test Set((get(p.address, :coefficient, nothing), p.address.part)
                for p in paired) == Set((((c, part) for c in shrunk
                    for part in (:raw, :lambda))..., (nothing, :tau)))
            # One normalized half-Cauchy per coefficient and one for the predictor.
            check_coordinate_transport(fixture; offset=log(2) * (length(shrunk) + 1))
        end
    end
    # Inside a component call they are outside the documented coverage, and the
    # error says which spellings are covered (snag i-checked-brm-us-0244ef82).
    called = @brm data begin
        sigma ~ Exponential(2)
        mu ~ shrunken_slopes(x, w)
        y .~ Normal.(mu, sigma)
    end
    rk = RKBRMI(called)
    sb = SBBRMI(called; mod=@__MODULE__, total_groups=())
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(tempdir(),
        "brm-coordinate-transport", "horseshoe_component.stan"))
    err = try
        brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
    catch e
        e
    end
    @test err isa BRMCoordinateTransportError
    @test err.reason === :unsupported_coverage
    message = sprint(showerror, err)
    covered, uncovered = split(message, "Other constructs")
    @test occursin("scalar `x ~ Horseshoe(...)` priors", covered)
    @test occursin("Horseshoe coefficients (`effect(mu, x) ~ Horseshoe(...)`)", covered)
    @test occursin("Horseshoe coefficients inside a component call", uncovered)
end

@stestset "coordinate transport scalar Horseshoe parameters" begin
    saved = deepcopy(RB6_DATA)
    data = merge(RB6_DATA, (; local_s=0.25))
    # The preservation corpus's `simple_and_horseshoe_priors`, and two
    # horseshoes, one with a data-scalar local scale and the default global one.
    corpus = @brm data begin
        beta ~ Horseshoe(local_scale=0.25, global_scale=0.1)
        sigma ~ Exponential(2)
        effect(mu, x) ~ Normal(0, 0.4)
        mu ~ 1 + x
        y .~ Normal.(mu .+ beta, sigma)
    end
    two = @brm data begin
        a ~ Horseshoe()
        b ~ Horseshoe(local_scale=local_s)
        sigma ~ Exponential(2)
        mu ~ 1 + x
        y .~ Normal.(mu .+ a .+ b .* x, sigma)
    end
    for (model, name, horseshoes) in ((corpus, "horseshoe_corpus", (:beta,)),
            (two, "horseshoe_two", (:a, :b)))
        @testset "$name" begin
            fixture = coordinate_transport_fixture(model, name)
            (; transport) = fixture
            paired = filter(p -> p.address.kind === :scalar_horseshoe, transport.pairs)
            @test Set((p.address.name, p.address.part) for p in paired) ==
                Set((h, part) for h in horseshoes for part in (:raw, :lambda, :tau))
            # Two normalized half-Cauchy scales per horseshoe on RK.
            check_coordinate_transport(fixture; offset=2log(2) * length(horseshoes))
        end
    end
    @test isequal(RB6_DATA, saved)
end

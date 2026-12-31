using Test
using BayesianRegressionModels
using Distributions
using LogDensityProblems
using Statistics
using StanBlocks
import SelectedInversion  # builds the `car` term

const BRM = BayesianRegressionModels
const BS = StanBlocks.BridgeStan
const SB_TERM_SEMANTICS_CACHE = joinpath(tempdir(), "brm-sb-term-prior-semantics")

asymmetric_simplex_prior(a, b, c) = Dirichlet([a, b, c])
BRM.brm_distribution_type(::typeof(asymmetric_simplex_prior)) = Dirichlet
BRM._sb_stan_dist_name(::typeof(asymmetric_simplex_prior)) = :asymmetric_simplex

StanBlocks.@deffun begin
    @lpxf asymmetric_simplex_lpdf(
        value::simplex[n], a::real, b::real, c::real
    )::real = dirichlet_lpdf(value, [a, b, c])
    asymmetric_simplex_rng(simplex[n], a::real, b::real, c::real)::simplex[n] =
        dirichlet_rng([a, b, c])
end

term_semantics_df = (;
    y = [0.1, -0.2, 0.3, 0.4],
    c = [1, 2, 3, 4],
)

function instantiate_term_semantics(sb)
    code = StanBlocks.stan_code(sb)
    mkpath(SB_TERM_SEMANTICS_CACHE)
    StanBlocks.stan_instantiate(sb.model;
        path=joinpath(SB_TERM_SEMANTICS_CACHE, string(hash(code)) * ".stan"))
end

@testset "StanBlocks monotonic simplex prior semantics" begin
    scalar = @brm term_semantics_df begin
        y .~ Normal.(mu, 1)
        mu ~ 0 + mo1(c)
        simplex(mu, mo1(c)) ~ Dirichlet(2)
    end
    scalar_sb = SBBRMI(scalar; mod=@__MODULE__)
    scalar_code = StanBlocks.stan_code(scalar_sb)
    # The concentration is a Stan datum (BRM 0.2.233), one value per increment.
    @test scalar_sb.data[:mo1_c_alpha] == fill(2.0, 3)
    @test occursin(
        "mo1_c_simplex_incr ~ dirichlet(mo1_c_alpha);", scalar_code)

    variadic = @brm term_semantics_df begin
        y .~ Normal.(mu, 1)
        mu ~ 0 + mo1(c)
        simplex(mu, mo1(c)) ~ Dirichlet(1, 2, 4)
    end
    variadic_sb = SBBRMI(variadic; mod=@__MODULE__)
    variadic_code = StanBlocks.stan_code(variadic_sb)
    @test variadic_sb.data[:mo1_c_alpha] == [1.0, 2.0, 4.0]
    @test occursin(
        "mo1_c_simplex_incr ~ dirichlet(mo1_c_alpha);", variadic_code)
    @test StanBlocks.stanc_check(variadic_code; warn_pedantic=false).ok

    vector_data = merge(term_semantics_df, (; alpha=[1.0, 2.0, 4.0]))
    vector_concentration = @brm vector_data begin
        y .~ Normal.(mu, 1)
        mu ~ 1 + mo1(c)
        simplex(mu, mo1(c)) ~ Dirichlet(alpha)
    end
    vector_sb_code = StanBlocks.stan_code(SBBRMI(vector_concentration; mod=@__MODULE__))
    @test occursin("vector[alpha_n] alpha;", vector_sb_code)
    @test occursin("simplex[alpha_n] mo1_c_simplex_incr;", vector_sb_code)
    @test occursin("mo1_c_simplex_incr ~ dirichlet(alpha);", vector_sb_code)
    @test !occursin("dirichlet(rep_vector(alpha", vector_sb_code)
    @test StanBlocks.stanc_check(vector_sb_code; warn_pedantic=false).ok

    fitted = @brm term_semantics_df begin
        y .~ Normal.(mu, 1)
        mu ~ 0 + mo1(c)
        simplex(mu, mo1(c)) ~ asymmetric_simplex_prior(1, 2, 4)
    end
    fitted_sb = SBBRMI(fitted; mod=@__MODULE__)
    fitted_code = StanBlocks.stan_code(fitted_sb)
    # The simplex is sized by the term's concentration datum (user principle
    # `0ikeidi`), three increments here.
    @test occursin("simplex[mo1_c_alpha_n] mo1_c_simplex_incr;", fitted_code)
    @test fitted_sb.data[:mo1_c_alpha] == ones(3)
    @test occursin(
        "mo1_c_simplex_incr ~ asymmetric_simplex(1, 2, 4);", fitted_code)
    @test StanBlocks.stanc_check(fitted_code; warn_pedantic=false).ok

    fitted_problem = instantiate_term_semantics(fitted_sb)
    @test LogDensityProblems.dimension(fitted_problem) == 2
    raw = zeros(2)
    names = BS.param_names(fitted_problem.model; include_tp=true)
    values = BS.param_constrain(fitted_problem.model, raw; include_tp=true)
    constrained = Dict(zip(names, values))
    simplex_value = [constrained["mo1_c_simplex_incr.$i"] for i in 1:3]
    monotonic = [0.0; cumsum(simplex_value)]
    expected = logpdf(Dirichlet([1.0, 2.0, 4.0]), simplex_value) +
        sum(logpdf.(Normal.(monotonic[term_semantics_df.c], 1.0),
                    term_semantics_df.y))
    @test BS.log_density(fitted_problem.model, raw;
        propto=false, jacobian=false) ≈ expected atol=1e-10

    # A prior program keeps its observation statement with the response
    # omitted from the data (a statement-free `@brm` is refused since 413d201).
    prior = @brm (; c=term_semantics_df.c) begin
        y .~ Normal.(mu, 1)
        mu ~ 0 + mo1(c)
        simplex(mu, mo1(c)) ~ asymmetric_simplex_prior(1, 2, 4)
    end
    prior_sb = SBBRMI(prior; mod=@__MODULE__)
    prior_code = StanBlocks.stan_code(prior_sb)
    @test occursin("asymmetric_simplex_simplex_rng(mo1_c_alpha_n, 1, 2, 4)", prior_code)
    @test occursin(r"parameters\s*\{\s*\}", prior_code)
    @test StanBlocks.stanc_check(prior_code; warn_pedantic=false).ok

    prior_problem = instantiate_term_semantics(prior_sb)
    @test LogDensityProblems.dimension(prior_problem) == 0
    prior_names = BS.param_names(
        prior_problem.model; include_tp=true, include_gq=true)
    simplex_indices = [findfirst(==("mo1_c_simplex_incr.$i"), prior_names)
                       for i in 1:3]
    @test all(!isnothing, simplex_indices)
    simplex_indices = Int[index for index in simplex_indices]
    draws = Matrix{Float64}(undef, 256, 3)
    for draw_index in axes(draws, 1)
        draw = BS.param_constrain(prior_problem.model, Float64[];
            include_tp=true, include_gq=true,
            rng=BS.StanRNG(prior_problem.model, 10_000 + draw_index))
        draws[draw_index, :] = draw[simplex_indices]
    end
    @test all(draws .>= 0)
    @test all(isapprox.(vec(sum(draws; dims=2)), 1.0; atol=1e-12))
    @test vec(mean(draws; dims=1)) ≈ [1, 2, 4] ./ 7 atol=0.04
end

# Two consumer modules, neither of them Main nor this file's module, define a
# simplex family of one name with different concentrations. A model takes the
# density and the prior draws of the module it is built for. `_sb_mo` keeps
# BRM's module, so a family looked up by name there was found only in Main.
# Each module also has a function named as StanBlocks' `dirichlet`, which a
# StanBlocks builtin of that name precedes, and a family named as its Julia
# function `stanc_check`, which is no builtin and so does not.
function simplex_consumer(name, concentration)
    consumer = Module(name)
    # On its own: the next block's macros are expanded before any of it runs.
    Core.eval(consumer, :(using BayesianRegressionModels, Distributions))
    Core.eval(consumer, :(import StanBlocks: @deffun, @lpxf))
    Core.eval(consumer, quote
        shared_simplex_prior(a, b, c) = Dirichlet([a, b, c])
        BayesianRegressionModels.brm_distribution_type(::typeof(shared_simplex_prior)) = Dirichlet
        BayesianRegressionModels._sb_stan_dist_name(::typeof(shared_simplex_prior)) = :shared_simplex
        @deffun begin
            @lpxf shared_simplex_lpdf(
                value::simplex[n], a::real, b::real, c::real
            )::real = dirichlet_lpdf(value, $concentration)
            shared_simplex_rng(simplex[n], a::real, b::real, c::real)::simplex[n] =
                dirichlet_rng($concentration)
        end
        stanc_check_prior(a, b, c) = Dirichlet([a, b, c])
        BayesianRegressionModels.brm_distribution_type(::typeof(stanc_check_prior)) = Dirichlet
        BayesianRegressionModels._sb_stan_dist_name(::typeof(stanc_check_prior)) = :stanc_check
        @deffun begin
            @lpxf stanc_check_lpdf(
                value::simplex[n], a::real, b::real, c::real
            )::real = dirichlet_lpdf(value, $concentration)
            stanc_check_rng(simplex[n], a::real, b::real, c::real)::simplex[n] =
                dirichlet_rng($concentration)
        end
        dirichlet(_...) = error("the consumer's `dirichlet` is not a Stan family")
        builtin_simplex_prior(a, b, c) = Dirichlet([a, b, c])
        BayesianRegressionModels.brm_distribution_type(::typeof(builtin_simplex_prior)) = Dirichlet
        BayesianRegressionModels._sb_stan_distribution_call(
            ::typeof(builtin_simplex_prior), args, _kwargs) =
            Expr(:call, :dirichlet, Expr(:vect, args...))
        unknown_simplex_prior(a, b, c) = Dirichlet([a, b, c])
        BayesianRegressionModels.brm_distribution_type(::typeof(unknown_simplex_prior)) = Dirichlet
        BayesianRegressionModels._sb_stan_dist_name(::typeof(unknown_simplex_prior)) =
            :unknown_simplex

        # `mo1` is a direct summand, `mo` a population column with a free slope.
        both = @brm begin
            y .~ Normal.(mu, 1)
            mu ~ 0 + mo1(c) + mo(d)
            simplex(mu, mo1(c)) ~ shared_simplex_prior(1, 2, 4)
            simplex(mu, mo(d)) ~ shared_simplex_prior(1, 2, 4)
        end
        grouped = @brm begin
            y .~ Normal.(mu, 1)
            mu ~ 1 + mo(d) + (1 + mo(d) | g)
            simplex(mu, mo(d)) ~ shared_simplex_prior(1, 2, 4)
        end
        referenced = @brm begin
            first_concentration ~ Exponential(1)
            y .~ Normal.(mu, 1)
            mu ~ 1 + mo(d)
            simplex(mu, mo(d)) ~ shared_simplex_prior(first_concentration, 2, 4)
        end
        builtin = @brm begin
            y .~ Normal.(mu, 1)
            mu ~ 0 + mo1(c)
            simplex(mu, mo1(c)) ~ builtin_simplex_prior(1, 2, 4)
        end
        julia_named = @brm begin
            y .~ Normal.(mu, 1)
            mu ~ 0 + mo1(c)
            simplex(mu, mo1(c)) ~ stanc_check_prior(1, 2, 4)
        end
        unknown = @brm begin
            y .~ Normal.(mu, 1)
            mu ~ 0 + mo1(c)
            simplex(mu, mo1(c)) ~ unknown_simplex_prior(1, 2, 4)
        end
        build(builder, data) = SBBRMI(builder(data); mod=@__MODULE__)
    end)
    consumer
end
const FORWARD_SIMPLEX = simplex_consumer(:BRMForwardSimplex, :([a, b, c]))
const REVERSED_SIMPLEX = simplex_consumer(:BRMReversedSimplex, :([c, b, a]))

# The model a reader rebuilds in `consumer` from the text `show` prints.
function displayed_model(sb, consumer)
    header, body = split(sprint(show, sb), "emitted @slic body:\n"; limit=2)
    # The bindings its body names: BRM's own submodels, if any, and the configured.
    for definitions in split(header, r"^(?:BRM|configured) submodels:\n"m)[2:end]
        Core.eval(consumer, Meta.parse("begin\n" * definitions * "\nend"))
    end
    StanBlocks.SlicModel(Meta.parse(body), sb.data, consumer)
end

@testset "a custom simplex family comes from the model's module" begin
    data = (; c=[1, 2, 3, 4, 2, 3], d=[4, 3, 2, 1, 1, 2], g=[1, 1, 2, 2, 3, 3])
    fitted_data = merge(data, (; y=[0.1, -0.2, 0.3, 0.4, 0.0, 0.2]))
    consumers = (FORWARD_SIMPLEX => ("[a, b, c]'", [1.0, 2.0, 4.0]),
                 REVERSED_SIMPLEX => ("[c, b, a]'", [4.0, 2.0, 1.0]))
    for (consumer, (order, concentration)) in consumers
        other = only(o for (m, (o, _)) in consumers if m !== consumer)
        fitted_sb = consumer.build(consumer.both, fitted_data)
        fitted_code = StanBlocks.stan_code(fitted_sb)
        prior_sb = consumer.build(consumer.both, data)
        prior_code = StanBlocks.stan_code(prior_sb)
        for name in ("mo1_c", "mo_d")
            @test occursin("$(name)_simplex_incr ~ shared_simplex(1, 2, 4);", fitted_code)
            @test occursin("shared_simplex_simplex_rng($(name)_alpha_n, 1, 2, 4)", prior_code)
        end
        for code in (fitted_code, prior_code)
            @test occursin(order, code)
            @test !occursin(other, code)
            @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
        end
        # A replay and the printed configuration keep the family.
        @test StanBlocks.stan_code(reprocess(fitted_sb, fitted_data)) == fitted_code
        @test occursin("(\$shared_simplex)(1, 2, 4)", sprint(show, fitted_sb))
        @test StanBlocks.stan_code(displayed_model(fitted_sb, consumer)) == fitted_code

        grouped_code = StanBlocks.stan_code(consumer.build(consumer.grouped, fitted_data))
        # The address reaches the population term and the group's own simplex.
        @test count("simplex_incr ~ shared_simplex(1, 2, 4);", grouped_code) == 2
        @test occursin(order, grouped_code) && !occursin(other, grouped_code)
        referenced_code = StanBlocks.stan_code(consumer.build(consumer.referenced, fitted_data))
        @test occursin(
            "mo_d_simplex_incr ~ shared_simplex(first_concentration, 2, 4);", referenced_code)
        @test occursin(order, referenced_code) && !occursin(other, referenced_code)

        for (model_data, call) in ((fitted_data, "mo1_c_simplex_incr ~ stanc_check(1, 2, 4);"),
                                   (data, "stanc_check_simplex_rng(mo1_c_alpha_n, 1, 2, 4)"))
            julia_named_code = StanBlocks.stan_code(
                consumer.build(consumer.julia_named, model_data))
            @test occursin(call, julia_named_code)
            @test occursin(order, julia_named_code) && !occursin(other, julia_named_code)
        end

        builtin_code = StanBlocks.stan_code(consumer.build(consumer.builtin, fitted_data))
        @test occursin("mo1_c_simplex_incr ~ dirichlet([1, 2, 4]');", builtin_code)
        @test_throws "simplex-prior family `unknown_simplex` is not defined in StanBlocks, the model module `$(consumer)`" consumer.build(
            consumer.unknown, fitted_data)

        # One compiled program per module: the density of the first, the prior
        # draws of the second.
        problem = instantiate_term_semantics(consumer === FORWARD_SIMPLEX ? fitted_sb : prior_sb)
        names = BS.param_names(problem.model; include_tp=true, include_gq=true)
        at(name) = [something(findfirst(==("$(name)_simplex_incr.$i"), names)) for i in 1:3]
        if consumer === FORWARD_SIMPLEX
            raw = collect(range(-0.4, 0.5; length=LogDensityProblems.dimension(problem)))
            values = BS.param_constrain(problem.model, raw; include_tp=true, include_gq=true,
                rng=BS.StanRNG(problem.model, 1))
            shift = BS.log_density(problem.model, raw; propto=false, jacobian=false)
            slope = values[only(findall(startswith("pop_mu_beta"), names))]
            curve(name) = [0.0; cumsum(values[at(name)])]
            mean_y = curve("mo1_c")[fitted_data.c] .+ slope .* curve("mo_d")[fitted_data.d]
            expected = sum(logpdf(Dirichlet(concentration), values[at(name)])
                           for name in ("mo1_c", "mo_d")) +
                logpdf(Normal(), slope) + sum(logpdf.(Normal.(mean_y, 1.0), fitted_data.y))
            @test shift ≈ expected atol=1e-10
        else
            draws = reduce(vcat, transpose(BS.param_constrain(problem.model, zeros(
                    LogDensityProblems.dimension(problem)); include_tp=true, include_gq=true,
                    rng=BS.StanRNG(problem.model, 20_000 + i))) for i in 1:256)
            for name in ("mo1_c", "mo_d")
                @test vec(mean(draws[:, at(name)]; dims=1)) ≈ concentration ./ 7 atol=0.04
            end
        end
    end
end

# Every other term prior also enters a submodel BRM owns: a length scale, a
# standard deviation, an autocorrelation, a mixing weight, a latent covariate,
# the slope and group priors of a hyper-predictor, and a coefficient beside a
# `Horseshoe`. Two consumer modules define a family of one name at different
# locations; each prior has its own argument, so the emitted code shows which
# statement took which family. One more family is named as StanBlocks' Julia
# function `stanc_check`, which is no builtin.
scale_family(location) = quote
    @deffun begin
        @lpxf stanc_check_lpdf(y::real, a::real)::real = lognormal_lpdf(y, $location, a)
        stanc_check_lccdf(y::real, a::real)::real = lognormal_lccdf(y, $location, a)
        stanc_check_rng(a::real)::real = lognormal_rng($location, a)
        @lpxf shared_scale_lpdf(y::real, a::real)::real = lognormal_lpdf(y, $location, a)
        shared_scale_lcdf(y::real, a::real)::real = lognormal_lcdf(y, $location, a)
        shared_scale_lccdf(y::real, a::real)::real = lognormal_lccdf(y, $location, a)
        shared_scale_rng(a::real)::real = lognormal_rng($location, a)
        shared_scale_lpdf(y::vector[n], a::real)::real = lognormal_lpdf(y, $location, a)
        shared_scale_rng(vector[n], a::real)::vector[n] = begin
            out::vector[n]
            for i in 1:n
                out[i] = lognormal_rng($location, a)
            end
            out
        end
    end
end
function scale_consumer(name, location)
    consumer = Module(name)
    Core.eval(consumer, :(using BayesianRegressionModels, Distributions))
    Core.eval(consumer, :(import StanBlocks: @deffun, @lpxf))
    Core.eval(consumer, scale_family(location))
    Core.eval(consumer, quote
        shared_scale_prior(a) = LogNormal(0, a)
        BayesianRegressionModels.brm_distribution_type(::typeof(shared_scale_prior)) = LogNormal
        BayesianRegressionModels._sb_stan_dist_name(::typeof(shared_scale_prior)) = :shared_scale
        stanc_check_scale_prior(a) = LogNormal(0, a)
        BayesianRegressionModels.brm_distribution_type(::typeof(stanc_check_scale_prior)) = LogNormal
        BayesianRegressionModels._sb_stan_dist_name(::typeof(stanc_check_scale_prior)) = :stanc_check
        unknown_scale_prior(a) = LogNormal(0, a)
        BayesianRegressionModels.brm_distribution_type(::typeof(unknown_scale_prior)) = LogNormal
        BayesianRegressionModels._sb_stan_dist_name(::typeof(unknown_scale_prior)) = :unknown_scale
        smooth = @brm begin
            y .~ Normal.(mu, tau)
            tau ~ truncated(shared_scale_prior(1.01); lower=0.1)
            mu ~ gp(x) + hsgp(u; k=4) + me(w, 0.5)
            length_scale(mu, gp(x)) ~ shared_scale_prior(1.02)
            sd(mu, gp(x)) ~ shared_scale_prior(1.03)
            length_scale(mu, hsgp(u)) ~ shared_scale_prior(1.04)
            sd(mu, hsgp(u)) ~ shared_scale_prior(1.05)
            latent(mu, me(w, 0.5)) ~ shared_scale_prior(1.06)
        end
        hyper = @brm begin
            y .~ Normal.(mu, 1)
            mu ~ hsgp(u; k=4, by=g)
            log(length_scale(mu, hsgp(u))) ~ 1 + z + (1 | g)
            length_scale(mu, hsgp(u)) ~ shared_scale_prior(1.01)
            effect(length_scale(mu, hsgp(u)), z) ~ shared_scale_prior(1.02)
            sd(length_scale(mu, hsgp(u)), g) ~ shared_scale_prior(1.03)
            sd(mu, hsgp(u)) ~ shared_scale_prior(1.04)
        end
        # Coefficients and the standard deviations of smooths and groups take a
        # generated family, traced in the module of the family it calls.
        vectors = @brm begin
            y .~ Normal.(mu, 1)
            mu ~ 1 + x + w + s(u) + s(t) + (1 | g) + (1 | shared | patch) + (1 | area)
            effect(mu, x) ~ shared_scale_prior(1.01)
            effect(mu, w) ~ truncated(shared_scale_prior(1.02); lower=0.1)
            sd(mu, s(u)) ~ shared_scale_prior(1.03)
            sd(mu, s(t)) ~ truncated(shared_scale_prior(1.04); lower=0.1)
            sd(mu, g) ~ shared_scale_prior(1.05)
            sd(:, shared) ~ truncated(shared_scale_prior(1.06); lower=0.1)
            sd(mu, area) ~ truncated(Normal(0, 1.07); lower=0.1)
            unread ~ truncated(shared_scale_prior(1.08); lower=0.1)
        end
        # The population's smooth and the group's take one prior.
        grouped = @brm begin
            y .~ Normal.(mu, 1)
            mu ~ 1 + s(u) + (1 + s(u) | g)
            sd(mu, s(u)) ~ shared_scale_prior(1.01)
        end
        horseshoe = @brm begin
            y .~ Normal.(mu, 1)
            mu ~ 1 + x + w
            effect(mu, x) ~ Horseshoe()
            effect(mu, w) ~ shared_scale_prior(1.01)
        end
        # A parameter named as the family, and a family named as a Julia
        # function, passed by a `truncated` prior and called by a plain one.
        names = @brm begin
            shared_scale ~ Exponential(1)
            y .~ Normal.(mu, 1)
            mu ~ 1 + rw(t) + dar(t) + (1 | g)
            sd(mu, rw(t)) ~ truncated(shared_scale_prior(shared_scale); lower=0.1)
            sd(mu, dar(t)) ~ truncated(stanc_check_scale_prior(1.01); lower=0.1)
            sd(mu, g) ~ stanc_check_scale_prior(1.02)
        end
        walks = @brm begin
            y .~ Normal.(mu, 1)
            mu ~ 1 + rw(t) + dar(t) + cdar(week; by=patch) +
                car(area; edges=(from, to), type=:bym2) +
                gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
            sd(mu, rw(t)) ~ truncated(shared_scale_prior(1.01); lower=0.1)
            sd(mu, dar(t)) ~ shared_scale_prior(1.02)
            ar(mu, dar(t)) ~ shared_scale_prior(1.03)
            sd(mu, cdar(week)) ~ shared_scale_prior(1.04)
            ar(mu, cdar(week)) ~ shared_scale_prior(1.05)
            sd(mu, car(area)) ~ shared_scale_prior(1.06)
            mixing(mu, car(area)) ~ shared_scale_prior(1.07)
            sd(mu, gmrf((east, north), time)) ~ shared_scale_prior(1.08)
            length_scale(mu, gmrf((east, north), time), space) ~ shared_scale_prior(1.09)
            length_scale(mu, gmrf((east, north), time), time) ~ shared_scale_prior(1.11)
        end
        walk = @brm begin
            y .~ Normal.(mu, 1)
            mu ~ 0 + x + rw(t)
            effect(mu, x) ~ truncated(shared_scale_prior(0.5), 1.0, 3.0)
            sd(mu, rw(t)) ~ shared_scale_prior(0.5)
        end
        unknown = @brm begin
            y .~ Normal.(mu, 1)
            mu ~ rw(t)
            sd(mu, rw(t)) ~ unknown_scale_prior(0.5)
        end
        build(builder, data) = SBBRMI(builder(data); mod=@__MODULE__)
    end)
    consumer
end
const LOW_SCALE = scale_consumer(:BRMLowScale, 0.25)
const HIGH_SCALE = scale_consumer(:BRMHighScale, 0.75)

@testset "a custom scale family comes from the model's module" begin
    n = 12
    data = (; x=collect(range(-1.0, 1.0; length=n)), u=cos.(1:n), w=1 .+ sin.(1:n), t=1:n,
        z=repeat([-1.0, 0.0, 1.0]; inner=4), g=repeat(1:3; inner=4),
        week=repeat(1:4; inner=3), patch=repeat(["a", "b", "c"]; outer=4),
        area=repeat(1:4; inner=3), from=[1, 2, 3], to=[2, 3, 4],
        east=repeat([0.2, 0.7, 0.4]; outer=4), north=repeat([0.3, 0.6, 0.8]; outer=4),
        time=repeat([0.0, 1.0]; inner=6),
        xy=[0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0], triangles=[1 2 3; 1 3 4])
    fitted_data = merge(data, (; y=sin.(1:n)))
    consumers = (LOW_SCALE => 0.25, HIGH_SCALE => 0.75)
    # A family of the same name in `Main` changes nothing for these modules.
    Core.eval(Main, :(import StanBlocks: @deffun, @lpxf))
    Core.eval(Main, scale_family(99.0))
    # The arguments in the statements that call the family, and the locations its
    # functions pass to `lognormal`. No prior here keeps a `lognormal` default.
    arguments(code) = Set(parse(Float64, m.match) for statement in eachsplit(code, ';')
        if occursin(r"shared_scale|stanc_check|brm_vector_prior", statement)
        for m in eachmatch(r"\b1\.\d\d\b", statement))
    locations(code) = Set(parse(Float64, m[1]) for m in
        eachmatch(r"lognormal_(?:lpdf|rng|lcdf|lccdf)\((?:y \| )?(\d+\.\d+)", code))
    fitted_code(consumer, name) =
        StanBlocks.stan_code(consumer.build(getfield(consumer, name), fitted_data))
    prior_code(consumer, name) =
        StanBlocks.stan_code(consumer.build(getfield(consumer, name), data))
    models = (smooth=1.01:0.01:1.06, hyper=1.01:0.01:1.04, walks=[1.01:0.01:1.09; 1.11],
        vectors=1.01:0.01:1.08, horseshoe=[1.01], names=[1.01, 1.02],
        grouped=[1.01])
    @testset "$name of $(nameof(consumer)), $code_of" for (consumer, location) in consumers,
            (name, expected) in pairs(models), code_of in (fitted_code, prior_code)
        code = code_of(consumer, name)
        @test arguments(code) == Set(round.(expected; digits=2))
        @test locations(code) == Set(location)
        @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
    end
    # A replay keeps the family, and so does the printed model. It prints a
    # named submodel with the changed statements (`smooth`, `walks`), or the
    # whole submodel BRM assembled (`hyper`, `horseshoe`).
    for name in (:smooth, :walks, :hyper, :horseshoe)
        fitted_sb = LOW_SCALE.build(getfield(LOW_SCALE, name), fitted_data)
        code = StanBlocks.stan_code(fitted_sb)
        @test StanBlocks.stan_code(reprocess(fitted_sb, fitted_data)) == code
        @test StanBlocks.stan_code(displayed_model(fitted_sb, LOW_SCALE)) == code
    end
    @test_throws "term-prior family `unknown_scale` is not defined in StanBlocks, the model module `$(LOW_SCALE)`" LOW_SCALE.build(
        LOW_SCALE.unknown, fitted_data)

    # `Main` serves a module that has no such family.
    reader = Module(:BRMScaleReader)
    @test locations(StanBlocks.stan_code(
        SBBRMI(LOW_SCALE.walk(fitted_data); mod=reader))) == Set(99.0)

    # The family a `truncated` prior passes is no value the prior reads, so a
    # parameter nothing reads stays one: it is no omitted observation.
    @test only(d.role for d in generative_plan(LOW_SCALE.build(
        LOW_SCALE.vectors, fitted_data)).declarations if d.target === :unread) === :prior
    @test BRM._sb_plan_value_refs(Expr(:call, StanBlocks.lower_conditioning,
        Expr(:parameters, Expr(:kw, :lower, 0.1)), :shared_scale, 0.1, :tau)) == Set([:tau])

    # One compiled program per module: the density of the first, the prior draws
    # of the second.
    fitted = instantiate_term_semantics(LOW_SCALE.build(LOW_SCALE.walk, fitted_data))
    names = BS.param_names(fitted.model; include_tp=true, include_gq=true)
    raw = collect(range(-0.4, 0.5; length=LogDensityProblems.dimension(fitted)))
    values = BS.param_constrain(fitted.model, raw; include_tp=true, include_gq=true,
        rng=BS.StanRNG(fitted.model, 1))
    sigma = values[only(findall(endswith("_sigma"), names))]
    steps = values[findall(contains(r"_z\.\d+$"), names)]
    @test length(steps) == n - 1
    slope = values[only(findall(startswith("pop_mu_beta"), names))]
    mean_y = slope .* data.x .+ [0.0; cumsum(sigma .* steps)]
    @test BS.log_density(fitted.model, raw; propto=false, jacobian=false) ≈
        logpdf(LogNormal(0.25, 0.5), sigma) + sum(logpdf.(Normal(), steps)) +
        logpdf(truncated(LogNormal(0.25, 0.5), 1.0, 3.0), slope) +
        sum(logpdf.(Normal.(mean_y, 1.0), fitted_data.y)) atol=1e-10

    prior = instantiate_term_semantics(HIGH_SCALE.build(HIGH_SCALE.walk, data))
    prior_names = BS.param_names(prior.model; include_tp=true, include_gq=true)
    draws = reduce(hcat, BS.param_constrain(prior.model,
            zeros(LogDensityProblems.dimension(prior)); include_tp=true, include_gq=true,
            rng=BS.StanRNG(prior.model, 30_000 + i)) for i in 1:1024)
    log_sigma = log.(draws[only(findall(endswith("_sigma"), prior_names)), :])
    @test mean(log_sigma) ≈ 0.75 atol=0.06
    @test std(log_sigma) ≈ 0.5 atol=0.05
    slopes = draws[only(findall(startswith("pop_mu_beta"), prior_names)), :]
    @test all(1.0 .<= slopes .<= 3.0)
    # Draws of a law take a uniform position in it.
    positions = cdf.(truncated(LogNormal(0.75, 0.5), 1.0, 3.0), slopes)
    @test mean(positions) ≈ 1 / 2 atol=0.04
    @test std(positions) ≈ sqrt(1 / 12) atol=0.02
end

# The printed statement alone, read back in modules that name the family differently.
# A standard deviation's prior is declared at `lower=0`. The fitted density keeps
# the law's own normalization, so a law with mass below zero loses a share of it
# that depends on the law's parameters. A program without a response must have
# that same prior: it samples those parameters instead of drawing them first.
module CutScale
using BayesianRegressionModels, Distributions
import StanBlocks: @deffun, @lpxf
@deffun begin
    @lpxf cut_scale_lpdf(y::real, a::real)::real = normal_lpdf(y, a, 1)
    cut_scale_lcdf(y::real, a::real)::real = normal_lcdf(y, a, 1)
    cut_scale_lccdf(y::real, a::real)::real = normal_lccdf(y, a, 1)
    cut_scale_rng(a::real)::real = normal_rng(a, 1)
end
cut_scale_prior(a) = Normal(a, 1)
BayesianRegressionModels.brm_distribution_type(::typeof(cut_scale_prior)) = Normal
BayesianRegressionModels._sb_stan_dist_name(::typeof(cut_scale_prior)) = :cut_scale
group(prior) = @eval @brm begin
    m ~ Normal(0, 1)
    y .~ Normal.(mu, 1)
    mu ~ 0 + (1 | g)
    sd(mu, g) ~ $prior
end
build(builder, data) = SBBRMI(Base.invokelatest(builder, data); mod=@__MODULE__)
end

@testset "a scale prior cut at zero is the same prior with and without a response" begin
    data = (; g=repeat(1:3; inner=4), m0=0.3)
    fitted_data = merge(data, (; y=sin.(1:12)))
    sampled(sb) = Set(k for (k, v) in pairs(BRM._traced_output_kinds(sb)) if v === :parameter)
    restricted(sb) = BRM._sb_holds_restricted(sb.model.model)
    kept = (:(truncated(Normal(m, 1); upper=2)), :(truncated(Normal(m, 1); lower=-1)),
        :(cut_scale_prior(m)))
    # No mass below zero, or none that a parameter moves.
    drawn = (:(truncated(Normal(m, 1); lower=0.5)), :(truncated(LogNormal(m, 1); upper=2)),
        :(truncated(Normal(0.3, 1); upper=2)), :(truncated(Normal(m0, 1); upper=2)),
        :(cut_scale_prior(0.3)), :(cut_scale_prior(m0)))
    @testset "$prior" for (priors, expected) in ((kept, 2), (drawn, 0)), prior in priors
        builder = CutScale.group(prior)
        sb = CutScale.build(builder, data)
        @test length(sampled(sb)) == expected
        @test StanBlocks.stanc_check(StanBlocks.stan_code(sb); warn_pedantic=false).ok
        @test :m in sampled(CutScale.build(builder, fitted_data)) || !occursin(r"\bm\b", string(prior))
    end
    @test !restricted(CutScale.build(CutScale.group(drawn[1]), data))
    @test !restricted(CutScale.build(CutScale.group(drawn[2]), data))

    # Two standard deviations of a group with different lower bounds. `m` moves the
    # mass that only the first bound cuts off (StanBlocks 0.2.167).
    @testset "different lower bounds, $law" for (law, expected) in (
            (:(truncated(Normal(m, 1); upper=2)), 2), (:(truncated(Normal(m0, 1); upper=2)), 0))
        builder = @eval CutScale @brm begin
            m ~ Normal(0, 1)
            y .~ Normal.(mu, 1)
            mu ~ 0 + (1 + x | g)
            sd(mu, g, Intercept) ~ $law
            sd(mu, g, x) ~ truncated(Normal(0, 1); lower=0.2)
        end
        two = merge(data, (; x=cos.(1:12)))
        for d in (two, merge(two, (; y=fitted_data.y)))
            sb = CutScale.build(builder, d)
            @test StanBlocks.stanc_check(StanBlocks.stan_code(sb); warn_pedantic=false).ok
            haskey(d, :y) || @test length(sampled(sb)) == expected
        end
    end

    # The compiled program without a response: the prior a fit uses.
    prior = instantiate_term_semantics(CutScale.build(CutScale.group(kept[1]), data))
    @test LogDensityProblems.dimension(prior) == 2
    @test first(BS.param_unc_names(prior.model)) == "m"
    for raw in ([-1.0, -0.7], [-1.0, 0.2], [0.4, -0.7], [0.4, 0.2])
        m, tau = BS.param_constrain(prior.model, raw)
        @test 0 < tau < 2
        @test BS.log_density(prior.model, raw; propto=false, jacobian=false) ≈
            logpdf(Normal(), m) + logpdf(truncated(Normal(m, 1); upper=2), tau) atol=1e-10
    end
end

# A term with one standard deviation declares it as a number, not as a vector.
@testset "the one standard deviation of a term, cut at zero, $term" for term in (:(gp(x)), :(hsgp(x)))
    data = (; x=[0.1, 0.4, 0.7, 1.0], u=2.0)
    fitted_data = merge(data, (; y=[0.1, 0.2, 0.3, 0.4]))
    built(prior, d) = CutScale.build(@eval(CutScale, @brm begin
        m ~ Normal(0, 1)
        mu ~ 1 + $term
        sd(mu, $term) ~ $prior
        y .~ Normal.(mu, 1)
    end), d)
    sampled(sb) = Set(k for (k, v) in pairs(BRM._traced_output_kinds(sb)) if v === :parameter)
    entry(names) = only(findall(endswith("_sigma"), names))
    # A bound that is data is cut at zero as well.
    for (prior, law) in ((:(truncated(Normal(m, 1); upper=2)), m -> truncated(Normal(m, 1); upper=2)),
            (:(truncated(Normal(m, 1); upper=u)), m -> truncated(Normal(m, 1); upper=2)),
            (:(truncated(Normal(m, 1); lower=-1, upper=2)), m -> truncated(Normal(m, 1), -1, 2)))
        fitted_sb = built(prior, fitted_data)
        @test StanBlocks.stan_code(displayed_model(fitted_sb, CutScale)) == StanBlocks.stan_code(fitted_sb)
        fitted = instantiate_term_semantics(fitted_sb)
        names = BS.param_unc_names(fitted.model)
        # Two values of `m`, which no other term of the density reads.
        points = map((-0.3, 0.9)) do m
            raw = fill(0.2, length(names)); raw[only(findall(==("m"), names))] = m
            raw
        end
        sigma = BS.param_constrain(fitted.model, points[1])[entry(BS.param_names(fitted.model))]
        @test 0 < sigma < 2
        prior_density(m) = logpdf(Normal(), m) + logpdf(law(m), sigma)
        @test -(reverse(BS.log_density.(Ref(fitted.model), points; propto=false, jacobian=false))...) ≈
            prior_density(0.9) - prior_density(-0.3) atol=1e-9
        drawn = built(prior, data)
        @test :m in sampled(drawn)
        @test StanBlocks.stan_code(reprocess(drawn, data)) == StanBlocks.stan_code(drawn)
        # Any printed model without a response leaves out the copy `y_gen` of `y`.
        without_copy(code) = replace(code, r"\n[^\n]* y_gen = y;" => "")
        @test StanBlocks.stan_code(displayed_model(drawn, CutScale)) == without_copy(StanBlocks.stan_code(drawn))
    end
    # Constants and data: drawn directly, and never below zero.
    for prior in (:(truncated(Normal(-0.5, 1); upper=2)), :(truncated(Normal(0, 1); upper=u)),
            :(truncated(Normal(-0.5, 1); lower=-1, upper=2)))
        sb = built(prior, data)
        @test isempty(filter(endswith("_sigma") ∘ string, sampled(sb)))
        stan = instantiate_term_semantics(sb)
        at = entry(BS.param_names(stan.model; include_tp=true, include_gq=true))
        raw = zeros(LogDensityProblems.dimension(stan))
        draws = [BS.param_constrain(stan.model, raw; include_tp=true, include_gq=true,
            rng=BS.StanRNG(stan.model, 40_000 + i))[at] for i in 1:1024]
        @test all(0 .<= draws .<= 2)
        law = truncated(Normal(prior.args[end].args[2], 1), 0, 2)
        @test mean(cdf.(law, draws)) ≈ 1 / 2 atol=0.04
    end
end

# With `iso=false` the term has one length scale per axis, declared as a vector.
@testset "a length scale per axis, cut at zero, $term" for term in (:(gp(x, z; iso=false)), :(hsgp(x, z; k=(3, 3), iso=false)))
    data = (; x=[0.1, 0.4, 0.7, 1.0], z=[0.9, 0.2, 0.5, 0.3], u=2.0)
    fitted_data = merge(data, (; y=[0.1, 0.2, 0.3, 0.4]))
    built(prior, d) = CutScale.build(@eval(CutScale, @brm begin
        m ~ Normal(0, 1)
        mu ~ 1 + $term
        length_scale(mu, $(Expr(:call, filter(arg -> !Meta.isexpr(arg, :parameters), term.args)...))) ~ $prior
        y .~ Normal.(mu, 1)
    end), d)
    scales(names) = findall(name -> occursin(r"_rho\.\d+$", name), names)
    for prior in (:(truncated(Normal(m, 1); upper=2)), :(truncated(Normal(m, 1); upper=u)))
        fitted = instantiate_term_semantics(built(prior, fitted_data))
        names = BS.param_unc_names(fitted.model)
        points = map((-0.3, 0.9)) do m
            raw = fill(0.2, length(names)); raw[only(findall(==("m"), names))] = m
            raw
        end
        rho = BS.param_constrain(fitted.model, points[1])[scales(BS.param_names(fitted.model))]
        @test length(rho) == 2 && all(0 .< rho .< 2)
        prior_density(m) = logpdf(Normal(), m) + sum(logpdf.(truncated(Normal(m, 1); upper=2), rho))
        @test -(reverse(BS.log_density.(Ref(fitted.model), points; propto=false, jacobian=false))...) ≈
            prior_density(0.9) - prior_density(-0.3) atol=1e-9
        drawn = built(prior, data)
        @test StanBlocks.stan_code(reprocess(drawn, data)) == StanBlocks.stan_code(drawn)
    end
    for prior in (:(truncated(Normal(-0.5, 1); upper=2)), :(truncated(Normal(0, 1); upper=u)))
        stan = instantiate_term_semantics(built(prior, data))
        at = scales(BS.param_names(stan.model; include_tp=true, include_gq=true))
        raw = zeros(LogDensityProblems.dimension(stan))
        draws = reduce(hcat, [BS.param_constrain(stan.model, raw; include_tp=true, include_gq=true,
            rng=BS.StanRNG(stan.model, 50_000 + i))[at] for i in 1:512])
        @test size(draws, 1) == 2 && all(0 .<= draws .<= 2)
        law = truncated(Normal(prior.args[end].args[2], 1), 0, 2)
        @test all(abs.(vec(mean(cdf.(law, draws); dims=2)) .- 1 / 2) .< 0.05)
    end
    # The floor of an `hsgp` length scale is never below zero, and these priors have no
    # values there: the law is cut once and keeps its Stan code.
    if first(term.args) === :hsgp
        code = StanBlocks.stan_code(built(:(truncated(LogNormal(0, 4); lower=length_scale_floor)), fitted_data))
        @test !occursin("brm_restricted_truncation", code)
    end
end

@testset "a printed simplex family reads back as the same function" begin
    extension = Base.get_extension(BRM, :BayesianRegressionModelsStanBlocksExt)
    owner = Module(:BRMPriorOwner)
    Core.eval(owner, :(custom(_...) = nothing))
    consumer(statements...) = begin
        m = Module(:BRMPriorConsumer)
        Core.eval(m, :(custom(_...) = nothing))
        foreach(statement -> Core.eval(m, statement), statements)
        m
    end
    printed(family, m) = string(Expr(:quote, extension._sb_display_override(
        Expr(:call, :~, :simplex_incr, Expr(:call, family, 1, 2, 4)), m)))
    read_family(family, m) = first(Core.eval(m, Meta.parse(printed(family, m))).args[3].args)
    named_owner = :(const PriorOwner = $owner)
    imported = consumer(named_owner, :(import .PriorOwner: custom as caller_alias))
    @test occursin("(\$caller_alias)(1, 2, 4)", printed(owner.custom, imported))
    @test read_family(owner.custom, imported) === owner.custom
    @test read_family(imported.custom, imported) === imported.custom
    # `names` leaves this alias out, and the owner's name reaches the family.
    used = consumer(named_owner, :(using .PriorOwner: custom as caller_alias))
    @test occursin("(\$(PriorOwner.custom))(1, 2, 4)", printed(owner.custom, used))
    @test read_family(owner.custom, used) === owner.custom
    # `Base.tail` stands for a family only `Main` reaches: these modules do not
    # see `Base`. The second one's own `Main` has another function at that path.
    for (root, statements) in (("Main", ()), ("Core.Main",
            (:(baremodule Main; baremodule Base; function tail end; end; end),)))
        m = Module(:BRMPriorReader, false)
        foreach(statement -> Core.eval(m, statement), statements)
        @test occursin("(\$($root.Base.tail))(1, 2, 4)", printed(Base.tail, m))
        @test read_family(Base.tail, m) === Base.tail
    end
    # Nothing here names the other module's family, so it is not printed as the
    # consumer's own `custom`.
    @test !occursin("\$", printed(owner.custom, consumer()))
end

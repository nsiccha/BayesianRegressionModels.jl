using Test
using BayesianRegressionModels
using Distributions
using LogDensityProblems
using Statistics
using StanBlocks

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

# The printed statement alone, read back in modules that name the family differently.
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

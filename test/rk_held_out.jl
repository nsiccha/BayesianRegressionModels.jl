include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random: Xoshiro

# A held-out response is the given-a-fit program: the full fit's model with the
# response conditioned on and no value bound. A fit of the full model supplies
# its draws; it reads values and priors from them and redraws the response.
# It has no density to sample: a fit that does not condition on a response
# omits its column (user decision `0daz9rw`).
@stestset "a held-out response keeps the full fit's coordinates and has no density" begin
    data = (; y=[0.2, -0.4, 0.7], z=[0.1, 0.3, -0.2], x=[-0.2, 0.4, 0.8])
    before = deepcopy(data)
    for separate in (false, true), hold in (:y, :z)
        brmi = if separate
            @brm data begin
                a ~ Normal(0, 1)
                b ~ Normal(0, 2)
                mu_y = a .+ x
                mu_z = b .- x
                y .~ Normal.(mu_y, 1)
                z .~ Normal.(mu_z, 1)
            end
        else
            @brm data begin
                a ~ Normal(0, 1)
                mu = a .+ x
                y .~ Normal.(mu, 1)
                z .~ Normal.(mu, 1)
            end
        end
        full = RKBRMI(brmi)
        backend = check_rk_source_roundtrip(RKBRMI(brmi; held_out=hold))
        names = coordinate_names(backend.model.layout)
        expected_names = separate ? [:a, :b] : [:a]
        # Also a parameter only the held-out response reads stays a coordinate.
        @test names == expected_names == coordinate_names(full.model.layout)
        active = hold === :y ? :z : :y
        ext = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
        # The program is the full fit's, with both observation statements.
        @test BRM._rk_program_statements(BRM._rk_emit_ast(backend.plan)) ==
            BRM._rk_program_statements(BRM._rk_emit_ast(full.plan))
        @test BRM._rk_observed_names(backend.plan) == (active,)
        @test issetequal(BRM._rk_conditioned_names(backend.plan), (:y, :z))
        @test occursin("held_out    = [$hold]", BRM.show_rk_plan(backend.plan))
        # No value of the held-out response is bound.
        bound = BRM._rk_source_data_columns(backend, BRM._rk_emit_ast(backend.plan))
        @test !haskey(bound, hold)
        @test bound[active] == getproperty(data, active)
        @test_throws "holds out $hold" rk_logdensity_problem(backend;
            ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=(), held_out=hold)
        stan = StanBlocks.stan_instantiate(sb; path=joinpath(tempdir(), "brm-rk-consumer", "held-out-$separate-$hold.stan"))
        @test BridgeStan.param_unc_names(stan.model) == string.(expected_names)
        # A fit of the full model supplies the draws.
        U = separate ? [0.0 0.23 -0.17; 0.0 -0.31 0.29] : [0.0 0.23 -0.17]
        read = separate ? (:mu_y, :mu_z) : (:mu,)
        @test rk_draw_values(backend, U, read) == rk_draw_values(full, U, read)
        prior(model, plan) = prepare_query(model, plan, :prior)
        held_prior = prior(backend.model, ext._rk_translated_plan(backend.plan))
        full_prior = prior(full.model, ext._rk_translated_plan(full.plan))
        predict = prepare_predictive(backend.model, rk_bound_plan(backend))
        location = hold === :y ? (separate ? :mu_y : :mu) : (separate ? :mu_z : :mu)
        for (k, u) in enumerate(eachcol(U))
            u = collect(u)
            @test Base.invokelatest(held_prior, u) == Base.invokelatest(full_prior, u)
            # The held-out response is redrawn under its law at the fit's draw.
            @test mean.(getproperty(predictive_laws(predict, u), hold)) ≈
                getproperty(rk_draw_values(backend, U, (location,)), location)[k]
            @test size(getproperty(predict(u, Xoshiro(k)), hold)) == size(data.x)
        end
        artifact = BRM.emit_rk_artifact(brmi; case_id="held-out-$separate-$hold", held_out=hold)
        translated = BRM.rk_translate_artifact(artifact)
        rebuilt = build_kernel(translated)
        @test coordinate_names(rebuilt.layout) == names
        for u in eachcol(U)
            @test isequal(Base.invokelatest(prior(rebuilt, translated), collect(u)),
                Base.invokelatest(held_prior, collect(u)))
        end
        for selection in (:all, (:y, :z), :typo, "y", (1,))
            @test_throws ErrorException RKBRMI(brmi; held_out=selection)
            @test_throws ErrorException SBBRMI(brmi; mod=@__MODULE__, total_groups=(), held_out=selection)
        end
        @test isequal(data, before)
    end
end

# A first fit has no fitted state to read a held-out response's facts from. An
# ordinal response's level count comes from the outcomes it withholds, so the
# program and the coordinates are those of the fit that observes it.
@stestset "a held-out ordinal response keeps the full fit's levels" begin
    data = (; x=[-1.0, -0.2, 0.3, 0.9, 1.4, 2.0], c=[1, 2, 2, 3, 1, 3],
        w=[0.1, 0.0, 0.4, 0.2, -0.1, 0.5])
    brmi = @brm data begin
        eta ~ 0 + x
        c .~ OrderedLogistic.(eta)
        mu ~ 1 + x
        sigma ~ Exponential(1)
        w .~ Normal.(mu, sigma)
    end
    full = RKBRMI(brmi)
    held = RKBRMI(brmi; held_out=:c)
    names = coordinate_names(full.model.layout)
    @test count(name -> occursin("cutpoints", string(name)), names) == 2
    @test coordinate_names(held.model.layout) == names
    @test brm_fitted_state(held).program == brm_fitted_state(full).program
end

@stestset "held-out selection requires measured outcomes" begin
    shared = @brm begin
        mu ~ 1 + x
        ya .~ Normal.(mu, 0.5)
        yb .~ Normal.(mu, 0.5)
    end
    rows = (; x=[-0.7, 0.3, 0.5], ya=ones(3))
    partial = shared(rows)
    @test :yb in authored_roles(rk_bound_plan(RKBRMI(partial))).generated
    @test_throws "unbound (response omitted)" RKBRMI(partial; held_out=:yb)
    @test_throws "covers every observation" RKBRMI(partial; held_out=:ya)
    full = shared((; rows..., yb=zeros(3)))
    held = RKBRMI(full; held_out=:yb)
    @test :yb in authored_roles(rk_bound_plan(held)).observed
    @test brm_descriptor(held).held_out == (:yb,)
    @test coordinate_names(held.model.layout) == coordinate_names(RKBRMI(full).model.layout)
end

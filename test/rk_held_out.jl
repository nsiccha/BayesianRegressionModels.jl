include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random: Xoshiro
using Serialization

const joint = @brm begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 2)
    mu_y = a .+ x
    mu_z = b .- x
    y .~ Normal.(mu_y, 1)
    z .~ Normal.(mu_z, 1)
end
const data = (; y=[0.2, -0.4, 0.7], z=[0.1, 0.3, -0.2], x=[-0.2, 0.4, 0.8])

# The RK migration must name both alternatives, even for an explicitly empty
# selection. A cross-validation mark is for prediction given a fit (10u52zc).
@stestset "RK rejects held_out and explains fitting and prediction" begin
    brmi = joint(data)
    fit = RKBRMI(brmi)
    state = brm_fitted_state(fit)
    routes = r"held_out.*fit without a response, omit.*redraw.*reprocess\(rk, design\).*omitted"
    for held_out in (:y, (), nothing)
        @test_throws routes RKBRMI(brmi; held_out)
        @test_throws routes RKBRMI(brmi, state; held_out)
        @test_throws routes BRM.emit_rk_artifact(brmi; case_id="joint", held_out)
        @test_throws routes reprocess(fit, data; held_out)
        @test_throws routes rk_design_binder(fit; held_out)
    end
    @test_throws "typo" RKBRMI(brmi; typo=:y)
    @test SBBRMI(brmi; mod=@__MODULE__, held_out=:y).held_out == Set([:y])
end

@stestset "omitting a response at fit time and on replay" begin
    before = deepcopy(data)
    full = RKBRMI(joint(data))
    U = [0.0 0.23 -0.17; 0.0 -0.31 0.29]
    u0 = U[:, 1]
    scores = BRM._rk_pointwise_values(BRM._rk_pointwise_query(full), u0)
    @test scores.y ≈ logpdf.(Normal.(data.x, 1), data.y)
    @test scores.z ≈ logpdf.(Normal.(-data.x, 1), data.z)
    @test BRM._rk_likelihood_reader(full)(u0) ≈ sum(scores.y) + sum(scores.z)
    for (response, retained, location) in ((:y, :b, :mu_y), (:z, :a, :mu_z))
        design = Base.structdiff(data, NamedTuple{(response,)})
        # At fit time only the coefficient the other response reads is fitted.
        partial = RKBRMI(joint(design))
        @test coordinate_names(partial.model.layout) == [retained]
        @test response in ReactiveKernelsPPL.authored_roles(rk_bound_plan(partial)).generated
        # A replay takes the full fit's draws, including the coefficient only
        # the missing response reads. Its prior and predictive law are unchanged.
        replay = reprocess(full, design)
        @test replay.model === full.model
        @test BRM._rk_bound_coordinate_names(replay) == [:a, :b]
        columns = BRM._rk_source_data_columns(replay, BRM._rk_emit_ast(replay.plan))
        @test !haskey(columns, response)
        other = response === :y ? :z : :y
        @test columns[other] == getproperty(data, other)
        @test rk_draw_values(replay, U, (:mu_y, :mu_z)) == rk_draw_values(full, U, (:mu_y, :mu_z))
        # A query that scores the omitted column must fail, including through
        # BRM's likelihood readers (RKPPL §14, Predicting without the response).
        @test_throws ReactiveKernelsPPL.ContractValidationError LogDensityProblems.logdensity(
            rk_logdensity_problem(replay; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse)), u0)
        @test_throws ReactiveKernelsPPL.ContractValidationError BRM._rk_likelihood_reader(replay)(u0)
        @test_throws ReactiveKernelsPPL.ContractValidationError BRM._rk_pointwise_values(
            BRM._rk_pointwise_query(replay), u0)
        replay_prior = prepare_query(replay.model, rk_bound_plan(replay), :prior)
        full_prior = prepare_query(full.model, rk_bound_plan(full), :prior)
        predict = prepare_predictive(replay.model, rk_bound_plan(replay))
        expected = getproperty(rk_draw_values(full, U, (location,)), location)
        for (k, u) in enumerate(eachcol(U))
            u = collect(u)
            @test Base.invokelatest(replay_prior, u) == Base.invokelatest(full_prior, u)
            @test mean.(getproperty(predictive_laws(predict, u), response)) ≈ expected[k]
            @test size(getproperty(predict(u, Xoshiro(k)), response)) == size(data.x)
        end
    end
    @test isequal(data, before)
end

# Reconstruct the fields written by a previously marked fit. Such records
# carried the full program and its coordinates, and could save scalar outcomes.
function marked_state(state; scalars=state.scalars)
    BRMFittedState((name === :held_out ? (:y,) :
        name === :scalars ? scalars : getfield(state, name)
        for name in fieldnames(BRMFittedState))...)
end

# Keep the format-2 record readable without scoring a saved mark (190qce1).
@stestset "format-2 replay of a previously marked fit" begin
    fit = RKBRMI(joint(data))
    state = brm_fitted_state(fit)
    @test state.held_out == ()
    io = IOBuffer()
    serialize(io, marked_state(state))
    stored = deserialize(seekstart(io))
    design = (; data.x, data.z)
    replay = RKBRMI(joint(design), stored)
    U = [0.0 0.23; 0.0 -0.31]
    @test rk_draw_values(replay, U, (:mu_y,)) == rk_draw_values(fit, U, (:mu_y,))
    @test_throws r"saved fit marked `y`.*Omit" RKBRMI(joint(data), stored)
    @test_throws r"saved fit marked `y`.*Omit" reprocess(replay, data)
    @test_throws r"saved fit marked `y`.*Omit" reprocess(replay, data; freeze_constants=false)
    binder = rk_design_binder(replay)
    @test keys(binder(design)) == keys(rk_bound_data(replay))
    @test_throws r"saved fit marked `y`.*Omit" binder(data)
    exported = brm_fitted_state(replay)
    @test exported.held_out == (:y,)
    @test_throws r"saved fit marked `y`.*Omit" RKBRMI(joint(data), exported)
    @test stored.held_out == (:y,)
end

@stestset "an omitted scalar response is never a replay default" begin
    scalar = @brm begin
        a ~ Normal(0, prior_sd)
        y ~ Normal(a, 1)
        z ~ Normal(a, 2)
    end
    rows = (; y=0.25, z=-0.3, prior_sd=1.5)
    fit = RKBRMI(scalar(rows))
    state = brm_fitted_state(fit)
    @test state.scalars == Dict(:prior_sd => rows.prior_sd)
    legacy = marked_state(state; scalars=Dict{Symbol,Any}(pairs(rows)))
    design = (; rows.z, rows.prior_sd)
    @test isfinite(BRM._rk_likelihood_reader(fit)([0.0]))
    for replay in (reprocess(fit, design), RKBRMI(scalar(design), state),
            RKBRMI(scalar(design), legacy))
        @test !haskey(BRM._rk_source_data_columns(replay, BRM._rk_retained_program(replay)), :y)
        @test_throws ReactiveKernelsPPL.ContractValidationError BRM._rk_likelihood_reader(replay)([0.0])
        @test !haskey(brm_fitted_state(replay).scalars, :y)
    end
    @test legacy.scalars[:y] == rows.y
end

@stestset "a replay without ordinal outcomes keeps the fitted level count" begin
    ordinal = @brm begin
        eta ~ 0 + x
        c .~ OrderedLogistic.(eta)
        mu ~ 1 + x
        sigma ~ Exponential(1)
        w .~ Normal.(mu, sigma)
    end
    rows = (; x=[-1.0, -0.2, 0.3, 0.9, 1.4, 2.0], c=[1, 2, 2, 3, 1, 3],
        w=[0.1, 0.0, 0.4, 0.2, -0.1, 0.5])
    fit = RKBRMI(ordinal(rows))
    replay = reprocess(fit, (; rows.x, rows.w))
    names = coordinate_names(fit.model.layout)
    @test count(name -> occursin("cutpoints", string(name)), names) == 2
    @test BRM._rk_bound_coordinate_names(replay) == names
end

# test/rk_unread_assignments.jl — a model-scope `=` assignment no response
# reads is an RKBRMI graph value of its authored name (user decision `0kpugvc`;
# snag `rk-unread-assign-95f83dc1`), on the value route and on the structural
# route alike, when everything it reads is data, another such assignment, or a
# value the fitted program already computes.
#
# Each model is compared with the same model without its unread line: the
# coordinates, the density and its gradient are the same, and the sampler never
# runs the unread value. Oracles recompute each value from the draws' own
# predictor and parameter values. Public synthetic models only.
#
# Run: julia --startup-file=no --project=test test/rk_unread_assignments.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module UnreadModels
using BayesianRegressionModels, Distributions
const CALLS = Ref(0)
counted(v) = (CALLS[] += 1; 2 .* v)
# Value route: an assignment reading a formula predictor.
decayed(d) = @brm d begin
    mu ~ 1 + x
    q = exp.(mu - decay * elapsed)
    y .~ Normal.(mu, 0.4)
end
chained(d) = @brm d begin
    mu ~ 1 + x
    a = exp.(mu)
    q = a .* 2
    y .~ Normal.(mu, 0.4)
end
mixed(d) = @brm d begin
    mu ~ 1 + x
    sigma ~ Exponential(1)
    q = mu .* sigma
    y .~ Normal.(mu, sigma)
end
called(d) = @brm d begin
    mu ~ 1 + x
    q = counted(mu)
    y .~ Normal.(mu, 0.4)
end
plain(d) = @brm d begin
    mu ~ 1 + x
    y .~ Normal.(mu, 0.4)
end
# Structural route: scalar assignments over a sampled parameter.
scalars(d) = @brm d begin
    mu ~ 1 + x
    sigma ~ Exponential(1)
    variance = sigma^2
    two = 2.0
    scale = sigma
    doubled = two * sigma
    y .~ Normal.(mu, sigma)
end
plain_scale(d) = @brm d begin
    mu ~ 1 + x
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
# A generated quantity: a value of a declaration no response reaches (a
# parameter, a formula predictor's coefficients). Reading a predictor puts this
# model on the value route.
unreached(d) = @brm d begin
    mu ~ 1 + x
    z ~ Normal(0, 1)
    q = exp(z)
    other ~ 1 + x
    p = exp.(other)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
# Unread assignments reading data: graph values of the fit's rows, and of a
# replay's rows on a replay.
column_scale(d) = @brm d begin
    mu ~ 1 + x
    sigma ~ Exponential(1)
    w = sigma .* elapsed
    spread = sigma * sum(elapsed)
    scaled = sigma * decay
    y .~ Normal.(mu, sigma)
end
end
const UM = UnreadModels

unread_data() = (; x=[-0.4, 0.1, 0.7, 1.2], decay=0.02, elapsed=[1.0, 2.0, 3.0, 4.0],
    y=[0.1, -0.2, 0.3, 0.5])
replay_data() = (; x=[0.3, -0.2, 0.9], decay=0.02, elapsed=[5.0, 6.0, 7.0], y=[0.0, 0.1, 0.2])
draws(rk) = hcat(collect(range(-0.6, 0.8; length=rk.model.layout.total)),
    zeros(rk.model.layout.total), fill(0.3, rk.model.layout.total))
problem(rk) = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
# The coordinates, density and gradient of `rk` are those of `reference`.
function same_density(rk, reference)
    @test coordinate_names(rk.model.layout) == coordinate_names(reference.model.layout)
    for u in eachcol(draws(rk))
        @test LogDensityProblems.logdensity(problem(rk), u) ==
              LogDensityProblems.logdensity(problem(reference), u)
        l, g = LogDensityProblems.logdensity_and_gradient(problem(rk), u)
        l0, g0 = LogDensityProblems.logdensity_and_gradient(problem(reference), u)
        @test l == l0
        @test g == g0
    end
end

@stestset "value route: an unread assignment reading a predictor is a graph value" begin
    data = unread_data()
    reference = RKBRMI(UM.plain(data))
    for (model, expected) in (
            (UM.decayed, v -> exp.(v.mu .- data.decay .* data.elapsed)),
            (UM.chained, v -> 2 .* exp.(v.mu)),
            (UM.mixed, v -> v.mu .* v.sigma))
        rk = check_rk_source_roundtrip(RKBRMI(model(data)))
        @test rk.plan isa BRM._RKValuePlan
        model === UM.mixed || same_density(rk, reference)
        U = draws(rk)
        names = model === UM.mixed ? (:q, :mu, :sigma) : (:q, :mu)
        values = rk_draw_values(rk, U, names)
        for k in axes(U, 2)
            @test values.q[k] == expected(map(v -> v[k], values))
        end
    end
    # `mixed` reads `sigma`, which the response also reads.
    same_density(RKBRMI(UM.mixed(data)), RKBRMI(UM.plain_scale(data)))
    # A frozen replay of other rows answers for its own rows.
    rk = RKBRMI(UM.decayed(data))
    # Another `decay` too: the graph binds it, so the replay uses it.
    new = merge(replay_data(), (; decay=0.05))
    replay = reprocess(rk, new)
    U = draws(replay)
    values = rk_draw_values(replay, U, (:q, :mu))
    for k in axes(U, 2)
        @test length(values.q[k]) == 3
        @test values.q[k] == exp.(values.mu[k] .- new.decay .* new.elapsed)
    end
end

@stestset "value route: the sampler never runs an unread value" begin
    data = unread_data()
    rk = RKBRMI(UM.called(data))
    same_density(rk, RKBRMI(UM.plain(data)))
    p = problem(rk)
    u = draws(rk)[:, 1]
    LogDensityProblems.logdensity_and_gradient(p, u)
    UM.CALLS[] = 0
    for v in eachcol(draws(rk))
        LogDensityProblems.logdensity(p, v)
        LogDensityProblems.logdensity_and_gradient(p, v)
    end
    @test UM.CALLS[] == 0
    values = rk_draw_values(rk, reshape(u, :, 1), (:q, :mu))
    @test UM.CALLS[] > 0
    @test only(values.q) == 2 .* only(values.mu)
end

@stestset "structural route: unread scalars, literals and aliases are graph values" begin
    data = unread_data()
    rk = check_rk_source_roundtrip(RKBRMI(UM.scalars(data)))
    @test rk.plan isa BRM._RKStructuralPlan
    same_density(rk, RKBRMI(UM.plain_scale(data)))
    U = draws(rk)
    v = rk_draw_values(rk, U, (:variance, :two, :scale, :doubled, :sigma))
    for k in axes(U, 2)
        sigma = v.sigma[k]
        @test v.variance[k] == sigma^2
        @test v.two[k] == 2.0
        @test v.scale[k] == sigma
        @test v.doubled[k] == 2.0 * sigma
    end
    # The program reads no data it did not read before: other rows replay.
    replay = reprocess(rk, replay_data())
    v = rk_draw_values(replay, U, (:variance, :sigma))
    @test v.variance == v.sigma .^ 2
end

@stestset "a value needing a declaration no response reaches is a generated quantity" begin
    data = unread_data()
    rk = RKBRMI(UM.unreached(data))
    # No `z` or `other` coordinate: RKPPL's activity analysis finds that no
    # likelihood reads them, so the sampler fits neither.
    same_density(rk, RKBRMI(UM.plain_scale(data)))
    @test rk.plan isa BRM._RKValuePlan
    U = draws(rk)
    for name in (:q, :p)
        @test_throws "$name is a generated quantity" rk_draw_values(rk, U, (name,))
    end
    # A generated batch draws them once per fitted draw, from their priors.
    batch = rk_generated_draws(rk, U; seed=11)
    v = rk_draw_values(rk, batch, (:q, :z, :p, :other, :mu, :sigma))
    fitted = rk_draw_values(rk, U, (:mu, :sigma))
    for k in axes(U, 2)
        @test v.q[k] == exp(v.z[k])
        @test v.p[k] == exp.(v.other[k])
        @test v.mu[k] == fitted.mu[k]
        @test v.sigma[k] == fitted.sigma[k]
    end
    @test allunique(v.z)
    @test rk_draw_values(rk, rk_generated_draws(rk, U; seed=11), (:z,)).z == v.z
    @test rk_draw_values(rk, rk_generated_draws(rk, U; seed=12), (:z,)).z != v.z
end

# Through 0.3.14 the program of a fit left out what no observation reaches. A
# state stored then is this fit's: the statements it lacks are unfitted by
# RKPPL's roles, so they add no coordinate and no density.
@stestset "a state stored without its unfitted statements is the same fit" begin
    model = UM.unreached(unread_data())
    state = brm_fitted_state(RKBRMI(model))
    statement(line) = Meta.parse(chopprefix(line, "statement: "); raise=false)
    writes(line, names) = startswith(line, "statement: ") &&
        !isdisjoint(BRM._rk_source_outputs!(Set{Symbol}(), statement(line)), names)
    earlier = filter(line -> !writes(line, (:z, :q, :other, :p)), state.program)
    @test length(earlier) < length(state.program)
    restored = RKBRMI(model, BRM._rk_with_fitted_program(state, earlier))
    @test coordinate_names(restored.model.layout) == state.coordinates
    @test brm_fitted_state(restored).program == state.program
    # A program that lacks a fitted statement, or holds another one, is not.
    without_sigma = filter(line -> !writes(line, (:sigma,)), state.program)
    @test length(without_sigma) < length(state.program)
    @test_throws "program" RKBRMI(model, BRM._rk_with_fitted_program(state, without_sigma))
    @test_throws "program" RKBRMI(model, BRM._rk_with_fitted_program(state,
        vcat(earlier, "statement: invented = 1")))
end

@stestset "an unread assignment reading data is a graph value on the fit and on a replay" begin
    data = unread_data()
    rk = RKBRMI(UM.column_scale(data))
    same_density(rk, RKBRMI(UM.plain_scale(data)))
    U = draws(rk)
    function check(backend, rows)
        v = rk_draw_values(backend, U, (:w, :spread, :scaled, :sigma))
        for k in axes(U, 2)
            @test v.w[k] ≈ v.sigma[k] .* rows.elapsed
            @test v.spread[k] ≈ v.sigma[k] * sum(rows.elapsed)
            @test v.scaled[k] ≈ v.sigma[k] * rows.decay
        end
    end
    check(rk, data)
    # Other rows, and another scalar data value, replay with the fit's coordinates.
    other = merge(replay_data(), (; decay=0.05))
    replay = reprocess(rk, other)
    @test coordinate_names(replay.model.layout) == coordinate_names(rk.model.layout)
    check(replay, other)
end

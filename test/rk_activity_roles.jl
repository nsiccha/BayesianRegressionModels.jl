# test/rk_activity_roles.jl — RKBRMI emits the whole model and takes each
# site's role from ReactiveKernelsPPL's activity analysis (`authored_roles`):
# a site a likelihood term reads is a sampler coordinate, any other is a
# generated quantity that RKPPL draws after the fit (`prepare_generated`). BRM
# emits no `@generate` block and cuts nothing out of the program.
#
# The declarations BRM states by role (population coefficients on a shared
# design, a shared `|ID|` block) are covered here for the coefficients and in
# test/rk_marginal_ranef.jl for the block. Public synthetic models only.
#
# Run: julia --startup-file=no --project=test test/rk_activity_roles.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random: Xoshiro

module RKActivityRoles
using BayesianRegressionModels, Distributions

const DF = (;
    subject = [1, 1, 2, 2, 3, 3, 4, 4],
    x = [-1.0, 0.5, -0.5, 1.0, 0.0, 1.5, -1.5, 0.25],
    ya = [0.3, 0.9, -0.2, 0.4, 0.1, 1.2, -0.8, 0.0],
    yb = [1.1, 0.7, 0.2, 0.5, -0.3, 0.6, 0.9, 1.4],
    yc = [-0.4, -0.1, 0.8, 0.3, 0.5, 0.2, -0.6, 0.1],
)
const OMIT_B = (; DF.subject, DF.x, DF.ya, DF.yc)

# Three predictors on one design matrix; `nu` is read only by `yb`.
pooled(data) = @brm data begin
    mu1 ~ 1 + x
    mu2 ~ 1 + x
    nu ~ 1 + x
    ya .~ Normal.(mu1, 0.5)
    yb .~ Normal.(nu, 0.5)
    yc .~ Normal.(mu2, 0.5)
end
# The same model without `nu` and its response.
kept(data) = @brm data begin
    mu1 ~ 1 + x
    mu2 ~ 1 + x
    ya .~ Normal.(mu1, 0.5)
    yc .~ Normal.(mu2, 0.5)
end
# A shared block; `b_loc` is read only by `yb`.
blocked(data) = @brm data begin
    a_loc ~ 1 + x + (1 + x | p | subject)
    b_loc ~ 1 + (1 | p | subject)
    ya .~ Normal.(a_loc, 0.5)
    yb .~ Normal.(b_loc, 0.5)
end
end
const RAR = RKActivityRoles

# What RKPPL's own query draws at each column, with the streams
# `rk_generated_draws` gives the columns.
function rkppl_generated(rk, U, seed)
    query = prepare_generated(rk_bound_plan(rk))
    rng = Xoshiro(seed)
    [query(collect(u), Xoshiro(rand(rng, UInt64))) for u in eachcol(U)]
end

@stestset "the program is the whole model and RKPPL assigns the roles" begin
    rk = RKBRMI(RAR.pooled(RAR.OMIT_B))
    source = rkppl_source(rk)
    @test !occursin("@generate", source)
    # The omitted response and what only it reads are statements of the program.
    @test occursin("yb .~ Normal.(nu, 0.5)", source)
    @test occursin("pop_nu ~", source)
    roles = authored_roles(rk_bound_plan(rk))
    @test issubset((:ya, :yc), roles.observed)
    @test issubset((:yb, :nu, Symbol("pop_nu.beta_pop")), roles.generated)
    @test isdisjoint((:mu1, :mu2), roles.generated)
    # The sampler fits what the model without `nu` fits: same coordinates in
    # number, same density and gradient.
    reference = RKBRMI(RAR.kept(RAR.OMIT_B))
    @test length(coordinate_names(rk.model.layout)) ==
        length(coordinate_names(reference.model.layout)) == 4
    @test !any(n -> occursin("nu", string(n)), coordinate_names(rk.model.layout))
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    expected = rk_logdensity_problem(reference; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    for u in ([0.1, -0.3, 0.7, 0.2], zeros(4))
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        reference_value, reference_gradient =
            LogDensityProblems.logdensity_and_gradient(expected, u)
        @test value ≈ reference_value
        @test gradient ≈ reference_gradient
    end
    # A fully observed model has no generated quantity and fits `nu` too.
    full = RKBRMI(RAR.pooled(RAR.DF))
    @test isempty(authored_roles(rk_bound_plan(full)).generated)
    @test length(coordinate_names(full.model.layout)) == 6
end

@stestset "population coefficients on a shared design are stated per role" begin
    fit = RKBRMI(RAR.pooled(RAR.OMIT_B))
    full = RKBRMI(RAR.pooled(RAR.DF))
    U = randn(Xoshiro(4), fit.model.layout.total, 3)
    @test_throws "nu is a generated quantity" rk_draw_values(fit, U, (:nu,))
    batch = rk_generated_draws(fit, U; seed=3)
    (; backend, points) = rk_generated_replay(fit, batch)
    # The replay target is the fully observed model: one block of all three.
    @test coordinate_names(backend.model.layout) == coordinate_names(full.model.layout)
    @test all(isfinite, points)
    values = rk_draw_values(fit, batch, (:nu, :mu1, :mu2))
    fitted = rk_draw_values(fit, U, (:mu1, :mu2))
    drawn = rkppl_generated(fit, U, 3)
    for k in axes(U, 2)
        @test values.nu[k] ≈ drawn[k].nu
        @test values.mu1[k] ≈ fitted.mu1[k]
        @test values.mu2[k] ≈ fitted.mu2[k]
    end
    # The packed draws read the same on the fully observed model's kernel.
    again = rk_draw_values(full, points, (:nu, :mu1, :mu2))
    @test again.nu ≈ values.nu
    @test again.mu1 ≈ values.mu1
    @test again.mu2 ≈ values.mu2
    # Seeded, and one draw per fitted column.
    @test rk_generated_replay(fit, rk_generated_draws(fit, U; seed=3)).points == points
    @test rk_generated_replay(fit, rk_generated_draws(fit, U; seed=5)).points != points
    @test allunique(first.(values.nu))
end

@stestset "a fitted state of a partial fit replays with the fit's roles" begin
    fit = RKBRMI(RAR.blocked((; RAR.DF.subject, RAR.DF.x, RAR.DF.ya)))
    @test !any(n -> occursin("_rest", string(n)), coordinate_names(fit.model.layout))
    @test occursin("b_p_subject_rest ~ brm_group_effects_completion", rkppl_source(fit))
    state = brm_fitted_state(fit)
    design = (; subject=[1, 2, 3, 4], x=[0.5, 0.5, 0.5, 0.5])
    replay = RKBRMI(RAR.blocked(design), state)
    @test coordinate_names(replay.model.layout) == coordinate_names(fit.model.layout)
    @test occursin("b_p_subject_rest ~ brm_group_effects_completion", rkppl_source(replay))
    U = randn(Xoshiro(9), fit.model.layout.total, 2)
    values = rk_draw_values(replay, U, (:a_loc,)).a_loc
    expected = rk_draw_values(reprocess(fit, design), U, (:a_loc,)).a_loc
    @test values ≈ expected
end

# NLMEEstimation's integrated families on BRM models
# (ext/BayesianRegressionModelsNLMEEstimationExt.jl): SAEM integrates chosen
# covariance families by BRM's sparse Laplace (src/nlme_laplace_sparse.jl) and
# samples the rest. Checked: `check_protocol` with each set of families
# integrated, on a Normal and a Poisson nested model (values, modes and
# covariance blocks against NLMEEstimation's own Laplace; gradients against
# central differences); Laplace-EM on a Gaussian nested panel against the
# direct maximum of the same objective; SAEM sampling the subjects with the
# units integrated; brm_ladder_fit's rung 3 (SAEM from rung 2's point).
#
# NLMEEstimation.jl is not part of test/Project.toml. Run this file in the
# NLMEEstimation scratch environment (test/README.md, "NLME estimators"):
#     julia --project=<scratch-env> test/nlme_integrated.jl
Base.find_package("NLMEEstimation") === nothing && error(
    "test/nlme_integrated.jl needs NLMEEstimation.jl in the active environment; " *
    "see the header of this file")

include(joinpath(@__DIR__, "fitting_packages.jl"))
using NLMEEstimation
import NLMEEstimation as NE
using LinearAlgebra
using Random
using WarmupHMC
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
include(joinpath(@__DIR__, "laplace_corner_fixture.jl"))
# Optim is not a direct test dependency; WarmupHMC loads it through Pathfinder.
const Optim = Base.root_module(Base.PkgId(
    Base.UUID("429524aa-4258-5aef-a3af-852621145aeb"), "Optim"))

# `nested_model`'s Normal model with each row's predictor reading both
# families directly, without a `@plate` cell. The automatic plan certifies
# such affine Normal rows and integrates both families; it samples
# `nested_model`'s, whose cell it does not certify (BRM 0.2.166).
nested_rows(data) = @brm (; data.obs_subject, data.unit, data.y) begin
    sigma ~ Exponential(1)
    mu ~ 1 + (1 | p | obs_subject) + (1 | u | unit)
    y .~ Normal.(mu, sigma)
end

@stestset "check_protocol with each set of families integrated" begin
    rng = Xoshiro(3)
    for (build, data) in ((nested_model, NESTED_DATA),
            (nested_poisson, nested_panel(4; counts=true, rng)))
        m = nested_nlme(build, data)
        layout = NE.nlme_layout(m)
        @test layout isa NE.RaggedNLMELayout && length(layout.family_sizes) == 2
        θ = 0.2 .* randn(rng, length(m.theta)); σ = 0.2 .* randn(rng, length(m.sigma))
        ω = 0.3 .* randn(rng, NE.nomega(layout))
        H = [0.3 .* randn(rng, length(c)) for c in m.view.subject_coordinates]
        for integrated in ([2], [1], [1, 2])
            @test NE.check_protocol(m, θ, σ, ω; integrated, η=H)
        end
        # one problem per set of families, built once
        @test sort(collect(keys(m.laplace))) == [[1], [1, 2], [2]]
    end
end

@stestset "Laplace-EM reaches the maximum of the same objective" begin
    data = nested_panel(20)
    m = nested_nlme(nested_model, data)
    n = NE.nsubjects(m)
    nθ, nσ = length(m.theta), length(m.sigma)
    start = (zeros(nθ), zeros(nσ), zeros(NE.nomega(NE.nlme_layout(m))))
    H0 = [zeros(length(c)) for c in m.view.subject_coordinates]
    # The fit's objective: the Laplace marginals (exact here, the model is
    # Gaussian in its effects) and the population prior.
    function objective(x)
        θ, σ, ω = x[1:nθ], x[nθ+1:nθ+nσ], x[nθ+nσ+1:end]
        ℓ, gθ, gσ, gω = NE.laplace_conditionals_and_population_gradient(m, [1, 2],
            1:n, θ, σ, ω, H0)
        lp, pθ, pσ, pω = NE.population_logprior_and_gradient(m, θ, σ, ω)
        sum(ℓ) + lp, vcat(gθ .+ pθ, gσ .+ pσ, gω .+ pω)
    end
    result = Optim.optimize(x -> -first(objective(x)), (G, x) -> (G .= .-last(objective(x))),
        vcat(start...), Optim.LBFGS(), Optim.Options(; g_abstol=1e-9, iterations=1000))
    x̂ = Optim.minimizer(result)
    best = first(objective(x̂))
    @test norm(last(objective(x̂))) < 1e-5
    fit = saem(m, start...; integrated=[1, 2], options=SAEMOptions(iterations=400))
    @test fit.kernel == :laplace_em && fit.integrated == [1, 2]
    @test fit.objective == :MAP
    x = vcat(fit.theta, fit.sigma, fit.omega)
    @test best - first(objective(x)) < 1e-6
    @test maximum(abs, x - x̂) < 1e-3
    # The covariance step takes the Laplace-gradient hook: 2p + 1 calls, its R
    # the central difference of the objective's gradient.
    @test NE.provides_laplace_gradient(m)
    step = NE.covariance_step(m, x̂[1:nθ], x̂[nθ+1:nθ+nσ], x̂[nθ+nσ+1:end];
        method=:r, approximation=NE.AdaptiveGaussHermite(nodes=1), η0=H0)
    p = length(x̂)
    @test step.evaluations == 2p + 1
    hessian = reduce(hcat, (last(objective(x̂ .+ 1e-4 .* e)) .-
        last(objective(x̂ .- 1e-4 .* e))) ./ 2e-4 for e in eachcol(Matrix(1.0I, p, p)))
    @test step.R ≈ -Symmetric((hessian + hessian') / 2) rtol=1e-3
end

@stestset "SAEM sampling the subjects, the units integrated" begin
    data = nested_panel(20)
    m = nested_nlme(nested_model, data)
    n = NE.nsubjects(m)
    start = (zeros(length(m.theta)), zeros(length(m.sigma)),
        zeros(NE.nomega(NE.nlme_layout(m))))
    H0 = [zeros(length(c)) for c in m.view.subject_coordinates]
    marginal(fit) = sum(NE.laplace_conditionals_and_population_gradient(m, [1, 2], 1:n,
        fit.theta, fit.sigma, fit.omega, H0)[1]) +
        NE.population_logprior(m, fit.theta, fit.sigma, fit.omega)
    em = saem(m, start...; integrated=[1, 2], options=SAEMOptions(iterations=400))
    fit = saem(m, start...; integrated=[2], rng=Xoshiro(7),
        options=SAEMOptions(iterations=300))
    @test fit.integrated == [2] && fit.kernel != :laplace_em
    # within half a log-likelihood unit of the Laplace-EM maximum
    @test marginal(em) - marginal(fit) < 0.5
end

@stestset "brm_ladder_fit's rung 3: SAEM over the units from rung 2's point" begin
    data = nested_panel(20)
    rk = RKBRMI(nested_rows(data))
    fit = brm_ladder_fit(rk; ad_backend=NLME_AD, upto=4, draws=20, rng=Xoshiro(5),
        subject_group=:obs_subject, nested_groups=(unit=:obs_subject,),
        saem_options=(SAEMOptions(iterations=100), SAEMOptions(iterations=100)))
    @test [r.rung for r in fit.rungs] == [1, 2, 3, 4]
    c = fit.ladder[3]
    # every row reading either family is affine Normal, so the plan integrates
    # both and SAEM is Laplace-EM
    @test all(t -> t.admitted && t.class === :integrated, fit.plan.terms)
    @test c.kernel == :laplace_em && c.integrated == [1, 2]
    # rung 2 is the Laplace target's maximum; rung 3's MAP, taken in
    # NLMEEstimation's coordinates, sits at or below it
    @test isfinite(c.gap) && c.gap >= -1e-6
    @test fit.point == fit.rungs[3].point
    @test all(fit.draws[fit.problem.population, k] == fit.point for k in 1:20)
    phases = fit.rungs[3].phases
    @test c.phases == length(phases) == 2 && c.iterations == 200
    @test phases[1].start == vec(fit.rungs[2].draws)
    @test phases[2].start == phases[1].point
    @test phases[1].plan !== phases[2].plan && phases[2].plan === fit.plan
    @test Set(b.declaration for b in fit.problem.blocks) ==
        Set(t.declaration for t in fit.plan.terms if t.admitted)

    # The same model read in a `@plate` cell (`nested_model`): the automatic
    # plan does not certify a cell's conditional log-concavity, so it samples
    # both families and rung 3 is ordinary SAEM over every unit's effects,
    # whose step-size schedule needs burnin < iterations.
    plate = RKBRMI(nested_model(data))
    sampled = brm_ladder_fit(plate; ad_backend=NLME_AD, upto=3, rng=Xoshiro(6),
        subject_group=:subject, nested_groups=(unit=:obs_subject,),
        saem_options=SAEMOptions(iterations=20, burnin=10))
    @test sampled.automatic && !isempty(sampled.plan.terms)
    @test all(t -> !t.admitted && t.class === :sampled &&
        occursin("not structurally certified", t.reason), sampled.plan.terms)
    @test isempty(sampled.problem.blocks)
    s = sampled.ladder[3]
    @test isempty(s.integrated) && s.kernel != :laplace_em && s.iterations == 20
    @test isfinite(s.gap)

    # Explicit groupings opt in: they have no automatic plan and still tell
    # SAEM which families to integrate, including when units are supplied on
    # continuation.
    first = brm_ladder_fit(plate; ad_backend=NLME_AD, upto=4, draws=2,
        integrate=(:subject, :unit), rng=Xoshiro(8))
    @test first.plan === nothing && first.ladder[3].skipped
    continued = brm_ladder_fit(plate; ad_backend=NLME_AD, upto=4, draws=20,
        continue_from=first, subject_group=:subject,
        nested_groups=(unit=:obs_subject,), rng=Xoshiro(9),
        saem_options=SAEMOptions(iterations=200))
    @test continued.plan === nothing && !continued.automatic
    @test continued.ladder[3].integrated == [1, 2]
    @test continued.ladder[3].kernel == :laplace_em
    @test continued.point == continued.rungs[3].point
    @test all(continued.draws[continued.problem.population, k] == continued.point for k in 1:20)
    @test first.ladder[3].skipped && size(first.draws, 2) == 2
end

@stestset "fully integrated subjects keep their modes beside a persistent corner" begin
    # Subject 2's maximum stays sharp at weight one. Its neighbours have
    # smooth maxima at 5/3 and 2, both with conditional variance 1/3.
    model(a) = brm_nlme_model(corner_model(a); ad_backend=NLME_AD, subject_group=:g)
    m = model([2.0, 0.75, 3.0])
    θ = zeros(length(m.theta)); σ = zeros(length(m.sigma))
    ω = zeros(NE.nomega(NE.nlme_layout(m)))
    H = zeros(1, 3)
    ℓ, gθ, gσ, gω = @test_logs (:warn, r"subjects \[2\]") match_mode=:any NE.laplace_marginals_and_gradient(
        m, 1:3, θ, σ, ω, H)
    @test ℓ[2] == -Inf && all(isfinite, ℓ[[1, 3]])
    @test all(isnan, vcat(gθ, gσ, gω))
    ℓm, M, C = NE.laplace_conditional_moments(m, [1], 1:3, θ, σ, ω, H)
    @test isequal(ℓm, ℓ)
    @test M[1, [1, 3]] ≈ [5/3, 2]
    @test all(i -> only(only(C[i])) ≈ 1/3, (1, 3))
    @test isempty(C[2]) && M[1, 2] == H[1, 2]
    @test all(iszero, H)
    ℓg, G = NE.laplace_conditionals_and_gradients(m, [1], 1:3, θ, σ, ω, H)
    @test isequal(ℓg, ℓ) && all(iszero, G)

    # The gradient of a smooth subset is defined even though the search
    # covers the full cohort. Compare with a model built without the corner.
    ids = [3, 1]
    start = H[:, ids]
    actual = NE.laplace_marginals_and_gradient(m, ids, θ, σ, ω, start)
    reference = NE.laplace_marginals_and_gradient(model([3.0, 2.0]), 1:2, θ, σ, ω, start)
    @test first(actual) == ℓ[ids]
    @test all(isapprox.(actual, reference))
    @test first(NE.laplace_marginals_and_gradient(m, [2], θ, σ, ω, H[:, 2:2])) == [-Inf]
    if pkgversion(NE) >= v"0.2.17" # compares the smooth subjects at their own modes
        @test NE.check_protocol(m, θ, σ, ω; η=H)
    end
end

@stestset "one infeasible subject leaves the batch, not the others" begin
    rng = Xoshiro(8)
    m = nested_nlme(nested_poisson, nested_panel(4; counts=true, rng))
    n = NE.nsubjects(m)
    θ, σ = 0.2 .* randn(rng, length(m.theta)), 0.2 .* randn(rng, length(m.sigma))
    ω = zeros(NE.nomega(NE.nlme_layout(m)))
    H = [0.3 .* randn(rng, length(c)) for c in m.view.subject_coordinates]
    integrated = [2]                       # the units; each subject's effect is sampled
    ℓ, G = NE.laplace_conditionals_and_gradients(m, integrated, 1:n, θ, σ, ω, H)
    @test all(isfinite, ℓ)
    @test_throws DimensionMismatch NE.laplace_conditionals_and_gradients(m, integrated,
        1:n, θ, σ, ω, H[1:end-1])
    sampled = findfirst(!iszero, G[2])
    for others in (1:n, [3, 2, 1])
        # Subject 2's rate overflows at this effect.
        bad = deepcopy(H[others]); at = findfirst(==(2), others)
        bad[at][sampled] = 800.0
        rest = [k for k in eachindex(others) if k != at]
        ℓ2, G2 = NE.laplace_conditionals_and_gradients(m, integrated, others, θ, σ, ω, bad)
        @test ℓ2[at] == -Inf && all(iszero, G2[at])
        @test ℓ2[rest] ≈ ℓ[others[rest]] rtol=1e-12
        @test all(k -> isapprox(G2[k], G[others[k]]; rtol=1e-9), rest)
        ℓm, M, C = NE.laplace_conditional_moments(m, integrated, others, θ, σ, ω, bad)
        _, M0, C0 = NE.laplace_conditional_moments(m, integrated, 1:n, θ, σ, ω, H)
        @test isequal(ℓm, ℓ2) && M[at] == bad[at] && isempty(C[at])
        @test all(k -> isapprox(M[k], M0[others[k]]; rtol=1e-9) &&
            isapprox(C[k], C0[others[k]]; rtol=1e-9), rest)
        # The population gradient is of the batch's sum, which has no value here.
        ℓp, gθ, _, _ = NE.laplace_conditionals_and_population_gradient(m, integrated,
            others, θ, σ, ω, bad)
        @test isequal(ℓp, ℓ2) && all(isnan, gθ)
    end
    # Where the whole batch fails, all of it is -Inf.
    @test NE.laplace_conditionals_and_gradients(m, integrated, [2], θ, σ, ω,
        [setindex!(copy(H[2]), 800.0, sampled)])[1] == [-Inf]

    # With all effects integrated, there is no sampled effect to reset. At
    # this intercept the Poisson rate overflows even at the prior mode.
    all_families = collect(eachindex(m.view.families))
    marginal(θ) = NE.laplace_conditionals_and_population_gradient(m, all_families,
        1:n, θ, σ, ω, H)
    bad_values, bad_θ, _, bad_ω = marginal(fill(800.0, length(θ)))
    @test all(==(-Inf), bad_values)
    @test all(isnan, bad_θ) && all(isnan, bad_ω)
    @test all(isfinite, first(marginal(θ)))
end

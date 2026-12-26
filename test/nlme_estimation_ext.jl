# The NLMEEstimation.jl protocol for RK-lowered BRM models
# (ext/BayesianRegressionModelsNLMEEstimationExt.jl): batched evaluation and the
# Newton posthoc estimator, checked against the analytic oracle of
# nlme_fixtures.jl.
#
# NLMEEstimation.jl is not published yet, so it is not part of test/Project.toml.
# Run this file from an environment that adds it to the test environment; see the
# "NLME estimators" section of test/README.md. It refuses to run without
# NLMEEstimation rather than skipping silently.
Base.find_package("NLMEEstimation") === nothing && error(
    "test/nlme_estimation_ext.jl needs NLMEEstimation.jl in the active environment; " *
    "see the header of this file")

include(joinpath(@__DIR__, "fitting_packages.jl"))
using NLMEEstimation
using LinearAlgebra
using Random
include(joinpath(@__DIR__, "nlme_fixtures.jl"))

const NLMEEXT = Base.get_extension(BRM, :BayesianRegressionModelsNLMEEstimationExt)

@stestset "population priors use the authored laws in NLME coordinates" begin
    data = NLME_PLATE_DATA
    brmi = @brm data begin
        sigma ~ Exponential(2)
        log_CL ~ 1 + weight + (1 | pk | subject)
        log_V ~ 1 + (1 | pk | subject)
        effect(log_CL, Intercept) ~ Normal(0.3, 0.8)
        effect(log_CL, weight) ~ Normal(-0.1, 0.4)
        effect(log_V, Intercept) ~ Normal(1.5, 0.6)
        sd(:, pk) ~ Exponential(0.7)
        cor(:, pk) ~ LKJCholesky(2, 2)
        @plate for i in eachindex(log_CL)
            CL = exp(log_CL[i])
            Vc = exp(log_V[i])
            pred[i] = dose[i] / Vc .* exp.(-(CL / Vc) .* t[i])
            dv[i] ~ normal(pred[i], sigma)
        end
    end
    m = brm_nlme_model(RKBRMI(brmi); ad_backend=NLME_AD)
    named = Dict(Symbol("pop_log_CL.beta_pop.1") => 0.25,
        Symbol("pop_log_CL.beta_pop.2") => -0.15, :log_V_Intercept => 1.4)
    θ = [named[name] for name in m.view.coordinates[m.theta]]
    σ = [log(0.8)]
    ω = [log(0.7), 0.15, log(0.6)]
    a, b, c = exp(ω[1]), ω[2], exp(ω[3])
    τ = hypot(b, c)
    ρ = b / τ
    # K=2 LKJ(η=2) has density 3/4*(1-ρ²) on its free Cholesky entry.
    # The change from NLME's log-Cholesky ω to (τ₁, τ₂, ρ) has Jacobian
    # log(a) + 2log(c/τ). BRM's standardized z prior belongs to NLME instead.
    oracle = logpdf(Normal(0.3, 0.8), named[Symbol("pop_log_CL.beta_pop.1")]) +
        logpdf(Normal(-0.1, 0.4), named[Symbol("pop_log_CL.beta_pop.2")]) +
        logpdf(Normal(1.5, 0.6), named[:log_V_Intercept]) +
        logpdf(Exponential(2), exp(only(σ))) + only(σ) +
        logpdf(Exponential(0.7), a) + logpdf(Exponential(0.7), τ) +
        log(3 / 4) + log1p(-ρ^2) + log(a) + 2log(c / τ)
    value = population_logprior(m, θ, σ, ω)
    @test value ≈ oracle atol=1e-10
    v, gθ, gσ, gω = population_logprior_and_gradient(m, θ, σ, ω)
    @test v ≈ value atol=1e-10
    θgradient = Dict(Symbol("pop_log_CL.beta_pop.1") =>
            -(named[Symbol("pop_log_CL.beta_pop.1")] - 0.3) / 0.8^2,
        Symbol("pop_log_CL.beta_pop.2") =>
            -(named[Symbol("pop_log_CL.beta_pop.2")] + 0.1) / 0.4^2,
        :log_V_Intercept => -(named[:log_V_Intercept] - 1.5) / 0.6^2)
    @test gθ ≈ [θgradient[name] for name in m.view.coordinates[m.theta]] atol=1e-9
    @test gσ ≈ [1 - exp(only(σ)) / 2] atol=1e-9
    @test gω ≈ [1 - a / 0.7,
        -b / (0.7τ) - 4b / τ^2,
        -c^2 / (0.7τ) + 4b^2 / τ^2] atol=1e-9
    provenance = population_prior_provenance(m)
    @test provenance.source === :BRM_RK_authored_priors
    @test provenance.theta == m.view.coordinates[m.theta]
    @test provenance.omega === :NLME_log_Cholesky
end

@stestset "three-margin covariance prior gradient follows NLME coordinates" begin
    data = (; subject=["a", "b", "c"],
        ya=[0.2, -0.1, 0.5], yb=[-0.3, 0.4, 0.1], yc=[0.1, 0.0, -0.2])
    brmi = @brm data begin
        sigma ~ Exponential(1)
        a ~ 1 + (1 | pk | subject)
        b ~ 1 + (1 | pk | subject)
        c ~ 1 + (1 | pk | subject)
        sd(:, pk) ~ Exponential(0.7)
        cor(:, pk) ~ LKJCholesky(3, 2)
        ya .~ Normal.(a, sigma)
        yb .~ Normal.(b, sigma)
        yc .~ Normal.(c, sigma)
    end
    m = brm_nlme_model(RKBRMI(brmi); ad_backend=NLME_AD)
    θ = fill(0.1, length(m.theta))
    σ = [log(0.8)]
    ω = [log(0.7), 0.12, log(0.8), -0.08, 0.16, log(0.9)]
    value, _, _, gω = population_logprior_and_gradient(m, θ, σ, ω)
    @test value ≈ population_logprior(m, θ, σ, ω) atol=1e-10
    @test length(gω) == 6
    for j in eachindex(ω)
        plus, minus = copy(ω), copy(ω)
        plus[j] += 1e-5
        minus[j] -= 1e-5
        numerical = (population_logprior(m, θ, σ, plus) -
            population_logprior(m, θ, σ, minus)) / 2e-5
        @test gω[j] ≈ numerical atol=1e-6
    end
end

# An SAEM MAP M-step can try a finite ω whose Cholesky row is dominated by an
# off-diagonal entry, so that row's partial correlation rounds to ±1. The prior
# is then -Inf, which the line search rejects, instead of an LKJ refusal that
# aborts the fit (snag saem-map-mstep-l-82de0b0a).
@stestset "a covariance prior at a correlation that rounds to ±1 is -Inf" begin
    data = (; subject=["a", "b", "c"],
        ya=[0.2, -0.1, 0.5], yb=[-0.3, 0.4, 0.1], yc=[0.1, 0.0, -0.2])
    brmi = @brm data begin
        sigma ~ Exponential(1)
        a ~ 1 + (1 | pk | subject)
        b ~ 1 + (1 | pk | subject)
        c ~ 1 + (1 | pk | subject)
        sd(:, pk) ~ Exponential(0.7)
        cor(:, pk) ~ LKJCholesky(3, 2)
        ya .~ Normal.(a, sigma)
        yb .~ Normal.(b, sigma)
        yc .~ Normal.(c, sigma)
    end
    m = brm_nlme_model(RKBRMI(brmi); ad_backend=NLME_AD)
    layout = NLMEEstimation.nlme_layout(m)
    θ = fill(0.1, length(m.theta))
    σ = [log(0.8)]
    # Row 2's partial correlation C[2,1]/‖C[2,1:2]‖, then row 3's
    # C[3,2]/‖C[3,2:3]‖, rounds to exactly 1.
    for (ω, row, col) in (([log(0.7), 0.5, log(1e-10), -0.08, 0.16, log(0.9)], 2, 1),
            ([log(0.7), 0.12, log(0.8), -0.08, 0.5, log(1e-10)], 3, 2))
        C = Matrix(NLMEEstimation.omega_cholesky(layout, ω))
        @test C[row, col] / norm(C[row, col:row]) == 1
        @test population_logprior(m, θ, σ, ω) == -Inf
        value, gθ, gσ, gω = population_logprior_and_gradient(m, θ, σ, ω)
        @test value == -Inf
        @test all(isnan, gθ) && all(isnan, gσ) && all(isnan, gω)
    end
    # Approaching that boundary, the prior stays finite and differentiable.
    ω = [log(0.7), 0.12, log(0.8), -0.08, 0.5, log(1e-4)]
    value, _, _, gω = population_logprior_and_gradient(m, θ, σ, ω)
    @test isfinite(value) && all(isfinite, gω)
    @test value ≈ population_logprior(m, θ, σ, ω) atol=1e-10
    for j in eachindex(ω)
        plus, minus = copy(ω), copy(ω)
        plus[j] += 1e-5
        minus[j] -= 1e-5
        numerical = (population_logprior(m, θ, σ, plus) -
            population_logprior(m, θ, σ, minus)) / 2e-5
        @test gω[j] ≈ numerical rtol=1e-4 atol=1e-4
    end
end

# A realistic population point for NLME_PLATE_DATA: V ≈ 5, CL ≈ 1.2.
function plate_pk_point(m)
    named = Dict(Symbol("pop_log_CL.beta_pop.1") => 0.2,
        Symbol("pop_log_CL.beta_pop.2") => 0.1, :log_V_Intercept => 1.6)
    θ = [named[c] for c in m.view.coordinates[m.theta]]
    θ, [0.0]
end

# Subject columns placed into the all-subject η matrix the oracle takes.
function full_eta(m, subjects, H)
    full = zeros(size(H, 1), length(m.view.levels))
    full[:, subjects] .= H
    full
end

@stestset "the extension loads with NLMEEstimation" begin
    @test NLMEEXT !== nothing
end

# The prior reads only θ, σ and ω. Each call used to re-read the coordinate
# records and round-trip the whole packed point, so on an 80-subject model one
# prior value cost 30 whole-cohort likelihood values (snag
# saem-map-fits-nl-a96a4fe5). The model now keeps the prior's coordinate
# structure after the first call.
@stestset "the population prior's work stays flat as subjects are added" begin
    d = NLME_PLATE_DATA
    ω = [log(0.7), 0.15, log(0.6)]
    measured = map((3, 9, 27)) do n
        data = (; subject=["s$j" for j in 1:n],
            dose=[d.dose[mod1(j, 3)] for j in 1:n],
            weight=[d.weight[mod1(j, 3)] for j in 1:n],
            t=[d.t[mod1(j, 3)] for j in 1:n],
            dv=[d.dv[mod1(j, 3)] for j in 1:n])
        m = brm_nlme_model(RKBRMI(nlme_plate_pk(data)); ad_backend=NLME_AD)
        θ, σ = plate_pk_point(m)
        @test m.prior_structure[] === nothing
        value() = population_logprior(m, θ, σ, ω)
        gradient() = population_logprior_and_gradient(m, θ, σ, ω)
        value(); gradient()
        structure = m.prior_structure[]
        @test structure !== nothing
        value()
        @test m.prior_structure[] === structure
        (; value=value(), gradient=gradient(), coordinates=length(m.unit),
            primal_bytes=minimum(@allocated(value()) for _ in 1:3),
            gradient_bytes=minimum(@allocated(gradient()) for _ in 1:3))
    end
    @test all(x -> isapprox(x.value, measured[1].value; rtol=1e-12), measured)
    for k in 2:4
        @test all(x -> isapprox(x.gradient[k], measured[1].gradient[k];
            rtol=1e-12), measured)
    end
    # Only the packed point and its RK gradient grow with the subjects. The
    # round trip allocated about 67 Float64s per added packed coordinate.
    added = measured[end].coordinates - measured[1].coordinates
    @test measured[end].primal_bytes - measured[1].primal_bytes <= 8 * 8added
    @test measured[end].gradient_bytes - measured[1].gradient_bytes <= 8 * 8added
end

@stestset "subject-cell population gradient includes estimated HSGP coordinates" begin
    data = (; subject=["a", "b", "c"], t=[-0.8, 0.1, 0.7],
        y=[0.2, -0.1, 0.5])
    brmi = @brm data begin
        sigma ~ Exponential(1)
        mu ~ 1 + hsgp(t; k=3, domain=(-1.0, 1.0)) + (1 | subject)
        @plate for i in eachindex(mu)
            loc[i] = mu[i]
            y[i] ~ normal(loc[i], sigma)
        end
    end
    m = brm_nlme_model(RKBRMI(brmi); ad_backend=NLME_AD)
    shared = findall(==(:shared_latent), m.view.role)
    @test !isempty(shared) && all(i -> i in m.theta, shared)
    @test parameter_names(m).theta == string.(m.view.coordinates[m.theta])
    θ = fill(0.2, length(m.theta))
    σ = [-0.3]
    η = [0.1]
    value, gθ, gσ = conditional_loglikelihood_and_population_gradient(
        m, 2, θ, σ, η)
    @test value ≈ conditional_loglikelihood(m, 2, θ, σ, η) rtol=1e-12
    h = 1e-5
    for j in eachindex(θ)
        plus = copy(θ); plus[j] += h
        minus = copy(θ); minus[j] -= h
        finite = (conditional_loglikelihood(m, 2, plus, σ, η) -
            conditional_loglikelihood(m, 2, minus, σ, η)) / (2h)
        @test gθ[j] ≈ finite rtol=1e-5 atol=1e-6
    end
    @test length(gσ) == 1 && isfinite(only(gσ))
    ω = [log(0.7)]
    prior, pgθ, _, _ = population_logprior_and_gradient(m, θ, σ, ω)
    @test prior ≈ population_logprior(m, θ, σ, ω) atol=1e-10
    @test population_prior_provenance(m).theta == m.view.coordinates[m.theta]
    for j in eachindex(θ)
        plus = copy(θ); plus[j] += h
        minus = copy(θ); minus[j] -= h
        finite = (population_logprior(m, plus, σ, ω) -
            population_logprior(m, minus, σ, ω)) / (2h)
        @test pgθ[j] ≈ finite rtol=1e-5 atol=1e-6
    end
end

# SAEM's population value and gradient in one shared sweep, against one subject at a
# time.
function check_population_gradient_styles(m, subjects, θ, σ, H)
    batched, single = map((BatchedEvaluation(), PerSubjectEvaluation())) do style
        NLMEEstimation._saem_population_value_gradient(style, m, subjects, θ, σ, H)
    end
    @test batched[1] ≈ single[1] rtol=1e-11 atol=1e-11
    @test batched[2] ≈ single[2] rtol=1e-9 atol=1e-9
end

@stestset "batched protocol methods match the analytic oracle" begin
    m = brm_nlme_model(RKBRMI(nlme_plate_pk(NLME_PLATE_DATA)); ad_backend=NLME_AD)
    # The η HVP query is prepared on first use, by the Hessian blocks below
    # (before ReactiveKernels 0.1.12 its preparation held 8n² bytes for n
    # packed coordinates).
    @test m.eta_hvp.cached[] === nothing
    n = nsubjects(m)
    @test n == 3
    @test nlme_layout(m) == NLMELayout(; ntheta=3, nsigma=1, eta_blocks=[2])
    @test evaluation_style(m) isa BatchedEvaluation
    @test saem_population_gradient_style(m) isa PerSubjectEvaluation
    @test saem_population_gradient_style(m, Val(:online)) isa PerSubjectEvaluation
    @test saem_population_gradient_style(m, Val(:mixture)) isa BatchedEvaluation
    @test provides_eta_hessian(m)
    names = parameter_names(m)
    @test length(names.theta) == 3 && length(names.sigma) == 1 && length(names.eta) == 2
    θ, σ = plate_pk_point(m)
    for subjects in ([1, 2, 3], [3, 1], [2])
        H = 0.1 .* reshape(collect(1.0:(2length(subjects))), 2, :) .- 0.2
        full = full_eta(m, subjects, H)
        values = conditional_loglikelihoods(m, subjects, θ, σ, H)
        @test values ≈ plate_pk_oracle(m, θ, σ, full)[subjects] rtol=1e-12
        ℓ, G = conditional_loglikelihoods_and_gradients(m, subjects, θ, σ, H)
        @test ℓ == values
        @test G ≈ plate_pk_oracle_gradients(m, θ, σ, full)[:, subjects] rtol=1e-10
        blocks = conditional_loglikelihood_hessian_blocks(m, subjects, θ, σ, H)
        oracle = plate_pk_oracle_hessians(m, θ, σ, full)[subjects]
        @test length(blocks) == length(subjects)
        @test all(isapprox.(blocks, oracle; rtol=1e-9, atol=1e-9))
    end
    @test m.eta_hvp.cached[] !== nothing
    for subjects in ([3, 1], [1, 2, 3])
        H = 0.1 .* reshape(collect(1.0:(2length(subjects))), 2, :) .- 0.2
        check_population_gradient_styles(m, subjects, θ, σ, H)
    end
    # The per-subject entry points evaluate their unit partition directly.
    η = [0.05, -0.1]
    oracle_H = full_eta(m, [2], reshape(η, 2, 1))
    @test conditional_loglikelihood(m, 2, θ, σ, η) ≈
        plate_pk_oracle(m, θ, σ, oracle_H)[2] rtol=1e-12
    value, gradient = conditional_loglikelihood_and_gradient(m, 2, θ, σ, η)
    @test value ≈ plate_pk_oracle(m, θ, σ, oracle_H)[2] rtol=1e-12
    @test gradient ≈ plate_pk_oracle_gradients(m, θ, σ, oracle_H)[:, 2] rtol=1e-10
    for i in (3, 1, 2)
        ηi = [0.05 * i, -0.1 * i]
        Hi = full_eta(m, [i], reshape(ηi, :, 1))
        oracle = _plate_pk_oracle_terms(m, θ, σ, Hi)[i]
        ℓ, gθ, gσ = conditional_loglikelihood_and_population_gradient(m, i, θ, σ, ηi)
        @test ℓ ≈ oracle.value rtol=1e-12
        @test gθ ≈ oracle.theta_gradient rtol=1e-10
        @test gσ ≈ oracle.sigma_gradient rtol=1e-10
    end
    @test_throws ArgumentError conditional_loglikelihoods(m, [1, 1], θ, σ, zeros(2, 2))
    @test_throws ArgumentError conditional_loglikelihoods(m, [n + 1], θ, σ, zeros(2, 1))
    @test_throws DimensionMismatch conditional_loglikelihoods(m, [1, 2], θ, σ, zeros(2, 1))
    empty_H = zeros(2, 0)
    @test conditional_loglikelihoods(m, Int[], θ, σ, empty_H) isa Vector{Float64}
    @test conditional_loglikelihoods(m, Int[], θ, σ, empty_H) == Float64[]
    empty_values, empty_gradient = conditional_loglikelihoods_and_gradients(
        m, Int[], θ, σ, empty_H)
    @test empty_values isa Vector{Float64} && isempty(empty_values)
    @test size(empty_gradient) == (2, 0)
    for call in (conditional_loglikelihoods, conditional_loglikelihoods_and_gradients)
        @test_throws DimensionMismatch call(m, Int[], θ[1:end-1], σ, empty_H)
        @test_throws DimensionMismatch call(m, Int[], θ, σ, zeros(1, 0))
        @test_throws ArgumentError call(m, [1, 1, 2], θ, σ, zeros(2, 3))
    end
end

@stestset "batched population gradient takes plain shadow updates" begin
    # Snag event-kernel-pop-1ec6dab9. In a process with more than one
    # default-pool thread, Enzyme compiles every shadow accumulation as an
    # atomic update unless the mode says otherwise. On a dogfood Enzyme with
    # derivative contraction (1be97c08 and later) an atomic update rounds the
    # multiply and the add separately where a plain one fuses them, so the
    # batched population gradient of one seeded SAEM fit differed in its last
    # bits between a 1- and a 4-thread process. The derivative's shadows are
    # private to the call. Check the backend selection and compare the
    # batched gradient with the same objective differentiated in plain mode.
    isdefined(Enzyme, :set_atomic_add) || error(
        "this testset needs an Enzyme with `set_atomic_add` (the dogfood line test/setup_env.jl pins)")
    m = brm_nlme_model(RKBRMI(nlme_plate_pk(NLME_PLATE_DATA)); ad_backend=NLME_AD)
    stock = NLMEEstimation.ad_backend(m)
    owned = NLMEEXT._owned_shadow_backend(stock)
    @test Enzyme.atomic_add(stock.mode) === nothing
    @test owned.mode === Enzyme.set_atomic_add(stock.mode, false)
    @test Enzyme.runtime_activity(owned.mode) === Enzyme.runtime_activity(stock.mode)
    # A mode that already chose is kept, and so is a forward mode.
    for chosen in (true, false)
        backend = AutoEnzyme(; mode=Enzyme.set_atomic_add(stock.mode, chosen))
        @test NLMEEXT._owned_shadow_backend(backend) === backend
    end
    forward = AutoEnzyme(; mode=Enzyme.Forward)
    @test NLMEEXT._owned_shadow_backend(forward) === forward
    θ, σ = plate_pk_point(m)
    subjects = [3, 1]
    H = 0.1 .* reshape(collect(1.0:4.0), 2, :) .- 0.2
    value, gradient = NLMEEstimation._saem_population_value_gradient(
        BatchedEvaluation(), m, subjects, θ, σ, H)
    plain_value, plain_gradient = NLMEEXT.DI.value_and_gradient(
        NLMEEXT._population_objective, owned, vcat(θ, σ),
        NLMEEXT.DI.Constant(NLMEEXT._population_context(m)),
        NLMEEXT.DI.Constant(subjects),
        NLMEEXT.DI.Constant(NLMEEXT._batch_eta(m, subjects, H)),
        NLMEEXT.DI.Constant(length(θ)))
    @test value === plain_value
    @test gradient == plain_gradient
end

@stestset "protocol subsets preserve values and bounded allocations as units grow" begin
    measured = map((3, 27)) do n
        d = NLME_PLATE_DATA
        data = (; subject=["s$j" for j in 1:n],
            dose=[d.dose[mod1(j, 3)] for j in 1:n],
            weight=[d.weight[mod1(j, 3)] for j in 1:n],
            t=[d.t[mod1(j, 3)] for j in 1:n],
            dv=[d.dv[mod1(j, 3)] for j in 1:n])
        m = brm_nlme_model(RKBRMI(nlme_plate_pk(data)); ad_backend=NLME_AD)
        θ, σ = plate_pk_point(m)
        i, j = [findfirst(==(s), m.view.levels) for s in ("s2", "s3")]
        map(([i], [i, j])) do subjects
            H = repeat([0.05, -0.1], 1, length(subjects))
            values() = conditional_loglikelihoods(m, subjects, θ, σ, H)
            gradients() = conditional_loglikelihoods_and_gradients(m, subjects, θ, σ, H)
            values(); gradients()
            primal_bytes = minimum(@allocated(values()) for _ in 1:3)
            gradient_bytes = minimum(@allocated(gradients()) for _ in 1:3)
            (; result=gradients(), primal_bytes, gradient_bytes)
        end
    end
    for k in 1:2
        few, many = getindex.(measured, k)
        @test many.result[1] ≈ few.result[1] rtol=1e-12
        @test many.result[2] ≈ few.result[2] rtol=1e-10
        # Bound growth as unrelated units are added. Different compiled
        # shapes can reduce fixed workspace, which must not fail this check.
        @test many.primal_bytes <= 1.2 * few.primal_bytes
        @test many.gradient_bytes <= 1.2 * few.gradient_bytes
    end
end

@stestset "declared mu-referencing holds on the density" begin
    m = brm_nlme_model(RKBRMI(nlme_plate_pk(NLME_PLATE_DATA)); ad_backend=NLME_AD)
    mr = mu_referencing(m)
    @test mr isa MuReferencing
    @test sort(parameter_names(m).theta[mr.theta_indices]) ==
        ["log_V_Intercept", "pop_log_CL.beta_pop.1", "pop_log_CL.beta_pop.2"]
    cl_margin = findfirst(b -> b.predictor === :log_CL, m.view.block_margins)
    weight_column = findfirst(==("pop_log_CL.beta_pop.2"),
        parameter_names(m).theta[mr.theta_indices])
    @test [X[cl_margin, weight_column] for X in mr.design] ==
        NLME_PLATE_DATA.weight
    θ, σ = plate_pk_point(m)
    δ = [0.3, -0.2, 0.4]
    θs = copy(θ); θs[mr.theta_indices] .+= δ
    subjects = collect(1:nsubjects(m))
    H = repeat([0.1, 0.2], 1, length(subjects))
    Hs = H .- reduce(hcat, [mr.design[i] * δ for i in subjects])
    @test conditional_loglikelihoods(m, subjects, θs, σ, Hs) ≈
        conditional_loglikelihoods(m, subjects, θ, σ, H) rtol=1e-12
    for j in eachindex(δ)
        shift = zeros(length(δ)); shift[j] = δ[j]
        shifted = copy(θ); shifted[mr.theta_indices] .+= shift
        effects = H .- reduce(hcat, [mr.design[i] * shift for i in subjects])
        @test conditional_loglikelihoods(m, subjects, shifted, σ, effects) ≈
            conditional_loglikelihoods(m, subjects, θ, σ, H) rtol=1e-12
    end
end

@stestset "check_protocol accepts the model" begin
    m = brm_nlme_model(RKBRMI(nlme_plate_pk(NLME_PLATE_DATA)); ad_backend=NLME_AD)
    θ, σ = plate_pk_point(m)
    ω = omega_parameters(nlme_layout(m), [0.09 0.0; 0.0 0.04])
    @test check_protocol(m, θ, σ, ω; η=[0.1 -0.05 0.2; -0.1 0.15 0.05])
end

# A periodic hsgp's basis is data its program computes. The sparse Laplace probe
# behind `provides_laplace_gradient`, which `check_protocol` reads, prepares that
# data prefix as a program of its own, so a run-time dispatch in the basis helper
# refuses a project that sets `type_stability = :error`, whatever the number of
# basis functions (snag brm-nlme-check-p-d7ec2672).
@stestset "a periodic hsgp passes check_protocol under strict type stability" begin
    @test BRM._brm_hsgp_periodic_harmonics(3) == [1, 2, 3, 1, 2, 3]
    @test BRM._brm_hsgp_periodic_harmonics(3) isa Vector{Float64}
    data = (; subject=["a", "b", "c", "d"],
        row_subject=["a", "b", "a", "c", "d", "b", "c", "a", "d", "c", "b", "d"],
        t=[0.0, 5.0, 10.0, 2.0, 1.0, 15.0, 18.0, 25.0, 22.0, 30.0, 29.0, 34.0],
        y=[0.1, 0.9, 0.4, -0.2, 1.4, 0.6, 0.0, 0.8, 1.7, -0.4, 1.1, 1.5])
    brmi = @brm data begin
        sigma ~ Exponential(1)
        base ~ 1 + (1 | subject)
        daily ~ 0 + hsgp(t; k=2, cov=:periodic, period=24.0)
        rows = groups(row_subject => subject)
        @plate for i in eachindex(base)
            y[rows[i]] .~ Normal.(base[i] .+ daily[rows[i]], sigma)
        end
    end
    ReactiveKernels._with_type_stability(:error, :all) do
        m = brm_nlme_model(RKBRMI(brmi); ad_backend=NLME_AD)
        start = brm_nlme_start(m)
        @test check_protocol(m, start.theta, start.sigma, start.omega; η=start.eta)
    end
end

# A cell that reduces its data to its distinct step lengths, as a PK event reader
# does. Static Enzyme before dogfood `0ed41342` could not take forward over reverse
# through `unique!(sort!(...))` (Enzyme snag `static-forward-o-b7a86278`), and the
# sparse Laplace's cell products meet it. `sort!(unique(...))` is the same lengths
# through code it could take.
function nlme_step_lengths(dt)
    lengths = Float64[]
    for x in dt
        (isempty(lengths) || !isequal(x, last(lengths))) && push!(lengths, x)
    end
    unique!(sort!(lengths))
end
nlme_step_lengths_reference(dt) = sort!(unique(dt))
nlme_step_curve(lengths, dt, k, A) =
    (A .* exp.(-k .* lengths))[Int[searchsortedfirst(lengths, x) for x in dt]]

const NLME_STEP_DATA = (; subject=["a", "b", "c"], dose=[100.0, 80.0, 120.0],
    t=[[2.0, 0.5, 1.0, 1.0], [3.0, 0.5], [1.0, 8.0, 2.0, 4.0]],
    dv=[[11.0, 18.0, 15.0, 15.5], [8.0, 20.0], [16.0, 3.0, 12.0, 7.0]],
    qt=[[1.1, 1.8, 1.5, 1.4], [0.8, 2.0], [1.6, 0.3, 1.2, 0.7]])

nlme_step_model(data, ::Val{:lengths}) = @brm data begin
    sigma ~ Exponential(1)
    sigma_q ~ Exponential(1)
    log_CL ~ 1 + (1 | pk | subject)
    log_V ~ 1 + (1 | pk | subject)
    slope ~ 1 + (1 | pk | subject)
    @plate for i in eachindex(log_CL)
        conc = nlme_step_curve(nlme_step_lengths(t[i]), t[i], exp(log_CL[i] - log_V[i]),
            dose[i] / exp(log_V[i]))
        qt[i] ~ normal(slope[i] .* conc, sigma_q)
        pk_loc[i] = conc
        dv[i] ~ normal(pk_loc[i], sigma)
    end
end
nlme_step_model(data, ::Val{:reference}) = @brm data begin
    sigma ~ Exponential(1)
    sigma_q ~ Exponential(1)
    log_CL ~ 1 + (1 | pk | subject)
    log_V ~ 1 + (1 | pk | subject)
    slope ~ 1 + (1 | pk | subject)
    @plate for i in eachindex(log_CL)
        conc = nlme_step_curve(nlme_step_lengths_reference(t[i]), t[i],
            exp(log_CL[i] - log_V[i]), dose[i] / exp(log_V[i]))
        qt[i] ~ normal(slope[i] .* conc, sigma_q)
        pk_loc[i] = conc
        dv[i] ~ normal(pk_loc[i], sigma)
    end
end

# At these points the predictions lie far above the data, and each unit's
# conditional has a second mode far from the one followed from the prior. The
# check compares the Laplace gradient with central differences, so it fails where
# neighbouring points end at different modes. With equal stages of the
# likelihood's weight they did, by up to 1e6 in the derivative.
@stestset "check_protocol holds far from the data" begin
    m = brm_nlme_model(nlme_far_model(NLME_FAR_DATA); ad_backend=NLME_AD)
    for (sigma, omega) in (([-0.4], [-0.4, 0.0, -0.4]), ([0.0], [0.0, 0.0, 0.0]))
        @test check_protocol(m, [0.0, 0.0], sigma, omega)
    end
end

# Omitting `dv` is how a regime stops conditioning on a response. It is here
# because the sparse Laplace is what `check_protocol` reaches on such a model.
function check_sorting_cell(data)
    model(shape) = brm_nlme_model(RKBRMI(nlme_step_model(data, shape)); ad_backend=NLME_AD)
    m, reference = model(Val(:lengths)), model(Val(:reference))
    start = brm_nlme_start(m)
    θ, σ, ω, H = start.theta, start.sigma, start.omega, start.eta
    @test provides_laplace_gradient(m)
    # Its Laplace value against the package's own and its gradient against central
    # differences, the independent references.
    @test check_protocol(m, θ, σ, ω; η=H)
    subjects = collect(1:nsubjects(m))
    ℓ, gθ, gσ, gω = laplace_marginals_and_gradient(m, subjects, θ, σ, ω, H)
    ℓr, gθr, gσr, gωr = laplace_marginals_and_gradient(reference, subjects, θ, σ, ω, H)
    @test ℓ ≈ ℓr rtol=1e-8
    @test vcat(gθ, gσ, gω) ≈ vcat(gθr, gσr, gωr) rtol=1e-6
end
@stestset "check_protocol and the Laplace gradient of a cell that sorts its data, both responses" begin
    check_sorting_cell(NLME_STEP_DATA)
end
@stestset "check_protocol and the Laplace gradient of a cell that sorts its data, one response omitted" begin
    check_sorting_cell(Base.structdiff(NLME_STEP_DATA, NamedTuple{(:dv,)}))
end

struct NLMERaisingCellHVP{E}
    err::E
end
ReactiveKernels.ad_gradient_and_hvp(h::NLMERaisingCellHVP, _directions, _base, _active,
    _indices, _i) = throw(h.err)

# Independent of which cells Enzyme can take today, so it still covers the move
# once Enzyme takes the cell above.
@stestset "a Laplace cell group moves to reverse over forward on the activity error alone" begin
    m = brm_nlme_model(RKBRMI(nlme_plate_pk(NLME_PLATE_DATA)); ad_backend=NLME_AD)
    L = NLMEEXT._new_laplace_problem(m, collect(eachindex(m.view.families)))
    group = first(L.p.cells)
    ad, c, u = group.ad, first(group.cells), copy(m.unit)
    BRM._brm_spl_cell_directions!(group.dirs, c.lpos, 1.0)
    block() = BRM._rk_spl_cell_newton(ad, u) do batch
        g, cols = BRM._rk_spl_cell_block(ad, group.dirs, u, c.sel, c.i; context=batch)
        copy(g), map(copy, cols)
    end
    gradient, columns = block()
    @test !ad.reverse_over_forward

    ad.hvp = NLMERaisingCellHVP(ArgumentError("unrelated"))
    @test_throws ArgumentError block()
    @test !ad.reverse_over_forward

    activity = Enzyme.Compiler.EnzymeRuntimeActivityError("stub", nothing, nothing)
    ad.hvp = NLMERaisingCellHVP(activity)
    moved_gradient, moved_columns = block()
    @test ad.reverse_over_forward
    @test !(ad.hvp isa NLMERaisingCellHVP)
    @test moved_gradient ≈ gradient rtol=1e-12
    @test all(a ≈ b for (a, b) in zip(moved_columns, columns))

    # Reverse over forward has no further fallback: the error is the caller's.
    ad.hvp = NLMERaisingCellHVP(activity)
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError block()
    BRM._brm_spl_cell_directions!(group.dirs, c.lpos, 0.0)
end

@stestset "SAEM differentiates the batched conditional density" begin
    m = brm_nlme_model(RKBRMI(nlme_plate_pk(NLME_PLATE_DATA)); ad_backend=NLME_AD)
    θ, σ = plate_pk_point(m)
    ω = omega_parameters(nlme_layout(m), [0.09 0.0; 0.0 0.04])
    @test NLMEEstimation.ad_backend(m) isa AutoEnzyme
    # Three subjects now identify three mu-referenced coefficients, so this
    # tiny AD smoke test needs a covariance floor in its Gaussian M-step.
    fit = saem(m, θ, σ, ω; rng=Random.Xoshiro(2026),
        options=SAEMOptions(iterations=3, burnin=1, mcmc_burnin=0,
            adapt_iterations=0, numeric_maxiter=2, mstep_interval=3,
            omega_floor=0.05))
    @test fit.kernel == :standard_mh
    @test all(isfinite, (fit.theta..., fit.sigma..., fit.omega...))
    @test size(fit.eta) == (2, nsubjects(m))
end

@stestset "posthoc finds the oracle's complete-data modes" begin
    m = brm_nlme_model(RKBRMI(nlme_plate_pk(NLME_PLATE_DATA)); ad_backend=NLME_AD)
    θ, σ = plate_pk_point(m)
    ω = omega_parameters(nlme_layout(m), [0.09 0.02; 0.02 0.04])
    prior = re_prior(m, ω)
    result = empirical_bayes(m, θ, σ, ω)
    @test result.method isa NewtonEBE
    @test all(result.converged)
    @test result.hessians !== nothing
    @test length(ebe_covariances(result)) == nsubjects(m)
    H = result.modes
    quasi = empirical_bayes(m, θ, σ, ω; method=QuasiNewtonEBE())
    @test all(quasi.converged)
    @test H ≈ quasi.modes rtol=1e-5 atol=1e-7
    @test result.conditional_loglikelihood ≈ plate_pk_oracle(m, θ, σ, H) rtol=1e-12
    oracle_hessians = plate_pk_oracle_hessians(m, θ, σ, H)
    @test all(isapprox.(result.hessians,
        [B - prior.precision for B in oracle_hessians]; rtol=1e-8, atol=1e-8))
    @test all(isapprox.(ebe_covariances(result),
        [inv(-B + prior.precision) for B in oracle_hessians]; rtol=1e-8, atol=1e-8))
    # Stationary for the oracle's complete-data density: analytic likelihood
    # gradient plus the Gaussian prior's, standardized as the solver measures it.
    G = plate_pk_oracle_gradients(m, θ, σ, H) .- prior.precision * H
    @test maximum(abs, prior.cholesky_factor' * G) <= 1e-6
    # A maximum, not merely stationary: every nearby point is lower.
    f(Hc, i) = plate_pk_oracle(m, θ, σ, Hc)[i] + re_logprior(prior, Hc[:, i])
    for i in axes(H, 2), d in ([1e-3, 0.0], [0.0, 1e-3], [-1e-3, 1e-3])
        moved = copy(H); moved[:, i] .+= d
        @test f(moved, i) < f(H, i)
    end
    # A subset of subjects gives the same modes for those subjects.
    subset = empirical_bayes(m, θ, σ, ω; subjects=[3, 1])
    @test subset.modes ≈ H[:, [3, 1]] rtol=1e-6 atol=1e-8
end

@stestset "batched Gaussian observations and colored η Jacobians" begin
    d = NLME_RAGGED_DATA
    m = brm_nlme_model(RKBRMI(nlme_ragged_pk(d)); ad_backend=NLME_AD)
    @test observation_model(m) isa GaussianObservations
    cached = m.observations_pushforward.cached
    @test cached.value === nothing
    θ = [0.4, 2.1]
    σ = [log(0.8)]
    H = [0.15 -0.2 0.05; -0.1 0.25 0.3]
    population(pred) = θ[findfirst(==(only(r.population for r in m.view.mu_references
        if r.predictor === pred)), m.theta)]
    margin(pred) = findfirst(b -> b.predictor === pred, m.view.block_margins)
    kcl, kv = margin(:CL), margin(:V)
    function oracle(i)
        level = string(m.view.levels[i])
        r = only(findall(==(level), d.subject))
        rows = findall(==(level), d.obs_subject)
        CL = exp(population(:CL) + H[kcl, i])
        V = exp(population(:V) + H[kv, i])
        kt = (CL / V) .* d.t[rows]
        μ = d.dose[r] / V .* exp.(-kt)
        v = fill(exp(2 * only(σ)), length(rows))
        Jμ = zeros(length(rows), size(H, 1))
        Jμ[:, kcl] .= μ .* -kt
        Jμ[:, kv] .= μ .* (kt .- 1)
        (d.y[rows], μ, v, Jμ, zeros(size(Jμ)))
    end
    prepared = nothing
    for subjects in ([1, 2, 3], [3, 1], [2])
        observed = observations(m, subjects)
        moments = observation_moments(m, subjects, θ, σ, H[:, subjects])
        @test cached.value === prepared
        with_jacobians = observation_moments_and_jacobians(
            m, subjects, θ, σ, H[:, subjects])
        if prepared === nothing
            prepared = cached.value
            @test prepared !== nothing
        else
            @test cached.value === prepared
        end
        densities = conditional_loglikelihoods(m, subjects, θ, σ, H[:, subjects])
        for (k, i) in enumerate(subjects)
            y, μ, v, Jμ, Jv = oracle(i)
            @test observed[k] == y
            @test moments[k][1] ≈ μ rtol=1e-12
            @test moments[k][2] ≈ v rtol=1e-12
            @test with_jacobians[k][1] ≈ μ rtol=1e-12
            @test with_jacobians[k][2] ≈ v rtol=1e-12
            @test with_jacobians[k][3] ≈ Jμ rtol=1e-10 atol=1e-12
            @test with_jacobians[k][4] ≈ Jv atol=1e-12
            @test sum(logpdf.(Normal.(μ, sqrt.(v)), y)) ≈ densities[k] rtol=1e-12
        end
    end
    ω = omega_parameters(nlme_layout(m), [0.09 0.0; 0.0 0.04])
    # Conformance also probes the single-subject routes, which a ragged join
    # serves from its per-subject cell.
    @test check_protocol(m, θ, σ, ω; η=H, population_gradient=true)
end

@stestset "a censored ragged join beside an in-cell observation meets the protocol" begin
    d = NLME_CENSORED_JOIN_DATA
    backend = RKBRMI(nlme_censored_join(d))
    m = brm_nlme_model(backend; ad_backend=NLME_AD)
    @test saem_population_gradient_style(m) isa PerSubjectEvaluation
    θ = [0.3, 2.0]
    σ = [-0.4, -1.0, -0.7]
    H = [0.15 -0.2 0.05 0.1; -0.1 0.25 0.3 -0.2]
    ω = omega_parameters(nlme_layout(m), [0.09 0.0; 0.0 0.04])
    @test check_protocol(m, θ, σ, ω; η=H, population_gradient=true)
    oracle = censored_join_oracle(m, backend, θ, σ, H, d)
    @test conditional_loglikelihoods(m, [4, 2], θ, σ, H[:, [4, 2]]) ≈ oracle[[4, 2]] rtol=1e-12
    for i in eachindex(m.view.levels)
        @test conditional_loglikelihood(m, i, θ, σ, H[:, i]) ≈ oracle[i] rtol=1e-12
    end
    fit = saem(m, θ, σ, ω; rng=Random.Xoshiro(2026),
        options=SAEMOptions(iterations=3, burnin=1, mcmc_burnin=0,
            adapt_iterations=0, numeric_maxiter=2, mstep_interval=1,
            numeric_mstep=:online, omega_floor=0.05))
    @test all(isfinite, (fit.theta..., fit.sigma..., fit.omega...))
end

@stestset "flat grouped rows keep SAEM's shared population sweep" begin
    # Unit conditionals use partitions, while a full population-gradient pass
    # keeps the existing shared sweep for this observation shape.
    m = brm_nlme_model(RKBRMI(nlme_pk(NLME_DATA)); ad_backend=NLME_AD)
    @test m.cell_gradient !== nothing && only(m.cell_query).elementwise
    @test saem_population_gradient_style(m, Val(:online)) isa BatchedEvaluation
    @test saem_population_gradient_style(m, Val(:mixture)) isa BatchedEvaluation
    θ = fill(0.1, length(m.theta))
    σ = [log(2.0)]
    H = reshape(collect(range(-0.3, 0.4; length=2nsubjects(m))), 2, :)
    check_population_gradient_styles(m, collect(1:nsubjects(m)), θ, σ, H)
    # The only run whose online M-step reads the shared sweep.
    fit = saem(m, θ, σ, zeros(3); rng=Random.Xoshiro(1),
        options=SAEMOptions(iterations=3, burnin=1, mcmc_burnin=0,
            adapt_iterations=0, numeric_maxiter=2, mstep_interval=1,
            numeric_mstep=:online, omega_floor=0.05))
    @test all(isfinite, (fit.theta..., fit.sigma..., fit.omega...))
end

@stestset "Gaussian moments and colored η Jacobians for array-valued plate cells" begin
    d = NLME_PLATE_DATA
    m = brm_nlme_model(RKBRMI(nlme_plate_pk(d)); ad_backend=NLME_AD)
    @test observation_model(m) isa GaussianObservations
    θ, σ = plate_pk_point(m)
    H = [0.15 -0.2 0.05; -0.1 0.25 0.3]
    θn = Dict(zip(m.view.coordinates[m.theta], θ))
    kcl = findfirst(b -> b.predictor === :log_CL, m.view.block_margins)
    kv = findfirst(b -> b.predictor === :log_V, m.view.block_margins)
    function oracle(i)
        r = only(m.view.rows[i])
        CL = exp(θn[Symbol("pop_log_CL.beta_pop.1")] +
            θn[Symbol("pop_log_CL.beta_pop.2")] * d.weight[r] + H[kcl, i])
        V = exp(θn[:log_V_Intercept] + H[kv, i])
        kt = (CL / V) .* d.t[r]
        μ = d.dose[r] / V .* exp.(-kt)
        v = fill(exp(2 * only(σ)), length(μ))
        Jμ = zeros(length(μ), size(H, 1))
        Jμ[:, kcl] .= -kt .* μ
        Jμ[:, kv] .= (kt .- 1) .* μ
        (d.dv[r], μ, v, Jμ, zeros(size(Jμ)))
    end
    for subjects in ([1, 2, 3], [3, 1], [2])
        observed = observations(m, subjects)
        moments = observation_moments(m, subjects, θ, σ, H[:, subjects])
        with_jacobians = observation_moments_and_jacobians(
            m, subjects, θ, σ, H[:, subjects])
        densities = conditional_loglikelihoods(m, subjects, θ, σ, H[:, subjects])
        for (k, i) in enumerate(subjects)
            y, μ, v, Jμ, Jv = oracle(i)
            @test observed[k] == y
            @test moments[k][1] ≈ μ rtol=1e-12
            @test moments[k][2] ≈ v rtol=1e-12
            @test with_jacobians[k][1] ≈ μ rtol=1e-12
            @test with_jacobians[k][2] ≈ v rtol=1e-12
            @test with_jacobians[k][3] ≈ Jμ rtol=1e-10 atol=1e-12
            @test with_jacobians[k][4] ≈ Jv atol=1e-12
            @test sum(logpdf.(Normal.(μ, sqrt.(v)), y)) ≈ densities[k] rtol=1e-12
        end
    end
end

@stestset "per-cell Gaussian scales expand over their observations" begin
    d = (; subject=["a", "b", "c"],
        y=[[1.0, 2.0], [3.0], [1.5, 0.4, -0.2]])
    brmi = @brm d begin
        mu ~ 1 + (1 | subject)
        log(sigma) ~ 1 + (1 | subject)
        @plate for i in eachindex(mu)
            pred[i] = mu[i]
            y[i] ~ normal(pred[i], sigma[i])
        end
    end
    m = brm_nlme_model(RKBRMI(brmi); ad_backend=NLME_AD)
    @test observation_model(m) isa GaussianObservations
    θ = [name === :mu_Intercept ? 0.5 : log(0.8)
        for name in m.view.coordinates[m.theta]]
    H = [0.1 -0.2 0.3; -0.05 0.2 -0.1]
    kmu = findfirst(b -> b.predictor === :mu, m.view.block_margins)
    ksigma = findfirst(b -> b.predictor === :sigma, m.view.block_margins)
    for subjects in ([1, 2, 3], [3, 1], [2])
        y = observations(m, subjects)
        result = observation_moments_and_jacobians(m, subjects, θ, Float64[], H[:, subjects])
        densities = conditional_loglikelihoods(m, subjects, θ, Float64[], H[:, subjects])
        for (k, i) in enumerate(subjects)
            r = only(m.view.rows[i])
            μ = fill(0.5 + H[kmu, i], length(d.y[r]))
            v = fill(exp(2 * (log(0.8) + H[ksigma, i])), length(d.y[r]))
            Jμ = zeros(length(μ), 2); Jμ[:, kmu] .= 1
            Jv = zeros(length(v), 2); Jv[:, ksigma] .= 2 .* v
            @test y[k] == d.y[r]
            @test result[k][1] ≈ μ rtol=1e-12
            @test result[k][2] ≈ v rtol=1e-12
            @test result[k][3] ≈ Jμ rtol=1e-10 atol=1e-12
            @test result[k][4] ≈ Jv rtol=1e-10 atol=1e-12
            @test sum(logpdf.(Normal.(μ, sqrt.(v)), y[k])) ≈ densities[k] rtol=1e-12
        end
    end
end

@stestset "a modeled Gaussian scale has a nonzero variance Jacobian" begin
    d = (; subject=["a", "b", "a", "c", "b"], y=[1.0, 2.2, 0.6, -0.4, 1.7])
    brmi = @brm d begin
        mu ~ 1 + (1 | subject)
        log(sigma) ~ 1 + (1 | subject)
        y .~ Normal.(mu, sigma)
    end
    m = brm_nlme_model(RKBRMI(brmi); ad_backend=NLME_AD)
    @test observation_model(m) isa GaussianObservations
    @test isempty(m.sigma)
    θ = [name === :mu_Intercept ? 0.5 : log(0.8)
        for name in m.view.coordinates[m.theta]]
    H = [0.1 -0.2 0.3; -0.05 0.2 -0.1]
    kmu = findfirst(b -> b.predictor === :mu, m.view.block_margins)
    ksigma = findfirst(b -> b.predictor === :sigma, m.view.block_margins)
    for subjects in ([1, 2, 3], [3, 1])
        y = observations(m, subjects)
        result = observation_moments_and_jacobians(m, subjects, θ, Float64[], H[:, subjects])
        for (k, i) in enumerate(subjects)
            rows = findall(==(string(m.view.levels[i])), d.subject)
            μ = fill(0.5 + H[kmu, i], length(rows))
            v = fill(exp(2 * (log(0.8) + H[ksigma, i])), length(rows))
            Jμ = zeros(length(rows), 2); Jμ[:, kmu] .= 1
            Jv = zeros(length(rows), 2); Jv[:, ksigma] .= 2 .* v
            @test y[k] == d.y[rows]
            @test result[k][1] ≈ μ rtol=1e-12
            @test result[k][2] ≈ v rtol=1e-12
            @test result[k][3] ≈ Jμ rtol=1e-10 atol=1e-12
            @test result[k][4] ≈ Jv rtol=1e-10 atol=1e-12
        end
    end
end

# A program whose reverse gradient needs Enzyme runtime activity needs it in
# the η Hessian's reverse-over-forward and the Gaussian pushforward too, so
# both take the runtime activity of the caller's `ad_backend` (BRM e6a72328).
# The model that first raised `EnzymeRuntimeActivityError` there (a derived
# per-row `map` over a closure that no likelihood reads) differentiates under
# static activity from ReactiveKernels fef260229, which drops unread plate
# outputs from the query, so the modes are checked directly.
@stestset "η Hessian blocks take the caller's runtime activity" begin
    ad = AutoEnzyme(; mode=Enzyme.set_runtime_activity(Enzyme.Reverse))
    for mode in (Enzyme.Reverse, Enzyme.Forward)
        @test Enzyme.runtime_activity(BRM._brm_enzyme_mode(mode, ad))
        @test !Enzyme.runtime_activity(BRM._brm_enzyme_mode(mode, NLME_AD))
    end
    @test Enzyme.runtime_activity(BRM._brm_nlme_forward_backend(ad).mode)
    @test !Enzyme.runtime_activity(BRM._brm_nlme_forward_backend(NLME_AD).mode)
    m = brm_nlme_model(RKBRMI(nlme_plate_pk(NLME_PLATE_DATA)); ad_backend=ad)
    θ, σ = plate_pk_point(m)
    H = 0.1 .* reshape(collect(1.0:6.0), 2, :) .- 0.2
    blocks = conditional_loglikelihood_hessian_blocks(m, [1, 2, 3], θ, σ, H)
    @test all(isapprox.(blocks, plate_pk_oracle_hessians(m, θ, σ, H); rtol=1e-9, atol=1e-9))
    ω = omega_parameters(nlme_layout(m), [0.09 0.02; 0.02 0.04])
    result = empirical_bayes(m, θ, σ, ω)
    @test result.method isa NewtonEBE
    @test all(result.converged)
    plain = brm_nlme_model(RKBRMI(nlme_plate_pk(NLME_PLATE_DATA)); ad_backend=NLME_AD)
    @test result.modes ≈ empirical_bayes(plain, θ, σ, ω).modes rtol=1e-10 atol=1e-12
end

# Units that `subject_group` names in a model with no random-effect block hold
# no η (snag brm-svi-fit-refu-d79b878a). With this extension loaded,
# `brm_nlme_model` prepares the Gaussian observations' η pushforward, which has
# no direction to push for them: it is left out, as without a forward backend,
# and SVI fits the model. NLMEEstimation's estimators need at least one random
# effect and refuse the model by name.
@stestset "units with no random effects: SVI fits, the NLME estimators refuse" begin
    data = (; series=["s3", "s3", "s1", "s1", "s1", "s4", "s3", "s2", "s2", "s4", "s2"],
        x=[0.1, -0.4, 0.8, 0.3, -0.2, 0.5, 0.0, -0.7, 0.9, 0.2, -0.1],
        y=[0.6, 0.1, 1.2, -0.3, -0.6, 1.4, 0.9, 0.2, 1.8, -0.9, -1.1])
    model = @brm data begin
        sigma ~ Exponential(1)
        b ~ Normal(0.0, 1.0)
        @plate for p in groups(series)
            m ~ Normal(0.0, 1.0)
            y[p] .~ Normal.(m .+ b .* x[p], sigma)
        end
    end
    m = brm_nlme_model(RKBRMI(model); ad_backend=NLME_AD, subject_group=:series)
    @test isempty(m.eta_blocks)
    @test m.observations_query !== nothing && m.observations_pushforward === nothing
    fit = brm_svi_fit(m; rng=Random.Xoshiro(11), batch_size=2, max_iterations=6,
        ndraws=4, threads=1)
    @test all(isfinite, fit.draws)
    @test_throws "needs at least one random effect" brm_nlme_fit(m, focei)
end

# A numerical method that cannot evaluate a model function throws a
# `ReactiveKernels.NumericalFailure`, as RK's ODE solvers do when a solve exceeds
# its step limit. Here a decay curve stands in for one: it refuses rates above
# `exp(2)`.
struct RateLimitFailure <: ReactiveKernels.NumericalFailure end
function limited_decay(t::AbstractVector, dose::Real, log_k::Real)
    log_k > 2 && throw(RateLimitFailure())
    dose .* exp.(-exp(log_k) .* t)
end

# Compiled Stan rejects such a point and RKBRMI's sampler density is -Inf there
# (test/rk_ode_solve_failure.jl). An NLME estimator takes the same signal from
# its model as a `DomainError`, and then rejects the trial point. Before, the
# failure left the protocol method as it was thrown and ended the fit.
@stestset "a numerical failure in the model is a DomainError to the NLME estimators" begin
    model = @brm NLME_PLATE_DATA begin
        sigma ~ Exponential(1)
        log_k ~ 1 + (1 | subject)
        @plate for i in eachindex(log_k)
            pred[i] = limited_decay(t[i], dose[i], log_k[i])
            dv[i] ~ normal(pred[i], sigma)
        end
    end
    m = brm_nlme_model(RKBRMI(model); ad_backend=NLME_AD)
    n = NLMEEstimation.nsubjects(m)
    everyone = collect(1:n)
    θ, σ = [-1.0], [log(0.8)]
    H = reshape([0.1, -0.2, 0.3], 1, n)
    values = NLMEEstimation.conditional_loglikelihoods(m, everyone, θ, σ, H)
    @test all(isfinite, values)
    _, gradients = NLMEEstimation.conditional_loglikelihoods_and_gradients(m, everyone, θ, σ, H)
    @test all(isfinite, gradients)

    # Subject 2's rate is exp(-1 + 4): beyond the limit.
    outside = copy(H)
    outside[1, 2] = 4.0
    failure = try
        NLMEEstimation.conditional_loglikelihood(m, 2, θ, σ, outside[:, 2])
        nothing
    catch err
        err
    end
    @test failure isa DomainError
    @test failure.val isa RateLimitFailure
    @test occursin("outside the model's support", failure.msg)
    @test occursin("RateLimitFailure", failure.msg)    # RK's own message is kept
    @test_throws DomainError NLMEEstimation.conditional_loglikelihoods(m, everyone, θ, σ, outside)
    @test_throws DomainError NLMEEstimation.conditional_loglikelihoods(m, [2], θ, σ, outside[:, [2]])
    @test_throws DomainError NLMEEstimation.conditional_loglikelihood_and_gradient(
        m, 2, θ, σ, outside[:, 2])
    @test_throws DomainError NLMEEstimation.conditional_loglikelihood_and_population_gradient(
        m, 2, θ, σ, outside[:, 2])
    @test_throws DomainError NLMEEstimation.conditional_loglikelihoods_and_gradients(
        m, everyone, θ, σ, outside)
    @test_throws DomainError NLMEEstimation.conditional_loglikelihood_hessian_blocks(
        m, everyone, θ, σ, outside)

    # The other subjects' values at that point are the ones they had, and the
    # refused evaluations leave nothing behind.
    @test NLMEEstimation.conditional_loglikelihoods(m, [1, 3], θ, σ, outside[:, [1, 3]]) ≈
        values[[1, 3]] rtol=1e-12
    @test NLMEEstimation.conditional_loglikelihoods(m, everyone, θ, σ, H) == values
    _, again = NLMEEstimation.conditional_loglikelihoods_and_gradients(m, everyone, θ, σ, H)
    @test again == gradients
end

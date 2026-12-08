# Per-row component membership of a `MixtureModel` response on RKBRMI (todo
# 1fw7t3n): the RK form of SBBRMI's `<y>_membership` (decision 1l78mxi,
# `test/mixture_membership.jl`). An RK fit writes only unconstrained draws, so
# `brm_output_draws(rk, draws, names; logical=:y, role=:membership)` replays
# them through the RK graph, where RKPPL's discrete-latent posterior gives each
# row's component probabilities. At each point the values must equal
# Distributions.jl's `w_k f_k(y_i) / sum_j w_j f_j(y_i)` and SBBRMI's generated
# `y_membership` at the same physical point (`brm_rk_point_to_stan`).
#
#     julia --project=test test/rk_mixture_membership.jl
using Test, BayesianRegressionModels, Distributions, BridgeStan, LogDensityProblems
using ReactiveKernels, ReactiveKernelsPPL
using LogExpFunctions: logistic
import StanBlocks
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "mixture_stan_values.jl"))

# Distributions' posterior component probabilities of one observation.
reference_membership(mixture, y) =
    exp.(log.(probs(mixture)) .+ logpdf.(components(mixture), y) .- logpdf(mixture, y))

membership_matrix(values, name, n, K) = [values["$name.$i.$k"] for i in 1:n, k in 1:K]

# Both backends of one BRMI, the compiled Stan program and the coordinate
# transport between them.
function membership_backends(builder, data)
    brmi = builder(data)
    rk = RKBRMI(brmi)
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    stan = mixture_problem(brm_descriptor(sb))
    transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
    (; rk, stan, transport, names=coordinate_names(rk.model.layout))
end

# RK's membership at the draws `U` (draws × coordinates), checked row by row
# against SBBRMI's generated quantity and against `expected(values, i)`, the
# Distributions mixture of row `i` built from Stan's constrained values.
function check_membership(b, U, n, K, expected; response=:y)
    M = brm_output_draws(b.rk, U, b.names; logical=response, role=:membership)
    @test size(M) == (size(U, 1), n * K)
    for s in axes(U, 1)
        rk = reshape(M[s, :], n, K)
        @test sum(rk; dims=2) ≈ ones(n, 1) atol=1e-12
        values = mixture_values(b.stan, brm_rk_point_to_stan(b.transport, U[s, :]))
        @test rk ≈ membership_matrix(values, "$(response)_membership", n, K) atol=1e-10
        @test rk ≈ permutedims(reduce(hcat, [expected(values, i) for i in 1:n])) atol=1e-10
    end
    M
end

points(D) = permutedims(hcat(zeros(D), fill(0.13, D), collect(range(-0.4, 0.5; length=D))))

@testset "complementary weights from one sampled scalar" begin
    data = (; y=[-2.1, -1.9, 2.0, 2.2, 0.1])
    builder = @brm begin
        mu1 ~ Normal(-2, 0.1)
        mu2 ~ Normal(2, 0.1)
        w ~ Beta(2, 5)
        y ~ MixtureModel([Normal(mu1, 0.5), Normal(mu2, 0.5)], [1 - w, w])
    end
    b = membership_backends(builder, data)
    output = brm_output(b.rk, :y; role=:membership)
    @test output.name === :y_membership
    @test output.kind === :replayed
    @test output.role === :membership
    @test output.source === :y && output.logical === :y
    @test output.labels == [:component_1, :component_2]
    @test output.dims == (5, 2)
    U = points(length(b.names))
    M = check_membership(b, U, 5, 2, (v, i) -> reference_membership(MixtureModel(
        [Normal(v["mu1"], 0.5), Normal(v["mu2"], 0.5)], [1 - v["w"], v["w"]]), data.y[i]))
    # The draws' columns are matched by name, in any order.
    order = reverse(eachindex(b.names))
    @test brm_output_draws(b.rk, U[:, order], b.names[order];
        logical=:y, role=:membership) == M
    @test brm_output_draws(b.rk, U, string.(b.names);
        logical=:y, role=:membership) == M

    # refused: on an RKBRMI these readers answer the membership address only,
    # the same `logical=<response>, role=:membership` as on SBBRMI (decision
    # 1l78mxi); other graph values have their own reader, `rk_draw_values`.
    @test_throws "pass `logical=<response>, role=:membership`" brm_output_draws(
        b.rk, U, b.names; logical=:y)
    @test_throws "pass `logical=<response>, role=:membership`" brm_output(b.rk, :mu1)
    # refused: an emitted name is not a logical target (descriptor contract).
    @test_throws "pass `logical=:y, role=:membership`" brm_output_draws(
        b.rk, U, b.names; logical=:y_membership, role=:membership)
    @test_throws "is not a `MixtureModel` response" brm_output(b.rk, :mu1; role=:membership)
    # refused: a draw must give every coordinate of the backend, by name.
    @test_throws "must name exactly the backend's unconstrained coordinates" brm_output_draws(
        b.rk, U[:, 1:2], b.names[1:2];
        logical=:y, role=:membership)
end

@testset "per-row weights from a linked linear predictor" begin
    data = (; y=[-2.1, -1.9, 2.0, 2.2, 0.1, 1.5],
              x=[-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    builder = @brm begin
        mu1 ~ Normal(-2, 0.1)
        mu2 ~ Normal(2, 0.1)
        sigma ~ Exponential(1)
        logit(w) ~ 1 + x
        y ~ MixtureModel([Normal(mu1, sigma), Normal(mu2, sigma)], [1 - w, w])
    end
    b = membership_backends(builder, data)
    @test brm_output(b.rk, :y; role=:membership).dims == (6, 2)
    check_membership(b, points(length(b.names)), 6, 2, (v, i) -> reference_membership(
        MixtureModel([Normal(v["mu1"], v["sigma"]), Normal(v["mu2"], v["sigma"])],
            [1 - v["w.$i"], v["w.$i"]]), data.y[i]))
end

@testset "a discrete mixture with a simplex of three weights" begin
    data = (; y=[0, 1, 4, 9, 12, 3, 25])
    builder = @brm begin
        lambda1 ~ Gamma(2, 1)
        lambda2 ~ Gamma(5, 1)
        lambda3 ~ Gamma(20, 1)
        w ~ Dirichlet(3, 1.0)
        y ~ MixtureModel([Poisson(lambda1), Poisson(lambda2), Poisson(lambda3)], w)
    end
    b = membership_backends(builder, data)
    output = brm_output(b.rk, :y; role=:membership)
    @test output.labels == [:component_1, :component_2, :component_3]
    @test output.dims == (7, 3)
    check_membership(b, points(length(b.names)), 7, 3, (v, i) -> reference_membership(
        MixtureModel([Poisson(v["lambda$k"]) for k in 1:3], [v["w.$k"] for k in 1:3]),
        data.y[i]))
end

@testset "expression weights over a location predictor" begin
    data = (; y=[-2.1, -1.9, 2.0, 2.2, 0.1], x=[-1.0, -0.5, 0.0, 0.5, 1.0])
    builder = @brm begin
        mu ~ 1 + x
        a ~ Beta(2, 2)
        c ~ Beta(2, 2)
        sigma ~ Exponential(1)
        tau ~ Exponential(1)
        y ~ MixtureModel([Normal(mu, sigma), Normal(mu, tau), Normal(0, 5)],
            [a * c, a * (1 - c), 1 - a])
    end
    b = membership_backends(builder, data)
    @test brm_output(b.rk, :y; role=:membership).dims == (5, 3)
    check_membership(b, points(length(b.names)), 5, 3, function (v, i)
        a, c, mu = v["a"], v["c"], v["mu.$i"]
        reference_membership(MixtureModel([Normal(mu, v["sigma"]), Normal(mu, v["tau"]), Normal(0, 5)],
            [a * c, a * (1 - c), 1 - a]), data.y[i])
    end)
end

@testset "heterogeneous components" begin
    data = (; y=[-2.1, -1.9, 2.0, 2.2, 0.1])
    builder = @brm begin
        mu ~ Normal(0, 1)
        sigma ~ Exponential(1)
        tau ~ Exponential(1)
        w ~ Beta(1, 9)
        y ~ MixtureModel([Normal(mu, sigma), Cauchy(mu, tau)], [1 - w, w])
    end
    b = membership_backends(builder, data)
    check_membership(b, points(length(b.names)), 5, 2, (v, i) -> reference_membership(
        MixtureModel([Normal(v["mu"], v["sigma"]), Cauchy(v["mu"], v["tau"])],
            [1 - v["w"], v["w"]]), data.y[i]))
end

# Membership under response evidence or weights is not covered by RKPPL's
# discrete-latent posterior at the pinned ReactiveKernels (rkppl-use §14:
# "mixture responses with evidence (censoring, truncation), weights ..."). The
# general fix is upstream, ReactiveKernels snag `discrete-latents-65a2747e`;
# until it lands, BRM surfaces RKPPL's refusal, which names the response. When
# it lands, replace these with value checks against `test/mixture_evidence.jl`'s
# evidence-specific terms.
@testset "evidence and weights: refused upstream, naming the response" begin
    censored_data = (; y=[-2.0, -1.7, 0.3, 2.2, 3.0], lloq=fill(-2.0, 5), uloq=fill(3.0, 5))
    censored_builder = @brm begin
        mu1 ~ Normal(-1, 0.5)
        mu2 ~ Normal(2, 0.5)
        sigma ~ Exponential(1)
        w ~ Beta(2, 5)
        y ~ censored(MixtureModel([Normal(mu1, sigma), Normal(mu2, sigma)], [1 - w, w]);
                     lower=lloq, upper=uloq)
    end
    weighted_data = (; y=[-2.1, -1.9, 2.0, 2.2], x=[-1.0, -0.5, 0.0, 0.5], n=[1, 2, 1, 3])
    weighted_builder = @brm begin
        mu1 ~ Normal(-2, 0.1)
        mu2 ~ Normal(2, 0.1)
        sigma ~ Exponential(1)
        logit(w) ~ 1 + x
        y ~ weighted(MixtureModel([Normal(mu1, sigma), Normal(mu2, sigma)], [1 - w, w]),
                     fweights(n))
    end
    for (builder, data) in ((censored_builder, censored_data), (weighted_builder, weighted_data))
        rk = RKBRMI(builder(data))
        names = coordinate_names(rk.model.layout)
        @test brm_output(rk, :y; role=:membership).dims == (length(data.y), 2)
        @test_throws "mixture responses with evidence (censoring, truncation), weights" brm_output_draws(
            rk, zeros(1, length(names)), names; logical=:y, role=:membership)
    end
end

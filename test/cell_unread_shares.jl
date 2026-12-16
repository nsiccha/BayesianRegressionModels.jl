# Exact totals remain evidence when no response reads the cell latent.
# Original report: 0nxputh. Public toy cells only; no fitting or sampling.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random: Xoshiro

const TOY = (; mu=[[10., 20., 5.], [7., 3.]], total=[36., 10.5], w=[.3, -.2])
const SINGLETON = (; mu=[[4.]], total=[4.1], w=[.3])
const BOUNDED = merge(TOY, (; lo=[[1., 2., 1.], [1., .5]]))
const SCALED = merge(TOY, (; frac=TOY.total ./ 36.))

unread_shares(data) = @brm data begin
    s ~ Exponential(1.)
    @plate for i in eachindex(total)
        T::shares(total[i]) .~ LogNormal.(log.(mu[i]) .+ s, .5)
        w[i] ~ Normal(0, s)
    end
end

unread_sampled_total(data) = @brm data begin
    s ~ Exponential(1.)
    tau ~ LogNormal(log(36.), .2)
    @plate for i in eachindex(total)
        T::shares(tau * frac[i]) .~ LogNormal.(log.(mu[i]) .+ s, .5)
        w[i] ~ Normal(0, s)
    end
end

unread_lower_shares(data) = @brm data begin
    s ~ Exponential(1.)
    @plate for i in eachindex(total)
        T::shares(total[i]) .~ truncated.(LogNormal.(log.(mu[i]) .+ s, .5), lo[i], nothing)
        w[i] ~ Normal(0, s)
    end
end

unread_restricted_shares(data) = @brm data begin
    s ~ Exponential(1.)
    @plate for i in eachindex(total)
        T::shares(total[i]) .~ restricted.(LogNormal.(log.(mu[i]) .+ s, .5), lo[i], nothing)
        w[i] ~ Normal(0, s)
    end
end

unused_normalized(data) = @brm data begin
    s ~ Exponential(1.)
    @plate for i in eachindex(total)
        q .~ LogNormal.(log.(mu[i]) .+ s, .5)
        p ~ Dirichlet(mu[i])
        w[i] ~ Normal(0, s)
    end
end

# Independent Helmert matrix, followed by the softmax and total scaling.
# This computes the mathematical map directly, without BRM's coordinate helpers.
function oracle_cell(u, total, lower)
    n = length(u) + 1
    helmert = zeros(n, n - 1)
    for j in 1:n-1
        helmert[1:j, j] .= inv(sqrt(j * (j + 1)))
        helmert[j + 1, j] = -j / sqrt(j * (j + 1))
    end
    z = helmert * u
    logweights = z .- LogExpFunctions.logsumexp(z)
    slack = total - sum(lower)
    values = lower .+ slack .* exp.(logweights)
    logjac = n == 1 ? 0. : sum(logweights) + (n - 1) * log(slack)
    values, logjac
end

function oracle(u, names, data; bounded=false, normalized=true, shares=true, sampled_total=false)
    s = exp(u[coordinate(names, :s)])
    lp = logpdf(Exponential(1.), s) + log(s) + sum(logpdf.(Normal(0, s), data.w))
    tau = sampled_total ? exp(u[coordinate(names, :tau)]) : 1.
    sampled_total && (lp += logpdf(LogNormal(log(36.), .2), tau) + log(tau))
    shares || return lp
    for i in eachindex(data.total)
        n = length(data.mu[i])
        indices = [coordinate(names, Symbol("T.$i.$j")) for j in 1:n-1]
        lower = bounded ? data.lo[i] : zeros(n)
        total = sampled_total ? tau * data.frac[i] : data.total[i]
        values, logjac = oracle_cell(u[indices], total, lower)
        lp += logjac
        for j in 1:n
            law = LogNormal(log(data.mu[i][j]) + s, .5)
            lp += logpdf(law, values[j])
            bounded && normalized && (lp -= logccdf(law, lower[j]))
        end
    end
    lp
end

function check_unread(build, data, label; bounded=false, normalized=true, shares=true, sampled_total=false)
    declaration = build(data)
    rk = check_rk_source_roundtrip(RKBRMI(declaration))
    names = coordinate_names(rk.model.layout)
    # Prepare at a point of the joint geometry. Prior-median initialization
    # for a sampled total is tracked separately in BRM todo 0rg14fd.
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse),
        u0=zeros(length(names)))
    @test length(names) == 1 + sampled_total + (shares ? sum(length.(data.mu) .- 1) : 0)
    sb = SBBRMI(declaration; mod=@__MODULE__, total_groups=())
    folder = mkpath(joinpath(tempdir(), "brm-unread-shares"))
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(folder, "$label.stan"))
    transport = brm_coordinate_transport(rk, sb, String.(BridgeStan.param_unc_names(stan.model)))
    reference = u -> oracle(u, names, data; bounded, normalized, shares, sampled_total)
    n = length(names)
    for u in (zeros(n), fill(.2, n), collect(range(-.3, .4; length=n + 1))[1:n])
        value, gradient = check_consumer_point(problem, u, reference)
        sbvalue, sbgradient = BridgeStan.log_density_gradient(stan.model,
            brm_rk_to_stan(transport, u); propto=false, jacobian=true)
        @test sbvalue ≈ reference(u) atol=2e-10 rtol=2e-11
        @test value ≈ sbvalue atol=2e-10 rtol=2e-11
        @test gradient ≈ brm_stan_to_rk(transport, sbgradient) atol=2e-9 rtol=2e-10
        if shares
            # The original bug kept precisely this likelihood and prior,
            # discarding the additional density and its gradient in s.
            @test !isapprox(value, oracle(u, names, data; shares=false); atol=1e-5)
        end
    end
    @test all(isfinite, BridgeStan.param_constrain(stan.model, zeros(n);
        include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(stan.model, 11)))
    (; rk, sb, stan, transport)
end

@stestset "unread shares: original cells retain total evidence" begin
    check_unread(unread_shares, TOY, "original")
end
@stestset "unread shares: a singleton has density without coordinates" begin
    check_unread(unread_shares, SINGLETON, "singleton")
end
@stestset "unread shares: sampled totals retain their density" begin
    check_unread(unread_sampled_total, SCALED, "sampled_total"; sampled_total=true)
end
@stestset "unread shares: lower-bounded and restricted laws" begin
    check_unread(unread_lower_shares, BOUNDED, "lower"; bounded=true)
    check_unread(unread_restricted_shares, BOUNDED, "restricted"; bounded=true, normalized=false)
end
@stestset "ordinary unread normalized priors still prune" begin
    checked = check_unread(unused_normalized, TOY, "normalized"; shares=false)
    @test coordinate_names(checked.rk.model.layout) == [:s]
end

@stestset "unread plate priors are generated once per cell" begin
    rk = RKBRMI(unused_normalized(TOY))
    bound = rk_bound_plan(rk)
    roles = authored_roles(bound)
    @test coordinate_names(rk.model.layout) == [:s]
    @test all(in(roles.generated), (:q, :p))
    @test BRM._rk_likelihood_reader(rk)([0.0]) ≈ sum(logpdf.(Normal(), TOY.w))
    draw = prepare_generated(bound, (:q, :p))
    values = draw((; s=1.0), Xoshiro(42))
    @test length.(values.q) == length.(TOY.mu)
    @test length.(values.p) == length.(TOY.mu)
    @test all(cell -> all(>(0), cell), values.q)
    @test all(cell -> all(>(0), cell) && sum(cell) ≈ 1, values.p)
    shifted = draw((; s=2.0), Xoshiro(42))
    @test shifted.p == values.p
    @test all(shifted.q[i] ≈ exp(1) .* values.q[i] for i in eachindex(TOY.mu))

    U = [0.0 log(2.0)]
    @test_throws "p, q are generated quantities" rk_draw_values(rk, U, (:p, :s, :q))
    batch = rk_generated_draws(rk, U; seed=42)
    mixed = rk_draw_values(rk, batch, (:p, :s, :q))
    @test mixed.s ≈ [1.0, 2.0]
    @test mixed.q == rk_draw_values(rk, batch, (:q,)).q
    @test mixed.p == rk_draw_values(rk, batch, (:p,)).p
    rng = Xoshiro(42)
    for k in axes(U, 2)
        expected = draw(U[:, k], Xoshiro(rand(rng, UInt64)))
        @test mixed.q[k] == expected.q
        @test mixed.p[k] == expected.p
    end
end

@stestset "a plate of priors needs no observation" begin
    model = @brm begin
        @plate for i in eachindex(mu)
            q .~ LogNormal.(log.(mu[i]), 0.5)
            medians[i] = mu[i]
        end
    end
    rk = RKBRMI(model((; TOY.mu)))
    bound = rk_bound_plan(rk)
    @test isempty(coordinate_names(rk.model.layout))
    @test :q in authored_roles(bound).generated
    q = prepare_generated(bound, (:q,))(Float64[], Xoshiro(12)).q
    @test length.(q) == length.(TOY.mu)
    @test all(cell -> all(>(0), cell), q)
    batch = rk_prior_draws(rk, 2; seed=12)
    draws = rk_draw_values(rk, batch, (:q, :medians))
    @test draws.medians == [TOY.mu, TOY.mu]
    @test draws.q[1] != draws.q[2]
    @test draws.q == rk_draw_values(rk, batch, (:q,)).q
end

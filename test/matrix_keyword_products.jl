using Test, Logging, Distributions, BayesianRegressionModels, StanBlocks
import BridgeStan, ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
import LinearAlgebra
using DifferentiationInterface: AutoEnzyme

include(joinpath(@__DIR__, "..", "examples", "EpiRenewal", "src", "EpiRenewal.jl"))
using .EpiRenewal: renewal, redistributed_renewal, delay

# Co-report 135f8a46: all three spellings used to emit X .* I. The literal
# contains computed columns; every renewal overload also has a keyword default.
const literal_product = @brm begin
    a ~ Normal(0, 1)
    seed = exp(a + 2.0)
    I = vcat(seed, renewal(gen, R, [seed]; pop=N))
    mu = X * I
    y .~ Normal.(mu, 1)
end
const fill_product = @brm begin
    a ~ Normal(0, 1)
    seed = exp(a + 2.0)
    I = vcat(seed, renewal(gen, R, fill(seed, 1); pop=N))
    mu = X * I
    y .~ Normal.(mu, 1)
end
const data_product = @brm begin
    a ~ Normal(0, 1)
    I = exp(a) .* renewal(gen, R, past; pop=N)
    mu = X * I
    y .~ Normal.(mu, 1)
end
const direct_product = @brm begin
    a ~ Normal(0, 1)
    y .~ Normal.(X * renewal(gen, R .* exp(a), past; pop=N), 1)
end
const default_product = @brm begin
    a ~ Normal(0, 1)
    I = renewal(gen, R .* exp(a), past)
    mu = X * I
    y .~ Normal.(mu, 1)
end
const delayed_product = @brm begin
    a ~ Normal(0, 1)
    I = renewal(gen, R .* exp(a), past; pop=N)
    onsets = delay(pmf, I, no_past)
    deaths = exp(a) .* delay(pmf, onsets, no_past)
    mu = X * deaths
    y .~ Normal.(mu, 1)
end
const nested_product = @brm begin
    a ~ Normal(0, 1)
    mu = X * delay(pmf, renewal(gen, R .* exp(a), past; pop=N), no_past)
    y .~ Normal.(mu, 1)
end
const function_product = @brm begin
    a ~ Normal(0, 1)
    I = renewal(R .* exp(a), past, 3; pop=N) do s
        gen[s]
    end
    mu = X * I
    y .~ Normal.(mu, 1)
end
const patch_product = @brm begin
    a ~ Normal(0, 1)
    I = renewal(gen, R .* exp(a), past; pop=N)
    mu = X * I
    y .~ Normal.(mu, 1)
end
const coupled_product = @brm begin
    a ~ Normal(0, 1)
    I = renewal(gen, R .* exp(a), past, mixing; pop=N)
    mu = X * I
    y .~ Normal.(mu, 1)
end
const redistributed_product = @brm begin
    a ~ Normal(0, 1)
    I = redistributed_renewal(gen, R .* exp(a), past, flows, share; pop=N)
    mu = X * I
    y .~ Normal.(mu, 1)
end

# Independent finite-pool process, at higher precision and with the direct
# mass-balance equations S_t = S_(t-1) - I_t. The production implementation
# stabilizes these using expm1 and an exponential update instead.
# With `flows` and `share`, each origin's transmission R * force, a share of it exported along
# the columns of `flows` (`redistributed_renewal`), as the snag that asked for it wrote it.
function renewal_reference(gen, R, history, population; mixing=nothing, flows=nothing, share=nothing)
    setprecision(BigFloat, 256) do
        past = history isa AbstractVector ? reshape(history, :, 1) : history
        H, P = size(past)
        T = length(R) ÷ P
        rates = reshape(big.(R), T, P)
        pools = big.(population isa Number ? fill(population, P) : population)
        K = isnothing(mixing) ? Matrix{BigFloat}(LinearAlgebra.I, P, P) : big.(mixing)
        exported = isnothing(share) ? zeros(BigFloat, T, P) : reshape(big.(share), T, P)
        F = isnothing(flows) ? zeros(BigFloat, P, P) : big.(flows)
        incidence = zeros(BigFloat, T, P)
        left = [max(pools[g] - sum(big.(past[:, g])), 0) for g in 1:P]
        day(t, g) = t > 0 ? incidence[t, g] : H + t > 0 ? big(past[H + t, g]) : big(0)
        for t in 1:T
            force = [sum(big(gen[s]) * day(t - s, g) for s in eachindex(gen)) for g in 1:P]
            for g in 1:P
                pressure = isnothing(flows) ? rates[t, g] * sum(K[g, h] * force[h] for h in 1:P) :
                    (1 - exported[t, g] * sum(F[p, g] for p in 1:P)) * rates[t, g] * force[g] +
                    sum(exported[t, h] * F[g, h] * rates[t, h] * force[h] for h in 1:P if h != g)
                incidence[t, g] = isinf(pools[g]) ? clamp(pressure, 0, big(1e15)) :
                    left[g] * (1 - exp(-max(pressure / pools[g], 0)))
                left[g] -= incidence[t, g]
            end
        end
        Float64.(vec(incidence))
    end
end
delay_reference(q, series) =
    [sum(q[d] * series[t - d + 1] for d in 1:min(t, length(q))) for t in eachindex(series)]

const keyword_data = (; gen=[0.5, 0.3, 0.2], R=[1.2, 1.1, 1.0, 0.9, 0.8],
    N=1000.0, past=[7.0], pmf=[0.5, 0.3, 0.2], no_past=Float64[],
    X=[1.0 1 0 0 0; 0 0 1 1 0; 0 0 0 0 1], y=[10.0, 12.0, 9.0])
const seed_data = merge(keyword_data, (; X=[1.0 1 0 0 0 0; 0 0 1 1 0 0; 0 0 0 0 1 1]))
const patch_data = merge(keyword_data, (; R=vcat(keyword_data.R, 0.9 .* keyword_data.R),
    past=[7.0 11.0], N=[120.0, 180.0], mixing=[0.8 0.2; 0.3 0.7],
    X=[1.0 1 0 0 0 1 0 0 0 0; 0 0 1 1 0 0 1 1 0 0; 0 0 0 0 1 0 0 0 1 1]))
# flows[p, q]: the part of origin q's exports that lands in p; share: each origin's daily share
const redistributed_data = merge(patch_data, (; flows=[0.0 0.6; 1.0 0.0],
    share=[0.1, 0.2, 0.3, 0.4, 0.5, 0.3, 0.3, 0.2, 0.2, 0.1]))

# Both construction steps probe the operator. Read the result in the same
# function, before returning to top level could make a new method visible.
function build_function_product(data)
    world = Base.get_world_counter()
    model = function_product(data)
    @test Base.get_world_counter() == world
    sb = SBBRMI(model; mod=@__MODULE__)
    @test Base.get_world_counter() == world
    (; code=stan_code(sb), data=StanBlocks.stan_data(sb.model))
end

@testset "a function argument needs no new method to size a matrix product" begin
    first_build = build_function_product(keyword_data)
    @test first_build == build_function_product(keyword_data)
    @test first_build.data[:gen] == keyword_data.gen
    # An unknown shape would defer this error until evaluation.
    @test_throws "a right operand with 4 rows" function_product(
        merge(keyword_data, (; X=zeros(3, 4))))

    # A function can also occupy a keyword slot. The vector and matrix
    # overloads size their result from R, without calling the captured rule.
    for (rates, past, body) in (
            (keyword_data.R, keyword_data.past, :((x, used, day) -> x * gain)),
            (reshape(patch_data.R, :, 2), patch_data.past, :((x, used, day, g) -> x * gain[g])))
        rule = BayesianRegressionModels._BRMInlineBody(body, @__MODULE__)
        world = Base.get_world_counter()
        dims = BayesianRegressionModels._brm_stan_return_shape(
            renewal, (keyword_data.gen, rates, past); infect=rule)
        @test Base.get_world_counter() == world
        @test dims == size(rates)
    end
end

seed_series(a, d) = vcat(exp(a + 2), renewal_reference(d.gen, d.R, [exp(a + 2)], d.N))
scaled_series(a, d) = exp(a) .* renewal_reference(d.gen, d.R, d.past, d.N)
renewal_series(a, d) = renewal_reference(d.gen, d.R .* exp(a), d.past, d.N)
default_series(a, d) = renewal_reference(d.gen, d.R .* exp(a), d.past, Inf)
delayed_series(a, d) = exp(a) .* delay_reference(d.pmf, delay_reference(d.pmf, renewal_series(a, d)))
coupled_series(a, d) = renewal_reference(d.gen, d.R .* exp(a), d.past, d.N; mixing=d.mixing)
redistributed_series(a, d) =
    renewal_reference(d.gen, d.R .* exp(a), d.past, d.N; flows=d.flows, share=d.share)
keyword_target(a, d, series) = logpdf(Normal(), a) + sum(logpdf.(Normal.(d.X * series(a, d), 1), d.y))

function check_keyword_target(logdensity, gradient, data, series)
    for a in (0.0, -0.3, 0.4)
        @test logdensity([a]) ≈ keyword_target(a, data, series) atol=1e-8 rtol=1e-10
    end
    a, h = 0.2, 1e-5
    value, grad = gradient([a])
    @test value ≈ keyword_target(a, data, series) atol=1e-8 rtol=1e-10
    expected = (keyword_target(a + h, data, series) - keyword_target(a - h, data, series)) / (2h)
    @test only(grad) ≈ expected atol=2e-5 rtol=2e-5
end
function check_keyword_rk(rk, data, series)
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    @test LogDensityProblems.dimension(problem) == 1
    check_keyword_target(u -> LogDensityProblems.logdensity(problem, u),
        u -> LogDensityProblems.logdensity_and_gradient(problem, u), data, series)
end

const keyword_cases = (
    (:literal, literal_product, seed_data, seed_series),
    (:fill, fill_product, seed_data, seed_series),
    (:data, data_product, keyword_data, scaled_series),
    (:direct, direct_product, keyword_data, renewal_series),
    (:default, default_product, keyword_data, default_series),
    (:delayed, delayed_product, keyword_data, delayed_series),
    (:nested, nested_product, keyword_data, (a, d) -> delay_reference(d.pmf, renewal_series(a, d))),
    (:function_kernel, function_product, keyword_data, renewal_series),
    (:patches, patch_product, patch_data, renewal_series),
    (:coupled, coupled_product, patch_data, coupled_series),
    (:redistributed, redistributed_product, redistributed_data, redistributed_series),
)

@testset "matrix products after keyword operators: $label" for (label, builder, data, series) in keyword_cases
    model = @test_logs min_level=Logging.Warn builder(data)
    rk, sb = RKBRMI(model), SBBRMI(model; mod=@__MODULE__)
    for source in (rkppl_source(rk; part=:main), stan_code(sb))
        @test occursin("X *", source)
        @test !occursin("X .*", source)
    end
    check_keyword_rk(rk, data, series)
    # A square replay retains the product chosen by the rectangular fit.
    n = size(data.X, 2)
    replay = merge(data, (; X=Matrix{Float64}(LinearAlgebra.I, n, n), y=collect(1.0:n)))
    check_keyword_rk(reprocess(rk, replay), replay, series)
    mktempdir() do dir
        stan = stan_instantiate(sb; path=joinpath(dir, "keyword_product.stan")).model
        check_keyword_target(u -> BridgeStan.log_density(stan, u; propto=false),
            u -> BridgeStan.log_density_gradient(stan, u; propto=false), data, series)
        if label === :literal
            replay_stan = stan_instantiate(reprocess(sb, replay);
                path=joinpath(dir, "keyword_product.stan")).model
            check_keyword_target(u -> BridgeStan.log_density(replay_stan, u; propto=false),
                u -> BridgeStan.log_density_gradient(replay_stan, u; propto=false), replay, series)
        end
    end
end

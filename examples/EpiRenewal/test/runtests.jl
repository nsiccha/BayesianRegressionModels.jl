# Run from the repository root with BRM's test environment; no sampling:
#   julia --startup-file=no --project=test examples/EpiRenewal/test/runtests.jl
#
# The regression target is the documentation page "Epidemic renewal models": its three models are
# written by hand as Stan functions in research/epi_renewal/renewal.jl and were fitted and checked
# against simulated truth there. The same models spelled with this package's operators must be the
# SAME posterior: same dimension, and the same log density and gradient at arbitrary points. A model
# with the same density needs no second fit.

using Test, Random
using BayesianRegressionModels, StanBlocks
using Distributions: Normal, LogNormal, Gamma, Beta, Exponential, Uniform
import LogDensityProblems, BridgeStan, Distributions

include(joinpath(@__DIR__, "..", "src", "EpiRenewal.jl"))
using .EpiRenewal

# the page's source: data, hand-written models and its `build`
module Page
include(joinpath(@__DIR__, "..", "..", "..", "research", "epi_renewal", "renewal.jl"))
end

build(brmi; held_out=()) = StanBlocks.stan_instantiate(SBBRMI(brmi; mod=@__MODULE__, held_out).model)
function same_posterior(package_problem, page_problem; seeds=1:3, rtol=1e-8)
    dimension = LogDensityProblems.dimension(page_problem)
    @test LogDensityProblems.dimension(package_problem) == dimension
    for seed in seeds
        q = 0.1 .* randn(Xoshiro(seed), dimension)
        lp_page, grad_page = LogDensityProblems.logdensity_and_gradient(page_problem, q)
        lp, grad = LogDensityProblems.logdensity_and_gradient(package_problem, q)
        @test isfinite(lp) && all(isfinite, grad)
        @test isapprox(lp, lp_page; rtol)
        @test isapprox(grad, grad_page; rtol=1e-6)
    end
end

# ── the page's models in the package's spelling (also shown on the page) ───────
const page = Page
include(joinpath(@__DIR__, "..", "models.jl"))
include(joinpath(@__DIR__, "..", "shared_delay.jl"))   # its data; the fit runs as a script

@testset "censored_pmf" begin
    # BayesianRegressionModels' closed form, re-exported; the page computes the
    # same masses by a 400-point quadrature.
    @test censored_pmf === BayesianRegressionModels.censored_pmf
    pmf = censored_pmf(LogNormal(1.5, 0.5); D=15)
    @test length(pmf) == 15 && sum(pmf) ≈ 1
    @test pmf ≈ Page.reporting_pmf() rtol = 1e-5
    gen = censored_pmf(Gamma(6.5, 0.62); D=14, drop_zero=true)
    @test length(gen) == 13 && sum(gen) ≈ 1
    @test gen ≈ Page.generation_pmf() rtol = 1e-5
    # A delay without a closed form takes this package's quadrature method.
    exponential = censored_pmf(Exponential(3.0); D=10)
    @test length(exponential) == 10 && sum(exponential) ≈ 1
    @test exponential ≈ censored_pmf(Gamma(1.0, 3.0); D=10) rtol = 1e-5
    @test_throws ArgumentError censored_pmf(LogNormal(1.5, 0.5); D=0)
end

@testset "epi_frame: the row-order contract" begin
    shuffled = (; day=[2, 1, 2, 1, 3, 3], patch=["b", "b", "a", "a", "a", "b"], cases=[22, 21, 12, 11, 13, 23])
    frame = epi_frame(shuffled; time=:day, by=:patch)
    @test frame.patch == ["a", "a", "a", "b", "b", "b"]
    @test frame.day == [1, 2, 3, 1, 2, 3]
    @test frame.cases == [11, 12, 13, 21, 22, 23]
    @test epi_frame((; day=[3, 1, 2], cases=[3, 1, 2]); time=:day).cases == [1, 2, 3]
    @test_throws "more than one row" epi_frame((; day=[1, 1, 2], patch=["a", "a", "a"]); time=:day, by=:patch)
    @test_throws "does not cover the same" epi_frame((; day=[1, 2, 3, 1, 2], patch=["a", "a", "a", "b", "b"]); time=:day, by=:patch)
    @test_throws "not equally spaced" epi_frame((; day=[1, 2, 4]); time=:day)
    @test_throws "one entry per row" epi_frame((; day=[1, 2, 3], gen_pmf=[0.5, 0.5]); time=:day)
    @test_throws "no column `week`" epi_frame((; day=[1, 2, 3]); time=:week)
    # the page's six-patch frame already satisfies the contract: sorting it changes nothing
    patches = Page.renewal_patch_data()
    rows = (; time=patches.time, week=patches.week, patch=patches.patch, cases=patches.cases,
              observed=patches.observed, seed_mean=patches.seed_mean)
    @test epi_frame(rows; time=:time, by=:patch) == rows
end

@testset "reporting delay: BayesianRegressionModels' family is the page's" begin
    data = Page.reporting_delay_data()
    same_posterior(build(epirenewal_delay_model(data)), Page.build(Page.reporting_delay_model(data)).problem)
end

@testset "one population: renewal + delay are the page's hand-written recursion" begin
    data = Page.renewal_single_data()
    page_problem = Page.build(Page.renewal_single_model(data)).problem
    same_posterior(build(epirenewal_single_model(data)), page_problem)
    # kernels given as functions of the lag (do blocks reading data vectors): the same posterior again
    same_posterior(build(epirenewal_single_model_functions(data)), page_problem)
    # a forecast is a row mask, exactly as on the page
    masked = Page.renewal_single_data(; observed_through=42)
    same_posterior(build(epirenewal_single_model(masked)), Page.build(Page.renewal_single_model(masked)).problem)
    # prior-only build: same model, response column omitted -> fixed_param, dim 0
    prior_data = (; time=data.time, observed=data.observed,
                    gen_pmf=data.gen_pmf, delay_pmf=data.delay_pmf)
    @test LogDensityProblems.dimension(build(epirenewal_single_model(prior_data))) == 0
end

@testset "six coupled patches: gravity mixing and per-patch seeds" begin
    data = Page.renewal_patch_data()
    same_posterior(build(epirenewal_patch_model(data)), Page.build(Page.renewal_patch_model(data)).problem; seeds=1:2)
end

@testset "a delay distribution estimated inside the renewal model" begin
    data = Page.renewal_single_data()
    problem = build(epirenewal_estimated_delay_model(data))
    @test LogDensityProblems.dimension(problem) == 61               # the page's 59 + mu_delay + sigma_delay
    names = BridgeStan.param_unc_names(problem.model)
    q = 0.1 .* randn(Xoshiro(5), 61)
    q[findfirst(==("mu_delay"), names)] = 1.5                        # unconstrained
    q[findfirst(==("sigma_delay"), names)] = log(0.5)                # lower = 0: log transform
    lp, grad = LogDensityProblems.logdensity_and_gradient(problem, q)
    @test isfinite(lp) && all(isfinite, grad)
    @test grad[findfirst(==("mu_delay"), names)] != 0               # the counts inform the delay
    # at the true delay parameters the sampled masses reproduce the data-vector model's expected cases
    # (closed-form masses in Stan vs 400-point quadrature in Julia: equal to quadrature accuracy)
    reference = build(epirenewal_single_model(data))
    reference_names = BridgeStan.param_unc_names(reference.model)
    q_reference = [q[findfirst(==(name), names)] for name in reference_names]
    expected(problem_, q_) = begin
        all_names = BridgeStan.param_names(problem_.model; include_tp=true)
        values = BridgeStan.param_constrain(problem_.model, q_; include_tp=true)
        values[[startswith(name, "Y.") for name in all_names]]
    end
    Y_sampled, Y_data = expected(problem, q), expected(reference, q_reference)
    @test length(Y_sampled) == 56
    @test isapprox(Y_sampled, Y_data; rtol=1e-4)

    # masses given as a function of the lag that reads a sampled parameter: the
    # expected cases of the data-vector model with the same masses
    geometric = build(epirenewal_geometric_delay_model(data))
    names = BridgeStan.param_unc_names(geometric.model)
    q = 0.1 .* randn(Xoshiro(6), length(names))
    p = 0.3
    q[findfirst(==("p_delay"), names)] = log(p / (1 - p))
    masses = [p * (1 - p)^d for d in 0:14] ./ (1 - (1 - p)^15)
    reference = build(epirenewal_single_model(merge(data, (; delay_pmf=masses))))
    q_reference = [q[findfirst(==(name), names)] for name in BridgeStan.param_unc_names(reference.model)]
    @test expected(geometric, q) ≈ expected(reference, q_reference)
end

# ── the same operators and families on ReactiveKernels (RKBRMI) ──────────────────
# src/rk.jl reimplements every Stan function above as a ReactiveKernels graph. The reference is
# the same BRMI compiled to Stan: equal log density and gradient at the same coordinates
# (`brm_coordinate_transport` maps RK's onto Stan's). The JAX module of each program
# (`jax_source`) must equal the native RK program; `RK_JAX_PYTHON` names a Python with jax.
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsJAX, ReactiveKernelsCpp, Enzyme
using DifferentiationInterface: AutoEnzyme
import Libdl
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "..", "..", "..", "test", "jax_module_driver.jl"))

function same_posterior_rk(brmi; seeds=1:3)
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    stan = StanBlocks.stan_instantiate(sb.model)
    rk = RKBRMI(brmi)
    problem = BRM.rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    transport = BRM.brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
    n = length(transport)
    @test LogDensityProblems.dimension(problem) == n == LogDensityProblems.dimension(stan)
    for seed in seeds
        u = 0.1 .* randn(Xoshiro(seed), n)
        lp, grad = LogDensityProblems.logdensity_and_gradient(problem, u)
        stan_lp, stan_grad = BridgeStan.log_density_gradient!(stan.model,
            BRM.brm_rk_point_to_stan(transport, u), zeros(n); propto=false, jacobian=true)
        @test lp ≈ stan_lp + transport.logdensity_offset rtol=1e-12
        @test grad ≈ BRM.brm_stan_gradient_to_rk(transport, u, stan_grad) rtol=1e-10 atol=1e-10
    end
    rk, problem
end

function same_jax_module(rk, problem; seeds=1:2,
        forms=(BRM_JAX_DENSITY_FORMS..., "constrain_jit"))
    src = jax_source(rk.model, BRM.rk_bound_plan(rk))
    @test src isa JAXSource
    brm_jax_require_python() || return
    n = LogDensityProblems.dimension(problem)
    us = [0.1 .* randn(Xoshiro(seed), n) for seed in seeds]
    run = brm_jax_run(src, [BRM.rk_bound_data(rk, src)], [us]; forms)
    for (j, u) in enumerate(us)
        lp, grad = LogDensityProblems.logdensity_and_gradient(problem, u)
        point = run.datasets[1]["points"][j]
        @test point["log_density"]["eager"] ≈ lp rtol=1e-12
        @test point["log_density"]["jit"] ≈ lp rtol=1e-12
        @test vec(collect(point["grad"])) ≈ grad rtol=1e-10 atol=1e-10
    end
end

@testset "RKBRMI: the reporting-delay family" begin
    same_jax_module(same_posterior_rk(epirenewal_delay_model(Page.reporting_delay_data()))...)
end

@testset "RKBRMI: one population (growth-rate seeding, renewal, delay, counts)" begin
    same_jax_module(same_posterior_rk(epirenewal_single_model(Page.renewal_single_data()))...)
end

@testset "RKBRMI: six coupled patches" begin
    same_jax_module(same_posterior_rk(epirenewal_patch_model(Page.renewal_patch_data()))...; seeds=1:1)
end

# One declaration, two kinds of data, one sampled delay (`shared_delay.jl`): the
# line list observes it through BRM's censored-delay family and its daily masses
# (`censored_pmf` in an assignment) convolve four zones' infections. Stan and
# RKBRMI are one posterior, the RK program's JAX module equals it, and both
# halves read the same draw of the delay.
@testset "line lists and counts share one sampled delay, four zones" begin
    data = shared_delay_data()
    @test length(data.report_delay) < length(data.cases)          # the two halves have their own rows
    rk, problem = same_posterior_rk(epirenewal_shared_delay_model(data); seeds=1:2)
    values = prepare_query(rk.model, BRM.rk_bound_plan(rk), (:mu_delay, :sigma_delay, :delay_pmf))
    for seed in 1:2
        mu, sigma, pmf = Base.invokelatest(values, 0.3 .* randn(Xoshiro(seed), LogDensityProblems.dimension(problem)))
        @test pmf ≈ censored_pmf(LogNormal(mu, sigma); D=15) rtol=1e-12
    end
    same_jax_module(rk, problem; seeds=1:2)
end

@testset "RKBRMI: kernels given as `do` bodies" begin
    # BRM passes each `do` body to its operator as a lambda. Until the ReactiveKernels that
    # BRM 0.2.527 pins, RKPPL read a lambda argument's parameter (`s`) as a model name
    # (`ContractValidationError: assignment references unknown name s`). Both models now
    # build, and their RK posterior is the Stan one. From ReactiveKernels 0.1.611 on (BRM
    # 0.2.528 pins 0.1.613), `jax_source` translates the lambda, a data-only one (`s ->
    # gen_pmf[s]`) and one reading parameters (`d -> …p_delay…`) alike: the JAX module is
    # the native program.
    data = Page.renewal_single_data()
    for model in (epirenewal_single_model_functions, epirenewal_estimated_delay_model,
            epirenewal_geometric_delay_model)
        same_jax_module(same_posterior_rk(model(data); seeds=1:2)...)
    end
end

# ── a finite susceptible pool: `renewal(...; pop)` ───────────────────────────────
# The reference is the process as the snag that asked for it wrote it, in 256-bit BigFloat and
# without the operators' stabilisation (`1 - exp(-x)` and `S - I` where the operators take
# `expm1` and `S * exp(-x)`): for a pool `pop`, generation masses `g` and the seeded `past`,
#     S_0 = max(pop - sum(past), 0),  x_t = max(R_t * sum_s g_s I_{t-s} / pop, 0),
#     I_t = S_{t-1} * (1 - exp(-x_t)),  S_t = S_{t-1} - I_t,
# patch by patch with the force mixed by K. `pop = Inf` is the plain renewal.
function pooled_reference(gen, R, past::AbstractMatrix, K, pop)
    setprecision(BigFloat, 256) do
        H, P = size(past)
        T = length(R) ÷ P
        Rm, I = reshape(big.(R), T, P), zeros(BigFloat, T, P)
        pools = big.(pop isa Number ? fill(pop, P) : pop)
        S = [isinf(pools[g]) ? big(0.0) : max(pools[g] - sum(big.(past[:, g])), 0) for g in 1:P]
        day(t, h) = t >= 1 ? I[t, h] : (H + t >= 1 ? big(past[H + t, h]) : big(0.0))
        for t in 1:T
            force = [sum(big(gen[s]) * day(t - s, h) for s in eachindex(gen)) for h in 1:P]
            for g in 1:P
                pressure = Rm[t, g] * sum(K[g, h] * force[h] for h in 1:P)
                if isinf(pools[g])
                    I[t, g] = clamp(pressure, 0, big(1e15))
                else
                    I[t, g] = S[g] * (1 - exp(-max(pressure / pools[g], 0)))
                    S[g] -= I[t, g]
                end
            end
        end
        Float64.(vec(I))
    end
end
pooled_reference(gen, R, past::AbstractVector, pop) =
    pooled_reference(gen, R, reshape(past, :, 1), ones(1, 1), pop)
pooled_reference(gen, R, past::AbstractMatrix, pop) =
    pooled_reference(gen, R, past, [g == h ? 1.0 : 0.0 for g in axes(past, 2), h in axes(past, 2)], pop)

# R and the seeded past as data, so each backend's infections are the operator's alone: R is
# scaled by `exp(scale)` with `scale` the one coordinate, which at `scale = 0` is R exactly and
# makes `I` a model value (Stan's transformed parameter `I`, RK's value of `I`).
module PooledModels
using BayesianRegressionModels, StanBlocks
using Distributions: Normal
using ..EpiRenewal
single(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past; pop = pool)
    y .~ Normal.(I, 1.0)
end
single_function(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(R .* exp(scale), past, 13; pop = pool) do s
        gen_pmf[s]
    end
    y .~ Normal.(I, 1.0)
end
unpooled(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past)
    y .~ Normal.(I, 1.0)
end
independent(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past; pop = pool)
    y .~ Normal.(I, 1.0)
end
coupled(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past, mixing; pop = pool)
    y .~ Normal.(I, 1.0)
end
end
function values_both(brmi, name)
    stan = build(brmi)
    @test LogDensityProblems.dimension(stan) == 1
    names = BridgeStan.param_names(stan.model; include_tp=true)
    stan_value = BridgeStan.param_constrain(stan.model, [0.0]; include_tp=true)[startswith.(names, "$name.")]
    rk = RKBRMI(brmi)
    query = prepare_query(rk.model, BRM.rk_bound_plan(rk), (name,))
    stan_value, Base.invokelatest(query, [0.0])
end
infections_both(brmi) = values_both(brmi, :I)

@testset "a finite susceptible pool: the operators are the reference process" begin
    page_data = Page.renewal_single_data()
    gen = Float64.(page_data.gen_pmf)
    T = 60
    R = 1.6 .+ 0.4 .* sin.((1:T) ./ 9)
    past = 20.0 .* exp.(0.1 .* (-13:0))
    base = (; time=collect(1:T), y=zeros(T), gen_pmf=gen, R, past)
    plain = pooled_reference(gen, R, past, Inf)
    for pool in (5e3, 1e15, sum(past) + 1.0, 0.5 * sum(past), Inf)
        data = merge(base, (; pool))
        reference = pooled_reference(gen, R, past, pool)
        for model in (PooledModels.single, PooledModels.single_function)
            stan_I, rk_I = infections_both(model(data))
            @test stan_I ≈ reference rtol = 1e-12
            @test rk_I ≈ reference rtol = 1e-12
        end
        if isfinite(pool)
            @test sum(past) + sum(reference) <= pool * (1 + 1e-12) || pool < sum(past)
        end
    end
    # the pool bites: half the plain epidemic's size takes a visible share off its last day
    reference = pooled_reference(gen, R, past, 0.5 * sum(plain))
    @test reference[end] < 0.5 * plain[end]
    # a pool too large to bite (above, a share near 1e-11, exact where `1 - exp(-x)` in Float64
    # keeps about five digits of it) is the plain renewal
    stan_I, rk_I = infections_both(PooledModels.single(merge(base, (; pool=1e15))))
    @test stan_I ≈ plain rtol = 1e-8
    @test rk_I ≈ plain rtol = 1e-8
    # no pool (`Inf`) is the plain renewal exactly, and so is omitting it
    stan_plain, rk_plain = infections_both(PooledModels.unpooled(merge(base, (; pool=Inf))))
    stan_inf, rk_inf = infections_both(PooledModels.single(merge(base, (; pool=Inf))))
    @test stan_inf == stan_plain && rk_inf == rk_plain
    # a pressure that overflows the plain renewal takes what is left of the pool
    hot = merge(base, (; R=fill(1e8, T), pool=1e6))
    stan_I, rk_I = infections_both(PooledModels.single(hot))
    @test all(isfinite, rk_I) && all(>=(0), rk_I) && all(isfinite, stan_I)
    @test sum(rk_I) ≈ 1e6 - sum(past) rtol = 1e-12
    @test stan_I ≈ rk_I rtol = 1e-12

    # patches: one pool each, or one size for all; independent and gravity-coupled
    patch_page = Page.renewal_patch_data()
    P = length(patch_page.pop)
    Rp = vec(1.4 .+ 0.3 .* sin.((1:T) ./ 7 .+ (1:P)' ./ 2))
    pasts = 10.0 .* exp.(0.1 .* (-13:0)) .* (1:P)'
    mixing = [g == h ? 0.7 : 0.3 / (P - 1) for g in 1:P, h in 1:P]
    for pool in ([4e3 * g for g in 1:P], 3e4, [isodd(g) ? Inf : 3e3 for g in 1:P])
        data = (; time=repeat(1:T; outer=P), y=zeros(T * P), gen_pmf=gen, R=Rp, past=pasts, mixing, pool)
        independent = pooled_reference(gen, Rp, pasts, pool)
        stan_I, rk_I = infections_both(PooledModels.independent(data))
        @test stan_I ≈ independent rtol = 1e-12
        @test rk_I ≈ independent rtol = 1e-12
        coupled = pooled_reference(gen, Rp, pasts, mixing, pool)
        stan_I, rk_I = infections_both(PooledModels.coupled(data))
        @test stan_I ≈ coupled rtol = 1e-12
        @test rk_I ≈ coupled rtol = 1e-12
    end
end

# A pool in the page's models: the same posterior on Stan and RK (Enzyme reverse mode), and the
# RK program's JAX module equals it. The pools are small enough to bite at the test points.
function epirenewal_pooled_single_model(data)
    @brm data begin
        log_I0  ~ Normal(log(50.0), 0.5)
        cluster ~ Normal(0.0, 0.1; lower=0.0)
        log_R   ~ 1 + rw(time)
        effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
        sd(:, rw(time)) ~ Normal(0.0, 0.05)
        past    = seeded_history(log_I0, exp.(log_R), gen_pmf, 14)
        I       = renewal(gen_pmf, exp.(log_R), past; pop = N)
        Y       = delay(delay_pmf, I, past)
        cases   ~ nb_cases(Y, cluster, observed)
    end
end
function epirenewal_pooled_function_model(data)
    @brm data begin
        log_I0  ~ Normal(log(50.0), 0.5)
        cluster ~ Normal(0.0, 0.1; lower=0.0)
        log_R   ~ 1 + rw(time)
        effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
        sd(:, rw(time)) ~ Normal(0.0, 0.05)
        past    = seeded_history(log_I0, exp.(log_R), gen_pmf, 14)
        I       = renewal(exp.(log_R), past, 13; pop = N) do s
            gen_pmf[s]
        end
        Y       = delay(delay_pmf, I, past)
        cases   ~ nb_cases(Y, cluster, observed)
    end
end
function epirenewal_pooled_patch_model(data)
    @brm data begin
        gamma   ~ Normal(1.5, 0.5; lower=0.0)
        cluster ~ Normal(0.0, 0.1; lower=0.0)
        log_R   ~ 1 + rw(time) + cdar(week; by=patch, cor=C)
        effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
        sd(:, rw(time)) ~ Normal(0.0, 0.05)
        sd(:, cdar(week)) ~ Normal(0.0, 0.2)
        ar(:, cdar(week)) ~ Normal(0.8, 0.1)
        log_I0  ~ 0 + offset(seed_mean) + factor(patch)
        effect(log_I0, patch) ~ Normal(0.0, 0.5)
        seeds   = per_patch(log_I0, pop)
        mixing  = gravity(pop, dist_flat, gamma)
        past    = seeded_history(seeds, exp.(log_R), gen_pmf, 14)
        I       = renewal(gen_pmf, exp.(log_R), past, mixing; pop = pool)
        Y       = delay(delay_pmf, I, past)
        cases   ~ nb_cases(Y, cluster, observed)
    end
end

@testset "RKBRMI: a finite susceptible pool is Stan's posterior" begin
    data = merge(Page.renewal_single_data(), (; N=300.0))
    for model in (epirenewal_pooled_single_model, epirenewal_pooled_function_model)
        same_jax_module(same_posterior_rk(model(data); seeds=1:2)...)
    end
    patches = Page.renewal_patch_data()
    pool = [200.0 * g for g in eachindex(patches.pop)]
    # Every form of this module has to run in Python, not only the compared ones.
    same_jax_module(same_posterior_rk(epirenewal_pooled_patch_model(merge(patches, (; pool))); seeds=1:1)...;
        seeds=1:1, forms=BRM_JAX_FORMS)
end

# ── the model's own rule for a day's infections: `renewal(...; infect)` ──────────────
# The reference is EpiNow2's depletion as the snag that asked for it wrote it, in 256-bit BigFloat:
# with x_t the day's pressure and C the infections so far (the seeded past included), a depleted day
#     S = max(N - C, floor),  I_t = S * max(1 - exp(-x_t / S), 0),
# and any other day I_t = x_t. `use_pop` 0 depletes no day, 1 the last `future_time` days, 2 all.
function ruled_reference(gen, R, past::AbstractMatrix, K, N, floor, use_pop, future_time)
    setprecision(BigFloat, 256) do
        H, P = size(past)
        T = length(R) ÷ P
        Rm, I = reshape(big.(R), T, P), zeros(BigFloat, T, P)
        pops = big.(N isa Number ? fill(N, P) : N)
        day(t, h) = t >= 1 ? I[t, h] : (H + t >= 1 ? big(past[H + t, h]) : big(0.0))
        for t in 1:T
            force = [sum(big(gen[s]) * day(t - s, h) for s in eachindex(gen)) for h in 1:P]
            for g in 1:P
                x = Rm[t, g] * sum(K[g, h] * force[h] for h in 1:P)
                S = max(pops[g] - sum(big.(past[:, g])) - sum(I[1:(t - 1), g]; init=big(0.0)), big(floor))
                depleted = use_pop == 2 || (use_pop == 1 && t > T - future_time)
                I[t, g] = depleted ? S * max(1 - exp(-x / S), 0) : x
            end
        end
        Float64.(vec(I))
    end
end
ruled_reference(gen, R, past::AbstractVector, law...) =
    ruled_reference(gen, R, reshape(past, :, 1), ones(1, 1), law...)

module RuledModels
using BayesianRegressionModels, StanBlocks
using Distributions: Normal
using ..EpiRenewal
single(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past; infect = (x, used, day) -> begin
        left = max(population - used, pop_floor)
        use_pop == 2 || (use_pop == 1 && day > n_time - future_time) ? left * max(-expm1(-x / left), 0.0) : x
    end)
    y .~ Normal.(I, 1.0)
end
single_function(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(R .* exp(scale), past, 13; infect = (x, used, day) -> begin
        left = max(population - used, pop_floor)
        use_pop == 2 || (use_pop == 1 && day > n_time - future_time) ? left * max(-expm1(-x / left), 0.0) : x
    end) do s
        gen_pmf[s]
    end
    y .~ Normal.(I, 1.0)
end
independent(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past; infect = (x, used, day, g) -> begin
        left = max(population[g] - used, pop_floor)
        use_pop == 2 || (use_pop == 1 && day > n_time - future_time) ? left * max(-expm1(-x / left), 0.0) : x
    end)
    y .~ Normal.(I, 1.0)
end
coupled(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past, mixing; infect = (x, used, day, g) -> begin
        left = max(population[g] - used, pop_floor)
        use_pop == 2 || (use_pop == 1 && day > n_time - future_time) ? left * max(-expm1(-x / left), 0.0) : x
    end)
    y .~ Normal.(I, 1.0)
end
redistributed(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = redistributed_renewal(gen_pmf, R .* exp(scale), past, flows, share; infect = (x, used, day, g) -> begin
        left = max(population[g] - used, pop_floor)
        use_pop == 2 || (use_pop == 1 && day > n_time - future_time) ? left * max(-expm1(-x / left), 0.0) : x
    end)
    y .~ Normal.(I, 1.0)
end
# the pressure itself is the undepleted renewal
pressure(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past; infect = (x, used, day) -> x)
    y .~ Normal.(I, 1.0)
end
# rules reading data named like the operator's own keyword, locals and sizes
own_names(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past; infect = (x, used, day) -> S * x * exp(-used / pop))
    y .~ Normal.(I, 1.0)
end
other_names(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past; infect = (x, used, day) -> factor_x * x * exp(-used / population))
    y .~ Normal.(I, 1.0)
end
own_patch_names(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past, mixing; infect = (x, used, day, g) -> x * exp(-used / N[g]))
    y .~ Normal.(I, 1.0)
end
other_patch_names(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past, mixing; infect = (x, used, day, g) -> x * exp(-used / population[g]))
    y .~ Normal.(I, 1.0)
end
both(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = renewal(gen_pmf, R .* exp(scale), past; pop = population, infect = (x, used, day) -> x)
    y .~ Normal.(I, 1.0)
end
end

@testset "the model's own rule: EpiNow2's depletion, chosen by data" begin
    gen = Float64.(Page.renewal_single_data().gen_pmf)
    T = 60
    R = 1.6 .+ 0.4 .* sin.((1:T) ./ 9)
    past = 20.0 .* exp.(0.1 .* (-13:0))
    base = (; time=collect(1:T), y=zeros(T), gen_pmf=gen, R, past, population=5e3, n_time=T, future_time=14)
    plain = pooled_reference(gen, R, past, Inf)
    programs = Set{String}()
    for use_pop in 0:2, pop_floor in (1.0, 400.0)
        reference = ruled_reference(gen, R, past, 5e3, pop_floor, use_pop, 14)
        for model in (RuledModels.single, RuledModels.single_function)
            brmi = model(merge(base, (; use_pop, pop_floor)))
            stan_I, rk_I = infections_both(brmi)
            @test stan_I ≈ reference rtol = 1e-12
            @test rk_I ≈ reference rtol = 1e-12
            model === RuledModels.single &&
                push!(programs, StanBlocks.stan_code(SBBRMI(brmi; mod=@__MODULE__).model))
        end
    end
    # one Stan program for the three settings and both floors
    @test length(programs) == 1
    # the rule bites on the forecast alone under 1, earlier under 2, and the floor is reached
    late = ruled_reference(gen, R, past, 5e3, 1.0, 1, 14)
    always = ruled_reference(gen, R, past, 5e3, 1.0, 2, 14)
    @test late[1:(T - 14)] ≈ plain[1:(T - 14)] rtol = 1e-12
    @test late[end] < 0.5 * plain[end] && always[T - 14] < 0.9 * plain[T - 14]
    @test ruled_reference(gen, R, past, 5e3, 400.0, 2, 14) != always
    # no depletion is the plain renewal
    stan_I, rk_I = infections_both(RuledModels.pressure(merge(base, (; use_pop=0, pop_floor=1.0))))
    @test stan_I ≈ plain rtol = 1e-12
    @test rk_I ≈ plain rtol = 1e-12
    # the rule's names are the model's, and never meet the operator's
    named = infections_both(RuledModels.own_names(merge(base, (; pop=5e3, S=0.9))))
    renamed = infections_both(RuledModels.other_names(merge(base, (; factor_x=0.9))))
    for (own, other) in zip(named, renamed)
        @test own ≈ other rtol = 1e-12
        @test !(own ≈ plain)
    end
    @test named[1] ≈ named[2] rtol = 1e-12
    # a day follows one law
    both = RuledModels.both(merge(base, (; use_pop=0, pop_floor=1.0)))
    @test_throws "`pop` and `infect`" RKBRMI(both)
    @test_throws "pop_without_infect" build(both)

    # patches: the rule reads its own patch's population
    P = length(Page.renewal_patch_data().pop)
    Rp = vec(1.4 .+ 0.3 .* sin.((1:T) ./ 7 .+ (1:P)' ./ 2))
    pasts = 10.0 .* exp.(0.1 .* (-13:0)) .* (1:P)'
    mixing = [g == h ? 0.7 : 0.3 / (P - 1) for g in 1:P, h in 1:P]
    alone = [g == h ? 1.0 : 0.0 for g in 1:P, h in 1:P]
    weights = [p == q ? 0.0 : exp(-abs(p - q) / 2) for p in 1:P, q in 1:P]
    flows = weights ./ sum(weights; dims=1)
    share = 0.1 .* (1:P) ./ P
    population = [1.5e3 * g for g in 1:P]
    patches = (; time=repeat(1:T; outer=P), y=zeros(T * P), gen_pmf=gen, R=Rp, past=pasts, mixing)
    named = infections_both(RuledModels.own_patch_names(merge(patches, (; N=population))))
    renamed = infections_both(RuledModels.other_patch_names(merge(patches, (; population))))
    for (own, other) in zip(named, renamed)
        @test own ≈ other rtol = 1e-12
    end
    @test named[1] ≈ named[2] rtol = 1e-12
    for use_pop in 0:2
        law = (population, 1.0, use_pop, 14)
        data = (; time=repeat(1:T; outer=P), y=zeros(T * P), gen_pmf=gen, R=Rp, past=pasts, mixing,
            population, pop_floor=1.0, use_pop, n_time=T, future_time=14)
        for (model, K) in ((RuledModels.independent, alone), (RuledModels.coupled, mixing))
            reference = ruled_reference(gen, Rp, pasts, K, law...)
            stan_I, rk_I = infections_both(model(data))
            @test stan_I ≈ reference rtol = 1e-12
            @test rk_I ≈ reference rtol = 1e-12
            # R and I as T × P matrices are the same operator
            stan_m, rk_m = infections_both(model(merge(data, (; time=1:T, y=zeros(T, P), R=reshape(Rp, T, P)))))
            @test vec(stan_m) ≈ reference rtol = 1e-12
            @test vec(rk_m) ≈ reference rtol = 1e-12
        end
        # one R for every patch: then patch p's pressure is R[t] * sum_q M[p, q] force[q]
        Rs = repeat(1.4 .+ 0.3 .* sin.((1:T) ./ 7); outer=P)
        moved = [(p == q ? 1 - share[p] * sum(flows[:, p]) : 0.0) + flows[p, q] * share[q] for p in 1:P, q in 1:P]
        reference = ruled_reference(gen, Rs, pasts, moved, law...)
        stan_I, rk_I = infections_both(RuledModels.redistributed(
            merge(data, (; R=Rs, flows, share=repeat(share; inner=T)))))
        @test stan_I ≈ reference rtol = 1e-12
        @test rk_I ≈ reference rtol = 1e-12
    end
end

# The rule in the page's model, reading a sampled population: the same posterior on Stan and RK
# (Enzyme reverse mode), and the RK program's JAX module equals it.
function epirenewal_ruled_single_model(data)
    @brm data begin
        log_pop ~ Normal(log(N), 0.1)
        log_I0  ~ Normal(log(50.0), 0.5)
        cluster ~ Normal(0.0, 0.1; lower=0.0)
        log_R   ~ 1 + rw(time)
        effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
        sd(:, rw(time)) ~ Normal(0.0, 0.05)
        past    = seeded_history(log_I0, exp.(log_R), gen_pmf, 14)
        I       = renewal(gen_pmf, exp.(log_R), past; infect = (x, used, day) -> begin
            left = max(exp(log_pop) - used, pop_floor)
            use_pop == 2 || (use_pop == 1 && day > n_time - future_time) ? left * max(-expm1(-x / left), 0.0) : x
        end)
        Y       = delay(delay_pmf, I, past)
        cases   ~ nb_cases(Y, cluster, observed)
    end
end

@testset "RKBRMI: the model's own rule is Stan's posterior" begin
    data = Page.renewal_single_data()
    for use_pop in 0:2
        ruled = merge(data, (; N=1e3, pop_floor=1.0, use_pop, n_time=length(data.time), future_time=14))
        same_jax_module(same_posterior_rk(epirenewal_ruled_single_model(ruled); seeds=1:2)...)
    end
    # the patch forms, whose rule also reads the patch number, depleted on the last days
    T, P = 30, 3
    gen = Float64.(data.gen_pmf)
    patches = (; time=repeat(1:T; outer=P), y=zeros(T * P), gen_pmf=gen,
        R=vec(1.4 .+ 0.3 .* sin.((1:T) ./ 7 .+ (1:P)' ./ 2)), past=10.0 .* exp.(0.1 .* (-13:0)) .* (1:P)',
        mixing=[g == h ? 0.7 : 0.15 for g in 1:P, h in 1:P], flows=[p == q ? 0.0 : 0.5 for p in 1:P, q in 1:P],
        share=fill(0.1, T * P), population=[1e3 * g for g in 1:P], pop_floor=1.0, use_pop=1, n_time=T, future_time=14)
    for model in (RuledModels.independent, RuledModels.coupled, RuledModels.redistributed)
        same_jax_module(same_posterior_rk(model(patches); seeds=1:1)...; seeds=1:1)
    end
end

# ── redistributed_renewal: each origin's transmission, a share of it exported ─────────
# The reference is the process as the snag that asked for it wrote it, in 256-bit BigFloat: per day
#     F[q] = sum_s gen[s] I[t - s, q],   G[q] = R[t, q] F[q],   o[q] = sum_p K[p, q]   (K's diagonal 0),
#     y[p] = (1 - eps[t, p] o[p]) G[p] + sum_{q != p} eps[t, q] K[p, q] G[q],
# then each patch's own pool as in `pooled_reference` (no pool: the clamped pressure). The
# operators add the same terms as y = G - eps .* o .* G + K * (eps .* G), whose diagonal cancels.
function redistributed_reference(gen, R, past, K, eps, pop)
    setprecision(BigFloat, 256) do
        H, P = size(past)
        T = length(R) ÷ P
        Rm, Em, Kb = reshape(big.(R), T, P), reshape(big.(eps), T, P), big.(K)
        all(iszero, Kb[p, p] for p in 1:P) || error("the reference takes flows with a zero diagonal")
        I = zeros(BigFloat, T, P)
        pools = big.(pop isa Number ? fill(pop, P) : pop)
        S = [isinf(pools[g]) ? big(0.0) : max(pools[g] - sum(big.(past[:, g])), 0) for g in 1:P]
        out = [sum(Kb[p, q] for p in 1:P) for q in 1:P]
        day(t, h) = t >= 1 ? I[t, h] : (H + t >= 1 ? big(past[H + t, h]) : big(0.0))
        for t in 1:T
            generated = [Rm[t, q] * sum(big(gen[s]) * day(t - s, q) for s in eachindex(gen)) for q in 1:P]
            for p in 1:P
                y = (1 - Em[t, p] * out[p]) * generated[p] +
                    sum(Em[t, q] * Kb[p, q] * generated[q] for q in 1:P if q != p)
                if isinf(pools[p])
                    I[t, p] = clamp(y, 0, big(1e15))
                else
                    I[t, p] = S[p] * (1 - exp(-max(y / pools[p], 0)))
                    S[p] -= I[t, p]
                end
            end
        end
        Float64.(vec(I))
    end
end

module RedistributedModels
using BayesianRegressionModels, StanBlocks
using Distributions: Normal
using ..EpiRenewal
pooled(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = redistributed_renewal(gen_pmf, R .* exp(scale), past, flows, share; pop = pool)
    y .~ Normal.(I, 1.0)
end
unpooled(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = redistributed_renewal(gen_pmf, R .* exp(scale), past, flows, share)
    y .~ Normal.(I, 1.0)
end
end

@testset "redistributed_renewal: the operators are the reference process" begin
    gen = Float64.(Page.renewal_single_data().gen_pmf)
    P, T = length(Page.renewal_patch_data().pop), 60
    R = vec(1.4 .+ 0.3 .* sin.((1:T) ./ 7 .+ (1:P)' ./ 2))
    past = 10.0 .* exp.(0.1 .* (-13:0)) .* (1:P)'
    # flows[p, q]: the part of origin q's exports that lands in p (zero diagonal, columns summing to 1)
    weights = [p == q ? 0.0 : exp(-abs(p - q) / 2) for p in 1:P, q in 1:P]
    flows = weights ./ sum(weights; dims=1)
    # each origin's exported share: a base rate, a level per origin and a time ramp (T × P)
    share_matrix = [0.05 + 0.03 * q + 0.2 * t / T for t in 1:T, q in 1:P]
    share = vec(share_matrix)
    base = (; time=repeat(1:T; outer=P), y=zeros(T * P), gen_pmf=gen, R, past, flows, share)
    for pool in ([4e3 * g for g in 1:P], 3e4, [isodd(g) ? Inf : 3e3 for g in 1:P], Inf)
        data = merge(base, (; pool))
        reference = redistributed_reference(gen, R, past, flows, share, pool)
        stan_I, rk_I = infections_both(RedistributedModels.pooled(data))
        @test stan_I ≈ reference rtol = 1e-12
        @test rk_I ≈ reference rtol = 1e-12
        # the share as a T × P matrix is the same operator
        stan_m, rk_m = infections_both(RedistributedModels.pooled(merge(data, (; share=share_matrix))))
        @test stan_m ≈ stan_I rtol = 1e-14
        @test rk_m ≈ rk_I rtol = 1e-14
    end
    # the pools bite: the smallest takes a visible share off the epidemic its patch would have
    @test sum(redistributed_reference(gen, R, past, flows, share, 3e3)) <
          0.5 * sum(redistributed_reference(gen, R, past, flows, share, Inf))
    # omitting `pop` is no pool
    plain = redistributed_reference(gen, R, past, flows, share, Inf)
    stan_I, rk_I = infections_both(RedistributedModels.unpooled(base))
    @test stan_I ≈ plain rtol = 1e-12
    @test rk_I ≈ plain rtol = 1e-12
    # transmission is moved, not created: on day 1, every force read from the past, the patches'
    # infections add up to what the origins generate, whatever the flows and shares
    day1 = [(g - 1) * T + 1 for g in 1:P]
    generated = [R[(q - 1) * T + 1] * sum(gen[s] * past[end + 1 - s, q] for s in eachindex(gen)) for q in 1:P]
    @test !(rk_I[day1] ≈ generated)
    @test sum(rk_I[day1]) ≈ sum(generated) rtol = 1e-13
    @test sum(stan_I[day1]) ≈ sum(generated) rtol = 1e-13
    # the diagonal of `flows` cancels: a patch exporting to itself changes nothing
    looped = flows .+ [p == q ? 0.3 : 0.0 for p in 1:P, q in 1:P]
    stan_d, rk_d = infections_both(RedistributedModels.pooled(merge(base, (; flows=looped, pool=3e4))))
    stan_0, rk_0 = infections_both(RedistributedModels.pooled(merge(base, (; pool=3e4))))
    @test stan_d ≈ stan_0 rtol = 1e-12
    @test rk_d ≈ rk_0 rtol = 1e-12
    # no exports: independent patches
    quiet = merge(base, (; share=zeros(T * P), pool=[4e3 * g for g in 1:P]))
    stan_q, rk_q = infections_both(RedistributedModels.pooled(quiet))
    stan_i, rk_i = infections_both(PooledModels.independent(quiet))
    @test stan_q ≈ stan_i rtol = 1e-14
    @test rk_q ≈ rk_i rtol = 1e-14
end

# Count the work in the actual provider entries, independently of wall-clock speed.
module PatchLags
using ReactiveKernels
using ..EpiRenewal

struct Weights <: AbstractVector{Float64}
    values::Vector{Float64}
    reads::Base.RefValue{Int}
end
Base.size(w::Weights) = size(w.values)
Base.getindex(w::Weights, i::Int) = (w.reads[] += 1; w.values[i])

let definitions = Expr[], bindings = Pair{Symbol,Any}[]
    EpiRenewal._rk_callable_source!(definitions, bindings, :coupled, renewal, Val(4))
    EpiRenewal._rk_callable_source!(definitions, bindings, :redistributed, redistributed_renewal,
        Val(5), Val((:pop,)))
    foreach(d -> Core.eval(@__MODULE__, d), definitions)
end
end

@testset "one lag sum per origin and day, including short histories" begin
    coupled = ReactiveKernels.prepare(PatchLags.coupled)
    redistributed = ReactiveKernels.prepare(PatchLags.redistributed)
    K = [0.8 0.2; 0.3 0.7]
    flows = [0.0 0.7; 0.4 0.0]
    pool = [40.0, 60.0]
    for (T, H, G) in ((0, 2, 3), (1, 2, 3), (5, 1, 3), (4, 0, 2), (3, 2, 0))
        R = [0.7 + 0.1t + 0.2g for t in 1:T, g in 1:2]
        share = R ./ 10
        past = [0.5h + g for h in 1:H, g in 1:2]
        gen = [0.5, 0.3, 0.2][1:G]
        weights = PatchLags.Weights(gen, Ref(0))
        expected = 2 * sum(min(G, H + t - 1) for t in 1:T; init=0)
        a = coupled(weights, R, past, K)
        @test weights.reads[] == expected
        weights.reads[] = 0
        b = redistributed(weights, R, past, flows, share, pool)
        @test weights.reads[] == expected
        @test size(a) == size(b) == size(R)
        @test vec(a) ≈ (G == 0 ? zeros(2T) : pooled_reference(gen, R, past, K, Inf))
        @test vec(b) ≈ (G == 0 ? zeros(2T) : redistributed_reference(gen, R, past, flows, share, pool))
    end
end

# Flows and shares computed from sampled parameters: the same posterior on Stan and RK (Enzyme
# reverse mode, so the gradient reaches R, the seeds, the flows' gamma and the shares' effects), and
# the RK program's JAX module equals it. A gravity matrix serves as the flows (its diagonal cancels);
# each origin's share is a base rate, a time ramp and a level per patch.
function epirenewal_redistributed_patch_model(data)
    @brm data begin
        gamma     ~ restricted(Normal(1.5, 0.5); lower=0.0)
        cluster   ~ restricted(Normal(0.0, 0.1); lower=0.0)
        log_R     ~ 1 + rw(time) + cdar(week; by=patch, cor=C)
        effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
        sd(:, rw(time)) ~ Normal(0.0, 0.05)
        sd(:, cdar(week)) ~ Normal(0.0, 0.2)
        ar(:, cdar(week)) ~ Normal(0.8, 0.1)
        log_share ~ 1 + ramp + factor(patch)
        effect(log_share, Intercept) ~ Normal(log(0.1), 0.2)
        effect(log_share, ramp) ~ Normal(0.0, 0.5)
        effect(log_share, patch) ~ Normal(0.0, 0.3)
        log_I0    ~ 0 + offset(seed_mean) + factor(patch)
        effect(log_I0, patch) ~ Normal(0.0, 0.5)
        seeds     = per_patch(log_I0, pop)
        flows     = gravity(pop, dist_flat, gamma)
        past      = seeded_history(seeds, exp.(log_R), gen_pmf, 14)
        I         = redistributed_renewal(gen_pmf, exp.(log_R), past, flows, exp.(log_share); pop = pool)
        Y         = delay(delay_pmf, I, past)
        cases     ~ nb_cases(Y, cluster, observed)
    end
end

@testset "RKBRMI: redistributed_renewal with sampled flows and shares is Stan's posterior" begin
    patches = Page.renewal_patch_data()
    T = length(patches.time) ÷ length(patches.pop)
    pool = [200.0 * g for g in eachindex(patches.pop)]
    data = merge(patches, (; pool, ramp=(patches.time .- 1) ./ (T - 1)))
    same_jax_module(same_posterior_rk(epirenewal_redistributed_patch_model(data); seeds=1:2)...; seeds=1:1)
end

# ── a series with no history before day 1: `delay(pmf, I)`, `delay(I, D) do d … end` ──
# The reference is the convolution in plain Julia with nothing before day 1,
#     Y[t] = sum_{d = 0}^{min(D, t) - 1} pmf[d + 1] * x[t - d],
# and, as for the pool, the series is data scaled by `exp(scale)`, so that at `scale = 0`
# `Y` is the operator's alone.
no_past_delay(pmf, x) = [sum(pmf[d + 1] * x[t - d] for d in 0:(min(length(pmf), t) - 1)) for t in eachindex(x)]
module NoPastModels
using BayesianRegressionModels, StanBlocks
using Distributions: Normal, Poisson
using ..EpiRenewal
vector_form(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    Y = delay(pmf, x .* exp(scale))
    y .~ Normal.(Y, 1.0)
end
function_form(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    Y = delay(x .* exp(scale), 4) do d
        pmf[d + 1]
    end
    y .~ Normal.(Y, 1.0)
end
# one delay after another, the first of data alone
chained(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    onsets = delay(second_pmf, x)
    Y = delay(pmf, onsets .* exp(scale))
    y .~ Normal.(Y, 1.0)
end
# several patches: a long vector does not say how many it holds, so their call keeps a
# past, and with no history that past has no rows (H = 0)
patches(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    Y = delay(pmf, x .* exp(scale), past)
    y .~ Normal.(Y, 1.0)
end
# a latent series observed through the delay
latent(data) = @brm data begin
    a[1:n] .~ Normal.(0.0, 1.0)
    mu = exp.(a)
    y .~ Poisson.(delay(pmf, mu))
end
end

@testset "a series with no history before day 1" begin
    T = 30
    x = 5.0 .+ 4.0 .* sin.((1:T) ./ 4)
    pmf = [0.4, 0.3, 0.2, 0.1]
    second_pmf = [0.5, 0.25, 0.15, 0.1]
    reference = no_past_delay(pmf, x)
    data = (; y=zeros(T), x, pmf, second_pmf)
    for model in (NoPastModels.vector_form, NoPastModels.function_form)
        stan_Y, rk_Y = values_both(model(data), :Y)
        @test stan_Y ≈ reference rtol = 1e-12
        @test rk_Y ≈ reference rtol = 1e-12
    end
    chained = no_past_delay(pmf, no_past_delay(second_pmf, x))
    stan_Y, rk_Y = values_both(NoPastModels.chained(data), :Y)
    @test stan_Y ≈ chained rtol = 1e-12
    @test rk_Y ≈ chained rtol = 1e-12
    P = 3
    xp = vec(x .* (1:P)')
    stan_Y, rk_Y = values_both(NoPastModels.patches((; y=zeros(T * P), x=xp, pmf, past=zeros(0, P))), :Y)
    by_patch = reduce(vcat, [no_past_delay(pmf, x .* g) for g in 1:P])
    @test stan_Y ≈ by_patch rtol = 1e-12
    @test rk_Y ≈ by_patch rtol = 1e-12

    # a latent series: Stan and RK are one posterior, the density is the plain-Julia one, and
    # the RK program's JAX module equals it
    counts = (; n=12, pmf, y=[1, 0, 2, 3, 1, 4, 2, 5, 3, 6, 4, 7])
    brmi = NoPastModels.latent(counts)
    rk, problem = same_posterior_rk(brmi; seeds=1:2)
    stan = build(brmi)
    order = [findfirst(==("a.$i"), BridgeStan.param_unc_names(stan.model)) for i in 1:12]
    for seed in 1:2
        q = 0.5 .* randn(Xoshiro(seed), 12)
        a = q[order]
        plain = sum(Distributions.logpdf.(Normal(0.0, 1.0), a)) +
            sum(Distributions.logpdf.(Distributions.Poisson.(no_past_delay(pmf, exp.(a))), counts.y))
        @test BridgeStan.log_density(stan.model, q; propto=false, jacobian=true) ≈ plain rtol = 1e-12
    end
    same_jax_module(rk, problem)
end

# ── convolve_delays: the distribution of the sum of two delays ──────────────────
# The reference is the definition in 256-bit BigFloat, pair by pair: entry i of the first and
# entry j of the second add their product to entry i + j - 1 (lags from each vector's first). A
# cap D keeps the first D entries (zeros past the support) and divides them by their sum.
function convolution_reference(a, b; D=0)
    setprecision(BigFloat, 256) do
        full = zeros(BigFloat, length(a) + length(b) - 1)
        for i in eachindex(a), j in eachindex(b)
            full[i + j - 1] += big(a[i]) * big(b[j])
        end
        D == 0 && return Float64.(full)
        kept = [k <= length(full) ? full[k] : big(0.0) for k in 1:D]
        Float64.(kept ./ sum(kept))
    end
end

# The two distributions as data, the first scaled by `exp(scale)` with `scale` the one
# coordinate, so the result is a model value (Stan's transformed parameter, RK's value) that at
# `scale = 0` is the operator's on the data. `padded` is the device the operator replaces: one
# distribution read as a series, padded with zeros to the sum's support, with a one-day zero past.
module ConvolveModels
using BayesianRegressionModels, StanBlocks
using Distributions: Normal
using ..EpiRenewal
full(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    pmf = convolve_delays(a_pmf .* exp(scale), b_pmf)
    y .~ Normal.(pmf, 1.0)
end
capped(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    pmf = convolve_delays(a_pmf .* exp(scale), b_pmf; D = cap)
    y .~ Normal.(pmf, 1.0)
end
padded(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    pmf = delay(b_pmf, vcat(a_pmf .* exp(scale), pad), no_past)
    y .~ Normal.(pmf, 1.0)
end
data_only(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    pmf = convolve_delays(a_pmf, b_pmf)
    y .~ Normal.(pmf .* exp(scale), 1.0)
end
end

@testset "convolve_delays: the operators are the distribution of the sum" begin
    inc = censored_pmf(LogNormal(1.6, 0.5); D=15)               # lags 0 … 14
    det = censored_pmf(Gamma(1.2, 3.7); D=9)                    # lags 0 … 8
    gen = Float64.(Page.renewal_single_data().gen_pmf)          # a generation interval: lags 1, 2, …
    # the Julia method, which a data-only call evaluates
    @test convolve_delays(inc, det) ≈ convolution_reference(inc, det) rtol = 1e-14
    @test length(convolve_delays(inc, det)) == 23
    @test sum(convolve_delays(inc, det)) ≈ 1 rtol = 1e-14
    @test convolve_delays(det, inc) ≈ convolve_delays(inc, det) rtol = 1e-14    # either order
    @test convolve_delays(inc, det; D=0) == convolve_delays(inc, det)           # 0, the default: no cap
    # The first lag of gen is 1. A two-entry cap keeps lags 1 and 2.
    @test convolve_delays(gen, [1.0]; D=2) ≈ gen[1:2] ./ sum(gen[1:2])
    @test convolve_delays([0.0, 1.0], [0.5, 0.5]; D=4) == [0.0, 0.5, 0.5, 0.0]
    for D in (1, 5, 23, 30)
        capped = convolve_delays(inc, det; D)
        @test length(capped) == D
        @test capped ≈ convolution_reference(inc, det; D) rtol = 1e-14
    end
    # both backends, for two delays, a generation interval and a delay, and a one-day delay
    for (a, b) in ((inc, det), (det, inc), (gen, inc), (inc, [1.0]))
        n = length(a) + length(b) - 1
        base = (; a_pmf=a, b_pmf=b, y=zeros(n), pad=zeros(length(b) - 1), no_past=[0.0])
        stan, rk = values_both(ConvolveModels.full(base), :pmf)
        @test stan ≈ convolution_reference(a, b) rtol = 1e-12
        @test rk ≈ convolution_reference(a, b) rtol = 1e-12
        # the padded `delay` device computes the same masses
        stan_padded, rk_padded = values_both(ConvolveModels.padded(base), :pmf)
        @test stan_padded ≈ stan rtol = 1e-14
        @test rk_padded ≈ rk rtol = 1e-14
        for cap in (1, 7, n, n + 4, 0)                          # 0: no cap, the whole support as it is
            stan_capped, rk_capped = values_both(ConvolveModels.capped(merge(base, (; cap, y=zeros(cap > 0 ? cap : n)))), :pmf)
            @test stan_capped ≈ convolution_reference(a, b; D=cap) rtol = 1e-12
            @test rk_capped ≈ convolution_reference(a, b; D=cap) rtol = 1e-12
        end
    end
    # both distributions as data: a data-only call, which the Julia method evaluates; the same
    # posterior on both backends, whose log density moves as the reference's does
    reference = convolution_reference(inc, det)
    y = 0.02 .* (1:length(reference))
    brmi = ConvolveModels.data_only((; a_pmf=inc, b_pmf=det, y))
    stan = build(brmi)
    _, problem = same_posterior_rk(brmi; seeds=1:2)
    lp(s) = -s^2 / 2 - sum((y .- reference .* exp(s)) .^ 2) / 2
    for s in (-0.3, 0.4)
        @test LogDensityProblems.logdensity(stan, [s]) - LogDensityProblems.logdensity(stan, [0.0]) ≈ lp(s) - lp(0.0) rtol = 1e-10
        @test LogDensityProblems.logdensity(problem, [s]) - LogDensityProblems.logdensity(problem, [0.0]) ≈ lp(s) - lp(0.0) rtol = 1e-10
    end
end

# Two delays with sampled parameters chained into one (infection to onset, then onset to report)
# and convolved with the infections, in full (15 days) and capped at 12: the same posterior on
# Stan and RK (Enzyme reverse mode, so the gradient reaches both delays' parameters through the
# convolution), and the RK program's JAX module equals it.
chained_delay_brm(data, ::Val{false}) = @brm data begin
    log_I0       ~ Normal(log(50.0), 0.5)
    cluster      ~ restricted(Normal(0.0, 0.1); lower=0.0)
    log_R        ~ 1 + rw(time)
    effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
    sd(:, rw(time)) ~ Normal(0.0, 0.05)
    inc_mu       ~ Normal(1.0, 0.1)
    inc_sigma    ~ restricted(Normal(0.5, 0.05); lower=0.0)
    report_shape ~ restricted(Normal(1.2, 0.1); lower=0.0)
    report_scale ~ restricted(Normal(2.0, 0.2); lower=0.0)
    inc_pmf      = censored_pmf(LogNormal(inc_mu, inc_sigma); D=8)
    report_pmf   = censored_pmf(Gamma(report_shape, report_scale); D=8)
    inf_report   = convolve_delays(inc_pmf, report_pmf)
    past         = seeded_history(log_I0, exp.(log_R), gen_pmf, 14)
    I            = renewal(gen_pmf, exp.(log_R), past)
    Y            = delay(inf_report, I, past)
    cases        ~ nb_cases(Y, cluster, observed)
end
chained_delay_brm(data, ::Val{true}) = @brm data begin
    log_I0       ~ Normal(log(50.0), 0.5)
    cluster      ~ restricted(Normal(0.0, 0.1); lower=0.0)
    log_R        ~ 1 + rw(time)
    effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
    sd(:, rw(time)) ~ Normal(0.0, 0.05)
    inc_mu       ~ Normal(1.0, 0.1)
    inc_sigma    ~ restricted(Normal(0.5, 0.05); lower=0.0)
    report_shape ~ restricted(Normal(1.2, 0.1); lower=0.0)
    report_scale ~ restricted(Normal(2.0, 0.2); lower=0.0)
    inc_pmf      = censored_pmf(LogNormal(inc_mu, inc_sigma); D=8)
    report_pmf   = censored_pmf(Gamma(report_shape, report_scale); D=8)
    inf_report   = convolve_delays(inc_pmf, report_pmf; D = 12)
    past         = seeded_history(log_I0, exp.(log_R), gen_pmf, 14)
    I            = renewal(gen_pmf, exp.(log_R), past)
    Y            = delay(inf_report, I, past)
    cases        ~ nb_cases(Y, cluster, observed)
end

@testset "RKBRMI: delays with sampled parameters chained by convolve_delays are Stan's posterior" begin
    data = Page.renewal_single_data()
    for capped in (false, true)
        same_jax_module(same_posterior_rk(chained_delay_brm(data, Val(capped)); seeds=1:2)...)
    end
end

# One population, operator by operator, as the RK C++ emitter sees it: the providers' entries, as
# BRM calls them (each deciding its shape by the argument types, the seeding through `vcat`),
# composed into one kernel, translated, compiled, and evaluated against the native kernel. The
# kernel scores the counts through the plain renewal, through a finite pool `pop`, through the
# model's own rule (`infect`, EpiNow2's depletion chosen by the data) and through `do` kernels.
module RKChain
using ReactiveKernels
import ReactiveKernels: plate
end
@testset "the one-population operators translate to C++" begin
    definitions, bindings = Expr[], Pair{Symbol,Any}[]
    EpiRenewal._rk_callable_source!(definitions, bindings, :seed_entry, EpiRenewal.seeded_history)
    EpiRenewal._rk_callable_source!(definitions, bindings, :renewal_entry, EpiRenewal.renewal, Val(3))
    EpiRenewal._rk_callable_source!(definitions, bindings, :pooled_entry, EpiRenewal.renewal, Val(3), Val((:pop,)))
    EpiRenewal._rk_callable_source!(definitions, bindings, :ruled_entry, EpiRenewal.renewal, Val(3), Val((:infect,)))
    EpiRenewal._rk_callable_source!(definitions, bindings, :ruled_do_entry, EpiRenewal.renewal, Val(4), Val((:infect,)))
    EpiRenewal._rk_callable_source!(definitions, bindings, :delay_entry, EpiRenewal.delay, Val(3))
    EpiRenewal._rk_callable_source!(definitions, bindings, :delay_do_entry, EpiRenewal.delay, Val(4))
    EpiRenewal._rk_callable_source!(definitions, bindings, :nopast_entry, EpiRenewal.delay, Val(2))
    EpiRenewal._rk_observation_source!(definitions, bindings, :nb_law, EpiRenewal.nb_cases)
    for (name, value) in bindings
        Core.eval(RKChain, :(const $name = $value))
    end
    # both delay providers append the same graphs; BRM emits a repeated one once
    for definition in unique(definitions)
        Core.eval(RKChain, definition)
    end
    Core.eval(RKChain, :(ReactiveKernels.@kernel chain(log_I0::Float64, log_R::Vector{Float64},
            gen_pmf::Vector{Float64}, delay_pmf::Vector{Float64}, cases::Vector{Float64},
            observed::Vector{Float64}, cluster::Float64, pop::Float64, H::Int64,
            pop_floor::Float64, use_pop::Int64, future_time::Int64) = begin
        R = exp.(log_R)
        past = seed_entry(log_I0, R, gen_pmf, H)
        I = renewal_entry(gen_pmf, R, past)
        Y = delay_entry(delay_pmf, I, past)
        pooled = pooled_entry(gen_pmf, R, past, pop)
        pooled_Y = delay_entry(delay_pmf, pooled, past)
        unseeded_Y = nopast_entry(delay_pmf, I)
        n_time = length(cases)
        ruled = ruled_entry(gen_pmf, R, past, (x, used, day) -> begin
            left = max(pop - used, pop_floor)
            use_pop == 2 || (use_pop == 1 && day > n_time - future_time) ? left * max(-expm1(-x / left), 0.0) : x
        end)
        ruled_Y = delay_entry(delay_pmf, ruled, past)
        ruled_do = ruled_do_entry(s -> gen_pmf[s], R, past, length(gen_pmf), (x, used, day) -> begin
            left = max(pop - used, pop_floor)
            use_pop == 2 || (use_pop == 1 && day > n_time - future_time) ? left * max(-expm1(-x / left), 0.0) : x
        end)
        ruled_do_Y = delay_do_entry(d -> delay_pmf[d + 1], ruled_do, past, length(delay_pmf))
        lp = sum(nb_law(cases[t], Y[t], cluster, observed[t]) +
            nb_law(cases[t], pooled_Y[t], cluster, observed[t]) +
            nb_law(cases[t], unseeded_Y[t], cluster, observed[t]) +
            nb_law(cases[t], ruled_Y[t], cluster, observed[t]) +
            nb_law(cases[t], ruled_do_Y[t], cluster, observed[t]) for t in 1:length(cases); init = 0.0)
        return lp
    end))
    data = Page.renewal_single_data()
    log_R = log(1.3) .+ 0.05 .* randn(Xoshiro(3), length(data.cases))
    args = (3.9, log_R, Float64.(data.gen_pmf), Float64.(data.delay_pmf), Float64.(data.cases),
            Float64.(data.observed), 0.1, 2e4, 14, 1.0)
    # no depletion, depletion on the last 14 days, depletion on every day
    prepared = ReactiveKernels.prepare(Base.invokelatest(getfield, RKChain, :chain))
    natives = [prepared(args..., use_pop, 14) for use_pop in 0:2]
    @test all(isfinite, natives) && allunique(natives)
    source = ReactiveKernels.cpp_source(Base.invokelatest(getfield, RKChain, :chain);
        want=:lp, runtime=:portable, name=:epi_chain)
    clang = Sys.which("clang++")
    if clang === nothing
        @test_skip "clang++ compiles the translated chain"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "chain.cpp"), joinpath(dir, "chain." * Libdl.dlext)
            write(file, source)
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -shared $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                log_I0, log_R, gen, delay_pmf, cases, observed, cluster, pop, H, pop_floor = args
                for (use_pop, native) in zip(0:2, natives)
                    value = Ref(0.0)
                    status = GC.@preserve log_R gen delay_pmf cases observed ccall(
                        Libdl.dlsym(handle, :epi_chain), Cint,
                        (Float64, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Float64}, Int64,
                         Ptr{Float64}, Int64, Ptr{Float64}, Int64, Float64, Float64, Int64,
                         Float64, Int64, Int64, Ref{Float64}),
                        log_I0, log_R, length(log_R), gen, length(gen), delay_pmf, length(delay_pmf),
                        cases, length(cases), observed, length(observed), cluster, pop, H,
                        pop_floor, use_pop, 14, value)
                    @test status == 0
                    @test value[] ≈ native rtol=1e-12
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# ── several patches stated in matrices: a T × P series in, T × P out ──────────────
# A model that keeps its per-patch series as days × patches matrices passes R (to
# `seeded_history` and `renewal`) or I (to `delay`) as that matrix, patch g in column g, and
# gets a T × P result. Each matrix form is the long-vector form above read back T × P: the
# same numbers on Stan and on RKBRMI, independent, coupled or redistributed (its share as a
# long vector or as T × P), with or without a pool, `delay` by a data vector or a `do` body,
# and with no history before day 1 (`Z`, `V`: the T × P series says how many patches it
# holds, so the call needs no `0 × P` past). `R .* exp(scale)` keeps every value a model value (Stan's
# transformed parameters, RK's values), at `scale = 0.1` here; one scalar response reads them
# all, since SBBRMI cannot emit `vec` of a model matrix yet (StanBlocks has no `vec(::matrix)`).
module MatrixModels
using BayesianRegressionModels, StanBlocks
using Distributions: Normal, LogNormal
using ..EpiRenewal
long(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    S = seeded_history(seeds, R .* exp(scale), gen_pmf, 14)
    I = renewal(gen_pmf, R .* exp(scale), past; pop = pool)
    C = renewal(gen_pmf, R .* exp(scale), past, mixing)
    X = redistributed_renewal(gen_pmf, R .* exp(scale), past, flows, share; pop = pool)
    Xv = redistributed_renewal(gen_pmf, R .* exp(scale), past, flows, share_m; pop = pool)
    Y = delay(delay_pmf, I, past)
    W = delay(C, past, D) do d
        delay_pmf[d + 1]
    end
    Z = delay(delay_pmf, I, no_past)
    V = delay(C, no_past, D) do d
        delay_pmf[d + 1]
    end
    y .~ Normal.((sum(S) + sum(Y) + sum(W) + sum(X) + sum(Xv) + sum(Z) + sum(V)) / 1e4, 1.0)
end
matrix(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    S = seeded_history(seeds, Rm .* exp(scale), gen_pmf, 14)
    I = renewal(gen_pmf, Rm .* exp(scale), past; pop = pool)
    C = renewal(gen_pmf, Rm .* exp(scale), past, mixing)
    X = redistributed_renewal(gen_pmf, Rm .* exp(scale), past, flows, share_m; pop = pool)
    Xv = redistributed_renewal(gen_pmf, Rm .* exp(scale), past, flows, share; pop = pool)
    Y = delay(delay_pmf, I, past)
    W = delay(C, past, D) do d
        delay_pmf[d + 1]
    end
    Z = delay(delay_pmf, I)
    V = delay(C, D) do d
        delay_pmf[d + 1]
    end
    y .~ Normal.((sum(S) + sum(Y) + sum(W) + sum(X) + sum(Xv) + sum(Z) + sum(V)) / 1e4, 1.0)
end
# the snag's model (BatchedNUTS, snag epirenewal-patch-885a1754): a T × P R from a shared
# rate and per-patch deviations, its seeded past, and the national total as row sums; once
# with the long-vector form wrapped in `vec` and `reshape`, once with the matrix form. Both
# read the total through `vec`, so they run on RKBRMI only.
toy_wrapped(d) = @brm d begin
    r ~ LogNormal(log(0.1), 0.3)
    dv[1:n_p] .~ Normal.(0.0, 0.3)
    seeded = (2.0 .* exp.(r .* seed_age)) * transpose(exp.(dv) ./ sum(exp.(dv)))
    Rm = exp.(base .+ r) * transpose(exp.(dv))
    I_p = vcat(seeded, reshape(renewal(g, vec(Rm[rdays, :]), seeded; pop = pops), n_ren, n_p))
    y .~ Normal.(vec(sum(I_p; dims = 2)), 1.0)
end
toy_matrix(d) = @brm d begin
    r ~ LogNormal(log(0.1), 0.3)
    dv[1:n_p] .~ Normal.(0.0, 0.3)
    seeded = (2.0 .* exp.(r .* seed_age)) * transpose(exp.(dv) ./ sum(exp.(dv)))
    Rm = exp.(base .+ r) * transpose(exp.(dv))
    I_p = vcat(seeded, renewal(g, Rm[rdays, :], seeded; pop = pops))
    y .~ Normal.(vec(sum(I_p; dims = 2)), 1.0)
end
end

# Each named value on both backends at one point: Stan's transformed parameters (a matrix's
# names run column by column, as `vec` does) and RK's values.
function values_both(brmi, names, q)
    stan = build(brmi)
    all_names = BridgeStan.param_names(stan.model; include_tp=true)
    constrained = BridgeStan.param_constrain(stan.model, q; include_tp=true)
    rk = RKBRMI(brmi)
    query = prepare_query(rk.model, BRM.rk_bound_plan(rk), names)
    map(name -> constrained[startswith.(all_names, "$name.")], names), Base.invokelatest(query, q)
end

@testset "several patches stated in matrices: a T × P series in, T × P out" begin
    patch_page = Page.renewal_patch_data()
    gen, delay_pmf = Float64.(patch_page.gen_pmf), Float64.(patch_page.delay_pmf)
    P, T, H = length(patch_page.pop), 60, 14
    Rm = 1.4 .+ 0.3 .* sin.((1:T) ./ 7 .+ (1:P)' ./ 2)
    past = 10.0 .* exp.(0.1 .* (-13:0)) .* (1:P)'
    mixing = [g == h ? 0.7 : 0.3 / (P - 1) for g in 1:P, h in 1:P]
    weights = [p == q ? 0.0 : exp(-abs(p - q) / 2) for p in 1:P, q in 1:P]
    flows = weights ./ sum(weights; dims=1)
    share_m = [0.05 + 0.03 * q + 0.2 * t / T for t in 1:T, q in 1:P]
    shared = (; seeds=log.(5.0 .* (1:P)), gen_pmf=gen, delay_pmf, D=length(delay_pmf), Rm, past, mixing,
              flows, share=vec(share_m), share_m, no_past=zeros(0, P))
    names, q = (:S, :I, :C, :Y, :W, :X, :Xv, :Z, :V), [0.1]
    for pool in ([4e3 * g for g in 1:P], 3e4, Inf)
        data = merge(shared, (; y=[0.0], R=vec(Rm), pool))
        stan_long, rk_long = values_both(MatrixModels.long(data), names, q)
        stan_matrix, rk_matrix = values_both(MatrixModels.matrix(data), names, q)
        for (name, sl, rl, sm, rm) in zip(names, stan_long, rk_long, stan_matrix, rk_matrix)
            @test size(rm) == (name === :S ? (H, P) : (T, P))
            @test vec(rm) == vec(rl)                    # RK: the long vector, read back T × P
            @test sm == sl                              # Stan: the same numbers, column by column
            @test vec(rm) ≈ sm rtol = 1e-12             # and the two backends agree
        end
        # anchored to the reference process of the pool testset above
        @test vec(rk_matrix[2]) ≈ pooled_reference(gen, vec(Rm) .* exp(0.1), past, pool) rtol = 1e-12
        @test vec(rk_matrix[3]) ≈ pooled_reference(gen, vec(Rm) .* exp(0.1), past, mixing, Inf) rtol = 1e-12
        redistributed = redistributed_reference(gen, vec(Rm) .* exp(0.1), past, flows, vec(share_m), pool)
        @test vec(rk_matrix[6]) ≈ redistributed rtol = 1e-12
        @test vec(rk_matrix[7]) ≈ redistributed rtol = 1e-12
        # with no history, each patch is delayed alone from its day 1
        for (delayed, series) in ((rk_matrix[8], rk_matrix[2]), (rk_matrix[9], rk_matrix[3]))
            @test delayed ≈ reduce(hcat, [no_past_delay(delay_pmf, series[:, g]) for g in 1:P]) rtol = 1e-12
        end
    end
    # one posterior on Stan and RK (Enzyme reverse mode), and the RK program's JAX module
    data = merge(shared, (; y=[0.0], pool=[4e3 * g for g in 1:P]))
    same_jax_module(same_posterior_rk(MatrixModels.matrix(data); seeds=1:2)...; seeds=1:1)
end

@testset "the snag's model: the matrix form is its vec/reshape wrapping" begin
    d = (; n=7, n_p=3, n_ren=5, rdays=[3, 4, 5, 6, 7], g=[0.5, 0.3, 0.2], base=collect(range(0.3, -0.2; length=7)),
           pops=[50.0, 80.0, 30.0], seed_age=[-1.0, 0.0], y=[0.5, 1.0, 2.0, 3.0, 2.5, 2.0, 1.0])
    wrapped, matrix = map((MatrixModels.toy_wrapped, MatrixModels.toy_matrix)) do model
        BRM.rk_logdensity_problem(RKBRMI(model(d)); ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    end
    @test LogDensityProblems.dimension(matrix) == LogDensityProblems.dimension(wrapped) == 4
    for seed in 1:3
        u = 0.3 .* randn(Xoshiro(seed), LogDensityProblems.dimension(wrapped))
        lp, grad = LogDensityProblems.logdensity_and_gradient(matrix, u)
        lp_wrapped, grad_wrapped = LogDensityProblems.logdensity_and_gradient(wrapped, u)
        @test isfinite(lp) && all(isfinite, grad)
        @test lp ≈ lp_wrapped rtol = 1e-12
        @test grad ≈ grad_wrapped rtol = 1e-10 atol = 1e-12
    end
end

# A T × P series is several patches, so beside one population's past (a vector) or one seed
# (a number) it has no reading. Stan has no such overload; RKBRMI refuses it with the reason
# instead of reading the matrix as one long series (which would carry each patch's last days
# into the next patch's first).
module MismatchModels
using BayesianRegressionModels, StanBlocks
using Distributions: Normal
using ..EpiRenewal
delay_past(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    Y = delay(pmf, Im .* exp(scale), past)
    y .~ Normal.(sum(Y), 1.0)
end
delay_past_body(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    Y = delay(Im .* exp(scale), past, 2) do d
        pmf[d + 1]
    end
    y .~ Normal.(sum(Y), 1.0)
end
renewal_past(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    Y = renewal(pmf, Rm .* exp(scale), past)
    y .~ Normal.(sum(Y), 1.0)
end
pooled_past(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    Y = renewal(pmf, Rm .* exp(scale), past; pop = 100.0)
    y .~ Normal.(sum(Y), 1.0)
end
one_seed(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    Y = seeded_history(seed, Rm .* exp(scale), pmf, 3)
    y .~ Normal.(sum(Y), 1.0)
end
# Separate inputs let each check fail in isolation while sharing a Stan build.
widths(data) = @brm data begin
    scale ~ Normal(0.0, 1.0)
    I = Im .* exp(scale)
    R = Rm .* exp(scale)
    Y = delay(pmf, I, direct_past)
    W = delay(I, body_past, 2) do d
        pmf[d + 1]
    end
    Z = delay(pmf, I)
    V = delay(I, 2) do d
        pmf[d + 1]
    end
    S = seeded_history(seeds, R, gen_pmf, 3)
    A = renewal(gen_pmf, R, independent_past)
    B = renewal(gen_pmf, R, pooled_past; pop = 1000.0)
    C = renewal(gen_pmf, R, coupled_past, mixing)
    X = redistributed_renewal(gen_pmf, R, export_past, mixing, share; pop = 1000.0)
    F = redistributed_renewal(gen_pmf, Rlong .* exp(scale), past, mixing, share_long)
    y .~ Normal.(sum(Y) + sum(W) + sum(Z) + sum(V) + sum(S) + sum(A) + sum(B) + sum(C) + sum(X) + sum(F), 1.0)
end
end

@testset "a T × P series beside one population's past or seed is refused" begin
    T, P = 6, 2
    Im = Float64[t + 10g for t in 1:T, g in 1:P]
    data = (; y=[0.0], Im, Rm=1.0 .+ Im ./ 300, pmf=[0.6, 0.4], past=[0.0, 1.0], seed=0.5)
    function rk_Y(model)
        rk = RKBRMI(model(data))
        Base.invokelatest(prepare_query(rk.model, BRM.rk_bound_plan(rk), (:Y,)), [0.0])
    end
    for (model, op, series, wanted) in (
            (MismatchModels.delay_past, :delay, :I, "population's vector; with nothing before day 1, leave `past` out"),
            (MismatchModels.delay_past_body, :delay, :I, "population's vector; with nothing before day 1, leave `past` out"),
            (MismatchModels.renewal_past, :renewal, :R, "`past` must be their H × P matrix"),
            (MismatchModels.pooled_past, :renewal, :R, "`past` must be their H × P matrix"),
            (MismatchModels.one_seed, :seeded_history, :R, "the seeds must be one per patch"))
        message = try
            rk_Y(model)
            "not refused"
        catch err
            sprint(showerror, err)
        end
        @test occursin("EpiRenewal.$op: `$series` is a T × P matrix (several patches", message)
        @test occursin(wanted, message)
        @test_throws Exception build(model(data))
    end
end

@testset "patch counts agree before matrix series are flattened" begin
    Im = [1. 10.; 2. 20.; 3. 30.]
    Rm = 1.0 .+ Im ./ 300
    past, share = [100. 200.], fill(0.1, 3, 2)
    data = (; y=[0.0], Im, Rm, Rlong=vec(Rm), pmf=[0., 1.], gen_pmf=[0.6, 0.4],
            seeds=log.([5., 10.]), past, direct_past=past, body_past=past,
            independent_past=past, pooled_past=past, coupled_past=past, export_past=past,
            mixing=[0. 1.; 1. 0.], share, share_long=share)
    names = (:Y, :W, :Z, :V, :S, :A, :B, :C, :X, :F)
    # A one-day lag cannot carry the last day of patch one into patch two.
    empty_delay = [0. 0.; 1. 10.; 2. 20.]
    for last_day in (3., 900.), history in (past, zeros(0, 2))
        series = copy(Im)
        series[end, 1] = last_day
        inputs = merge(data, (; Im=series, direct_past=history, body_past=history))
        stan, rk = values_both(MismatchModels.widths(inputs), names, [0.0])
        expected = isempty(history) ? empty_delay : [100. 200.; 1. 10.; 2. 20.]
        for (i, target) in enumerate((expected, expected, empty_delay, empty_delay))
            @test stan[i] == vec(target)
            @test rk[i] == target
        end
        for i in 5:length(names)
            @test stan[i] ≈ vec(rk[i]) rtol=1e-12
        end
    end

    # StanBlocks already guards repeated dimensions in the @deffun signatures.
    # It infers P from the first argument declaring it (the seeds for seeding).
    function check_width(change, message, stan_message)
        brmi = MismatchModels.widths(merge(data, change))
        @test_throws stan_message BridgeStan.param_constrain(build(brmi).model, [0.0]; include_tp=true)
        @test_throws message begin
            rk = RKBRMI(brmi)
            query = prepare_query(rk.model, BRM.rk_bound_plan(rk), names)
            Base.invokelatest(query, [0.0])
        end
    end
    history_error = "past must have 2 columns, got 1"
    stan_history = "`past` dim 2 (= 1) does not match `P` (= 2)"
    for key in (:direct_past, :body_past, :independent_past, :pooled_past, :coupled_past, :export_past)
        check_width((; key => past[:, 1:1]), history_error, stan_history)
    end
    for key in (:direct_past, :body_past)
        check_width((; key => zeros(0, 1)), history_error, stan_history)
    end
    check_width((; seeds=[0.5]), "log_I0 must have 2 seeds, got 1",
        "`R` dim 2 (= 2) does not match `P` (= 1), inferred from `log_I0`")
    for key in (:share, :share_long)
        check_width((; key => share[:, 1:1]), "share must have 2 columns, got 1",
            "`share` dim 2 (= 1) does not match `P` (= 2)")
    end
    # Same element count as a 3 × 2 share. A length check would accept this.
    check_width((; share_long=reshape(share, 6, 1)), "share must have 2 columns, got 1",
        "`share` dim 2 (= 1) does not match `P` (= 2)")
end

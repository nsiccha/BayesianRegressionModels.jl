# test/cell_latent_dirichlet.jl — a simplex per `@plate` cell:
# `theta ~ Dirichlet(K, a)` or `theta ~ Dirichlet(alpha)` on a bare cell name
# (snag `mixed-membership-1a1930a6`, design decision `0b9jgl5`).
#
# A data concentration uses the K - 1 coordinates of `shares(total)` with the
# total 1, `theta = softmax(sum_to_zero_constrain(y))`, and the density of the
# coordinates is the Dirichlet's at `theta` plus `sum(log.(theta))`. Checked:
# that density against an independent reading at RK points, RKBRMI against
# SBBRMI through the coordinate transport (value and gradient), the symmetric,
# shared and per-cell vector concentrations, starts, draws, and SVI giving
# each cell's simplex to the unit whose rows it reads.
#
# A concentration the model samples takes the stick frame on both backends
# (todo `0r1hdpi`, WarmupHMC snag `hierarchical-spa-1a7808bd`): stick `k` holds
# the fraction `V_k` of what the sticks before it left, with
# `logit(V_k) = log σ(s_k) / a_k − log σ(−s_k) / b_k`. Checked: the coordinates'
# density against an independent reading (the Dirichlet at the simplex plus the
# map's Jacobian, in extended precision where a weight underflows), RKBRMI
# against SBBRMI, a concentration from another simplex, finite values and
# gradients at concentrations of 1e-3 and 1e-6, starts, draws and SVI.
#
# Run: julia --startup-file=no --project=test test/cell_latent_dirichlet.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "stan_pushforward.jl"))
using Random, LinearAlgebra
import SpecialFunctions

# Long-format rows: S series of T rows, one simplex per series.
function mixing_data(; S=4, T=5, K=2, seed=1)
    rng = Xoshiro(seed)
    series = repeat(1:S, inner=T)
    N = length(series)
    X = round.(randn(rng, N, K); digits=3)
    (; y=round.(randn(rng, N); digits=3), x1=X[:, 1], x2=X[:, 2],
        x3=K >= 3 ? X[:, 3] : zeros(N), series, n=K, alpha0=1.5,
        alpha=collect(range(0.8, 2.0; length=K)))
end
const D2 = mixing_data()
const D3 = mixing_data(; K=3, seed=2)
# One concentration per cell, in a plate over the series.
const D3C = merge(D3, (; labels=collect(1:4),
    alpha_cells=[[1.0, 1.5, 2.0], [0.5, 0.5, 3.0], [2.0, 2.0, 2.0], [1.2, 0.7, 0.9]]))

symmetric(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for p in groups(series)
        theta ~ Dirichlet(n, alpha0)
        y[p] .~ Normal.(theta[1] .* x1[p] .+ theta[2] .* x2[p], sigma)
    end
end
concentration_vector(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for p in groups(series)
        theta ~ Dirichlet(alpha)
        y[p] .~ Normal.(theta[1] .* x1[p] .+ theta[2] .* x2[p] .+ theta[3] .* x3[p], sigma)
    end
end
per_cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    rows = groups(series => labels)
    @plate for i in eachindex(alpha_cells)
        theta ~ Dirichlet(alpha_cells[i])
        y[rows[i]] .~ Normal.(theta[1] .* x1[rows[i]] .+ theta[2] .* x2[rows[i]] .+
            theta[3] .* x3[rows[i]], sigma)
    end
end
# A sampled concentration: the Dirichlet's normalizing constant reads it.
sampled(data) = @brm data begin
    sigma ~ Exponential(1.0)
    a ~ LogNormal(0.0, 0.5)
    @plate for p in groups(series)
        theta ~ Dirichlet(n, a)
        y[p] .~ Normal.(theta[1] .* x1[p] .+ theta[2] .* x2[p], sigma)
    end
end

sampled3(data) = @brm data begin
    sigma ~ Exponential(1.0)
    a ~ LogNormal(0.0, 0.5)
    @plate for p in groups(series)
        theta ~ Dirichlet(n, a)
        y[p] .~ Normal.(theta[1] .* x1[p] .+ theta[2] .* x2[p] .+ theta[3] .* x3[p], sigma)
    end
end
# A shared simplex controls the concentration in every series.
hierarchical(data) = @brm data begin
    sigma ~ Exponential(1.0)
    beta ~ Dirichlet(n, gamma_n)
    @plate for p in groups(series)
        theta ~ Dirichlet(alpha_n .* beta)
        y[p] .~ Normal.(theta[1] .* x1[p] .+ theta[2] .* x2[p] .+ theta[3] .* x3[p], sigma)
    end
end

const AD = AutoEnzyme(; mode=Enzyme.Reverse)
softmax_values(y) = (z = BRM._brm_sum_to_zero_values(y); w = exp.(z .- maximum(z)); w ./ sum(w))

# The stick frame, read independently in the number type of `s`: the simplex
# of the coordinates `s` under the concentration `alpha`, and the density of
# `s`, the Dirichlet's at the simplex plus the log-Jacobian of the triangular
# map (`∂theta_k/∂s_k = rest_k V_k (1 − V_k) (σ(−s_k)/a_k + σ(s_k)/b_k)`).
function stick_reading(s::AbstractVector{T}, alpha) where {T}
    K = length(alpha)
    sigmoid(x) = inv(one(T) + exp(-x))
    theta, rest, logjac = zeros(T, K), one(T), zero(T)
    for k in 1:K-1
        a, b = T(alpha[k]), T(sum(alpha[k+1:K]))
        logit = log(sigmoid(s[k])) / a - log(sigmoid(-s[k])) / b
        # The fraction and what it leaves, each from its own exponential.
        V, W = sigmoid(logit), sigmoid(-logit)
        theta[k] = V * rest
        logjac += log(rest) + log(V) + log(W) + log(sigmoid(-s[k]) / a + sigmoid(s[k]) / b)
        rest *= W
    end
    theta[K] = rest
    density = SpecialFunctions.loggamma(T(sum(alpha))) + logjac +
        sum((T(alpha[k]) - 1) * log(theta[k]) - SpecialFunctions.loggamma(T(alpha[k])) for k in 1:K)
    theta, density
end
stick_values(s, alpha) = first(stick_reading(s, alpha))

# The model's log density at the RK point `u`, read independently: the priors
# with their log transforms' Jacobians, each cell's Dirichlet at its simplex
# plus `sum(log.(theta))`, and the observations.
# `coordinate(s, k)` reads cell `s`'s k-th simplex coordinate, `scalar(name)` a
# scalar's unconstrained value (`nothing` when the model has none).
function oracle(data, coordinate, scalar; concentration)
    sigma = exp(scalar(:sigma))
    lp = logpdf(Exponential(1.0), sigma) + log(sigma)
    a = nothing
    if scalar(:a) !== nothing
        a = exp(scalar(:a))
        lp += logpdf(LogNormal(0.0, 0.5), a) + log(a)
    end
    K = data.n
    X = hcat(data.x1, data.x2, data.x3)[:, 1:K]
    for s in sort!(unique(data.series))
        y = [coordinate(s, k) for k in 1:K-1]
        alpha = concentration === :vector ? data.alpha :
            concentration === :per_cell ? data.alpha_cells[s] :
            fill(concentration === :sampled ? a : data.alpha0, K)
        # A sampled concentration's simplex is in the stick frame.
        if concentration === :sampled
            theta, density = stick_reading(y, alpha)
            lp += density
        else
            theta = softmax_values(y)
            lp += logpdf(Dirichlet(alpha), theta) + sum(log.(theta))
        end
        rows = findall(==(s), data.series)
        lp += sum(logpdf.(Normal.(X[rows, :] * theta, sigma), data.y[rows]))
    end
    lp
end

function rk_oracle(rk, data, u; concentration)
    names = Symbol.(coordinate_names(rk.model.layout))
    at(name) = (j = findfirst(==(name), names); j === nothing ? nothing : u[j])
    oracle(data, (s, k) -> at(Symbol("theta.", s, ".", k)), at; concentration)
end
function check_model(brmi, data, label; concentration, points=3)
    rk = RKBRMI(brmi)
    problem = rk_logdensity_problem(check_rk_source_roundtrip(rk); ad_backend=AD)
    names = Symbol.(coordinate_names(rk.model.layout))
    S, K = length(unique(data.series)), data.n
    @test count(n -> startswith(String(n), "theta."), names) == S * (K - 1)
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    folder = joinpath(tempdir(), "brm-cell-dirichlet")
    mkpath(folder)
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(folder, label * ".stan"))
    t = brm_coordinate_transport(rk, sb, String.(BridgeStan.param_unc_names(stan.model)))
    rng = Xoshiro(17)
    d = LogDensityProblems.dimension(problem)
    for _ in 1:points
        u = 0.4 .* randn(rng, d)
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test value ≈ rk_oracle(rk, data, u; concentration) atol=1e-10 rtol=1e-11
        stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model,
            brm_rk_to_stan(t, u); propto=false, jacobian=true)
        @test value ≈ stan_value atol=1e-10 rtol=1e-11
        @test gradient ≈ brm_stan_to_rk(t, stan_gradient) atol=1e-9 rtol=1e-10
        @test brm_check_coordinate_transport(t, rk, stan.model, u) isa NamedTuple
    end
    (; rk, sb, stan, t, problem)
end

@stestset "symmetric Dirichlet(n, a): density, and RKBRMI against SBBRMI" begin
    check_model(symmetric(D2), D2, "symmetric"; concentration=:symmetric)
end

@stestset "Dirichlet(alpha) per cell with K = 3" begin
    check_model(per_cell(D3C), D3C, "per_cell"; concentration=:per_cell)
end

@stestset "a shared asymmetric concentration vector" begin
    # Four cells use the same three concentrations. Also check the ambiguous
    # equal-length case, where per-cell indexing could silently change the law.
    for S in (4, 3)
        data = mixing_data(; S, K=3, seed=2)
        check_model(concentration_vector(data), data, "shared"; concentration=:vector)
    end
end

@stestset "a sampled vector cannot supply the joint cell's size" begin
    model = @brm D3 begin
        conc[1:n] .~ LogNormal.(0, 1)
        @plate for p in groups(series)
            theta ~ Dirichlet(conc)
            y[p] .~ Normal.(theta[1] .* x1[p], 1)
        end
    end
    @test_throws "must depend only on bound data" RKBRMI(model)
end

@stestset "a sampled concentration takes the stick frame on both backends" begin
    checked = check_model(sampled(D2), D2, "sampled"; concentration=:sampled)
    code = StanBlocks.stan_code(checked.sb)
    @test occursin("dirichlet_stick_lpdf", code) && occursin("dirichlet_stick_log_simplex", code)
    # A concentration from the data keeps the simplex's own coordinates.
    @test !occursin("dirichlet_stick", StanBlocks.stan_code(SBBRMI(symmetric(D2);
        mod=@__MODULE__, total_groups=())))
    # K = 3 in the same frame.
    triple = check_model(sampled3(D3), D3, "sampled3"; concentration=:sampled)
    # More than one stick, in flat cell order. Each stick's fraction is
    # relative to the mass the preceding sticks left.
    theta = [0.2, 0.1, 0.7, 0.3, 0.4, 0.3, 0.8, 0.1, 0.1, 0.1, 0.6, 0.3]
    inits = (; theta, a=1e-3, sigma=0.5)
    start = brm_start(triple.rk, inits)
    u = start isa NamedTuple ? start.u : start
    v = brm_start(triple.sb, triple.stan.model, inits)
    @test brm_rk_to_stan(triple.t, u) ≈ v atol=1e-10
    @test vec(reduce(vcat, rk_restore_draws(triple.rk, reshape(u, :, 1)).theta)) ≈ theta atol=1e-10
end

@stestset "the frame follows the concentration through assignments" begin
    fixed = @brm D3 begin
        concentration = alpha0 / n
        @plate for p in groups(series)
            theta ~ Dirichlet(n, concentration)
            y[p] .~ Normal.(theta[1] .* x1[p], 1.0)
        end
    end
    learned = @brm (; y=[0.1, 0.3], n=3, amount=[1.0, 2.0]) begin
        a ~ LogNormal(0.0, 0.5)
        @plate for i in eachindex(y)
            concentration = a * amount[i] / n
            theta ~ Dirichlet(n, concentration)
            y[i] ~ Normal(theta[1], 0.2)
        end
    end
    for (model, uses_sticks) in ((fixed, false), (learned, true))
        code = StanBlocks.stan_code(SBBRMI(model; mod=@__MODULE__, total_groups=()))
        @test occursin("dirichlet_stick_lpdf", code) == uses_sticks
        rk = RKBRMI(model)
        u = zeros(rk.model.layout.total)
        theta = first(ReactiveKernelsPPL.constrain(rk.model.layout, u).theta)
        expected = uses_sticks ? stick_values(zeros(2), fill(1/3, 3)) : fill(1/3, 3)
        @test theta ≈ expected
    end
    # The model computes a different concentration for each cell. The
    # inverse must read the local value at the start of the shared parameter.
    rk = RKBRMI(learned)
    sb = SBBRMI(learned; mod=@__MODULE__, total_groups=())
    stan = StanBlocks.stan_instantiate(sb;
        path=joinpath(mkpath(joinpath(tempdir(), "brm-cell-dirichlet")), "local.stan"))
    t = brm_coordinate_transport(rk, sb, String.(BridgeStan.param_unc_names(stan.model)))
    inits = (; theta=[[0.2, 0.5, 0.3], [0.2, 0.5, 0.3]], a=0.4)
    start = brm_start(rk, inits)
    u = start isa NamedTuple ? start.u : start
    v = brm_start(sb, stan.model, inits)
    @test brm_rk_to_stan(t, u) ≈ v atol=1e-10
    @test ReactiveKernelsPPL.constrain(rk.model.layout, u).theta ≈ inits.theta
end

@stestset "the stick frame stays finite and exact where a weight underflows" begin
    # The coordinate transport pairs two backends of one BRMI instance.
    brmi = sampled(D2)
    rk = RKBRMI(brmi)
    problem = rk_logdensity_problem(rk; ad_backend=AD)
    names = Symbol.(coordinate_names(rk.model.layout))
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    stan = StanBlocks.stan_instantiate(sb;
        path=joinpath(mkpath(joinpath(tempdir(), "brm-cell-dirichlet")), "underflow.stan"))
    t = brm_coordinate_transport(rk, sb, String.(BridgeStan.param_unc_names(stan.model)))
    S = length(unique(D2.series))
    for concentration in (1e-3, 1e-6)
        u = zeros(length(names))
        u[findfirst(==(:a), names)] = log(concentration)
        u[findfirst(==(:sigma), names)] = 0.2
        coordinates = (-2.0, 1.5, -0.9, 3.0)
        for s in 1:S
            u[findfirst(==(Symbol("theta.", s, ".1")), names)] = coordinates[s]
        end
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test isfinite(value) && all(isfinite, gradient)
        # Every simplex of this point has a weight below the smallest Float64.
        weights = rk_restore_draws(rk, reshape(u, :, 1)).theta
        @test all(w -> any(iszero, w) && sum(w) ≈ 1, weights)
        # The independent reading in extended precision, where no weight is zero.
        exact, exact_grad = setprecision(BigFloat, 512) do
            function target(x)
                at(name) = (j = findfirst(==(name), names); j === nothing ? nothing : x[j])
                oracle(D2, (s, k) -> at(Symbol("theta.", s, ".", k)), at; concentration=:sampled)
            end
            x, h = big.(u), big"1e-20"
            g = map(eachindex(x)) do j
                hi, lo = copy(x), copy(x)
                hi[j] += h
                lo[j] -= h
                Float64((target(hi) - target(lo)) / (2h))
            end
            Float64(target(x)), g
        end
        @test value ≈ exact rtol=1e-10
        @test gradient ≈ exact_grad atol=1e-8 rtol=1e-10
        stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model,
            brm_rk_to_stan(t, u); propto=false, jacobian=true)
        @test isfinite(stan_value) && all(isfinite, stan_gradient)
        @test stan_value ≈ value rtol=1e-10
        @test brm_stan_to_rk(t, stan_gradient) ≈ gradient rtol=1e-8
    end
end

@stestset "a concentration from another simplex (SBBRMI)" begin
    data = merge(D3, (; gamma_n=0.5, alpha_n=2.0))
    sb = SBBRMI(hierarchical(data); mod=@__MODULE__, total_groups=())
    code = StanBlocks.stan_code(sb)
    @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
    @test occursin("dirichlet_stick_lpdf", code)
    stan = StanBlocks.stan_instantiate(sb;
        path=joinpath(mkpath(joinpath(tempdir(), "brm-cell-dirichlet")), "hierarchical.stan"))
    S, K = length(unique(data.series)), data.n
    # sigma, the shared simplex and one simplex per series.
    @test BridgeStan.param_unc_num(stan.model) == 1 + (K - 1) + S * (K - 1)
    physical(u) = Dict(zip(BridgeStan.param_names(stan.model; include_tp=true),
        BridgeStan.param_constrain(stan.model, u; include_tp=true)))
    entry(v, stem, index...) = v[only(n for n in keys(v)
        if n == join((stem, index...), ".") || endswith(n, "_" * join((stem, index...), "."))) ]
    beta(v) = [entry(v, "beta", k) for k in 1:K]
    theta(v, s) = [entry(v, "theta", k, s) for k in 1:K]
    X = hcat(data.x1, data.x2, data.x3)
    function law(v)
        lp = logpdf(Exponential(1.0), v["sigma"]) + logpdf(Dirichlet(K, data.gamma_n), beta(v))
        for s in 1:S
            rows = findall(==(s), data.series)
            lp += logpdf(Dirichlet(data.alpha_n .* beta(v)), theta(v, s)) +
                sum(logpdf.(Normal.(X[rows, :] * theta(v, s), v["sigma"]), data.y[rows]))
        end
        lp
    end
    independent(v) = [v["sigma"]; beta(v)[1:K-1]; reduce(vcat, (theta(v, s)[1:K-1] for s in 1:S))]
    rng = Xoshiro(29)
    for _ in 1:3
        u = 0.4 .* randn(rng, BridgeStan.param_unc_num(stan.model))
        v = physical(u)
        @test all(s -> sum(theta(v, s)) ≈ 1, 1:S)
        lp = BridgeStan.log_density(stan.model, u; propto=false, jacobian=true)
        @test lp ≈ law(v) + log_jacobian(x -> independent(physical(x)), u) atol=1e-6
    end
    # A small shared weight gives every series a small concentration; the
    # density and its gradient stay finite.
    u = 0.5 .* randn(rng, BridgeStan.param_unc_num(stan.model))
    unc = String.(BridgeStan.param_unc_names(stan.model))
    u[findall(startswith("beta"), unc)] .= [40.0, -35.0][1:K-1]
    value, gradient = BridgeStan.log_density_gradient(stan.model, u; propto=false, jacobian=true)
    @test isfinite(value) && all(isfinite, gradient)
end

@stestset "draws and starts read the simplex by its name" begin
    rk = RKBRMI(symmetric(D2))
    names = Symbol.(coordinate_names(rk.model.layout))
    U = 0.5 .* randn(Xoshiro(3), length(names), 4)
    draws = rk_restore_draws(rk, U)
    S = length(unique(D2.series))
    @test length(draws.theta) == S
    for s in 1:S
        @test size(draws.theta[s]) == (2, 4)
        @test all(x -> isapprox(x, 1; atol=1e-12), sum(draws.theta[s]; dims=1))
        @test all(>(0), draws.theta[s])
        y = U[findfirst(==(Symbol("theta.", s, ".1")), names), :]
        @test draws.theta[s][:, 2] ≈ softmax_values([y[2]]) rtol=1e-12
    end
    theta = [[0.3, 0.7], [0.5, 0.5], [0.9, 0.1], [0.25, 0.75]]
    start = brm_start(rk, (; theta, sigma=0.5))
    u = start isa NamedTuple ? start.u : start
    r = rk_restore_draws(rk, reshape(u, :, 1))
    @test [vec(r.theta[s]) for s in 1:S] ≈ theta rtol=1e-10
    @test only(r.sigma) ≈ 0.5 rtol=1e-12
    @test_throws "sum to 1" brm_start(rk, (; theta=[[0.3, 0.6], [0.5, 0.5], [0.9, 0.1], [0.2, 0.8]],
        sigma=0.5))
    # SBBRMI: the same start, through the cell's coordinates `theta_coordinates`.
    sb = SBBRMI(symmetric(D2); mod=@__MODULE__, total_groups=())
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(tempdir(), "brm-cell-dirichlet", "start.stan"))
    v = brm_start(sb, stan.model, (; theta, sigma=0.5))
    values = BridgeStan.param_constrain(stan.model, v; include_tp=true)
    names = String.(BridgeStan.param_names(stan.model; include_tp=true))
    at(k, s) = values[only(findall(n -> endswith(n, "_theta.$k.$s"), names))]
    @test [[at(k, s) for k in 1:2] for s in 1:S] ≈ theta rtol=1e-10
    @test_throws "sum to 1" brm_start(sb, stan.model,
        (; theta=[[0.3, 0.6], [0.5, 0.5], [0.9, 0.1], [0.2, 0.8]], sigma=0.5))
end

@stestset "the stick frame: draws and starts read the simplex by its name" begin
    brmi = sampled(D2)
    rk = RKBRMI(brmi)
    names = Symbol.(coordinate_names(rk.model.layout))
    S = length(unique(D2.series))
    U = 0.5 .* randn(Xoshiro(5), length(names), 4)
    draws = rk_restore_draws(rk, U)
    a = exp.(U[findfirst(==(:a), names), :])
    for s in 1:S
        @test size(draws.theta[s]) == (2, 4)
        @test all(x -> isapprox(x, 1; atol=1e-12), sum(draws.theta[s]; dims=1))
        coordinate = U[findfirst(==(Symbol("theta.", s, ".1")), names), :]
        @test draws.theta[s][:, 3] ≈ stick_values([coordinate[3]], fill(a[3], 2)) rtol=1e-12
    end
    # A start names the simplex; its coordinates follow from the started
    # concentration, whatever the order of the start's entries.
    theta = [[0.3, 0.7], [0.5, 0.5], [0.9, 0.1], [0.25, 0.75]]
    for inits in ((; theta, sigma=0.5, a=0.2), (; a=3.0, theta, sigma=0.5))
        start = brm_start(rk, inits)
        u = start isa NamedTuple ? start.u : start
        r = rk_restore_draws(rk, reshape(u, :, 1))
        @test [vec(r.theta[s]) for s in 1:S] ≈ theta rtol=1e-9
        @test only(r.a) ≈ inits.a rtol=1e-12
    end
    @test_throws "sum to 1" brm_start(rk, (; theta=[[0.3, 0.6], [0.5, 0.5], [0.9, 0.1], [0.2, 0.8]],
        sigma=0.5, a=1.0))
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(tempdir(), "brm-cell-dirichlet", "stick_start.stan"))
    for inits in ((; theta, sigma=0.5, a=0.2), (; a=3.0, theta, sigma=0.5))
        v = brm_start(sb, stan.model, inits)
        values = BridgeStan.param_constrain(stan.model, v; include_tp=true)
        stan_names = String.(BridgeStan.param_names(stan.model; include_tp=true))
        at(k, s) = values[only(findall(n -> endswith(n, "_theta.$k.$s"), stan_names))]
        @test [[at(k, s) for k in 1:2] for s in 1:S] ≈ theta rtol=1e-9
        @test values[only(findall(==("a"), stan_names))] ≈ inits.a rtol=1e-12
        # The two backends start at the same point.
        t = brm_coordinate_transport(rk, sb, String.(BridgeStan.param_unc_names(stan.model)))
        start = brm_start(rk, inits)
        @test brm_rk_to_stan(t, start isa NamedTuple ? start.u : start) ≈ v rtol=1e-8 atol=1e-9
    end
    @test_throws "sum to 1" brm_start(sb, stan.model,
        (; theta=[[0.3, 0.6], [0.5, 0.5], [0.9, 0.1], [0.2, 0.8]], sigma=0.5, a=1.0))
end

# A level per series beside its simplex.
with_levels(data) = @brm data begin
    sigma ~ Exponential(1.0)
    mu ~ 0 + (1 | series)
    @plate for p in groups(series)
        theta ~ Dirichlet(n, alpha0)
        y[p] .~ Normal.(mu[p] .+ theta[1] .* x1[p] .+ theta[2] .* x2[p], sigma)
    end
end

# The same with a sampled concentration: each simplex in the stick frame.
with_levels_sampled(data) = @brm data begin
    sigma ~ Exponential(1.0)
    a ~ LogNormal(0.0, 0.5)
    mu ~ 0 + (1 | series)
    @plate for p in groups(series)
        theta ~ Dirichlet(n, a)
        y[p] .~ Normal.(mu[p] .+ theta[1] .* x1[p] .+ theta[2] .* x2[p] .+ theta[3] .* x3[p], sigma)
    end
end

# SVI's split of the density, a global term plus one term per unit, sums to the
# sampler's density in value and gradient. A stick simplex's density is its
# geometry's log-Jacobian (RKPPL's `:log_jacobian`, with a zero `:prior`), so
# this checks that the split keeps it.
function check_svi_split(t)
    m = t.m
    sampler = prepare_sampler(m.backend.model, rk_bound_plan(m.backend), m.unit; backend=AD)
    for offset in (-0.23, 0.31)
        u = [0.12sin(i) + offset for i in eachindex(m.unit)]
        g = u[t.globals]
        value, gg = BRM._brm_svi_global_term(t, g)
        grad = zeros(length(u))
        grad[t.globals] .= gg
        for (i, block) in enumerate(t.units)
            gg, gz = zeros(length(g)), zeros(length(block))
            value += BRM._brm_svi_unit_term!(gg, gz, t, i, g, u[block])
            grad[t.globals] .+= gg
            grad[block] .+= gz
        end
        expected_grad = similar(u)
        expected, _ = sampler_value_and_gradient!(sampler, expected_grad, u)
        @test value ≈ expected atol=2e-10 rtol=2e-12
        @test grad ≈ expected_grad atol=2e-9 rtol=2e-10
    end
end

@stestset "SVI assigns each simplex to its series" begin
    for (model, population) in ((with_levels, ("sigma",)), (with_levels_sampled, ("sigma", "a")))
        rk = RKBRMI(model(D3))
        m = brm_nlme_model(rk; ad_backend=AD, subject_group=:series)
        t = BRM._brm_svi_target(m)
        names = string.(m.view.coordinates)
        for (j, name) in enumerate(names)
            startswith(name, "theta.") || continue
            series = parse(Int, split(name, '.')[2])
            @test t.ownership.owner[j] == findfirst(==(series), m.view.levels)
        end
        @test count(n -> startswith(n, "theta."), names) == length(unique(D3.series)) * (D3.n - 1)
        for name in population
            @test t.ownership.owner[findfirst(==(name), names)] == 0
        end
        check_svi_split(t)
        fit = brm_svi_fit(m; batch_size=2, max_iterations=30, rng=Xoshiro(9))
        @test size(fit.draws, 1) == length(names)
        @test all(isfinite, fit.draws)
    end
end

@stestset "refusals name the spelling" begin
    message(f) = try f(); "" catch e; sprint(showerror, e) end
    @test occursin("positional arguments", message(() -> @eval @brm begin
        @plate for p in groups(series)
            theta ~ Dirichlet(alpha; check_args=false)
            y[p] .~ Normal.(theta[1], 1.0)
        end
    end))
end

using Test, Distributions, BayesianRegressionModels, StanBlocks, Logging
import BridgeStan, ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme

const formula_product = @brm begin
    g ~ 1 + (1 | kind)
    b ~ 1 + (1 | kind)
    effect(g, Intercept) ~ Normal(0, 1)
    effect(b, Intercept) ~ Normal(0, 1)
    sd(g, kind) ~ Exponential(1)
    sd(b, kind) ~ Exponential(1)
    effort = exp.(log_weight) .* (A * exp.(g))
    joint = exp.(log_weight) .* (A * exp.(g .+ b))
    y ~ Normal(effort + joint, 1)
end

const product_data = (; A=[1.0 2.0; 0.5 3.0; 2.0 0.2; 0.3 1.2],
    kind=["second", "first"], log_weight=[-0.2, 0.1, 0.3, -0.1],
    y=[1.0, 2.0, 0.0, -1.0])
const product_square = merge(product_data, (; A=[0.2 1.1; 1.5 0.3],
    log_weight=[0.1, -0.1], y=[0.5, 1.0]))

function product_values(values, data)
    g, b, effort, joint = (getproperty(values, key) for key in (:g, :b, :effort, :joint))
    @test length(g) == length(data.kind)
    @test length(b) == length(data.kind)
    @test effort ≈ exp.(data.log_weight) .* (data.A * exp.(g)) atol=1e-10
    @test joint ≈ exp.(data.log_weight) .* (data.A * exp.(g .+ b)) atol=1e-10
end

function product_stan_values(stan, u, data)
    names = BridgeStan.param_names(stan; include_tp=true, include_gq=false)
    values = BridgeStan.param_constrain(stan, u; include_tp=true, include_gq=false)
    named = Dict(zip(names, values))
    (; (key => [named["$key.$i"] for i in 1:n] for (key, n) in
        ((:g, length(data.kind)), (:b, length(data.kind)),
         (:effort, length(data.y)), (:joint, length(data.y))))...)
end

function product_gradient(logdensity, value_and_gradient, u)
    value, gradient = value_and_gradient(u)
    @test isfinite(value)
    @test all(isfinite, gradient)
    h = 1e-5
    fd = map(eachindex(u)) do j
        plus, minus = copy(u), copy(u)
        plus[j] += h
        minus[j] -= h
        (logdensity(plus) - logdensity(minus)) / (2h)
    end
    @test gradient ≈ fd atol=2e-5 rtol=2e-5
end

@testset "formula vectors contract a data matrix" begin
    for builder in (formula_product, brm(formula_product.source; mod=@__MODULE__))
        model = builder(product_data)
        code = stan_code(SBBRMI(model; mod=@__MODULE__))
        @test occursin("A *", code)
        @test !occursin("A .*", code)
        rk = RKBRMI(model)
        for (backend, data) in ((rk, product_data), (reprocess(rk, product_square), product_square))
            problem = rk_logdensity_problem(backend; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
            u = collect(range(-0.2, 0.3; length=LogDensityProblems.dimension(problem)))
            values = rk_draw_values(backend, reshape(u, :, 1), (:g, :b, :effort, :joint))
            product_values(map(only, values), data)
            product_gradient(x -> LogDensityProblems.logdensity(problem, x),
                x -> LogDensityProblems.logdensity_and_gradient(problem, x), u)
        end
    end
end

@testset "formula contraction retains sum-to-zero groups and replay" begin
    model = formula_product(product_data)
    square = product_square
    for options in ((;), (; s2z_groups=[:kind], s2z_rho=[:g => 1.0, :b => 1.0]))
        sb = SBBRMI(model; mod=@__MODULE__, options...)
        @test length(s2z_effect_blocks(sb)) == (isempty(options) ? 0 : 2)
        for (backend, data) in ((sb, product_data), (reprocess(sb, square), square))
            stan = stan_instantiate(backend).model
            u = collect(range(-0.2, 0.3; length=BridgeStan.param_unc_num(stan)))
            product_values(product_stan_values(stan, u, data), data)
            product_gradient(x -> BridgeStan.log_density(stan, x; propto=false),
                x -> BridgeStan.log_density_gradient(stan, x; propto=false), u)
        end
    end
end

@testset "formula row count, forward reads and explicit row scaling" begin
    # A formula has one value per input row, even when levels repeat.
    repeated = merge(product_data, (; A=[1.0 0.2 0.5; 0.4 1.2 0.3; 0.2 0.3 1.1; 0.5 0.1 0.7],
        kind=["a", "b", "a"]))
    @test occursin("A *", stan_code(SBBRMI(formula_product(repeated); mod=@__MODULE__)))
    forward = @brm begin
        effort = A * exp.(g)
        y ~ Normal(effort, 1)
        g ~ 1 + (1 | kind)
    end
    @test occursin("A *", stan_code(SBBRMI(forward(product_data); mod=@__MODULE__)))
    # Dotted scalar calls preserve the shape of a declared vector as well.
    declared = @brm begin
        g[1:K] .~ Normal.(0, 1)
        effort = A * exp.(g)
        y ~ Normal(effort, 1)
    end
    @test occursin("A *", stan_code(SBBRMI(declared(merge(product_data, (; K=2))); mod=@__MODULE__)))
    # Population-only and linked predictors use the same row evidence.
    for source in ("g ~ 1 + x; effort = A * exp.(g); y ~ Normal(effort, 1)",
            "log(g) ~ 1 + x; effort = A * g; y ~ Normal(effort, 1)")
        model = brm(source; mod=@__MODULE__)(merge(product_data, (; x=[-0.5, 0.8])))
        @test occursin("A *", stan_code(SBBRMI(model; mod=@__MODULE__)))
    end
    # A square design is Julia's matrix product too (up to BRM 0.2.550 it
    # scaled rows, and the build says so); `.*` scales rows.
    square = (; A=[1.0 0.2; 0.4 1.2], kind=["a", "b"], y=0.5)
    bare = brm("g ~ 1 + (1 | kind); value = A * exp.(g); y ~ Normal(sum(value), 1)"; mod=@__MODULE__)
    dotted = brm("g ~ 1 + (1 | kind); value = A .* exp.(g); y ~ Normal(sum(value), 1)"; mod=@__MODULE__)
    bare_code = stan_code(SBBRMI(@test_logs((:warn, r"is Julia's matrix product"),
        min_level=Logging.Warn, bare(square)); mod=@__MODULE__))
    @test occursin("A *", bare_code)
    @test bare_code != stan_code(SBBRMI(dotted(square); mod=@__MODULE__))
end

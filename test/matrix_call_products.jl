using Test, Distributions, BayesianRegressionModels, StanBlocks
import BridgeStan, ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
import BayesianRegressionModels: _rk_callable_source!

# A data matrix times a vector that a call computed: a caller-defined Julia
# function or a library operator (StanBlocks `@deffun`) states no shape, so the
# builder evaluates it once to learn its length (snag matrix-times-cal-2f14fe81).
twice(v::AbstractVector) = 2 .* v
scaled_by(v::AbstractVector; by=2.0) = by .* v
rowwise(v::AbstractVector) = v[1:3]
picky(v::AbstractVector) = all(<(1), v) ? 2 .* v : throw(DomainError(v, "needs entries below 1"))

# `lagged(x, first)`: x moved one row down, `first` in the first row.
StanBlocks.@deffun lagged(x::vector[n], first::real)::vector[n] = begin
    y::vector[n]
    y[1] = first
    for i in 2:n
        y[i] = x[i - 1]
    end
    y
end
lagged_julia(x, first) = vcat(first, x[1:end-1])
# The operator is Stan-only (no Julia method), so RK runs it as a graph, as a
# library package supplies one (EpiRenewal's src/rk.jl).
function _rk_callable_source!(definitions, bindings, entry, ::typeof(lagged), ::Val{2})
    push!(definitions, :(ReactiveKernels.@kernel $entry(x, first) = begin
        y = plate(eachindex(x)) do i
            i == 1 ? first : x[max(i - 1, 1)]
        end
        return y
    end))
    :done
end

const call_product = @brm begin
    a ~ Normal(0, 1)
    v = twice(exp.(a .+ x))
    mu = X * v
    y ~ Normal(mu, 1)
end

const call_data = (; x=[0.1, 0.2, 0.3, 0.4, 0.5],
    X=[1.0 0 0 0 0; 0 1 1 0 0; 0 0 0 1 1], y=[1.0, 2.0, 3.0])
# Replay on a design with a different number of rows, square included.
const call_replays = (merge(call_data, (; X=[0.5 0 1 0 0; 0 1 0 0 1; 1 0 0 1 0; 0 0 1 0 0],
        y=[1.5, 2.0, 0.5, 1.0])),
    merge(call_data, (; X=[1.0 0 0 0 1; 0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0; 0 1 0 0 1],
        y=[1.5, 2.0, 0.5, 1.0, 2.5])))

call_oracle(a, data; v=twice(exp.(a .+ data.x))) =
    logpdf(Normal(), a) + sum(logpdf.(Normal.(data.X * v, 1), data.y))

# The same product through the library operator, which Stan can also emit.
const operator_product = @brm begin
    a ~ Normal(0, 1)
    v = lagged(exp.(x), a)
    mu = X * v
    y ~ Normal(mu, 1)
end
operator_oracle(a, data) = call_oracle(a, data; v=lagged_julia(exp.(data.x), a))

function call_gradient(logdensity, value_and_gradient, u)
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

function check_rk_call(rk, data, oracle)
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    @test LogDensityProblems.dimension(problem) == 1
    for a in (0.0, -0.3, 0.4)
        @test LogDensityProblems.logdensity(problem, [a]) ≈ oracle(a, data) atol=1e-10
    end
    call_gradient(u -> LogDensityProblems.logdensity(problem, u),
        u -> LogDensityProblems.logdensity_and_gradient(problem, u), [0.2])
end

@testset "a data matrix contracts with a call result on RKBRMI" begin
    for builder in (call_product, brm(call_product.source; mod=@__MODULE__))
        rk = RKBRMI(builder(call_data))
        source = rkppl_source(rk; part=:main)
        @test occursin("X * v", source)
        @test !occursin("X .* v", source)
        check_rk_call(rk, call_data, call_oracle)
        for data in call_replays
            check_rk_call(reprocess(rk, data), data, call_oracle)
        end
    end
end

@testset "a call result contracts in likelihoods, with keywords and forward reads" begin
    direct = @brm begin
        a ~ Normal(0, 1)
        y ~ Normal(X * twice(exp.(a .+ x)), 1)
    end
    keyword = @brm begin
        a ~ Normal(0, 1)
        v = scaled_by(exp.(a .+ x); by=2.0)
        mu = X * v
        y ~ Normal(mu, 1)
    end
    # `a` is declared after the product reads it.
    forward = @brm begin
        v = twice(exp.(a .+ x))
        mu = X * v
        y ~ Normal(mu, 1)
        a ~ Normal(0, 1)
    end
    for builder in (direct, keyword, forward)
        rk = RKBRMI(builder(call_data))
        @test !occursin("X .*", rkppl_source(rk; part=:main))
        check_rk_call(rk, call_data, call_oracle)
    end
end

@testset "a library operator's result contracts" begin
    rk = RKBRMI(operator_product(call_data))
    @test !occursin("X .*", rkppl_source(rk; part=:main))
    check_rk_call(rk, call_data, operator_oracle)
end

@testset "row scaling and undecidable shapes keep bare * as before" begin
    # Three entries scale the three rows: the 0.2.x meaning of bare `*`.
    rows = @brm begin
        a ~ Normal(0, 1)
        w = rowwise(exp.(a .+ x))
        scaled = X * w
        y ~ Normal(sum(scaled), 1)
    end
    data = merge(call_data, (; y=2.0))
    @test occursin("X .* w", rkppl_source(RKBRMI(rows(data)); part=:main))
    # A square design never contracts under bare `*`, whatever the length.
    square_builder = @brm begin
        a ~ Normal(0, 1)
        v = twice(exp.(a .+ x))
        scaled = X * v
        y ~ Normal(sum(scaled), 1)
    end
    square = merge(call_data, (; X=[1.0 0 0 0 0; 0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0; 0 0 0 0 1],
        y=2.0))
    @test occursin("X .* v", rkppl_source(RKBRMI(square_builder(square)); part=:main))
    # A call that fails on the placeholder values (exp(0.5 + x) > 1): the
    # product keeps row scaling, and the builder says why.
    failing = @brm begin
        a ~ Normal(0, 1)
        v = picky(exp.(a .+ x))
        mu = X * v
        y ~ Normal(mu, 1)
    end
    model = @test_logs (:warn, r"could not tell the length of `v`") match_mode=:any failing(call_data)
    @test occursin("X .* v", rkppl_source(RKBRMI(model); part=:main))
end

# Stan emits a library operator; a plain Julia function has no Stan form.
@testset "a data matrix contracts with a call result on SBBRMI" begin
    model = operator_product(call_data)
    sb = SBBRMI(model; mod=@__MODULE__)
    code = stan_code(sb)
    @test occursin("X * v", code)
    @test !occursin("X .* v", code)
    mktempdir() do dir
        for (backend, data) in ((sb, call_data), (reprocess(sb, call_replays[1]), call_replays[1]))
            stan = stan_instantiate(backend; path=joinpath(dir, "operator_product.stan")).model
            @test BridgeStan.param_unc_names(stan) == ["a"]
            for a in (0.0, -0.3, 0.4)
                @test BridgeStan.log_density(stan, [a]; propto=false) ≈ operator_oracle(a, data) atol=1e-10
            end
            call_gradient(u -> BridgeStan.log_density(stan, u; propto=false),
                u -> BridgeStan.log_density_gradient(stan, u; propto=false), [0.2])
        end
    end
end

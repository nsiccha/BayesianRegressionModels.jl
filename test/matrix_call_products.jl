using Test, Distributions, BayesianRegressionModels, StanBlocks, Logging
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
no_probe_value(_x) = nothing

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
    y .~ Normal.(mu, 1)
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
    y .~ Normal.(mu, 1)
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
    call_gradient(u -> oracle(only(u), data),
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
        y .~ Normal.(X * twice(exp.(a .+ x)), 1)
    end
    keyword = @brm begin
        a ~ Normal(0, 1)
        v = scaled_by(exp.(a .+ x); by=2.0)
        mu = X * v
        y .~ Normal.(mu, 1)
    end
    # `a` is declared after the product reads it.
    forward = @brm begin
        v = twice(exp.(a .+ x))
        mu = X * v
        y .~ Normal.(mu, 1)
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

@testset "computed vector literals supply numeric call arguments" begin
    literal = @brm begin
        a ~ Normal(0, 1)
        seed = exp(a)
        v = twice([seed, a + 1, 0.3, a, -2.0])
        mu = X * v
        y .~ Normal.(mu, 1)
    end
    forward_literal = @brm begin
        v = twice([exp(a), a + 1, 0.3, a, -2.0])
        mu = X * v
        y ~ Normal(mu, 1)
        a ~ Normal(0, 1)
    end
    oracle(a, d) = call_oracle(a, d; v=2 .* [exp(a), a + 1, 0.3, a, -2.0])
    for builder in (literal, forward_literal)
        rk = RKBRMI(builder(call_data))
        @test occursin("X * v", rkppl_source(rk; part=:main))
        check_rk_call(rk, call_data, oracle)
        check_rk_call(reprocess(rk, call_replays[1]), call_replays[1], oracle)
    end
end

# The PMF is itself computed from model values, not supplied as data. This
# exercises the complete public EpiRenewal call chain from co-report 7147d2aa.
include(joinpath(@__DIR__, "..", "examples", "EpiRenewal", "src", "EpiRenewal.jl"))
using .EpiRenewal: delay

const distribution_call_product = @brm begin
    a ~ Normal(0, 1)
    q = censored_pmf(Gamma(exp(a), 1.0); D=4)
    v = delay(q, twice(exp.(a .+ x)), past)
    mu = X * v
    y ~ Normal(mu, 1)
end
const data_pmf_product = @brm begin
    a ~ Normal(0, 1)
    v = delay(pmf, twice(exp.(a .+ x)), past)
    mu = X * v
    y ~ Normal(mu, 1)
end
const scaled_distribution_product = @brm begin
    a ~ Normal(0, 1)
    q = censored_pmf(Gamma(exp(a), 1.0); D=4, drop_zero=true)
    v = exp(a) .* delay(q, exp.(a .+ x), past) .+ 0.1
    mu = X * v
    y ~ Normal(mu, 1)
end
const pmf_product = @brm begin
    a ~ Normal(0, 1)
    v = censored_pmf(Gamma(exp(a), 1.0); D=5)
    mu = X * v
    y ~ Normal(mu, 1)
end

# An independent convolution, including nonzero pre-observation history.
function delay_call_oracle(a, data, q; scaled=false)
    onsets = (scaled ? 1 : 2) .* exp.(a .+ data.x)
    history = vcat(zeros(length(q)), data.past, onsets)
    offset = length(q) + length(data.past)
    v = [sum(q[d] * history[offset + t - d + 1] for d in eachindex(q))
         for t in eachindex(onsets)]
    scaled && (v = exp(a) .* v .+ 0.1)
    call_oracle(a, data; v)
end
distribution_call_oracle(a, data; scaled=false) = delay_call_oracle(a, data,
    censored_pmf(Gamma(exp(a), 1.0); D=4, drop_zero=scaled); scaled)

@testset "a parameter-derived distribution feeds a matrix operand" begin
    data = merge(call_data, (; past=[0.2, 0.4], pmf=[0.5, 0.3, 0.2]))
    cases = ((distribution_call_product, distribution_call_oracle),
        (data_pmf_product, (a, d) -> delay_call_oracle(a, d, d.pmf)),
        (scaled_distribution_product, (a, d) -> distribution_call_oracle(a, d; scaled=true)),
        (pmf_product, (a, d) -> call_oracle(a, d; v=censored_pmf(Gamma(exp(a), 1.0); D=5))))
    for (builder, oracle) in cases
        rk = RKBRMI(builder(data))
        @test occursin("X * v", rkppl_source(rk; part=:main))
        check_rk_call(rk, data, oracle)
        for replay in call_replays
            replay = merge(replay, (; past=data.past, pmf=data.pmf))
            check_rk_call(reprocess(rk, replay), replay, oracle)
        end
    end

    # This spelling is also Stan-emittable (the ordinary `twice` function in
    # the exact report is Julia-only). Check the same target on both backends.
    sb = SBBRMI(scaled_distribution_product(data); mod=@__MODULE__)
    @test occursin("X * v", stan_code(sb))
    mktempdir() do dir
        stan = stan_instantiate(sb; path=joinpath(dir, "distribution_product.stan")).model
        for a in (0.0, -0.3, 0.4)
            @test BridgeStan.log_density(stan, [a]; propto=false) ≈
                distribution_call_oracle(a, data; scaled=true) atol=1e-10
        end
        call_gradient(u -> distribution_call_oracle(only(u), data; scaled=true),
            u -> BridgeStan.log_density_gradient(stan, u; propto=false), [0.2])
    end
end

@testset "bare * with a call result is Julia's *, whatever the shapes" begin
    # Three entries for the three rows of a 3 × 5 design: Julia's `*` has no
    # such product, so the build refuses it and names `.*`, which scales rows
    # (up to BRM 0.2.550 bare `*` scaled rows here; decision `0qvzfus`).
    rows = @brm begin
        a ~ Normal(0, 1)
        w = rowwise(exp.(a .+ x))
        scaled = X * w
        y ~ Normal(sum(scaled), 1)
    end
    data = merge(call_data, (; y=2.0))
    @test_throws "Write `X .* w` for the elementwise product." rows(data)
    dotted_rows = @brm begin
        a ~ Normal(0, 1)
        w = rowwise(exp.(a .+ x))
        scaled = X .* w
        y ~ Normal(sum(scaled), 1)
    end
    @test occursin("X .* w", rkppl_source(RKBRMI(dotted_rows(data)); part=:main))
    # A square design contracts a vector of its width, as in Julia; up to
    # BRM 0.2.550 this scaled rows, and the build says so.
    square_builder = @brm begin
        a ~ Normal(0, 1)
        v = twice(exp.(a .+ x))
        scaled = X * v
        y ~ Normal(sum(scaled), 1)
    end
    square = merge(call_data, (; X=[1.0 0 0 0 0; 0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0; 0 0 0 0 1],
        y=2.0))
    square_model = @test_logs (:warn, r"`X \* v` is Julia's matrix product of a 5 × 5 matrix and a vector of 5 entries") min_level=Logging.Warn square_builder(square)
    @test occursin("X * v", rkppl_source(RKBRMI(square_model); part=:main))
    # A call that fails on the placeholder values (exp(0.5 + x) > 1) tells
    # no shape: bare `*` stays Julia's, which checks the shapes when the
    # model runs. Nothing is reinterpreted, so there is nothing to warn about.
    failing = @brm begin
        a ~ Normal(0, 1)
        v = picky(exp.(a .+ x))
        mu = X * v
        y ~ Normal(mu, 1)
    end
    model = @test_logs min_level=Logging.Warn failing(call_data)
    @test occursin("X * v", rkppl_source(RKBRMI(model); part=:main))
    # An unrepresented value used to propagate `nothing` silently, including
    # a distribution constructor nested inside the reported PMF call. It
    # still builds Julia's `*`.
    unknown = @brm begin
        a ~ Normal(0, 1)
        v = no_probe_value(a)
        mu = X * v
        y ~ Normal(mu, 1)
    end
    @test_logs min_level=Logging.Warn unknown(call_data)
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

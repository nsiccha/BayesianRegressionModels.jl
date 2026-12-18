# test/prior_entrywise.jl — a declared parameter's law follows Julia's dots.
#
# Run: julia --project=test test/prior_entrywise.jl   (no sampling)
#
# In `T[1:m, 1:n] .~ Normal.(p .* A, 1)` the mean of `T[i, j]` is
# `p[i, j] * A[i, j]`. Before 0.3.20 SBBRMI emitted `p * A` there, Stan's matrix
# product, without a message; the same law of an observation kept its dot.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

# Independent toy data: no downstream case-study model or data.
const PRIOR_DATA = (; x=[-1.0, 0.5, 1.0, 2.0], w=[0.5, 1.5, 2.5, 3.5],
    A=[0.1 0.2; 0.3 0.4], B=[1.0 2.0; 3.0 5.0], y=[0.2, 0.5, 0.8, 1.1], u=[0.2, 0.5])
prior_code(model) = StanBlocks.stan_code(SBBRMI(model; mod=@__MODULE__))
# The law the program draws `name` from, as Stan writes it.
prior_law(code, name) = only(m.captures[1] for m in eachmatch(Regex("^\\s+$name ~ (.*);\$", "m"), code))
total_logpdf(location, scale, value) = sum(logpdf.(Normal.(location, scale), value))
prior_points(n) = (zeros(n), [0.3 * sin(1.7k) + 0.05k for k in 1:n])

@stestset "a declared matrix's law, entry by entry and as a matrix product" begin
    model = @brm PRIOR_DATA begin
        p[1:2, 1:2] .~ Normal.(0, 1)
        each[1:2, 1:2] .~ Normal.(p .* A, 1)
        whole[1:2, 1:2] .~ Normal.(p * A, 1)
        ratio[1:2, 1:2] .~ Normal.(p ./ B, exp.(p .* A) .* B)
        powers[1:2, 1:2] .~ Normal.(p .^ 2 .- A .+ 1, 1)
        known[1:2, 1:2] .~ Normal.(A .* B, A ./ B)
        u .~ Normal.(each[:, 1] .+ whole[:, 1] .+ ratio[:, 1] .+ powers[:, 1] .+ known[:, 1], 1)
    end
    code = prior_code(model)
    @test prior_law(code, "each") == "normal((p .* A), 1)"
    @test prior_law(code, "whole") == "normal((p * A), 1)"
    stan = consumer_stan(model, "prior_entrywise_matrix")
    (; A, B, u) = PRIOR_DATA
    function oracle(z)
        p, each, whole, ratio, powers, known =
            (reshape(z[4k .+ (1:4)], 2, 2) for k in 0:5)
        total_logpdf(0, 1, p) + total_logpdf(p .* A, 1, each) +
            total_logpdf(p * A, 1, whole) +
            total_logpdf(p ./ B, exp.(p .* A) .* B, ratio) +
            total_logpdf(p .^ 2 .- A .+ 1, 1, powers) +
            total_logpdf(A .* B, A ./ B, known) +
            total_logpdf((each + whole + ratio + powers + known)[:, 1], 1, u)
    end
    # RKBRMI reads the data matrices `A` and `B` per entry, as SBBRMI does (todo
    # `BayesianRegressionModels:bound-refusals/todos/2026-12-18T03-48-43-362-0yywtb8`).
    _, problem = consumer_problem(model)
    for z in prior_points(24)
        @test BridgeStan.log_density(stan.model, z; propto=false) ≈ oracle(z) rtol=1e-12
        check_consumer_point(problem, z, oracle)
    end
end

@stestset "a declared vector's law, and a number from arrays" begin
    model = @brm PRIOR_DATA begin
        a ~ Normal(0, 1)
        q[1:4] .~ Normal.(0, 1)
        each[1:4] .~ Normal.(q .* x, 1)
        ratio[1:4] .~ Normal.(q ./ w, 1 ./ w)
        scaled[1:4] .~ Normal.(a .* x, 1)
        total ~ Normal(sum(q .* x) + sum(A .* B), 1)
        y .~ Normal.(each .+ ratio .+ scaled .+ total, 1)
    end
    problem = consumer_stan(model, "prior_entrywise_vector")
    (; x, w, A, B, y) = PRIOR_DATA
    for z in prior_points(18)
        a, total = z[1], z[18]
        q, each, ratio, scaled = (z[(1 + 4k) .+ (1:4)] for k in 0:3)
        oracle = logpdf(Normal(), a) + total_logpdf(0, 1, q) +
            total_logpdf(q .* x, 1, each) + total_logpdf(q ./ w, 1 ./ w, ratio) +
            total_logpdf(a .* x, 1, scaled) +
            logpdf(Normal(sum(q .* x) + sum(A .* B), 1), total) +
            total_logpdf(each .+ ratio .+ scaled .+ total, 1, y)
        @test BridgeStan.log_density(problem.model, z; propto=false) ≈ oracle rtol=1e-12
    end
end

@stestset "a law of data alone has Julia's value on both backends" begin
    model = @brm PRIOR_DATA begin
        b[1:4] .~ Normal.(x .* w, exp.(x) ./ w)
        y .~ Normal.(b, 1)
    end
    (; x, w, y) = PRIOR_DATA
    oracle(z) = total_logpdf(x .* w, exp.(x) ./ w, z) + total_logpdf(z, 1, y)
    stan = consumer_stan(model, "prior_entrywise_data")
    _, problem = consumer_problem(model)
    for z in prior_points(4)
        @test BridgeStan.log_density(stan.model, z; propto=false) ≈ oracle(z) rtol=1e-12
        check_consumer_point(problem, z, oracle)
    end
end

# The same laws over declared arrays alone.
@stestset "a law of declared arrays has Julia's value on both backends" begin
    model = @brm PRIOR_DATA begin
        p[1:2, 1:2] .~ Normal.(0, 1)
        r[1:2, 1:2] .~ Normal.(0, 1)
        q[1:2] .~ Normal.(0, 1)
        each[1:2, 1:2] .~ Normal.(p .* r, exp.(p))
        whole[1:2, 1:2] .~ Normal.(p * r, 1)
        powers[1:2, 1:2] .~ Normal.(p .^ 2 .- r ./ 2, 1)
        square[1:2, 1:2] .~ Normal.(p ^ 2, 1)
        b[1:2] .~ Normal.(q .^ 2 .+ 1, exp.(-q))
        u .~ Normal.(each[:, 1] .+ whole[:, 1] .+ powers[:, 1] .+ square[:, 1] .+ b, 1)
    end
    function oracle(z)
        p, r = (reshape(z[4k .+ (1:4)], 2, 2) for k in 0:1)
        q = z[9:10]
        each, whole, powers, square = (reshape(z[(10 + 4k) .+ (1:4)], 2, 2) for k in 0:3)
        b = z[27:28]
        total_logpdf(0, 1, p) + total_logpdf(0, 1, r) + total_logpdf(0, 1, q) +
            total_logpdf(p .* r, exp.(p), each) + total_logpdf(p * r, 1, whole) +
            total_logpdf(p .^ 2 .- r ./ 2, 1, powers) + total_logpdf(p ^ 2, 1, square) +
            total_logpdf(q .^ 2 .+ 1, exp.(-q), b) +
            total_logpdf((each + whole + powers + square)[:, 1] + b, 1, PRIOR_DATA.u)
    end
    stan = consumer_stan(model, "prior_entrywise_declared")
    _, problem = consumer_problem(model)
    for z in prior_points(28)
        @test BridgeStan.log_density(stan.model, z; propto=false) ≈ oracle(z) rtol=1e-12
        check_consumer_point(problem, z, oracle)
    end
end

# Where the undotted call equals the dotted one, the program is the one earlier
# versions wrote, which a saved fit is compared with.
@stestset "an RKBRMI program changes only where the law's value does" begin
    program(model) = let backend = RKBRMI(model)
        BayesianRegressionModels._rk_replay_statements(
            BayesianRegressionModels._rk_emit_ast(backend.plan), backend.plan)
    end
    dotted = program(@brm PRIOR_DATA begin
        a ~ Normal(0, 1)
        q[1:4] .~ Normal.(0, 1)
        r[1:4] .~ Normal.(0, 1)
        b[1:4] .~ Normal.(2 .* q .- r ./ 2 .+ a .* q, exp.(a))
        y .~ Normal.(b, 1)
    end)
    undotted = program(@brm PRIOR_DATA begin
        a ~ Normal(0, 1)
        q[1:4] .~ Normal.(0, 1)
        r[1:4] .~ Normal.(0, 1)
        b[1:4] .~ Normal.(2 * q - r / 2 + a * q, exp(a))
        y .~ Normal.(b, 1)
    end)
    @test dotted == undotted
    @test !any(contains(".*"), dotted)
    @test any(contains("q .* r"), program(@brm PRIOR_DATA begin
        q[1:4] .~ Normal.(0, 1)
        r[1:4] .~ Normal.(0, 1)
        b[1:4] .~ Normal.(q .* r, 1)
        y .~ Normal.(b, 1)
    end))
end

@stestset "an observation without data keeps its dots" begin
    code(data) = prior_code(@brm(data, begin
        p[1:2, 1:2] .~ Normal.(0, 1)
        q[1:4] .~ Normal.(0, 1)
        u .~ Normal.(p[:, 1], 1)
        y .~ Normal.(q .* x ./ w, 1)
    end))
    @test occursin("((q .* x) ./ w)", code(PRIOR_DATA))
    @test occursin("((q .* x) ./ w)", code(Base.structdiff(PRIOR_DATA, (; y=nothing))))
end

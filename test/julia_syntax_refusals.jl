# test/julia_syntax_refusals.jl — model code Julia rejects is refused at build.
#
# Run: julia --project=test test/julia_syntax_refusals.jl   (no sampling)
#
# Model code follows Julia and nothing else, predictor formulas excepted (user
# decision
# `BayesianRegressionModels:snag.rkbrmi-data-matr-1e10eb6b/decisions/2026-12-11T14-15-43-216-0qvzfus`):
# an undotted operator or function means what Julia makes of it for its
# operands, and a call Julia does not define is refused when the model is built,
# with the dotted spelling in the message. A law is one law and one draw: the
# per-entry statement is `lhs .~ Family.(args...)` (user decision
# `BayesianRegressionModels:julia-syntax/decisions/2026-12-11T14-34-28-218-020nslb`).
# Nothing is reinterpreted, on either backend.
#
using Test, Distributions, LinearAlgebra, BayesianRegressionModels, CategoricalArrays
using ReactiveKernels, ReactiveKernelsPPL
import StanBlocks
using BayesianRegressionModels: Cumulative, ProbitLink

const refusal_rows = (;
    y=[0.3, -0.4, 1.1, 0.8], x=[0.1, 0.4, -0.2, 0.7], w=[2.0, 0.5, 1.5, 1.0],
    cnt=[0, 2, 1, 3], k=[1, 2, 2, 1], lo=[-1.0, -1.0, -0.5, -0.5],
    hi=[0.5, 0.0, 1.5, 1.0], X=[0.1 0.7; 0.2 0.8; 0.3 0.9; 0.4 1.0],
    S=[1.0 0.2; 0.2 2.0])

# The message a model's build fails with, or `nothing` when it builds.
function refusal(build)
    try
        build()
        nothing
    catch err
        err isa ArgumentError || rethrow()
        sprint(showerror, err)
    end
end

const helper_calls = Ref(0)
function measured_input(x)
    helper_calls[] += 1
    x
end

@testset "the backend checks arithmetic that needs a caller's result" begin
    flat = @brm refusal_rows begin
        mu = measured_input(x) + 1
        y .~ Normal.(mu, 1)
    end
    cells = @brm (x=[[0.2, 0.3]], y=[1.0]) begin
        @plate for i in eachindex(x)
            mu = measured_input.(x[i]) + 1
            y[i] ~ Normal(sum(mu), 1)
        end
    end
    @test helper_calls[] == 0
    for model in (flat, cells), backend in (RKBRMI, brmi -> SBBRMI(brmi; mod=@__MODULE__))
        old = helper_calls[]
        message = refusal(() -> backend(model))
        @test helper_calls[] > old
        @test message !== nothing && occursin(".+ 1", message)
    end
end

# Decision `0qvzfus`: a dotted call is Julia's broadcast. Where the operands do
# not broadcast either, the message proposes no dotted spelling.
@testset "operands that do not broadcast get no dotted spelling" begin
    d = merge(refusal_rows, (; short=[1.0, 2.0, 3.0]))
    for (build, refused) in (
            (() -> @brm(d, begin
                b ~ Normal(0, 1)
                mu = (b .* x) + short
                y .~ Normal.(mu, 1)
            end), "Julia does not define `+` for a vector of 4 entries and a vector of 3 entries"),
            (() -> @brm(d, begin
                u[1:3] .~ Normal.(0, 1)
                mu = X * u
                y .~ Normal.(mu, 1)
            end), "multiplies a 4 × 2 matrix by a vector of 3 entries, which Julia's `*` does not define"))
        message = refusal(build)
        @test message !== nothing && occursin(refused, message)
        @test occursin("do not broadcast", message)
        @test !occursin("Write `", message)
    end
end

@testset "a value Julia does not define is refused with its dotted spelling" begin
    d = refusal_rows
    cases = (
        # Julia has no product of two vectors.
        (() -> @brm(d, begin
            a ~ Normal(0, 1)
            mu = x * w
            y .~ Normal.(a .+ mu, 1)
        end), "x * w", "x .* w"),
        # Julia has no sum of a number and a vector.
        (() -> @brm(d, begin
            a ~ Normal(0, 1)
            mu = a + x
            y .~ Normal.(mu, 1)
        end), "a + x", "a .+ x"),
        # Julia's `exp` takes a number or a square matrix.
        (() -> @brm(d, begin
            a ~ Normal(0, 1)
            mu = exp(x)
            y .~ Normal.(a .+ mu, 1)
        end), "exp(x)", "exp.(x)"),
        (() -> @brm(d, begin
            a ~ Normal(0, 1)
            mu = x ^ 2
            y .~ Normal.(a .+ mu, 1)
        end), "x ^ 2", "x .^ 2"),
        # A vector and a matrix do not add.
        (() -> @brm(d, begin
            a ~ Normal(0, 1)
            mu = x + X
            y .~ Normal.(a .+ x, 1)
        end), "x + X", "x .+ X"),
        # Inside a law's argument too.
        (() -> @brm(d, begin
            a ~ Normal(0, 1)
            cnt .~ Poisson.(exp(a .+ x))
        end), "exp(a .+ x)", "exp.(a .+ x)"),
    )
    for (build, written, replacement) in cases
        message = refusal(build)
        @test message !== nothing
        message === nothing && continue
        @test occursin("model code follows Julia", message)
        # The message quotes the statement and its source line, says what Julia
        # does not define, and names the spelling to write.
        @test occursin(written, message)
        @test occursin("julia_syntax_refusals.jl:", message)
        @test occursin("Julia does not define", message)
        @test occursin("Write `$replacement`", message)
    end
end

@testset "one law over several entries is refused with its per-entry statement" begin
    d = refusal_rows
    cases = (
        (() -> @brm(d, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y ~ Normal(mu, s)
        end), "y ~ Normal(mu, s)", "y .~ Normal.(mu, s)"),
        (() -> @brm(d, begin
            mu ~ 1 + x
            cnt ~ Poisson(exp.(mu))
        end), "cnt ~ Poisson(exp.(mu))", "cnt .~ Poisson.(exp.(mu))"),
        # A response with scalar arguments is still one draw per entry.
        (() -> @brm(d, begin
            s ~ Exponential(1)
            y ~ Normal(0, s)
        end), "y ~ Normal(0, s)", "y .~ Normal.(0, s)"),
        # A law of no arguments is the one law every entry is drawn from.
        (() -> @brm(d, begin
            y ~ Arcsine()
        end), "y ~ Arcsine()", "y .~ Arcsine()"),
        (() -> @brm(d, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y ~ truncated(Normal(mu, s); lower=-5.0)
        end), "y ~ truncated(Normal(mu, s); lower=-5.0)",
            "y .~ truncated.(Normal.(mu, s); lower=-5.0)"),
        # A vector of parameters is declared with its entries' laws.
        (() -> @brm(d, begin
            z ~ Normal(zeros(4), 1)
            y .~ Normal.(z, 1)
        end), "z ~ Normal(zeros(4), 1)", "z .~ Normal.(zeros(4), 1)"),
        # A law that takes its array argument whole is one law for every entry.
        (() -> @brm(d, begin
            s ~ Dirichlet([2.0, 5.0])
            k ~ Categorical(s)
        end), "k ~ Categorical(s)", "k .~ Categorical(s)"),
        # A bound that differs by row is an argument: Julia's broadcast passes
        # a keyword whole.
        (() -> @brm(d, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y ~ censored(Normal(mu, s); lower=lo)
        end), "y ~ censored(Normal(mu, s); lower=lo)",
            "y .~ censored.(Normal.(mu, s), lo, nothing)"),
        (() -> @brm(d, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y .~ censored.(Normal.(mu, s); lower=lo)
        end), "y .~ censored.(Normal.(mu, s); lower=lo)",
            "y .~ censored.(Normal.(mu, s), lo, nothing)"),
        (() -> @brm(d, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y ~ interval_censored(Normal(mu, s); upper=hi)
        end), "y ~ interval_censored(Normal(mu, s); upper=hi)",
            "y .~ interval_censored.(Normal.(mu, s), hi)"),
        (() -> @brm(d, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y .~ interval_censored.(Normal.(mu, s); upper=hi)
        end), "y .~ interval_censored.(Normal.(mu, s); upper=hi)",
            "y .~ interval_censored.(Normal.(mu, s), hi)"),
        # A varying end of the interval is positional even if the Normal
        # is shared by every row and only the outer law has a dot.
        (() -> @brm(d, begin
            y .~ weighted.(interval_censored(Normal(0, 1); upper=hi), weights(w))
        end), "y .~ weighted.(interval_censored(Normal(0, 1); upper=hi), weights(w))",
            "y .~ weighted.(interval_censored.(Normal(0, 1), hi), weights(w))"),
        (() -> @brm(d, begin
            mu ~ 1 + x
            y ~ weighted(interval_censored(Normal(mu, 1); upper=hi), weights(w))
        end), "y ~ weighted(interval_censored(Normal(mu, 1); upper=hi), weights(w))",
            "y .~ weighted.(interval_censored.(Normal.(mu, 1), hi), weights(w))"),
        # A mixture: `vcat.(A, B)` is each row's list of laws, and the weights
        # go whole to every row.
        (() -> @brm(d, begin
            mu1 ~ 1 + x
            mu2 ~ 1
            y ~ MixtureModel([Normal(mu1, 0.5), Normal(mu2, 0.5)], [0.4, 0.6])
        end), "y ~ MixtureModel([Normal(mu1, 0.5), Normal(mu2, 0.5)], [0.4, 0.6])",
            "y .~ MixtureModel.(vcat.(Normal.(mu1, 0.5), Normal.(mu2, 0.5)), Ref([0.4, 0.6]))"),
        (() -> @brm(d, begin
            wts ~ Dirichlet([1.0, 1.0])
            y ~ MixtureModel([Normal(0, 1), Normal(3, 1)], wts)
        end), "y ~ MixtureModel([Normal(0, 1), Normal(3, 1)], wts)",
            "y .~ MixtureModel([Normal(0, 1), Normal(3, 1)], wts)"),
        # An explicit statement's law is Julia's too.
        (() -> @brm(d, begin
            mu ~ 1 + x
            y .~ Normal(mu, 1)
        end), "y .~ Normal(mu, 1)", "y .~ Normal.(mu, 1)"),
    )
    for (build, written, replacement) in cases
        message = refusal(build)
        @test message !== nothing
        message === nothing && continue
        @test occursin("`$written`", message)
        @test occursin("Write `$replacement`", message)
    end
end

# `restricted(D, lower, upper)` bounds a parameter's declaration; BRM reads it as
# `D(...; lower, upper)`. Bounds that differ by entry need a declared vector,
# `z[1:n] .~ restricted.(D, lo, hi)` (decision
# `BayesianRegressionModels/decisions/2026-11-22T00-29-10-757-0gq7q09`), and a
# response's bounds are a truncation. A refusal quotes the statement as the model
# wrote it and names both, never the keyword form BRM reads, which it also
# refuses (todo `BayesianRegressionModels/todos/2026-12-18T02-15-29-618-1c44tzt`).
@testset "a restricted bound by entry is refused as written, with statements @brm builds" begin
    d = refusal_rows
    # An unbound target: a response left out, or a vector parameter.
    message = refusal(() -> @brm(d, begin
        m ~ Normal(0.0, 1.0)
        z .~ restricted.(Normal.(m .* x, 1.0), lo, nothing)
        y .~ Normal.(m, 1.0)
    end))
    @test message !== nothing
    if message !== nothing
        @test occursin("`z .~ restricted.(Normal.(m .* x, 1.0), lo, nothing)`", message)
        @test occursin("`restricted` bounds a parameter's declaration, and `z` declares " *
            "no size, so its bounds cannot differ by entry", message)
        @test occursin("`z .~ truncated.(Normal.(m .* x, 1.0), lo, nothing)`", message)
        @test occursin("`z[1:n] .~ restricted.(Normal.(m .* x, 1.0), lo, nothing)`", message)
        @test !occursin("lower=", message)
        @test !occursin("Write `", message)
    end
    # The keyword spelling of the bounds reads the same.
    message = refusal(() -> @brm(d, begin
        m ~ Normal(0.0, 1.0)
        z .~ restricted.(Normal.(m .* x, 1.0); lower=lo)
        y .~ Normal.(m, 1.0)
    end))
    @test message !== nothing &&
        occursin("`z .~ restricted.(Normal.(m .* x, 1.0); lower=lo)`", message) &&
        occursin("`z .~ truncated.(Normal.(m .* x, 1.0), lo, nothing)`", message) &&
        occursin("`z[1:n] .~ restricted.(Normal.(m .* x, 1.0), lo, nothing)`", message)
    # Both statements the message names build.
    @test refusal(() -> @brm(d, begin
        m ~ Normal(0.0, 1.0)
        z .~ truncated.(Normal.(m .* x, 1.0), lo, nothing)
        y .~ Normal.(m, 1.0)
    end)) === nothing
    @test refusal(() -> @brm((; d..., n=4), begin
        m ~ Normal(0.0, 1.0)
        z[1:n] .~ restricted.(Normal.(m .* x, 1.0), lo, nothing)
        y .~ Normal.(m, 1.0)
    end)) === nothing
    # Data: a response, whose bounds are a truncation.
    message = refusal(() -> @brm(d, begin
        mu ~ 1 + x
        y .~ restricted.(Normal.(mu, 1.0), lo, hi)
    end))
    @test message !== nothing &&
        occursin("`y .~ restricted.(Normal.(mu, 1.0), lo, hi)`", message) &&
        occursin("`restricted` bounds a parameter's declaration, and `y` is data. " *
            "A response's bounds are a truncation", message) &&
        occursin("`y .~ truncated.(Normal.(mu, 1.0), lo, hi)`", message) &&
        !occursin("[1:n]", message) && !occursin("lower=", message)
    @test refusal(() -> @brm(d, begin
        mu ~ 1 + x
        y .~ truncated.(Normal.(mu, 1.0), lo, hi)
    end)) === nothing
    # A law that does not fit its target without the bounds either is refused
    # for that, as written.
    message = refusal(() -> @brm(d, begin
        mu ~ 1 + x
        y ~ restricted(Normal(mu, 1.0), lo, hi)
    end))
    @test message !== nothing &&
        occursin("`y ~ restricted(Normal(mu, 1.0), lo, hi)`", message) &&
        !occursin("truncated", message) && !occursin("lower=", message)
end

# A data vector in the bounds of a plain `~` gives its one draw no rows: one draw
# takes one bound per side. SBBRMI read the vector as row evidence and refused
# `scale` as "an observation" through `restricted`. Both backends now refuse the
# parameter's bound by name with one text (`_brm_vector_bound_message`; todo
# `BayesianRegressionModels/todos/2026-12-18T02-15-20-755-0d5ofge`, snag
# `rk-vector-for-sc-910d07cf`). A wrapper's own limits, a truncation's or a
# censoring's, still vary by row: an unbound statement with them is a response
# left out of the data.
@testset "a data vector bounds elements and rows, never one draw, on both backends" begin
    d = (; y=[0.1, 0.2], lo=[0.0, 0.1], k=0.3, entry=[0.0, 0.1])
    unread = @brm d begin
        scale ~ Normal(0.0, 1.0; lower=lo)
        y .~ Normal.(0.0, 1.0)
    end
    read = @brm d begin
        t ~ LogNormal(k, 1.0; lower=entry)
        y .~ Normal.(t, 1.0)
    end
    for (model, target, bound) in ((unread, :scale, :lo), (read, :t, :entry))
        text = "parameter `$target` lower bound `$bound` is a vector, but `$target` is " *
            "one draw, which takes one lower bound. To bound each element, declare a " *
            "vector parameter: `$target[1:n] .~ restricted.(D, lower, upper)`"
        @test_throws "SBBRMI: " * text SBBRMI(model; mod=@__MODULE__)
        @test_throws "RK backend: " * text RKBRMI(model)
    end
    # Bounds that differ by row are a truncation's or a censoring's own, and an
    # unbound statement with them is the omitted response.
    roles(model) = Dict(declaration.target => declaration.role
        for declaration in generative_plan(SBBRMI(model; mod=@__MODULE__)).declarations)
    truncation = @brm d begin
        m ~ Normal(0.0, 1.0)
        z .~ truncated.(Normal.(m, 1.0), lo, nothing)
        y .~ Normal.(m, 1.0)
    end
    censoring = @brm d begin
        m ~ Normal(0.0, 1.0)
        c .~ censored.(Normal.(m, 1.0), lo, nothing)
        y .~ Normal.(m, 1.0)
    end
    @test roles(truncation)[:z] === :observation
    @test roles(censoring)[:c] === :observation
    @test roles(truncation)[:m] === :prior
end

# A bound may read data through a function written for Stan alone, as
# `research/seal/grey_seal_brm.jl` does. Julia cannot run it, so the check above
# cannot measure the bound and leaves it to Stan (Docs run 51102542280).
StanBlocks.@deffun stan_only_floor(n::int)::real = 0.1 * n
through_julia(n) = stan_only_floor(n) + 0.0
@testset "a bound may call a function written for Stan alone" begin
    d = (; y=[0.1, 0.2], n=3)
    direct = @brm d begin
        phi ~ restricted(Uniform(0.0, 1.0); lower=stan_only_floor(n))
        y .~ Normal.(phi, 1.0)
    end
    arithmetic = @brm d begin
        phi ~ restricted(Uniform(0.0, 1.0); lower=(stan_only_floor(n) - 0.2) / 2.0)
        y .~ Normal.(phi, 1.0)
    end
    for model in (direct, arithmetic)
        code = StanBlocks.stan_code(SBBRMI(model; mod=@__MODULE__))
        @test occursin(r"lower=[^;]*stan_only_floor\(n\)", code)
    end
    wrapped = @brm d begin
        phi ~ restricted(Uniform(0.0, 1.0); lower=(through_julia(n) - 0.2) / 2.0)
        y .~ Normal.(phi, 1.0)
    end
    @test SBBRMI(wrapped; mod=@__MODULE__) isa SBBRMI
end

# Julia's `MixtureModel` takes a vector of components and one number per
# component as its weights; weights that differ by entry are each entry's list.
@testset "mixture weights that differ by entry are each entry's list" begin
    d = (; x=[-1.0, 0.2, 0.7, 1.3], y=[-0.5, 0.1, 0.8, 1.4])
    explicit = "y .~ MixtureModel.(Ref([Normal(0, 1), Normal(2, 1)]), vcat.(1 .- w, w))"
    cases = (
        # Julia has no `MixtureModel` whose weights are vectors.
        (() -> @brm(d, begin
            logit(w) ~ 1 + x
            effect(w, :) ~ Normal(0, 1)
            y .~ MixtureModel([Normal(0, 1), Normal(2, 1)], [1 .- w, w])
        end), "one number per component as its weights, and these weights are 2 lists", explicit),
        # Nor one of tuples.
        (() -> @brm(d, begin
            logit(w) ~ 1 + x
            effect(w, :) ~ Normal(0, 1)
            y ~ MixtureModel((Normal(0, 1), Normal(2, 1)), (1 .- w, w))
        end), "as vectors `[...]`, not as tuples", explicit),
        # A name holding one list per component is assigned each entry's list.
        (() -> @brm(d, begin
            logit(w) ~ 1 + x
            effect(w, :) ~ Normal(0, 1)
            probabilities = [1 .- w, w]
            y ~ MixtureModel([Normal(0, 1), Normal(2, 1)], probabilities)
        end), "`probabilities = vcat.(...)`",
            "y .~ MixtureModel.(Ref([Normal(0, 1), Normal(2, 1)]), probabilities)"),
    )
    for (build, detail, replacement) in cases
        message = refusal(build)
        @test message !== nothing
        message === nothing && continue
        @test occursin(detail, message)
        @test occursin("Write `$replacement`", message)
    end
    # A call written twice in one statement is one rewrite.
    message = refusal(() -> @brm(d, begin
        logit(w) ~ 1 + x
        effect(w, :) ~ Normal(0, 1)
        y ~ MixtureModel([Normal(-1, 1), Normal(0, 1), Normal(2, 1)], [(1 - w) / 2, (1 - w) / 2, w])
    end))
    @test message !== nothing
    if message !== nothing
        @test count("Write `1 .- w`", message) == 1
        @test occursin("Write `y .~ MixtureModel.(Ref([Normal(-1, 1), Normal(0, 1), " *
            "Normal(2, 1)]), vcat.((1 .- w) / 2, (1 .- w) / 2, w))`", message)
    end
    # Tuples are refused under `.~` too, in Julia's words.
    message = refusal(() -> @brm(d, begin
        logit(w) ~ 1 + x
        effect(w, :) ~ Normal(0, 1)
        y .~ MixtureModel((Normal(0, 1), Normal(2, 1)), (1 .- w, w))
    end))
    @test message !== nothing && occursin("as vectors `[...]`, not as tuples", message)
    # Each entry's list builds, and one list every entry shares is one law.
    @test refusal(() -> @brm(d, begin
        logit(w) ~ 1 + x
        effect(w, :) ~ Normal(0, 1)
        y .~ MixtureModel.(Ref([Normal(0, 1), Normal(2, 1)]), vcat.(1 .- w, w))
    end)) === nothing
    @test refusal(() -> @brm(d, begin
        a ~ Normal(0, 1)
        w = 1 / (1 + exp(-a))
        y .~ MixtureModel([Normal(0, 1), Normal(2, 1)], [1 - w, w])
    end)) === nothing
end

# `coarsened(law; upper)` is a law like any other wrapper: a range per row is
# one law per row, and Julia's broadcast passes the keyword whole, so the
# per-row upper end is its second argument.
@testset "a coarsened range per row is refused with its per-entry statement" begin
    levels(v) = categorical(v; levels=0:4, ordered=true)
    d = (; x=collect(range(-1.1, 1.3; length=6)), y_min=levels([0, 1, 2, 2, 3, 1]),
        y_max=levels([0, 1, 3, 2, 3, 3]))
    message = refusal(() -> @brm(d, begin
        eta ~ 0 + x
        y_min ~ coarsened(Ordinal(Cumulative(), ProbitLink(), eta); upper=y_max)
    end))
    @test message !== nothing
    if message !== nothing
        @test occursin("Julia has no `Ordinal` of a Cumulative, a ProbitLink and a vector of 6 entries",
            message)
        @test occursin("Write `y_min .~ coarsened.(Ordinal.(Cumulative(), ProbitLink(), eta), y_max)`",
            message)
    end
    @test refusal(() -> @brm(d, begin
        eta ~ 0 + x
        y_min .~ coarsened.(Ordinal.(Cumulative(), ProbitLink(), eta), y_max)
    end)) === nothing
end

# Decisions 020nslb and 19w4j81. A keyword is shared by all calls. In the
# fitted-level form the fourth slot stays open for the estimated thresholds.
@testset "ordinal discrimination broadcasts in the fifth argument" begin
    data = (; x=[-0.8, 0.1, 0.6, 1.2], d=[0.6, 1.2, 0.9, 1.4],
        y=[1, 2, 3, 1], hi=[2, 2, 3, 1])
    build(s) = brm(data, "eta ~ 0 + x\n" * s; mod=@__MODULE__)
    law = "Ordinal.(Cumulative(), ProbitLink(), eta, nothing, d)"
    for (old, expected) in (
            ("y ~ Ordinal(Cumulative(), ProbitLink(), eta; discrimination=d)", "y .~ $law"),
            ("y .~ Ordinal.(Cumulative(), ProbitLink(), eta; discrimination=d)", "y .~ $law"),
            ("y ~ coarsened(Ordinal(Cumulative(), ProbitLink(), eta; discrimination=d); upper=hi)",
                "y .~ coarsened.($law, hi)"),
            ("y .~ Ordinal(Cumulative(), ProbitLink(), 0.0; discrimination=d)",
                "y .~ Ordinal.(Cumulative(), ProbitLink(), 0.0, nothing, d)"))
        @test_throws expected build(old)
        @test occursin(expected, sprint(show, build(expected)))
    end
    @test_throws "twice" build("y .~ Ordinal.(Cumulative(), ProbitLink(), eta, nothing, d; discrimination=2.0)")
    @test_throws "whole vector" build("y .~ Ordinal.(Cumulative(), ProbitLink(), eta, nothing, Ref(d))")
    @test_throws "do not line up" brm(merge(data, (; d=[0.5, 1.5])),
        "eta ~ 0 + x\ny .~ $law"; mod=@__MODULE__)
    scalar = "y .~ Ordinal.(Cumulative(), ProbitLink(), eta; discrimination=1.5)"
    @test occursin(scalar, sprint(show, build(scalar)))
    for src in ("y .~ $law", "y .~ coarsened.($law, hi)", scalar)
        model = build(src)
        @test !isempty(StanBlocks.stan_code(SBBRMI(model; mod=@__MODULE__)))
        rk = RKBRMI(model)
        query = prepare_query(rk.model, rk_bound_plan(rk), :pointwise)
        @test all(isfinite, Base.invokelatest(query, zeros(rk.model.layout.total)).y)
    end
end

# A constant is Julia source over the data, evaluated when the model is built:
# what reads it is read with the constant's value, a number here.
@testset "a constant is read with its value" begin
    d = refusal_rows
    message = refusal(() -> @brm(d, begin
        mu ~ 1 + x
        t_loc = constant(sum(y) / length(y))
        log_T = t_loc + mu
        y .~ Normal.(log_T, 1)
    end))
    @test message !== nothing
    if message !== nothing
        @test occursin("Julia does not define `+` for a number and a vector of 4 entries", message)
        @test occursin("Write `t_loc .+ mu`", message)
    end
    # A data-free model reads it once the data is bound.
    builder = @brm begin
        mu ~ 1 + x
        t_loc = constant(sum(y) / length(y))
        log_T = t_loc + mu
        y .~ Normal.(log_T, 1)
    end
    message = refusal(() -> builder(d))
    @test message !== nothing && occursin("Write `t_loc .+ mu`", message)
    @test refusal(() -> @brm(d, begin
        mu ~ 1 + x
        t_loc = constant(sum(y) / length(y))
        log_T = t_loc .+ mu
        scaled = 2 * t_loc
        y .~ Normal.(log_T, 1)
    end)) === nothing
end

@testset "what Julia defines is built as Julia reads it" begin
    d = refusal_rows
    builds = (
        # A number times a vector, a vector over a number, vectors that add.
        () -> @brm(d, begin
            a ~ Normal(0, 1)
            mu = a * x + w / 2 - x
            y .~ Normal.(mu, 1)
        end),
        # A matrix times a vector.
        () -> @brm(d, begin
            beta[1:2] .~ Normal.(0, 1)
            y .~ Normal.(X * beta, 1)
        end),
        # One law for a whole vector is one joint draw.
        () -> @brm(d, begin
            beta ~ MvNormal(zeros(2), S)
            y .~ Normal.(X * beta, 1)
        end),
        # A scalar law for a scalar.
        () -> @brm(d, begin
            a ~ Normal(0, 1)
            s ~ Exponential(1)
            y .~ Normal.(a, s)
        end),
        # One law every entry is drawn from, and `Ref` for the same thing dotted.
        () -> @brm(d, begin
            p ~ Dirichlet([2.0, 5.0])
            k .~ Categorical.(Ref(p))
        end),
        () -> @brm(d, begin
            s ~ Exponential(1)
            p ~ Dirichlet([2.0, 5.0])
            y .~ Normal(0, s)
            k .~ Categorical(p)
        end),
        # Bounds as arguments differ by row; a keyword is one bound for all.
        () -> @brm(d, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y .~ censored.(Normal.(mu, s), lo, nothing)
        end),
        () -> @brm(d, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y .~ truncated.(Normal.(mu, s), lo, hi .+ 5)
        end),
        () -> @brm(d, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y .~ censored.(Normal.(mu, s); lower=-5.0)
        end),
        () -> @brm(d, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y .~ interval_censored.(Normal.(mu, s), hi)
        end),
        () -> @brm(d, begin
            mu1 ~ 1 + x
            mu2 ~ 1
            y .~ MixtureModel.(vcat.(Normal.(mu1, 0.5), Normal.(mu2, 0.5)), Ref([0.4, 0.6]))
        end),
        () -> @brm(d, begin
            wts ~ Dirichlet([1.0, 1.0])
            y .~ MixtureModel([Normal(0, 1), Normal(3, 1)], wts)
        end),
        # A predictor formula keeps its formula operators.
        () -> @brm(d, begin
            mu ~ 1 + x * w
            y .~ Normal.(mu, 1)
        end),
    )
    for build in builds
        @test refusal(build) === nothing
    end
end

# A latent through `shares` has an entry per entry of its law's arguments
# (cell_total_coordinates.jl), and a completion with group totals one per row:
# their law is one law per entry, written dotted, with the typed left-hand side
# the model wrote. A cell is read past its `shares` latent.
@testset "a latent through shares takes its law per entry" begin
    cells = (; mu=[[10.0, 20.0, 5.0], [7.0, 3.0], [4.0]], obs=[[1, 2], [1], [1]],
        y=[[11.0, 19.0], [6.5], [4.2]], total=[36.0, 10.5, 4.1])
    message = refusal(() -> @brm(cells, begin
        sigma ~ Exponential(1.0)
        @plate for i in eachindex(total)
            T::shares(total[i]) ~ LogNormal(log.(mu[i]), 0.5)
            y[i] ~ Normal(T[obs[i]], sigma)
        end
    end))
    @test message !== nothing
    if message !== nothing
        @test occursin("`T::shares(total[i]) ~ LogNormal(log.(mu[i]), 0.5)` (julia_syntax_refusals.jl:", message)
        @test occursin("Julia has no `LogNormal` of a vector of 3 entries and a number", message)
        @test occursin("Write `T::shares(total[i]) .~ LogNormal.(log.(mu[i]), 0.5)`", message)
        @test occursin("Write `y[i] .~ Normal.(T[obs[i]], sigma)`", message)
        @test !occursin("_brm_", message)
    end
    model = @brm cells begin
        sigma ~ Exponential(1.0)
        @plate for i in eachindex(total)
            T::shares(total[i]) .~ LogNormal.(log.(mu[i]), 0.5)
            y[i] .~ Normal.(T[obs[i]], sigma)
        end
    end
    @test occursin("T::shares(total[i]) .~ LogNormal.(log.(mu[i]), 0.5)", sprint(show, model))
    @test occursin("T[i] ~ ", rkppl_source(RKBRMI(model)))

    totals = (; x=[0.1, -0.3, 0.5, 0.2, -0.1, 0.4], g=[1, 1, 1, 2, 2, 2], cells=[1, 2],
        tot=[6.0, 7.5], v=[2.0, missing, missing, 3.0, 1.5, missing],
        y=[1.1, 0.7, 0.9, 1.3, 0.8, 1.0])
    message = refusal(() -> @brm(totals, begin
        sigma ~ Exponential(1)
        mu ~ 1 + x
        rows = groups(g => cells)
        mi(v)::shares(tot, rows) ~ LogNormal(mu, sigma)
        y .~ Normal.(v, 0.5)
    end))
    @test message !== nothing
    if message !== nothing
        @test occursin("`mi(v)::shares(tot, groups(g => cells)) ~ LogNormal(mu, sigma)`", message)
        @test occursin("Write `mi(v)::shares(tot, groups(g => cells)) .~ LogNormal.(mu, sigma)`", message)
        @test !occursin("_brm_", message)
    end
    model = @brm totals begin
        sigma ~ Exponential(1)
        mu ~ 1 + x
        rows = groups(g => cells)
        mi(v)::shares(tot, rows) .~ LogNormal.(mu, sigma)
        y .~ Normal.(v, 0.5)
    end
    @test occursin("mi(v)::shares(tot, groups(g => cells)) .~ LogNormal.(mu, sigma)",
        sprint(show, model))
end

# A component's body is model code too, read when a backend expands it: the
# message names the line of each statement, also of the value it returns.
@brm function shifted_by_draw(x, center)
    a ~ Normal(center, 0.2)
    return x + a
end
const SHIFTED_RETURN_LINE = @__LINE__() - 2

@testset "a component's body is refused with its lines" begin
    d = (; x=[0.1, 0.4, -0.2], y=[0.3, 0.5, 0.1])
    model = @brm d begin
        m ~ shifted_by_draw(x, 0.3)
        y .~ Normal.(m, 1.0)
    end
    for backend in (RKBRMI, brmi -> SBBRMI(brmi; mod=@__MODULE__))
        message = refusal(() -> backend(model))
        @test message !== nothing
        if message !== nothing
            @test occursin("(julia_syntax_refusals.jl:$SHIFTED_RETURN_LINE)", message)
            @test occursin("Julia does not define `+` for a vector of 3 entries and a number", message)
            @test occursin("Write `x .+ a`", message)
        end
    end
end

@brm function syntax_shift(x)
    a ~ Normal(0, 1)
    return x .+ a
end
@brm function syntax_nested(x)
    inner ~ syntax_shift(x)
    return inner
end
@brm function syntax_pair(x)
    a ~ Normal(0, 1)
    return (lo=x .- a, hi=x .+ a)
end

# Decision 0qvzfus. A completed column and the result of a component
# participate in the same Julia operations as directly supplied arrays.
@testset "Julia operations on completed rows and component results" begin
    data = (; x=[0.1, -0.6, 0.8], p=Union{Missing,Float64}[0.25, missing, 0.7],
        y=[1., 0.4, -1.])
    completed = "mi(p) .~ Beta.(2, 2)"
    shifts = "left ~ syntax_shift(x)\nright ~ syntax_shift(x)"
    # Evaluate at zero coefficients. For the completed column check the
    # two known entries independently of the missing entry's coordinates.
    x = data.x
    known = findall(!ismissing, data.p)
    p = collect(skipmissing(data.p))
    cases = (
        (completed * "\nbeta ~ Normal(0, 1)", "beta * p", "p * x", "p .* x",
            0 * p, p .* x[known]),
        (completed, "log.(p) - log.(1 .- p)", "log(p)", "log.(p)",
            log.(p) - log.(1 .- p), log.(p)),
        (shifts, "left + right", "left * right", "left .* right", x + x, x .* x),
        ("left ~ syntax_nested(x)", "left + x", "left + 1", "left .+ 1", x + x, x .+ 1),
        ("k ~ syntax_pair(x)", "k.lo + k.hi", "exp(k.lo)", "exp.(k.lo)", x + x, exp.(x)))
    for (prefix, valid, invalid, suggestion, original, dotted) in cases
        build(expr) = brm(data, prefix * "\nmu = " * expr * "\ny .~ Normal.(mu, 1)";
            mod=@__MODULE__)
        for backend in (RKBRMI, m -> SBBRMI(m; mod=@__MODULE__, total_groups=()))
            @test_throws suggestion backend(build(invalid))
            report = tempname()
            withenv("BRM_SYNTAX_REPORT" => report) do
                for (expr, mean) in ((valid, original), (suggestion, dotted))
                    fit = backend(build(expr))
                    if fit isa RKBRMI
                        q = prepare_query(fit.model, rk_bound_plan(fit), :pointwise)
                        rows = length(mean) == length(x) ? eachindex(x) : known
                        actual = Base.invokelatest(q, zeros(fit.model.layout.total)).y
                        @test actual[rows] ≈ logpdf.(Normal.(mean, 1), data.y[rows])
                    else
                        @test !isempty(StanBlocks.stan_code(fit))
                    end
                end
            end
            @test !isfile(report) || isempty(readlines(report))
        end
    end
end

@testset "several refusals are reported together" begin
    d = refusal_rows
    message = refusal(() -> @brm(d, begin
        a ~ Normal(0, 1)
        mu = exp(x) * w
        y ~ Normal(a + mu, 1)
    end))
    @test message !== nothing
    if message !== nothing
        @test occursin("exp.(x)", message)
        @test occursin("y .~ Normal.(", message)
        @test occursin("  1. ", message) && occursin("  2. ", message)
    end
end

# Each backend runs Julia's meaning or says, when it is built, that it cannot;
# it never reads the call another way.
@testset "RKBRMI refuses a whole-array call it has no derivative for" begin
    d = (; y2=[0.3, -0.4], v2=[0.5, 1.5], S=[1.0 0.2; 0.2 2.0])
    rk(build) = refusal(() -> rkppl_source(RKBRMI(build())))
    # Julia's `exp` of a square matrix is the matrix exponential.
    message = rk(() -> @brm(d, begin
        a ~ Normal(0, 1)
        y2 .~ Normal.(exp(a .* S) * v2, 1)
    end))
    @test message !== nothing
    if message !== nothing
        @test occursin("RKBRMI: `exp(a .* S)`", message)
        @test occursin("has no derivative", message)
        @test occursin("Write `exp.(a .* S)`", message)
    end
    # A quotient of matrices solves a linear system.
    message = rk(() -> @brm(d, begin
        a ~ Normal(0, 1)
        y2 .~ Normal.((a .* S) / S * v2, 1)
    end))
    @test message !== nothing && occursin("has no derivative", message)
    # Over data alone the call is a constant, and an integer power of a
    # sampled matrix differentiates.
    @test rk(() -> @brm(d, begin
        a ~ Normal(0, 1)
        E = exp(S)
        y2 .~ Normal.(a .* (E * v2), 1)
    end)) === nothing
    @test rk(() -> @brm(d, begin
        a ~ Normal(0, 1)
        y2 .~ Normal.((a .* S) ^ 2 * v2, 1)
    end)) === nothing
end

# A `@plate for` cell is Julia code that runs once per cell, on the cell's
# slices, and follows the same rule. The cell's first statements are read as
# Julia reads them when the model is built.
@testset "a `@plate` cell is read as Julia reads its statements" begin
    d = (; axis=[0.2, -0.4, 1.1], paths=[[0.1, 0.2], [0.3], [0.5, 0.6, 0.7]],
        obs=[[0.3, 0.1], [-0.4], [1.1, 0.2, 0.9]], y=[0.3, -0.4, 1.1])
    # Julia has no `+` of a number and a vector and no `exp` of a vector.
    message = refusal(() -> @brm(d, begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(axis)
            cells[i] = exp(a + paths[i])
            location[i] = sum(cells[i])
            y[i] ~ Normal(location[i], 0.7)
        end
    end))
    @test message !== nothing
    if message !== nothing
        @test occursin("`cells[i] = exp(a + paths[i])` (julia_syntax_refusals.jl:", message)
        @test occursin("Julia does not define `+` for a number and a vector of 2 entries", message)
        @test occursin("Write `a .+ paths[i]`", message)
        @test occursin("Julia does not define `exp` for a vector of 2 entries", message)
        @test occursin("Write `exp.(a .+ paths[i])`", message)
    end
    # A cell that computes an index from its loop variable (`mu[k + 1]`) is
    # read as written, with its own line.
    indexed = (; n=6, yk=[2, 3, 1, 4, 2], win=[collect(k:(k + 1)) for k in 1:5])
    message = refusal(() -> @brm(indexed, begin
        a[1:n] .~ Normal.(0.0, 1.0)
        mu = exp.(a)
        @plate for k in eachindex(yk)
            m = mu[k + 1] + mu[win[k]]
            yk[k] ~ Poisson(sum(m))
        end
    end))
    @test message !== nothing
    if message !== nothing
        @test occursin("`m = mu[k + 1] + mu[win[k]]` (julia_syntax_refusals.jl:$(@__LINE__() - 6))", message)
        @test occursin("Julia does not define `+` for a number and a vector of 2 entries", message)
        @test occursin("Write `mu[k + 1] .+ mu[win[k]]`", message)
        @test !occursin("brm_plate_index", message)
    end
    @test refusal(() -> @brm(indexed, begin
        a[1:n] .~ Normal.(0.0, 1.0)
        mu = exp.(a)
        @plate for k in eachindex(yk)
            m = mu[k + 1] .+ mu[win[k]]
            yk[k] ~ Poisson(sum(m))
        end
    end)) === nothing
    # `Normal` of a vector is no law, and one draw of a `Normal` is a number.
    message = refusal(() -> @brm(d, begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(axis)
            obs[i] ~ Normal(a .+ paths[i], 0.7)
        end
    end))
    @test message !== nothing
    if message !== nothing
        @test occursin("`obs[i] ~ Normal(a .+ paths[i], 0.7)` (julia_syntax_refusals.jl:", message)
        @test occursin("Julia has no `Normal` of a vector of 2 entries and a number", message)
        @test occursin("Write `obs[i] .~ Normal.(a .+ paths[i], 0.7)`", message)
    end
    message = refusal(() -> @brm(d, begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(axis)
            obs[i] ~ Normal(a, 0.7)
        end
    end))
    @test message !== nothing
    if message !== nothing
        @test occursin("`obs[i]` has 2 entries, and one draw of `Normal` is a number", message)
        @test occursin("Write `obs[i] .~ Normal.(a, 0.7)`", message)
    end
    # A model put together by a program is read the same way, and RKBRMI is
    # refused the same model as SBBRMI.
    assembled = brm(quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(axis)
            obs[i] .~ Normal.(a - paths[i], 0.7)
        end
    end; mod=@__MODULE__)
    message = refusal(() -> assembled(d))
    @test message !== nothing && occursin("Write `a .- paths[i]`", message)
    # The dotted statements build, and what Julia defines in a cell is written
    # into the RK program as the cell wrote it.
    model = @brm d begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(axis)
            cells[i] = exp.(a .+ paths[i])
            location[i] = a + sum(cells[i]) - axis[i]
            y[i] ~ Normal(location[i], 0.7)
            obs[i] .~ Normal.(a .* paths[i], 0.5)
        end
    end
    program = rkppl_source(RKBRMI(model))
    @test occursin("cells_cell = exp.(a .+ paths[i])", program)
    @test occursin("location_cell = a + sum(cells_cell) - axis[i]", program)
    @test !occursin("stan_add", program) && !occursin("stan_sub", program)
end

@testset "a cell's law reads the same whichever other responses the data hold" begin
    full = (; axis=[1.0, 2.0], paths=[[0.1, 0.2], [0.3, 0.4]], obs=[[0.5, 0.6], [0.7, 0.8]],
        other=[[0.2, 0.1], [0.4, 0.3]], count=[1, 2])
    without(names...) = Base.structdiff(full, NamedTuple{names})
    undotted = @brm begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(axis)
            other[i] .~ Normal.(a .* paths[i], 0.5)
            count[i] ~ Poisson(exp(a) + axis[i])
            obs[i] ~ Normal(a, 0.7)
        end
    end
    message = refusal(() -> undotted(full))
    @test message !== nothing && occursin(
        "`obs[i]` has 2 entries, and one draw of `Normal` is a number", message)
    # `count` is a function of Julia as well.
    for missing_ones in ((:other,), (:count,), (:other, :count))
        @test refusal(() -> undotted(without(missing_ones...))) == message
    end
    # A response that is absent itself has no size, so one draw may be meant.
    @test refusal(() -> RKBRMI(undotted(without(:obs)))) === nothing
    @test refusal(() -> RKBRMI(undotted(without(:obs, :other, :count)))) === nothing
    # A cell that reads its absent response reads the value drawn for it.
    reading = @brm begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(axis)
            other[i] .~ Normal.(a .* paths[i], 0.5)
            location[i] = a .+ other[i]
            obs[i] ~ Normal(sum(location[i]), 0.7)
        end
    end
    for data in (full, without(:other))
        message = refusal(() -> reading(data))
        @test message !== nothing && occursin("`obs[i]` has 2 entries", message)
    end
    # A law with dots does not say how many entries its absent response has:
    # what is computed from it is not known, and the next statement is read.
    unsized = @brm begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(axis)
            other[i] .~ Normal.(a, 0.5)
            share[i] = exp(transpose(other[i]) * paths[i])
            obs[i] ~ Normal(a, 0.7)
        end
    end
    @test refusal(() -> unsized(without(:other))) == refusal(() -> unsized(full)) !== nothing
    # Nor does it hide the shape of a value another plate reads.
    across = @brm begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(axis)
            level[i] = a .* paths[i]
            other[i] .~ Normal.(level[i], 0.5)
        end
        @plate for i in eachindex(axis)
            obs[i] ~ Normal(level[i], 0.7)
        end
    end
    message = refusal(() -> across(full))
    @test message !== nothing && occursin("`Normal` of a vector of 2 entries", message)
    @test refusal(() -> across(without(:other))) == message
    # An absent response's own law is read as at model scope: its arguments are
    # arrays with or without the response.
    @test refusal(() -> across(without(:obs, :other))) == message
    # A backend reads the cell the same way: RKBRMI has no derivative for the
    # matrix function of a sampled value.
    whole = @brm begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(axis)
            E = exp(a .* squares[i])
            count[i] ~ Poisson(exp(a))
            obs[i] .~ Normal.(E * paths[i], 0.5)
        end
    end
    squares = [[1.0 0.2; 0.2 1.0], [1.0 0.1; 0.1 1.0]]
    message = refusal(() -> RKBRMI(whole((; full..., squares))))
    @test message !== nothing && occursin("has no derivative", message)
    @test refusal(() -> RKBRMI(whole((; without(:count)..., squares)))) == message
end

@testset "a law over groups needs a second plate or an explicit concatenation" begin
    # Decisions 0qvzfus and 020nslb. One dot visits groups, even if the
    # total number of entries equals the number of groups.
    x = [[0.2, 0.7], Float64[], [-0.4]]
    grouped = [[0.1, -0.2], Float64[], [0.4]]
    flat = reduce(vcat, grouped)
    @test_throws MethodError Normal.(x, 0.5)
    for statement in (:(y ~ Normal(loc, 0.5)), :(y .~ Normal.(loc, 0.5)))
        builder = brm(quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(x)
                loc[i] = a .* x[i]
            end
            $statement
        end; mod=@__MODULE__)
        for backend in (RKBRMI, model -> SBBRMI(model; mod=@__MODULE__))
            message = refusal(() -> backend(builder((; x, y=grouped))))
            @test occursin("@plate for i in eachindex(y)", message)
            @test occursin("y[i] .~ Normal.(loc[i], 0.5)", message)
            @test !occursin("Write `y .~ Normal.(loc, 0.5)`", message)
            message = refusal(() -> backend(builder((; x, y=flat))))
            @test occursin("reduce(vcat, loc)", message)
            @test !occursin("Write `y .~ Normal.(loc, 0.5)`", message)
        end
    end
    # A known list of groups rules `Normal` out whatever the other argument
    # is: BRM has no shape for `addprop` of a list. The advice reads every list
    # at the cell's index, and a flat response every list concatenated.
    lists = (; x, y=grouped, lloq=[fill(-1.0, length(cell)) for cell in x])
    cell_law(statement) = brm(quote
        a ~ Exponential(1)
        b ~ Exponential(1)
        @plate for i in eachindex(x)
            loc[i] = a .* x[i]
        end
        $statement
    end; mod=@__MODULE__)
    for (statement, advice) in (
            :(y .~ Normal.(loc, 0.5)) => "y[i] .~ Normal.(loc[i], 0.5)",
            :(y .~ censored.(Normal.(loc, addprop(loc, a, b)), lloq, nothing)) =>
                "y[i] .~ censored.(Normal.(loc[i], addprop(loc[i], a, b)), lloq[i], nothing)",
            :(y .~ Normal.(loc, addprop(loc, a, b))) =>
                "y[i] .~ Normal.(loc[i], addprop(loc[i], a, b))",
            :(y .~ censored.(Normal.(loc, addprop(loc, a, b)), -1.0, nothing)) =>
                "y[i] .~ censored.(Normal.(loc[i], addprop(loc[i], a, b)), -1.0, nothing)",
            :(y .~ Normal.(2 .* loc, addprop(loc, a, b))) =>
                "y[i] .~ Normal.(2 .* loc[i], addprop(loc[i], a, b))",
            :(y .~ LocationScale.(loc, 0.5, TDist(5.0))) =>
                "y[i] .~ LocationScale.(loc[i], 0.5, TDist(5.0))",
            :(y .~ LocationScale.(loc, addprop(loc, a, b), TDist(5.0))) =>
                "y[i] .~ LocationScale.(loc[i], addprop(loc[i], a, b), TDist(5.0))",
            :(y ~ Normal(loc, addprop(loc, a, b))) =>
                "y[i] .~ Normal.(loc[i], addprop(loc[i], a, b))")
        builder = cell_law(statement)
        for backend in (RKBRMI, model -> SBBRMI(model; mod=@__MODULE__))
            message = refusal(() -> backend(builder(lists)))
            @test occursin("Inside `@plate for i in eachindex(y)`, use `$advice`", message)
            @test !occursin("Write `", message)
        end
        # The advice is a model: its cell is Julia that BRM accepts.
        accepted = cell_law(Meta.parse("@plate for i in eachindex(y); $advice; end"))
        @test BayesianRegressionModels._brm_julia_values(accepted(lists); final=true) isa BRMI
    end
    unread = cell_law(:(y .~ Normal.(loc, addprop(loc, a, b))))
    message = refusal(() -> RKBRMI(unread(lists)))
    @test occursin("a vector of 2 entries and a value whose shape BRM cannot read", message)
    message = refusal(() -> RKBRMI(unread(merge(lists, (; y=flat)))))
    @test occursin("reduce(vcat, loc)", message)
    # The data of a stored fit bind to such a model, and its replay is not held
    # to the rule: the model was accepted when it was fitted.
    bound = unread(lists)
    @test bound isa BRMI
    frozen = BayesianRegressionModels._BRMFrozenReplay(Dict{Symbol,Any}(), Set{Symbol}())
    @test BayesianRegressionModels._brm_with_frozen_replay(
        () -> BayesianRegressionModels._brm_julia_values(bound; final=true), frozen) isa BRMI
    # Nothing BRM can read rules these out: the shape of a list of groups is no
    # objection to a family that takes vectors.
    @test BayesianRegressionModels._brm_julia_has_law(DiscreteNonParametric, (true, false), Any[[0.5], 0.5])
    @test !BayesianRegressionModels._brm_julia_has_law(Normal, (true, false), Any[[0.5], 0.5])
    @test !BayesianRegressionModels._brm_julia_has_law(Normal, (false, true), Any[0.5, [0.5]])
    @test all(BayesianRegressionModels._brm_julia_is_family, (Normal, LocationScale))
    @test !any(BayesianRegressionModels._brm_julia_is_family, (addprop, Float64, Union{Int,Float64}))
    # Different inner lengths admit neither correction, even though the
    # group count and total are unchanged.
    mismatched = (; x, y=[[0.1], [-0.2], [0.4]])
    message = refusal(() -> @brm(mismatched, begin
        y .~ Normal.(x, 0.5)
    end))
    @test occursin("each entry of `Normal.(...)` would get", message)
    @test occursin("Check the lengths", message)
    @test !occursin("Write", message)
    @test !occursin("@plate", message)
    @test !occursin("reduce(vcat", message)
    message = refusal(() -> @brm((; x, y=grouped, i=0.5), begin
        y .~ Normal.(x, i)
    end))
    @test occursin("y[i_] .~ Normal.(x[i_], i)", message)
end

# A scale whose value BRM cannot compute when it reads the model.
unread_scale(x, a) = error("no value for these arguments")
caller_law(x, scale) = Normal(sum(x), 1.0)

@testset "an undotted law in a cell is refused whatever its other arguments are" begin
    rows = (; x=[[0.2, 0.7], [0.1], [-0.4, 0.3, 0.9]], y=[[0.1, -0.2], [0.3], [0.4, 0.0, 0.2]],
        lloq=[[-1.0, -1.0], [-1.0], [-1.0, -1.0, -1.0]], w=[1.0, 2.0, 3.0], total=[0.3, 0.1, 0.8])
    cell(statements...) = brm(quote
        a ~ Exponential(1)
        b ~ Exponential(1)
        @plate for i in eachindex(x)
            loc[i] = a .* x[i]
            $(statements...)
        end
    end; mod=@__MODULE__)
    read_law(model) = BayesianRegressionModels._brm_julia_values(model; final=true)
    backends = (RKBRMI, model -> SBBRMI(model; mod=@__MODULE__))
    for (statement, advice) in (
            :(y[i] ~ Normal(loc[i], addprop(loc[i], a, b))) =>
                "y[i] .~ Normal.(loc[i], addprop(loc[i], a, b))",
            :(y[i] ~ Normal(loc[i], unread_scale(loc[i], b))) =>
                "y[i] .~ Normal.(loc[i], unread_scale(loc[i], b))",
            # A dotted cell law takes its bounds by position.
            :(y[i] ~ censored(Normal(loc[i], 0.5); lower=lloq[i])) =>
                "y[i] .~ censored.(Normal.(loc[i], 0.5), lloq[i], nothing)",
            :(y[i] ~ censored(Normal(loc[i], addprop(loc[i], a, b)); lower=lloq[i])) =>
                "y[i] .~ censored.(Normal.(loc[i], addprop(loc[i], a, b)), lloq[i], nothing)",
            :(y[i] ~ censored(Normal(loc[i], unread_scale(loc[i], b)); lower=-1.0)) =>
                "y[i] .~ censored.(Normal.(loc[i], unread_scale(loc[i], b)), -1.0, nothing)",
            :(y[i] ~ truncated(Normal(a, b); lower=lloq[i], upper=5.0)) =>
                "y[i] .~ truncated.(Normal.(a, b), lloq[i], 5.0)",
            :(y[i] ~ LocationScale(loc[i], unread_scale(loc[i], b), TDist(5.0))) =>
                "y[i] .~ LocationScale.(loc[i], unread_scale(loc[i], b), TDist(5.0))",
            # One draw is one number, whatever the law's arguments are.
            :(y[i] ~ Normal(a, unread_scale(loc[i], b))) =>
                "y[i] .~ Normal.(a, unread_scale(loc[i], b))")
        builder = cell(statement)
        # The data bind, as those of a stored fit do. A new fit is refused.
        bound = builder(rows)
        for backend in backends
            message = refusal(() -> backend(bound))
            @test message !== nothing && occursin("Write `$advice`", message)
        end
        # The advice is a law of every entry, which this pass has no word against.
        @test read_law(cell(Meta.parse(advice))(rows)) isa BRMI
        frozen = BayesianRegressionModels._BRMFrozenReplay(Dict{Symbol,Any}(), Set{Symbol}())
        @test BayesianRegressionModels._brm_with_frozen_replay(() -> read_law(bound), frozen) isa BRMI
    end
    message = refusal(() -> RKBRMI(cell(:(y[i] ~ Normal(loc[i], unread_scale(loc[i], b))))(rows)))
    @test occursin("a vector of 2 entries and a value whose shape BRM cannot read", message)
    # The value may come from a statement of its own, or from another response
    # of the cell that the data do not hold.
    message = refusal(() -> RKBRMI(cell(:(s[i] = unread_scale(loc[i], b)),
        :(y[i] ~ Normal(loc[i], s[i])))(rows)))
    @test message !== nothing && occursin("Write `y[i] .~ Normal.(loc[i], s[i])`", message)
    absent = cell(:(total[i] ~ Normal(a, 1.0)), :(y[i] ~ Normal(loc[i], exp(total[i]))))
    without_total = (; rows.x, rows.y)
    for data in (rows, without_total)
        message = refusal(() -> RKBRMI(absent(data)))
        @test message !== nothing &&
            occursin("Write `y[i] .~ Normal.(loc[i], exp(total[i]))`", message)
    end
    # A predictor without a column has no rows for BRM to read.
    message = refusal(() -> RKBRMI(brm(quote
        level ~ 1
        @plate for i in eachindex(x)
            loc[i] = exp(level[i]) .* x[i]
            y[i] ~ Normal(loc[i], 0.5)
        end
    end; mod=@__MODULE__)(rows)))
    @test message !== nothing && occursin("Write `y[i] .~ Normal.(loc[i], 0.5)`", message)
    # Nothing BRM can read rules these out: one number per cell, a family that
    # takes a vector, and the caller's own law.
    for statement in (:(total[i] ~ Normal(a, unread_scale(a, b))),
            :(total[i] ~ censored(Normal(a, unread_scale(a, b)); lower=0.05)),
            :(total[i] ~ DiscreteNonParametric(loc[i], unread_scale(loc[i], b))),
            :(y[i] ~ caller_law(loc[i], unread_scale(loc[i], b))))
        @test read_law(cell(statement)(rows)) isa BRMI
    end
end

# `_brm_julia_stand_ins` probes arrays longer than `_BRM_JULIA_PROBE_LENGTH`
# (64) on short stand-ins so whole-array calls stay O(1), and an undotted
# wrapper around a dotted law probes a 2-entry stand-in. Refusal messages and
# `BRM_SYNTAX_REPORT` details must still report the operands' real sizes.
@testset "refusals report original operand sizes past the stand-in threshold" begin
    for n in (65, 144, 919)
        d = (; y=collect(range(0.0, 1.0; length=n)), x=collect(range(-1.0, 1.0; length=n)))
        report = tempname()
        message = withenv("BRM_SYNTAX_REPORT" => report) do
            refusal(() -> @brm(d, begin
                mu ~ 1 + x
                sigma ~ Exponential(1)
                y ~ Normal(mu, sigma)
            end))
        end
        @test message !== nothing
        @test occursin("Julia has no `Normal` of a vector of $n entries and a number", message)
        @test occursin("Write `y .~ Normal.(mu, sigma)`", message)
        @test !occursin("2 entries", message)
        rows = readlines(report)
        @test length(rows) == 1
        fields = split(only(rows), '\t')
        @test length(fields) == 7
        @test fields[7] == "Julia has no `Normal` of a vector of $n entries and a number"
    end

    d144 = (; y=collect(range(0.0, 1.0; length=144)), x=collect(range(-1.0, 1.0; length=144)))
    # Shared `Ref` operand in a dotted law.
    message = refusal(() -> @brm(d144, begin
        mu ~ 1 + x
        sigma ~ Exponential(1)
        y .~ Normal.(Ref(mu), sigma)
    end))
    @test message !== nothing
    @test occursin("each entry of `Normal.(...)` would get a vector of 144 entries and a number",
        message)
    @test !occursin("2 entries", message)

    # Undotted wrapper around a dotted inner law (both below and above 64).
    for n in (30, 144)
        d = (; y=collect(range(0.0, 1.0; length=n)), x=collect(range(-1.0, 1.0; length=n)))
        message = refusal(() -> @brm(d, begin
            mu ~ 1 + x
            sigma ~ Exponential(1)
            y ~ truncated(Normal.(mu, sigma); lower=-5.0)
        end))
        @test message !== nothing
        @test occursin("Julia has no `truncated` of a vector of $n entries", message)
        @test !occursin("2 entries", message)
    end

    # Transpose of a >64-entry vector in an undotted law.
    message = refusal(() -> @brm(d144, begin
        y ~ Normal(x', 1)
    end))
    @test message !== nothing
    @test occursin("Julia has no `Normal` of a row of 144 entries and a number", message)

    # A >64-component weight list of vectors in MixtureModel.
    d70 = (; x=[-1.0, 0.2, 0.7, 1.3], y=[-0.5, 0.1, 0.8, 1.4],
        wlist=[fill(1.0 / 70, 4) for _ in 1:70])
    message = refusal(() -> @brm(d70, begin
        y ~ MixtureModel([Normal(0, 1), Normal(2, 1)], wlist)
    end))
    @test message !== nothing
    @test occursin("`wlist` holds 70 lists", message)
    @test !occursin("2 lists", message)

    # DimensionMismatch on shortened operands must not leak stand-in extents,
    # while MethodError keeps Julia's full first line and short arrays keep
    # Julia's full DimensionMismatch line.
    d_long = (; y=ones(144), x=ones(144), x2=ones(180), X=ones(144, 2), M=ones(10, 12))
    message = refusal(() -> @brm(d_long, begin
        a ~ Normal(0, 1)
        z = x + x2
        y .~ Normal.(a .+ x, 1)
    end))
    @test message !== nothing
    @test occursin("Julia does not define `+` for a vector of 144 entries and a vector of 180 entries (DimensionMismatch)",
        message)
    @test !occursin("OneTo(2)", message) && !occursin("OneTo(3)", message)

    message = refusal(() -> @brm(d_long, begin
        a ~ Normal(0, 1)
        z = exp(M)
        y .~ Normal.(a .+ x, 1)
    end))
    @test message !== nothing
    @test occursin("Julia does not define `exp` for a 10 × 12 matrix (DimensionMismatch)", message)
    @test !occursin("(2, 3)", message)

    message = refusal(() -> @brm(d_long, begin
        a ~ Normal(0, 1)
        z = x + X
        y .~ Normal.(a .+ x, 1)
    end))
    @test message !== nothing
    @test occursin("Julia does not define `+` for a vector of 144 entries and a 144 × 2 matrix (DimensionMismatch)",
        message)
    @test !occursin("OneTo(2)", message) && !occursin("OneTo(3)", message)

    message = refusal(() -> @brm(d_long, begin
        a ~ Normal(0, 1)
        z = a + x
        y .~ Normal.(z, 1)
    end))
    @test message !== nothing
    @test occursin("Julia does not define `+` for a number and a vector of 144 entries (MethodError:",
        message)

    d_short = (; y=ones(4), x=ones(4), x2=ones(5))
    message = refusal(() -> @brm(d_short, begin
        a ~ Normal(0, 1)
        z = x + x2
        y .~ Normal.(a .+ x, 1)
    end))
    @test message !== nothing
    @test occursin("DimensionMismatch: dimensions must match", message)
    @test occursin("OneTo(4)", message) && occursin("OneTo(5)", message)
end

@testset "reporting-delay laws follow dotted syntax and positional row arguments" begin
    d = (;
        delay=[3.0, 4.0, 5.0, 2.0], x=[0.1, 0.4, -0.2, 0.7],
        pwindow=[1.0, 2.0, 1.0, 2.0], obs_time=[9.0, 12.0, 10.0, 8.0],
        swindow=[1.0, 2.0, 1.0, 1.0], n=[2, 1, 3, 1],
    )
    cases = (
        (() -> @brm(d, begin
            mu ~ 1 + x
            log(sigma) ~ 1
            delay ~ primary_censored(LogNormal(mu, sigma), Uniform(0, pwindow))
        end), "delay ~ primary_censored(LogNormal(mu, sigma), Uniform(0, pwindow))",
            "delay .~ primary_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow))"),
        (() -> @brm(d, begin
            mu ~ 1
            log(sigma) ~ 1
            delay ~ primary_censored(LogNormal(mu, sigma), Uniform(0, pwindow))
        end), "delay ~ primary_censored(LogNormal(mu, sigma), Uniform(0, pwindow))",
            "delay .~ primary_censored.(LogNormal(mu, sigma), Uniform.(0, pwindow))"),
        (() -> @brm(d, begin
            mu ~ 1 + x
            log(sigma) ~ 1
            delay .~ primary_censored.(LogNormal.(mu, sigma), Uniform(0, pwindow))
        end), "delay .~ primary_censored.(LogNormal.(mu, sigma), Uniform(0, pwindow))",
            "delay .~ primary_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow))"),
        (() -> @brm(d, begin
            mu ~ 1
            log(sigma) ~ 1
            delay .~ primary_censored.(LogNormal(mu, sigma), Ref(Uniform.(0, pwindow)))
        end), "delay .~ primary_censored.(LogNormal(mu, sigma), Ref(Uniform.(0, pwindow)))",
            "delay .~ primary_censored.(LogNormal(mu, sigma), Uniform.(0, pwindow))"),
        (() -> @brm(d, begin
            mu ~ 1 + x
            log(sigma) ~ 1
            delay ~ weighted(double_interval_censored(LogNormal(mu, sigma);
                primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0), fweights(n))
        end), "delay ~ weighted(double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0), fweights(n))",
            "delay .~ weighted.(double_interval_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow), nothing, obs_time; interval=1.0), fweights(n))"),
        (() -> @brm(d, begin
            mu ~ 1
            log(sigma) ~ 1
            delay .~ double_interval_censored.(LogNormal(mu, sigma);
                primary_event=Uniform.(0, pwindow), upper=obs_time, interval=1.0)
        end), "delay .~ double_interval_censored.(LogNormal(mu, sigma); primary_event=Uniform.(0, pwindow), upper=obs_time, interval=1.0)",
            "delay .~ double_interval_censored.(LogNormal(mu, sigma), Uniform.(0, pwindow), nothing, obs_time; interval=1.0)"),
        (() -> @brm(d, begin
            mu ~ 1 + x
            log(sigma) ~ 1
            delay .~ double_interval_censored.(LogNormal.(mu, sigma);
                primary_event=Uniform.(0, pwindow), upper=20.0, interval=1.0)
        end), "delay .~ double_interval_censored.(LogNormal.(mu, sigma); primary_event=Uniform.(0, pwindow), upper=20.0, interval=1.0)",
            "delay .~ double_interval_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow); upper=20.0, interval=1.0)"),
        (() -> @brm(d, begin
            mu ~ 1 + x
            log(sigma) ~ 1
            delay .~ double_interval_censored.(LogNormal.(mu, sigma); upper=obs_time, interval=1.0)
        end), "delay .~ double_interval_censored.(LogNormal.(mu, sigma); upper=obs_time, interval=1.0)",
            "delay .~ double_interval_censored.(LogNormal.(mu, sigma), nothing, nothing, obs_time; interval=1.0)"),
        (() -> @brm(d, begin
            mu ~ 1 + x
            log(sigma) ~ 1
            delay .~ double_interval_censored.(LogNormal.(mu, sigma);
                primary_event=Uniform(0, 1), upper=obs_time, interval=swindow)
        end), "delay .~ double_interval_censored.(LogNormal.(mu, sigma); primary_event=Uniform(0, 1), upper=obs_time, interval=swindow)",
            "delay .~ double_interval_censored.(LogNormal.(mu, sigma), Uniform(0, 1), nothing, obs_time, swindow)"),
        (() -> @brm(d, begin
            mu ~ 1 + x
            log(sigma) ~ 1
            delay .~ double_interval_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow);
                upper=obs_time, interval=1.0)
        end), "delay .~ double_interval_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow); upper=obs_time, interval=1.0)",
            "delay .~ double_interval_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow), nothing, obs_time; interval=1.0)"),
    )
    for (build, written, replacement) in cases
        message = refusal(build)
        @test message !== nothing
        message === nothing && continue
        @test occursin("`$written`", message)
        @test occursin("Write `$replacement`", message)
    end
    # Scalar keywords stay valid under broadcast, and a scalar response admits undotted laws.
    @test refusal(() -> @brm(d, begin
        mu ~ 1 + x
        log(sigma) ~ 1
        delay .~ double_interval_censored.(LogNormal.(mu, sigma);
            primary_event=Uniform(0, 1), upper=20.0, interval=1.0)
    end)) === nothing
    @test refusal(() -> @brm((; delay=3.0), begin
        mu ~ Normal(1.5, 0.5)
        sigma ~ Exponential(1)
        delay ~ double_interval_censored(LogNormal(mu, sigma);
            primary_event=Uniform(0, 1), upper=10.0, interval=1.0)
    end)) === nothing
end

module EmptySliceDeffun
using BayesianRegressionModels, Distributions, StanBlocks
StanBlocks.@deffun cell_empty_vec(x::vector[n], s::real)::vector[n] = x * s
build(data) = @brm data begin
    s ~ Exponential(1.0)
    log_k ~ 1 + (1 | p | subject)
    @plate for i in eachindex(log_k)
        loc[i] = cell_empty_vec(t[i], s)
        y[i] .~ Normal.(loc[i], 1.0)
    end
end
end

# Broadcasting over an empty array returns an empty array without invoking the
# callee (`Union{}[]` for methodless `@deffun` helpers like `addprop`, `Any[]`
# when keywords are splatted). Cell probing must verify scalar dispatch on
# representative elements instead of treating a vacuous empty broadcast as
# proof that the dotted call exists (snag brm-cell-broadca-15026142).
@testset "empty plate slices verify broadcast dispatch instead of succeeding vacuously" begin
    empty_first = (;
        subject=["a", "b"],
        t=[Float64[], [1.0, 2.0]],
        y=[Float64[], [0.5, 0.2]],
        lloq=[Float64[], [0.05, 0.05]],
        lo=[Float64[], [0.0, 0.0]],
        hi=[Float64[], [2.0, 3.0]],
    )
    all_empty = (;
        subject=["a", "b"],
        t=[Float64[], Float64[]],
        y=[Float64[], Float64[]],
        lloq=[Float64[], Float64[]],
        lo=[Float64[], Float64[]],
        hi=[Float64[], Float64[]],
    )
    # Whole-vector `addprop` inside `@plate` builds cleanly when cell 1 (or
    # every cell) is empty, on both backends.
    for data in (empty_first, all_empty)
        model = @brm data begin
            sigma_add ~ Exponential(1.0)
            sigma_prop ~ Exponential(1.0)
            log_k ~ 1 + (1 | p | subject)
            @plate for i in eachindex(log_k)
                loc[i] = exp.(-exp(log_k[i]) .* t[i])
                y[i] .~ censored.(Normal.(loc[i], addprop(loc[i], sigma_add, sigma_prop)),
                    lloq[i], nothing)
            end
        end
        sb = SBBRMI(model; mod=@__MODULE__, total_groups=())
        @test StanBlocks.stanc_check(StanBlocks.stan_code(sb); warn_pedantic=false).ok
        rk = RKBRMI(model)
        query = prepare_query(rk.model, rk_bound_plan(rk), :pointwise)
        actual = Base.invokelatest(query, zeros(rk.model.layout.total)).y
        @test length.(actual) == length.(data.y)
        @test all(row -> all(isfinite, row), actual)
    end

    # A methodless StanBlocks `@deffun` is also accepted at backend build time
    # when cell 1 is empty (not falsely refused as `cell_empty_vec.(...)`).
    sb_deffun = SBBRMI(EmptySliceDeffun.build(empty_first); mod=EmptySliceDeffun, total_groups=())
    @test StanBlocks.stanc_check(StanBlocks.stan_code(sb_deffun); warn_pedantic=false).ok

    # Non-broadcastable calls and vector-valued keywords on an empty first cell
    # must not produce bogus dotted suggestions.
    @test refusal(() -> @brm(empty_first, begin
        log_k ~ 1 + (1 | p | subject)
        @plate for i in eachindex(log_k)
            loc[i] = sum(t[i], 0.5)
            y[i] .~ Normal.(loc[i], 1.0)
        end
    end)) === nothing
    @test refusal(() -> @brm(empty_first, begin
        sigma ~ Exponential(1.0)
        log_k ~ 1 + (1 | p | subject)
        @plate for i in eachindex(log_k)
            loc[i] = exp.(-exp(log_k[i]) .* t[i])
            y[i] ~ censored(Normal(loc[i], sigma); lower=lloq[i])
        end
    end)) === nothing

    # Genuine missing dots on scalar operations and laws are still refused on
    # empty slices (both empty-first and all-empty).
    for data in (empty_first, all_empty)
        cases = (
            (() -> @brm(data, begin
                a ~ Normal(0, 1)
                @plate for i in eachindex(subject)
                    loc[i] = exp(t[i])
                    y[i] .~ Normal.(loc[i], 1.0)
                end
            end), "Write `exp.(t[i])`"),
            (() -> @brm(data, begin
                a ~ Normal(0, 1)
                @plate for i in eachindex(subject)
                    loc[i] = a + t[i]
                    y[i] .~ Normal.(loc[i], 1.0)
                end
            end), "Write `a .+ t[i]`"),
            (() -> @brm(data, begin
                sigma ~ Exponential(1.0)
                log_k ~ 1 + (1 | p | subject)
                @plate for i in eachindex(log_k)
                    loc[i] = exp.(-exp(log_k[i]) .* t[i])
                    y[i] ~ Normal(loc[i], sigma)
                end
            end), "Write `y[i] .~ Normal.(loc[i], sigma)`"),
            (() -> @brm(data, begin
                sigma ~ Exponential(1.0)
                log_k ~ 1 + (1 | p | subject)
                @plate for i in eachindex(log_k)
                    loc[i] = exp.(-exp(log_k[i]) .* t[i])
                    y[i] ~ censored(Normal(loc[i], sigma), lloq[i], nothing)
                end
            end), "Write `y[i] .~ censored.(Normal.(loc[i], sigma), lloq[i], nothing)`"),
            (() -> @brm(data, begin
                sigma ~ Exponential(1.0)
                log_k ~ 1 + (1 | p | subject)
                @plate for i in eachindex(log_k)
                    loc[i] = exp.(-exp(log_k[i]) .* t[i])
                    y[i] ~ censored(Normal(loc[i], sigma); lower=0.05)
                end
            end), "Write `y[i] .~ censored.(Normal.(loc[i], sigma), 0.05, nothing)`"),
            (() -> @brm(data, begin
                @plate for i in eachindex(subject)
                    y[i] ~ Uniform(lo[i], hi[i])
                end
            end), "Write `y[i] .~ Uniform.(lo[i], hi[i])`"),
        )
        for (build, expected) in cases
            message = refusal(build)
            @test message !== nothing
            message === nothing && continue
            @test occursin(expected, message)
        end
    end
end

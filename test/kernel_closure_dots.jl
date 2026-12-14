# A deprecated `kernel(...) do` cell takes the dotted laws a `@plate for` cell
# takes: `yy .~ Normal.(mu, sigma)` is one law per entry of `yy` (snag
# kernel-do-cell-d-bb365c90). Its undotted laws keep their meaning while
# consumers migrate, so each dotted cell is compared with the undotted one.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

const CLOSURE_DATA = (; subject=["a", "b", "c"],
    t=[[1.0, 2.0, 3.0], [0.5, 1.5], [1.0, 2.5, 4.0]],
    lo=[[0.1, 0.1, 0.35], [0.2, 0.2], [0.1, 0.65, 0.1]],
    dv=[[0.9, 0.5, 0.35], [1.1, 0.7], [0.8, 0.65, 0.2]],
    dw=[[0.4, 0.2, 0.3], [0.3, 0.2], [0.2, 0.1, 0.2]])

closure_undotted(data) = @brm data begin
    sigma ~ Exponential(1)
    lk ~ 1 + (1 | subject)
    pred ~ kernel(t, dv, lk) do ts, yy, l
        mu = exp.(-exp(l) .* ts)
        yy ~ Normal(mu, sigma)
        mu
    end
end
closure_dotted(data) = @brm data begin
    sigma ~ Exponential(1)
    lk ~ 1 + (1 | subject)
    pred ~ kernel(t, dv, lk) do ts, yy, l
        mu = exp.(-exp(l) .* ts)
        yy .~ Normal.(mu, sigma)
        mu
    end
end
closure_stan_token(data) = @brm data begin
    sigma ~ Exponential(1)
    lk ~ 1 + (1 | subject)
    pred ~ kernel(t, dv, lk) do ts, yy, l
        mu = exp.(-exp(l) .* ts)
        yy .~ normal.(mu, sigma)
        mu
    end
end
# The lambda written as an argument is the same cell.
closure_argument(data) = @brm data begin
    sigma ~ Exponential(1)
    lk ~ 1 + (1 | subject)
    pred ~ kernel((ts, yy, l) -> begin
        mu = exp.(-exp(l) .* ts)
        yy .~ Normal.(mu, sigma)
        mu
    end, t, dv, lk)
end

# Two responses, one dotted: both are in the likelihood.
closure_two_undotted(data) = @brm data begin
    sigma ~ Exponential(1)
    lk ~ 1 + (1 | subject)
    pred ~ kernel(t, dv, dw, lk) do ts, yy, ww, l
        mu = exp.(-exp(l) .* ts)
        yy ~ Normal(mu, sigma)
        ww ~ LogNormal(log.(mu), sigma)
        mu
    end
end
closure_two_mixed(data) = @brm data begin
    sigma ~ Exponential(1)
    lk ~ 1 + (1 | subject)
    pred ~ kernel(t, dv, dw, lk) do ts, yy, ww, l
        mu = exp.(-exp(l) .* ts)
        yy ~ Normal(mu, sigma)
        ww .~ LogNormal.(log.(mu), sigma)
        mu
    end
end

# A bound per entry is the law's argument, as in a `@plate for` cell.
closure_bound_undotted(data) = @brm data begin
    sigma ~ Exponential(1)
    lk ~ 1 + (1 | subject)
    pred ~ kernel(t, dv, lo, lk) do ts, yy, low, l
        mu = exp.(-exp(l) .* ts)
        yy ~ censored(Normal(mu, sigma); lower=low)
        mu
    end
end
closure_bound_dotted(data) = @brm data begin
    sigma ~ Exponential(1)
    lk ~ 1 + (1 | subject)
    pred ~ kernel(t, dv, lo, lk) do ts, yy, low, l
        mu = exp.(-exp(l) .* ts)
        yy .~ censored.(Normal.(mu, sigma), low, nothing)
        mu
    end
end

closure_code(brmi) = StanBlocks.stan_code(SBBRMI(brmi; mod=@__MODULE__))

const CLOSURE_PAIRS = (
    "one law per entry" => (closure_dotted, closure_undotted),
    "a Stan family token" => (closure_stan_token, closure_undotted),
    "the lambda as an argument" => (closure_argument, closure_undotted),
    "two responses, one dotted" => (closure_two_mixed, closure_two_undotted),
    "a bound per entry" => (closure_bound_dotted, closure_bound_undotted),
)

@testset "a dotted closure cell is the undotted cell's Stan program" begin
    for (label, (dotted, undotted)) in CLOSURE_PAIRS
        @testset "$label" begin
            code = closure_code(dotted(CLOSURE_DATA))
            @test code == closure_code(undotted(CLOSURE_DATA))
            @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
        end
    end
    # An omitted response is drawn per cell, dotted or not.
    omitted = Base.structdiff(CLOSURE_DATA, (; dv=nothing))
    @test closure_code(closure_dotted(omitted)) == closure_code(closure_undotted(omitted))
end

@testset "a dotted closure cell is the undotted cell's density on RKBRMI" begin
    for (label, (dotted, undotted)) in CLOSURE_PAIRS
        @testset "$label" begin
            backend, problem = consumer_problem(dotted(CLOSURE_DATA))
            reference, expected = consumer_problem(undotted(CLOSURE_DATA))
            @test coordinate_names(backend.model.layout) ==
                coordinate_names(reference.model.layout)
            n = LogDensityProblems.dimension(problem)
            for u in (zeros(n), collect(range(-0.4, 0.4; length=n)))
                value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
                wanted, slope = LogDensityProblems.logdensity_and_gradient(expected, u)
                @test isfinite(value)
                @test value ≈ wanted atol=1e-12 rtol=1e-12
                @test gradient ≈ slope atol=1e-12 rtol=1e-12
            end
        end
    end
end

@testset "a closure cell prints its laws as written" begin
    dotted = sprint(show, closure_dotted(CLOSURE_DATA))
    @test occursin("yy .~ Normal.(mu, sigma)", dotted)
    undotted = sprint(show, closure_undotted(CLOSURE_DATA))
    @test occursin("yy ~ Normal(mu, sigma)", undotted)
    @test replace(dotted, "yy .~ Normal.(" => "yy ~ Normal(") == undotted
end

# A cell's own draws take the dots too: a latent, a declared vector and the
# seed and steps of a `@scan`.
const CLOSURE_DRAWS = """
    sigma ~ Exponential(1)
    pred ~ kernel(t, dv) do ts, yy
        eta ~ Normal(0, 1)
        @scan begin
            h[1] .~ Normal.(0, 1)
            for j in 2:length(ts)
                h[j] .~ Normal.(h[j - 1], 1)
            end
        end
        yy .~ Normal.(h .+ eta, sigma)
        h
    end
"""
@testset "a closure cell's own draws take the dots" begin
    dotted = brm(CLOSURE_DRAWS; mod=@__MODULE__)
    undotted = brm(replace(CLOSURE_DRAWS, " .~ Normal.(" => " ~ Normal(");
        mod=@__MODULE__)
    @test closure_code(dotted(CLOSURE_DATA)) == closure_code(undotted(CLOSURE_DATA))
    @test brm_columns(dotted) == brm_columns(undotted) == (:dv, :t)
    vector(data) = @brm data begin
        sigma ~ Exponential(1)
        pred ~ kernel(t, dv) do ts, yy
            z[1:2] .~ Normal.(0, 1)
            yy .~ Normal.(z[1] .+ z[2] .* ts, sigma)
            ts
        end
    end
    plate(data) = @brm data begin
        sigma ~ Exponential(1)
        @plate for i in eachindex(t)
            z[1:2] .~ Normal.(0, 1)
            dv[i] .~ Normal.(z[1] .+ z[2] .* t[i], sigma)
            pred[i] = t[i]
        end
    end
    @test closure_code(vector(CLOSURE_DATA)) == closure_code(plate(CLOSURE_DATA))
end

@testset "a dotted closure cell replays from its text, its state and a pruning" begin
    brmi = closure_dotted(CLOSURE_DATA)
    text = sprint(show, brmi)
    replayed = brm(text; mod=@__MODULE__)(CLOSURE_DATA)
    @test sprint(show, replayed) == text
    @test closure_code(replayed) == closure_code(brmi)

    backend, problem = consumer_problem(brmi)
    u = collect(range(-0.4, 0.4; length=LogDensityProblems.dimension(problem)))
    restored = RKBRMI(brmi, brm_fitted_state(backend))
    @test LogDensityProblems.logdensity(rk_logdensity_problem(restored;
        ad_backend=AutoEnzyme(; mode=Enzyme.Reverse)), u) ≈
        LogDensityProblems.logdensity(problem, u) atol=1e-12 rtol=1e-12

    for keep in (:dv, :dw)
        @test closure_code(prune_responses(closure_two_mixed(CLOSURE_DATA); keep)) ==
            closure_code(prune_responses(closure_two_undotted(CLOSURE_DATA); keep))
    end
end

@testset "a closure cell refuses a broadcast that is no law per entry" begin
    # `.~` gives each entry a law, so the law is a broadcast, as in a plate.
    shared = :(begin
        sigma ~ Exponential(1)
        pred ~ kernel(t, dv) do ts, yy
            yy .~ Normal(0, sigma)
            ts
        end
    end)
    @test_throws "yy .~ Family.(args...)" BRM._brm(shared)
    joint(data) = @brm data begin
        sigma ~ Exponential(1)
        pred ~ kernel(t, dv) do ts, yy
            yy .~ MvNormal.(ts, sigma)
            ts
        end
    end
    @test_throws "x ~ MvNormal(...)" joint(CLOSURE_DATA)
end

# `@observe` component clauses and their `observe(collection, s, trajectory)`
# call are deprecated (decision `BayesianRegressionModels/decisions/
# 2026-12-21T00-54-28-499-1k4xog5`, principle `explicit-model-iteration`).
# Defining either warns once per source location, naming the explicit
# spelling; that spelling, exactly as the warning shows it, fits the same
# model. The legacy fixtures (`component_collection_*.jl`,
# `component_length_scale_floor.jl`, `component_member_ranef_observed.jl`,
# `rk_fitted_state_collections.jl`, `rk_jax_member_inputs.jl`) check each
# legacy model beside its explicit spelling against the same oracles.
module ObserveDeprecationTest
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using ReactiveKernelsDistributionKernels, Logging

const FILE = @__FILE__

# The warnings of `f()`, with the result. A fresh test logger counts `maxlog`
# afresh.
function observe_warnings(f)
    logs, value = Test.collect_test_logs(f; min_level=Logging.Warn)
    filter(log -> occursin("`@observe` clauses", string(log.message)), logs), value
end

@stestset "An @observe clause and its caller warn once each, at their lines" begin
    start = @__LINE__
    component = quote
        function legacy_reading(config)
            shift ~ Normal(0, 1)
            @observe s trajectory member begin
                config.y[s] ~ Normal(trajectory .+ member, 1)
            end
            return shift
        end
    end
    caller = quote
        for config in records
            channels[config.id] ~ legacy_reading(config)
        end
        @plate for s in eachindex(input)
            trajectory[s] = 0.5 * input[s]
            observe(channels, s, trajectory[s])
        end
    end
    logs, reading = observe_warnings(() -> begin
        r = brm(component; mod=@__MODULE__)
        brm(component; mod=@__MODULE__)    # the same clause again
        r
    end)
    clause = only(logs)
    @test clause.level == Logging.Warn
    @test clause.file == FILE && clause.line == start + 4
    @test clause._module === @__MODULE__
    message = string(clause.message)
    @test startswith(message, "@brm: `@observe` clauses and their `observe(collection, s, trajectory)` call are deprecated")
    @test occursin("@brm function reading(entry, trajectory)", message)
    @test occursin("@plate for s in eachindex(entry.y)", message)
    @test occursin("entry.y[s] .~ Normal.(loc[s], 1)", message)
    @test occursin("channels[entry.id] ~ reading(entry, trajectory)", message)
    @test occursin("`curve[entry.pick[s]]` for `member.curve[entry.pick[s]]`", message)
    @eval legacy_reading = $reading
    logs, model = observe_warnings(() -> brm(caller; mod=@__MODULE__))
    call = only(logs)
    @test call.file == FILE && call.line == start + 16
    @test string(call.message) == message
    # The deprecated model still fits as before.
    data = (; records=[(; id=:a, y=[[0.3], [0.1, 0.4]])], input=[1.0, 2.0])
    fit, problem = consumer_problem(model(data))
    oracle(u) = logpdf(Normal(), only(u)) + sum(logpdf.(Normal(0.5 + only(u), 1), [0.3])) +
        sum(logpdf.(Normal(1.0 + only(u), 1), [0.1, 0.4]))
    check_consumer_point(problem, [0.2], oracle)
end

# The replacement exactly as the warning spells it.
@brm function reading(entry, trajectory)
    shift ~ Normal(0, 1)
    @plate for s in eachindex(entry.y)
        loc[s] = trajectory[s] .+ shift
        entry.y[s] .~ Normal.(loc[s], 1)
    end
    return (; shift, loc)
end
const experiment = @brm begin
    @plate for s in eachindex(input)
        trajectory[s] = 0.5 * input[s]
    end
    for entry in entries
        channels[entry.id] ~ reading(entry, trajectory)
    end
end

@stestset "The warned spelling fits the model without warning" begin
    logs, _ = observe_warnings(() -> brm(brm_source(reading); mod=@__MODULE__))
    @test isempty(logs)
    entries = [(; id=:right, y=[[0.9], [1.7, 1.2]]), (; id=:left, y=[[1.2, 1.0], Float64[]])]
    input = [2.0, 3.0]
    logs, m = observe_warnings(() -> experiment((; entries, input)))
    @test isempty(logs)
    rk, problem = consumer_problem(m)
    # Members are fitted in key order: left, then right.
    members = reverse(entries)
    function oracle(u)
        value = sum(logpdf.(Normal(), u))
        for (shift, e) in zip(u, members), s in eachindex(input)
            value += sum(logpdf.(Normal(0.5 * input[s] + shift, 1), e.y[s]); init=0.0)
        end
        value
    end
    for u in ([0.0, 0.0], [0.3, -0.4])
        check_consumer_point(problem, u, oracle)
    end
    # Each member's fitted location per subject, also for a subject without
    # readings: `loc[s]` is the trajectory shifted by the member's `shift`.
    U = [0.3 -0.2; -0.4 0.1]
    for (i, e) in enumerate(members)
        draws = rk_draw_values(rk, U, (:shift, :loc); submodel=(:channels, e.id))
        for j in axes(U, 2)
            @test only(draws.shift[j]) ≈ U[i, j]
            @test draws.loc[j] ≈ [0.5 * input[s] + U[i, j] for s in eachindex(input)]
        end
    end
    stan = consumer_stan(m, "observe-replacement")
    for u in ([0.0, 0.0], [0.3, -0.4])
        @test BridgeStan.log_density(stan.model, u; propto=false) ≈ oracle(u)
    end
end
end

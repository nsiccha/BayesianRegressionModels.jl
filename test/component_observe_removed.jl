# `@observe` component clauses and their `observe(collection, s, trajectory)`
# call were removed (decision `BayesianRegressionModels/decisions/
# 2026-12-21T00-54-28-499-1k4xog5`, principle `explicit-model-iteration`):
# they hid the subject loop behind four positional names. BRM 0.3.113 warned
# when a model defined either; now defining either is refused with the same
# explicit spelling, and that spelling, exactly as the refusal shows it, fits
# the same model. The fixtures that used the clause (`component_collection_*.jl`,
# `component_length_scale_floor.jl`, `component_member_ranef_observed.jl`,
# `rk_fitted_state_collections.jl`, `rk_jax_member_inputs.jl`) check their
# explicit spelling against the oracles the clause was checked against.
module ObserveRemovedTest
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using ReactiveKernelsDistributionKernels

const FILE = @__FILE__

# The refusal `f()` throws.
refusal(f) = try
    f()
    nothing
catch e
    e
end

# The replacement the refusal shows, and where it points.
function check_refusal(e, line)
    @test e isa ArgumentError
    message = e.msg
    @test startswith(message, "@brm (at $FILE:$line): `@observe` clauses and their " *
        "`observe(collection, s, trajectory)` call were removed.")
    @test occursin("@brm function reading(entry, trajectory)", message)
    @test occursin("@plate for s in eachindex(entry.y)", message)
    @test occursin("entry.y[s] .~ Normal.(loc[s], 1)", message)
    @test occursin("channels[entry.id] ~ reading(entry, trajectory)", message)
    @test occursin("`curve[entry.pick[s]]` for `member.curve[entry.pick[s]]`", message)
    message
end

@stestset "An @observe clause and its caller are refused with the explicit spelling" begin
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
            channels[config.id] ~ explicit_reading(config)
        end
        @plate for s in eachindex(input)
            trajectory[s] = 0.5 * input[s]
            observe(channels, s, trajectory[s])
        end
    end
    clause = check_refusal(refusal(() -> brm(component; mod=@__MODULE__)), start + 4)
    # The caller is refused for its call alone, even beside a component that
    # has no clause.
    @eval explicit_reading = $(brm(quote
        function explicit_reading(config)
            shift ~ Normal(0, 1)
            return shift
        end
    end; mod=@__MODULE__))
    call = check_refusal(refusal(() -> brm(caller; mod=@__MODULE__)), start + 16)
    @test replace(call, r"^@brm \(at [^)]*\)" => "") == replace(clause, r"^@brm \(at [^)]*\)" => "")
end

# The replacement exactly as the refusal spells it.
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

@stestset "The refusal's spelling fits the model" begin
    entries = [(; id=:right, y=[[0.9], [1.7, 1.2]]), (; id=:left, y=[[1.2, 1.0], Float64[]])]
    input = [2.0, 3.0]
    m = experiment((; entries, input))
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

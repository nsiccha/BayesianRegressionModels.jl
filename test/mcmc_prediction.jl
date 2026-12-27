using Test, BayesianRegressionModels, StanBlocks, Random, Statistics
import TreeArrays, Tables, LogDensityProblems

include(joinpath(@__DIR__, "..", "research", "mcmc_harness.jl"))

# The harness reuses a fit's stored draws by the name of their file, so the name
# must change with everything the draws depend on. No sampling here.
@testset "stored draws are named by the program, the data and the settings" begin
    model(data) = SBBRMI(@brm(data, begin
        theta ~ Normal(0, 1)
        y .~ Normal.(x .+ theta, 1)
    end); mod=@__MODULE__)
    settings = ((; theta=0.5), true, (; target_acceptance_rate=0.9))
    name(sb; tag="toy", n_chains=4, n_draws=100, seed=1, settings=settings) =
        draws_file_name(sb, tag; n_chains, n_draws, seed, settings)
    data = (; x=[-1.0, 0.0, 1.0], y=[-0.1, 0.8, 1.3])
    sb = model(data)

    # Equal data in new arrays: the stored draws are found again.
    @test name(model(deepcopy(data))) == name(sb)
    # Other data under the same Stan program: a response value, a covariate
    # value, and the order of the rows.
    for changed in ((; data.x, y=[-0.1, 0.8, 1.4]), (; x=[-1.0, 0.0, 1.1], data.y),
            map(reverse, data))
        other = model(changed)
        @test StanBlocks.stan_code(other.model) == StanBlocks.stan_code(sb.model)
        @test name(other) != name(sb)
    end
    for changed in ((; tag="other"), (; n_chains=3), (; n_draws=101), (; seed=2),
            (; settings=((; theta=0.6), settings[2:3]...)))
        @test name(sb; changed...) != name(sb)
    end
end

@testset "one joint prediction per retained draw" begin
    data = (; x=[-1.0, 0.0, 1.0], y=[-0.1, 0.8, 1.3], z=[0.1, 0.4, 1.6])
    model = @brm data begin
        theta ~ Normal(0, 1)
        y .~ Normal.(x .+ theta, 1)
        z .~ Normal.(x .+ theta, 1)
    end
    sb = SBBRMI(model; mod=@__MODULE__)
    d = brm_descriptor(sb)
    problem = brm_execute(d, :fit)

    # Exact Gaussian posterior for the shared offset. Store two unequal
    # chains in the sampler's coordinates × draws layout.
    precision = 1 + length(data.y) + length(data.z)
    location = (sum(data.y .- data.x) + sum(data.z .- data.x)) / precision
    @test LogDensityProblems.logdensity(problem, [location + 1]) -
          LogDensityProblems.logdensity(problem, [location]) ≈ -precision / 2
    U = location .+ randn(Xoshiro(17), 1, 7) ./ sqrt(precision)
    fit = (; problem, chains=[U[:, 1:3], U[:, 4:7]])
    saved = deepcopy(fit.chains)
    channel(observed) = (; subjects=[1, 1, 2], times=data.x, observed)
    channels = [:z => channel(data.z), :y => channel(data.y)]

    # A supplied operation receives each selected column and its scalar seed
    # once, even when the table requests both responses in reverse order.
    calls = NamedTuple[]
    function counted_predict(_descriptor; draws, seed, kwargs...)
        push!(calls, (; draws, seed))
        brm_execute(d, :predict; draws, seed, kwargs...)
    end
    counted = brm_descriptor(sb; operations=Dict(:predict => counted_predict))
    rows = ppc_rows(counted, fit, channels; n_ppc=4, seed=73)
    selected = permutedims(U[:, 1:2:7])
    expected_calls = [(; draws=selected[i, :], seed=72+i) for i in axes(selected, 1)]
    @test all(c -> c.draws isa Vector && c.seed isa Integer, calls)
    @test calls == expected_calls
    @test fit.chains == saved

    # A replacement may retain the native operation's metadata.
    native = brm_operation(d, :predict)
    supplied = BRMOperation(native.name, native.title, native.inputs, native.outputs,
                            native.origin, counted_predict)
    custom = brm_descriptor(sb; operations=Dict(:predict => supplied))
    empty!(calls)
    joint = brm_predictive_draws(custom, selected; problem, seed=73)
    @test calls == expected_calls
    @test joint == brm_predictive_draws(d, selected; problem, seed=73)
    batch = brm_execute(d, :predict; problem, draws=permutedims(selected), seed=73:76)
    @test joint.y == permutedims(batch.y_gen)
    @test joint.z == permutedims(batch.z_gen)

    # Compare every output field with the former per-response calculation.
    expected = map(channels) do (response, ch)
        draws = getproperty(joint, response)
        map(eachindex(ch.observed)) do j
            q = quantile(draws[:, j], [0.025, 0.25, 0.5, 0.75, 0.975])
            (String(response), ch.subjects[j], ch.times[j], ch.observed[j], fmt.(q)...)
        end
    end
    @test rows == reduce(vcat, expected)
    @test ppc_rows(d, fit, channels[1:1]; n_ppc=4, seed=73) == first(expected)
end

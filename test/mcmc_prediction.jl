using Test, BayesianRegressionModels, StanBlocks, Random, Statistics
import TreeArrays, Tables, LogDensityProblems

include(joinpath(@__DIR__, "..", "research", "mcmc_harness.jl"))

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

    # The descriptor's native operation must run once for each selected
    # column, even when the table requests both responses in reverse order.
    seeds = Int[]
    function counted_predict(_descriptor; seed, kwargs...)
        push!(seeds, seed)
        brm_execute(d, :predict; seed, kwargs...)
    end
    counted = brm_descriptor(sb; operations=Dict(:predict => counted_predict))
    rows = ppc_rows(counted, fit, channels; n_ppc=4, seed=73)
    @test seeds == collect(73:76)
    @test fit.chains == saved

    # Compare every output field with the former per-response calculation.
    selected = permutedims(U[:, 1:2:7])
    expected = map(channels) do (response, ch)
        draws = getproperty(brm_predictive_draws(d, selected; problem, seed=73), response)
        map(eachindex(ch.observed)) do j
            q = quantile(draws[:, j], [0.025, 0.25, 0.5, 0.75, 0.975])
            (String(response), ch.subjects[j], ch.times[j], ch.observed[j], fmt.(q)...)
        end
    end
    @test rows == reduce(vcat, expected)
    @test ppc_rows(d, fit, channels[1:1]; n_ppc=4, seed=73) == first(expected)
end

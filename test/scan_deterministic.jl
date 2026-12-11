# Deterministic cell recurrences: ordinary Julia oracles, compiled Stan and
# native RK Reverse gradients. All fixtures are generic, synthetic stock flows.
# Run: julia --startup-file=no --project=test test/scan_deterministic.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

const STOCK_DATA = (;
    inflow=[[2.0, 0.3, 1.4, 0.2], [0.8, 2.0, 0.1, 0.7, 1.3, 0.2]],
    demand=[[0.0, 0.4, 4.0, 0.1], [0.0, 0.2, 0.5, 3.0, 0.4, 0.1]],
    days=[[1, 3, 4], [2, 4, 6]],
    counts=[[2, 0, 1], [3, 0, 2]],
    total=[[2.1, 2.5, 3.6], [3.0, 4.1, 6.4]],
    x=[-0.8, 0.1, 0.7, -0.3, 0.4, 0.9],
)

function stock_model(data)
    @brm data begin
        b ~ Normal(0, 1)
        hazard = logistic.(b .* x .- 2)
        @plate for i in eachindex(inflow)
            # Caps and switches act only on fixed data. The parameter-dependent
            # outflow is a smooth fraction of available stock, never clamped.
            requested = min.(max.(0.8 .* demand[i], 0.0), 1.0)
            @scan begin
                stock[1] = inflow[i][1]
                accumulated[1] = inflow[i][1]
                for t in 2:length(inflow[i])
                    available = stock[t - 1] + inflow[i][t]
                    asked = demand[i][t] > 1.0 ? requested[t] : 0.5 * requested[t]
                    outflow = available * hazard[t] * asked
                    stock[t] = available - outflow
                    accumulated[t] = accumulated[t - 1] + stock[t]
                end
            end
            counts[i] .~ NegativeBinomial2.(stock[days[i]] .+ 0.1, 3.0)
            total[i] .~ Normal.(accumulated[days[i]], 1.0)
        end
    end
end

function stock_oracle(b, data)
    hazard = LogExpFunctions.logistic.(b .* data.x .- 2)
    lp = logpdf(Normal(), b)
    for i in eachindex(data.inflow)
        # Scalar iteration deliberately uses no BRM/RK recurrence helpers.
        current = data.inflow[i][1]
        cumulative = current
        stocks, totals = [current], [cumulative]
        for t in 2:length(data.inflow[i])
            requested = clamp(0.8 * data.demand[i][t], 0.0, 1.0)
            fraction = data.demand[i][t] > 1.0 ? requested : 0.5 * requested
            current = (current + data.inflow[i][t]) * (1 - hazard[t] * fraction)
            cumulative += current
            push!(stocks, current)
            push!(totals, cumulative)
        end
        for (j, t) in pairs(data.days[i])
            mean = stocks[t] + 0.1
            lp += logpdf(NegativeBinomial(3.0, 3.0 / (3.0 + mean)), data.counts[i][j])
            lp += logpdf(Normal(totals[t], 1.0), data.total[i][j])
        end
    end
    lp
end

# Vector-valued entries and a scalar carried array consuming both the earlier
# vector seed and the current vector step. The cross-array seed read regresses
# ReactiveKernels/snags/deterministic-sc-82bb6b74.
const VECTOR_DATA = (; y=[[1.0, 1.6, 2.1, 2.5], [0.9, 1.2, 1.8, 2.0]],
    start=[0.6, 1.1], weights=[0.2, 0.5, 0.3], T=4)

function vector_model(data)
    @brm data begin
        b ~ Normal(0, 1)
        keep = logistic(b)
        @plate for i in eachindex(y)
            @scan begin
                present[1] = fill(start[i], 3)
                value[1] = sum(weights .* present[1])
                for t in 2:T
                    present[t] = vcat(1.0, present[t - 1][1:2] .* keep)
                    value[t] = sum(weights .* present[t])
                end
            end
            y[i] .~ Normal.(value, 1.0)
        end
    end
end

function vector_oracle(b, data)
    keep = LogExpFunctions.logistic(b)
    lp = logpdf(Normal(), b)
    for i in eachindex(data.y)
        state = fill(data.start[i], 3)
        for t in 1:data.T
            if t > 1
                state = [1.0, keep * state[1], keep * state[2]]
            end
            lp += logpdf(Normal(sum(data.weights .* state), 1.0), data.y[i][t])
        end
    end
    lp
end

# The guide's smooth inflow/bounded-outflow example, with a literal bound.
const SIMPLE_DATA = (; inflow=[[1.0, 0.2, 0.8, 0.3], [2.0, 0.1, 0.3, 1.0]],
    y=[[1.2, 0.6, 0.8, 0.7], [2.1, 1.3, 0.8, 1.4]])

simple_model(data) = @brm data begin
    b ~ Normal(0, 1)
    outflow_fraction = logistic(b)
    @plate for i in eachindex(inflow)
        @scan begin
            stock[1] = inflow[i][1]
            for t in 2:4
                available = stock[t - 1] + inflow[i][t]
                outflow = available * outflow_fraction
                stock[t] = available - outflow
            end
        end
        y[i] .~ Normal.(stock, 1.0)
    end
end

function simple_oracle(b, data)
    fraction = LogExpFunctions.logistic(b)
    lp = logpdf(Normal(), b)
    for i in eachindex(data.y)
        stock = data.inflow[i][1]
        lp += logpdf(Normal(stock, 1.0), data.y[i][1])
        for t in 2:4
            stock = (stock + data.inflow[i][t]) * (1 - fraction)
            lp += logpdf(Normal(stock, 1.0), data.y[i][t])
        end
    end
    lp
end

@stestset "deterministic cell scans: values, Reverse gradients and compiled Stan" begin
    for (build, data, reference) in ((simple_model, SIMPLE_DATA, simple_oracle),
            (stock_model, STOCK_DATA, stock_oracle),
            (vector_model, VECTOR_DATA, vector_oracle))
        @testset "$(nameof(build))" begin
            saved = deepcopy(data)
            brmi = build(data)
            @testset "RK" begin
                backend, problem = consumer_problem(brmi)
                @test coordinate_names(backend.model.layout) == [:b]
                inventory = recipe_inventory(kernel_graph(backend.model.spec))
                @test any(entry -> entry.kind === :scan && entry.depth >= 1, inventory)
                for u in ([0.0], [0.35], [-0.4])
                    check_consumer_point(problem, u, v -> reference(only(v), data))
                end
            end
            # Run this independently: a failure in one backend must not hide
            # the other backend's values, gradients or compilation errors.
            @testset "compiled Stan" begin
                stan = consumer_stan(brmi, "deterministic-$(nameof(build))")
                @test BridgeStan.param_unc_names(stan.model) == ["b"]
                for u in ([0.0], [0.35], [-0.4])
                    gradient = similar(u)
                    value, _ = BridgeStan.log_density_gradient!(stan.model, u, gradient;
                        propto=false, jacobian=true)
                    @test value ≈ reference(only(u), data) atol=2e-11 rtol=2e-11
                    step = 1e-5
                    finite_difference = (reference(only(u) + step, data) -
                        reference(only(u) - step, data)) / (2step)
                    @test only(gradient) ≈ finite_difference atol=2e-8 rtol=2e-8
                end
            end
            @test isequal(data, saved)
        end
    end
end

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

# Different cell lengths, including an empty cell, and all three censoring
# events. A count at an upper limit includes the mass AT that integer.
const COUNT_CELL_DATA = (;
    cell=[1, 2, 3], x=[[0.2, 0.7], Float64[], [-0.1, 0.4]],
    y_upper=[[0, 2], Int[], [4, 1]],
    y_lower=[[0, 2], Int[], [4, 1]],
    y_both=[[0, 2], Int[], [4, 1]],
    lo=[[0, 1], Int[], [1, 0]], hi=[[3, 2], Int[], [4, 4]], z=[0.2])

count_cell_law(::Val{:poisson}, mu, b) = Poisson(mu)
count_cell_law(::Val{:nb}, mu, b) = NegativeBinomial(exp(b), exp(b)/(exp(b)+mu))
count_cell_law(::Val{:nb2}, mu, b) = NegativeBinomial2(mu, exp(b))

function count_cell_builder(family)
    law = family === :poisson ? :(Poisson.(mu)) :
        family === :nb ? :(NegativeBinomial.(exp(b), exp(b) ./ (exp(b) .+ mu))) :
        :(NegativeBinomial2.(mu, exp(b)))
    Core.eval(@__MODULE__, :(@brm begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        z .~ Normal.(b, 1)
        @plate for i in eachindex(cell)
            mu = exp.(a .+ x[i])
            y_upper[i] .~ censored.($law, nothing, hi[i])
            y_lower[i] .~ censored.($law, lo[i], nothing)
            y_both[i] .~ censored.($law, lo[i], hi[i])
        end
    end))
end

@stestset "bounded scalar cell laws share the existing response composition" begin
    builder = @brm begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(cell)
            mu = exp.(a .+ x[i])
            yt[i] .~ truncated.(Poisson.(mu), lo[i], hi[i])
            yi[i] .~ interval_censored.(Poisson.(mu), hi[i])
            yc[i] .~ censored.(LogNormal.(a .+ x[i], 0.7), nothing, cap[i])
        end
    end
    data = (; cell=[1, 2], x=[[0.2, 0.7], [-0.1]], yt=[[0, 2], [4]],
        yi=[[0, 2], [4]], yc=[[1.0, 0.5], [2.0]],
        lo=[[0, 1], [1]], hi=[[3, 5], [6]], cap=[[1.0, 3.0], [2.0]])
    backend, problem = consumer_problem(builder(data))
    function oracle(u)
        result = logpdf(Normal(), only(u))
        for i in eachindex(data.cell), j in eachindex(data.x[i])
            eta = only(u) + data.x[i][j]
            law = Poisson(exp(eta))
            lo, hi = data.lo[i][j], data.hi[i][j]
            result += logpdf(law, data.yt[i][j]) - log(cdf(law, hi)-cdf(law, lo-1))
            result += log(cdf(law, hi)-cdf(law, data.yi[i][j]))
            continuous = LogNormal(eta, 0.7)
            y, cap = data.yc[i][j], data.cap[i][j]
            result += y == cap ? logccdf(continuous, cap) : logpdf(continuous, y)
        end
        result
    end
    for u in ([0.0], [0.4], [-0.3])
        check_consumer_point(problem, u, oracle)
    end
end

function count_cell_rows(family, data, a, b, side)
    response = getproperty(data, Symbol(:y_, side))
    map(eachindex(data.cell)) do i
        map(eachindex(response[i])) do j
            y, lo, hi = response[i][j], data.lo[i][j], data.hi[i][j]
            law = count_cell_law(Val(family), exp(a + data.x[i][j]), b)
            # Use Distributions' NB reference for NB2, independently of BRM.
            family === :nb2 && (law = NegativeBinomial(exp(b), exp(b)/(exp(b)+exp(a+data.x[i][j]))))
            side !== :upper && y == lo ? logcdf(law, lo) :
                side !== :lower && y == hi ? logccdf(law, hi - 1) : logpdf(law, y)
        end
    end
end

@stestset "censored count cells retain integer tail mass, row bounds and gradients" begin
    data = COUNT_CELL_DATA
    saved = deepcopy(data)
    for family in (:poisson, :nb, :nb2)
        @testset "$family" begin
            builder = count_cell_builder(family)
            brmi = builder(data)
            backend, problem = consumer_problem(brmi)
            names = coordinate_names(backend.model.layout)
            ia, ib = coordinate(names, :a), coordinate(names, :b)
            oracle(u) = logpdf(Normal(), u[ia]) + logpdf(Normal(), u[ib]) +
                logpdf(Normal(u[ib], 1), only(data.z)) +
                sum(sum(sum, count_cell_rows(family, data, u[ia], u[ib], side))
                    for side in (:upper, :lower, :both))
            extension = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
            pointwise = prepare_query(backend.model, extension._rk_translated_plan(backend.plan), :pointwise)
            for u in (zeros(2), [0.3, -0.2], [-0.4, 0.6])
                check_consumer_point(problem, u, oracle)
                actual = Base.invokelatest(pointwise, u)
                for side in (:upper, :lower, :both)
                    expected = count_cell_rows(family, data, u[ia], u[ib], side)
                    rows = getproperty(actual, Symbol(:y_, side))
                    @test length.(rows) == [2, 0, 2]
                    @test all(isapprox.(rows, expected; atol=2e-11, rtol=2e-11))
                end
            end
            sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
            stan = StanBlocks.stan_instantiate(sb;
                path=joinpath(mktempdir(), "censored_$(family).stan"))
            transport = brm_coordinate_transport(backend, sb, BridgeStan.param_unc_names(stan.model))
            u = [0.3, -0.2]
            stan_u = brm_rk_point_to_stan(transport, u)
            stan_gradient = similar(stan_u)
            stan_value, _ = BridgeStan.log_density_gradient!(stan.model, stan_u, stan_gradient;
                propto=false, jacobian=true)
            value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
            @test value ≈ stan_value + transport.logdensity_offset atol=2e-10 rtol=2e-10
            @test gradient ≈ brm_stan_gradient_to_rk(transport, u, stan_gradient) atol=2e-8 rtol=2e-8
        end
    end
    @test isequal(data, saved)
end

const SCAN_COUNT_CELL = @brm begin
    a ~ Normal(0, 1)
    @plate for i in eachindex(seed)
        @scan begin
            stock[1] = seed[i]
            for t in 2:4
                stock[t] = 0.6 * stock[t-1] + exp(a)
            end
        end
        y[i] .~ weighted.(censored.(NegativeBinomial2.(stock[days[i]], 3.0),
            nothing, ceiling[i]), weight[i])
    end
end

@stestset "weighted censored counts read a recurrence and selected days in their cell" begin
    data = (; seed=[1.0, 2.0], days=[[1, 3, 4], [2, 4]],
        y=[[1, 2, 4], [1, 3]], ceiling=[[1, 4, 4], [2, 3]],
        weight=[[0.5, 0.0, 2.0], [1.0, 1.5]])
    backend, problem = consumer_problem(SCAN_COUNT_CELL(data))
    function oracle(u)
        result = logpdf(Normal(), only(u))
        for i in eachindex(data.seed)
            stock = [data.seed[i]]
            for t in 2:4
                push!(stock, 0.6 * stock[end] + exp(only(u)))
            end
            for j in eachindex(data.y[i])
                y, cap = data.y[i][j], data.ceiling[i][j]
                mu = stock[data.days[i][j]]
                law = NegativeBinomial(3.0, 3.0/(3.0+mu))
                result += data.weight[i][j] * (y == cap ? logccdf(law, cap-1) : logpdf(law, y))
            end
        end
        result
    end
    for u in ([0.0], [0.4], [-0.3])
        check_consumer_point(problem, u, oracle)
    end
end

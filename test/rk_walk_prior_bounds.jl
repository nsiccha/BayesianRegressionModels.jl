include(joinpath(@__DIR__, "rk_consumer_support.jl"))
import SelectedInversion

const walk_plain = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + rw(week)
    sd(mu, rw(week)) ~ Normal(0, 0.5)
    y .~ Normal.(mu, sigma)
end
const walk_restricted = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + rw(week)
    sd(mu, rw(week)) ~ restricted(Normal(0, 0.5); lower=0.0)
    y .~ Normal.(mu, sigma)
end
const walk_positional = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + rw(week)
    sd(mu, rw(week)) ~ restricted(Normal(0, 0.5), 0.0, Inf)
    y .~ Normal.(mu, sigma)
end
const walk_bounded = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + rw(week)
    sd(mu, rw(week)) ~ Normal(0.2, 0.5; lower=lo, upper=hi)
    y .~ Normal.(mu, sigma)
end
const walk_truncated = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + rw(week)
    sd(mu, rw(week)) ~ truncated(Normal(0.2, 0.5); lower=lo, upper=hi)
    y .~ Normal.(mu, sigma)
end
const walk_lognormal = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + rw(week)
    sd(mu, rw(week)) ~ restricted(LogNormal(0, 0.5); lower=lo, upper=hi)
    y .~ Normal.(mu, sigma)
end

function walk_oracle(names, data, law, lo, hi)
    intercept = coordinate(names, :mu_Intercept)
    residual = coordinate(names, :sigma)
    scale = coordinate(names, Symbol("rw_mu_week.sigma"))
    weeks = sort(unique(data.week))
    innovations = [coordinate(names, Symbol("rw_mu_week.z.$j")) for j in 1:length(weeks)-1]
    rows = [findfirst(==(week), weeks) for week in data.week]
    function density(u)
        walk_sd = isinf(hi) ? lo + exp(u[scale]) : uniform_value(u[scale], lo, hi)
        jacobian = isinf(hi) ? u[scale] : uniform_logjac(u[scale], lo, hi)
        path = vcat(0.0, cumsum(walk_sd .* u[innovations]))
        mu = u[intercept] .+ path[rows]
        logpdf(Normal(), u[intercept]) + sum(logpdf.(Normal(), u[innovations])) +
            logpdf(law, walk_sd) + jacobian +
            logpdf(Exponential(1), exp(u[residual])) + u[residual] +
            sum(logpdf.(Normal.(mu, exp(u[residual])), data.y))
    end
end

@stestset "walk scale bounds preserve density gradient and printed source" begin
    for week in ([div(t-1, 7)+1 for t in 1:25], ones(Int, 10))
        data = (; week, y=collect(0.2 .* (1:length(week)) ./ length(week)))
        for builder in (walk_plain, walk_restricted, walk_positional)
            backend, problem = consumer_problem(builder(data))
            names = coordinate_names(backend.model.layout)
            oracle = walk_oracle(names, data, Normal(0, 0.5), 0.0, Inf)
            @test length(names) == length(unique(week)) + 2
            for u in (zeros(length(names)), collect(range(-0.2, 0.3; length=length(names))))
                check_consumer_point(problem, u, oracle)
            end
        end
    end
    for (lo, hi) in ((0.1, 0.9), (0.25, 1.2))
        data = (; week=[3, 1, 2, 3, 4], y=[0.1, -0.2, 0.3, 0.2, 0.4], lo, hi)
        for (builder, law) in ((walk_bounded, Normal(0.2, 0.5)),
                (walk_truncated, truncated(Normal(0.2, 0.5); lower=lo, upper=hi)),
                (walk_lognormal, LogNormal(0, 0.5)))
            backend, problem = consumer_problem(builder(data))
            names = coordinate_names(backend.model.layout)
            oracle = walk_oracle(names, data, law, lo, hi)
            for u in (zeros(length(names)), fill(0.2, length(names)))
                check_consumer_point(problem, u, oracle)
            end
        end
    end
    # Declaration bounds intersect the scale's intrinsic positive support.
    data = (; week=[1, 2, 3], y=[0.1, 0.2, 0.3], lo=-0.5, hi=0.9)
    backend, problem = consumer_problem(walk_bounded(data))
    names = coordinate_names(backend.model.layout)
    check_consumer_point(problem, zeros(length(names)),
        walk_oracle(names, data, Normal(0.2, 0.5), 0.0, data.hi))
    # Numeric bounds remain data inputs, so changing them preserves the program.
    source(data) = BRM._rk_emit_ast(BRM._brm_rk_plan(walk_bounded(data)))
    a = source(data)
    b = source(merge(data, (; lo=0.2, hi=1.1)))
    @test sprint(show, a.defs) == sprint(show, b.defs)
    @test sprint(show, a.main) == sprint(show, b.main)
end

const cdar_plain = @brm begin
    mu ~ 1 + cdar(week; by=g)
    sd(mu, cdar(week)) ~ Normal(0, 0.5)
    y .~ Normal.(mu, 1)
end
const cdar_restricted = @brm begin
    mu ~ 1 + cdar(week; by=g)
    sd(mu, cdar(week)) ~ restricted(Normal(0, 0.5); lower=0.0)
    y .~ Normal.(mu, 1)
end
const cdar_truncated = @brm begin
    mu ~ 1 + cdar(week; by=g)
    sd(mu, cdar(week)) ~ truncated(Normal(0, 0.5); lower=0.0)
    y .~ Normal.(mu, 1)
end
const car_plain = @brm begin
    mu ~ 1 + car(g; edges=(edge_from, edge_to), type=:icar)
    sd(mu, car(g)) ~ Normal(0, 0.5)
    y .~ Normal.(mu, 1)
end
const car_restricted = @brm begin
    mu ~ 1 + car(g; edges=(edge_from, edge_to), type=:icar)
    sd(mu, car(g)) ~ restricted(Normal(0, 0.5); lower=0.0)
    y .~ Normal.(mu, 1)
end
const car_truncated = @brm begin
    mu ~ 1 + car(g; edges=(edge_from, edge_to), type=:icar)
    sd(mu, car(g)) ~ truncated(Normal(0, 0.5); lower=0.0)
    y .~ Normal.(mu, 1)
end

@stestset "CAR and grouped AR scales share restriction and truncation semantics" begin
    data = (; week=[1, 2, 1, 2, 1, 2], g=[1, 1, 2, 2, 3, 3],
        edge_from=[1, 2], edge_to=[2, 3], y=[0.1, 0.2, -0.1, 0.3, 0.1, 0.4])
    for builders in ((cdar_plain, cdar_restricted, cdar_truncated),
            (car_plain, car_restricted, car_truncated))
        backends = map(builder -> check_rk_source_roundtrip(RKBRMI(builder(data))), builders)
        names = map(backend -> coordinate_names(backend.model.layout), backends)
        @test allequal(names)
        queries = map(backend -> prepare_query(backend.model, rk_bound_plan(backend), :sampler), backends)
        for u in (zeros(length(first(names))), fill(0.2, length(first(names))))
            plain, restricted_value, normalized = map(query -> query(u), queries)
            @test plain ≈ restricted_value atol=2e-12 rtol=2e-12
            @test normalized ≈ plain + log(2) atol=2e-12 rtol=2e-12
        end
    end
end

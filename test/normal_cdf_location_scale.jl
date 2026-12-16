# test/normal_cdf_location_scale.jl — StatsFuns' location-scale normal CDF and
# quantile, `normcdf(mu, sigma, x)` and `norminvcdf(mu, sigma, p)`, mean what
# StatsFuns computes on both backends, undotted and dotted, in model-scope values
# and in `@plate` cells (todo `0bsquen`). SBBRMI wrote the three operands into
# Stan's one-argument `Phi`, which stanc refuses.
#
# StatsFuns computes `normcdf(mu, sigma, x)` as `normcdf((x - mu) / sigma)` and
# `norminvcdf(mu, sigma, p)` as `mu + sigma * norminvcdf(p)`, for any sign of
# `sigma`; a scale of zero is the point mass at `mu`, so `normcdf(mu, 0, mu)` is
# 1. Data locations and scales check those values.
#
# Oracle: the same expressions in plain Julia with StatsFuns, for the density
# and, by central differences, its gradient.
#
# Run: julia --startup-file=no --project=test test/normal_cdf_location_scale.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using StatsFuns: normcdf, norminvcdf

const CDF_DATA = (; x=[0.3, 1.7, -0.4], p=[0.2, 0.55, 0.9],
    c=[[0.2, 0.9], [1.5], [-1.0, 0.0, 0.5]], y=[0.4, 1.1, -0.3])
# The location `v[1]` is not zero and the scale `exp(v[2])` is not one.
const CDF_POINT = [0.4, -0.3]

cdf_normal(mean, y) = sum(logpdf.(Normal.(mean, 0.5), y))
cdf_oracle(f) = u -> sum(logpdf.(Normal(), u)) + f(u[1], exp(u[2]))

function check_cdf_rk(build, oracle; data=CDF_DATA, u=CDF_POINT)
    _, problem = consumer_problem(build(data))
    @test LogDensityProblems.dimension(problem) == length(u)
    check_consumer_point(problem, copy(u), cdf_oracle(oracle))
end
function check_cdf_stan(build, oracle, name; data=CDF_DATA, u=CDF_POINT)
    stan = consumer_stan(build(data), "normal_cdf_" * name)
    @test BridgeStan.param_unc_num(stan.model) == length(u)
    value, gradient = BridgeStan.log_density_gradient(stan.model, u; propto=false)
    full = cdf_oracle(oracle)
    @test value ≈ full(u) atol=1e-10
    step = 1e-5
    @test gradient ≈ [(full(u .+ step .* (eachindex(u) .== j)) -
        full(u .- step .* (eachindex(u) .== j))) / 2step for j in eachindex(u)] atol=1e-7
end

# Model-scope values: dotted over a data column, undotted at one number.
scope_cdf(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    s = exp(v[2])
    m = normcdf.(v[1], s, x) .+ normcdf(v[1], s, 1.2)
    y .~ Normal.(m, 0.5)
end
scope_quantile(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    s = exp(v[2])
    m = norminvcdf.(v[1], s, p) .+ norminvcdf(v[1], s, 0.3)
    y .~ Normal.(m, 0.5)
end
# A cell: undotted at the cell's number, dotted over the cell's vector.
cell_cdf(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    @plate for i in eachindex(y)
        below = normcdf(v[1], exp(v[2]), x[i])
        shares = normcdf.(v[1], exp(v[2]), c[i])
        q = norminvcdf(v[1], exp(v[2]), p[i])
        m[i] = below + sum(shares) + 0.1 * q
        y[i] ~ Normal(m[i], 0.5)
    end
end

@stestset "location-scale normcdf and norminvcdf follow StatsFuns" begin
    d = CDF_DATA
    for (name, build, oracle) in (
            ("scope_cdf", scope_cdf,
                (mu, s) -> cdf_normal(normcdf.(mu, s, d.x) .+ normcdf(mu, s, 1.2), d.y)),
            ("scope_quantile", scope_quantile,
                (mu, s) -> cdf_normal(norminvcdf.(mu, s, d.p) .+ norminvcdf(mu, s, 0.3), d.y)),
            ("cell_cdf", cell_cdf,
                (mu, s) -> cdf_normal([normcdf(mu, s, d.x[i]) + sum(normcdf.(mu, s, d.c[i])) +
                    0.1 * norminvcdf(mu, s, d.p[i]) for i in eachindex(d.y)], d.y)))
        check_cdf_rk(build, oracle)
        check_cdf_stan(build, oracle, name)
    end
    # The three-argument forms are the Stan functions that compute them as
    # StatsFuns does.
    code = StanBlocks.stan_code(SBBRMI(cell_cdf(d); mod=@__MODULE__, total_groups=()))
    @test occursin("brm_normcdf", code) && occursin("brm_norminvcdf", code)
end

# Data locations and scales: a scale of zero at, above and below the location,
# and a negative scale.
const DOMAIN_DATA = (; loc=[0.3, 0.3, 0.3, -0.2], scale=[0.0, 0.0, 0.0, -0.7],
    x=[0.3, 1.0, -1.0, 0.6], p=[0.5, 0.5, 0.5, 0.8], y=[0.4, 1.1, -0.3, 0.2])
domain(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    @plate for i in eachindex(y)
        m[i] = v[1] * normcdf(loc[i], scale[i], x[i]) + v[2] * norminvcdf(loc[i], scale[i], p[i])
        y[i] ~ Normal(m[i], 0.5)
    end
end

@stestset "a scale of zero is the point mass, and a negative scale the same formula" begin
    d = DOMAIN_DATA
    # Positive control: the values the oracle reads.
    @test normcdf.(d.loc, d.scale, d.x)[1:3] == [1.0, 1.0, 0.0]
    @test normcdf(d.loc[4], d.scale[4], d.x[4]) ≈ normcdf((d.x[4] - d.loc[4]) / d.scale[4])
    @test norminvcdf.(d.loc, d.scale, d.p)[1:3] == d.loc[1:3]
    # `cdf_oracle` passes `exp(v[2])`; this model reads `v[2]` itself.
    oracle = (a, s) -> cdf_normal(a .* normcdf.(d.loc, d.scale, d.x) .+
        log(s) .* norminvcdf.(d.loc, d.scale, d.p), d.y)
    check_cdf_rk(domain, oracle; data=d)
    check_cdf_stan(domain, oracle, "domain"; data=d)
end

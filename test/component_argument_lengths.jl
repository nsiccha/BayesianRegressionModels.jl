# test/component_argument_lengths.jl — a component call's argument written as an
# expression over data (`z ~ effects(n_levels - 1)`) sizes the component's
# declarations, on both backends, at model scope and in a `@plate` cell.
#
# Density and gradient are checked against an independent density written with
# Distributions, on RKBRMI and on the compiled Stan program at the point
# `brm_coordinate_transport` pairs with RK's. A model value stays refused as a
# length.
#
# Run: julia --startup-file=no --project=test test/component_argument_lengths.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module ComponentArgumentLengths
using BayesianRegressionModels
using BayesianRegressionModels: Normal, Exponential, Dirichlet

# The argument is a length and a value.
@brm function effects(m)
    loc[1:m] .~ Normal.(0.0, 1.0)
    return loc ./ m
end

# An expression over an argument that is itself one.
@brm function nested(m)
    inner ~ effects(m - 1)
    return inner
end

@brm function table(m)
    W[1:2, 1:m] .~ Normal.(0.0, 0.8)
    return W' * [1.0, -1.0]
end

@brm function shares(m)
    p ~ Dirichlet(m, 1.0)
    return p
end

model_scope(data) = @brm data begin
    sigma ~ Exponential(1.0)
    z ~ effects(n_levels - 1)
    u ~ nested(n_levels + 0)
    w ~ table(maximum(h))
    y .~ Normal.(z[g] .+ u[g] .+ w[h], sigma)
end

cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ effects(n_levels - 1)
        y[i] .~ Normal.(z[g[i]], sigma)
    end
end

simplex(data) = @brm data begin
    sigma ~ Exponential(1.0)
    z ~ shares(n_levels - 1)
    y .~ Normal.(z[g], sigma)
end
literal_simplex(data) = @brm data begin
    sigma ~ Exponential(1.0)
    z ~ shares(3)
    y .~ Normal.(z[g], sigma)
end

model_value(data) = @brm data begin
    sigma ~ Exponential(1.0)
    z ~ effects(sigma + 2)
    y .~ Normal.(z[g], sigma)
end
model_value_cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ effects(sigma + 2)
        y[i] .~ Normal.(z[g[i]], sigma)
    end
end
fractional(data) = @brm data begin
    sigma ~ Exponential(1.0)
    z ~ effects(n_levels / 3)
    y .~ Normal.(z[g], sigma)
end
end

const ROWS = (; y=[0.3, -0.1, 0.4, 0.2], g=[1, 2, 3, 1], h=[1, 2, 2, 1], n_levels=4)
const CELL_ROWS = (; y=[[0.3, -0.1, 0.4], [0.2]], g=[[1, 2, 3], [2]], n_levels=4)

normals(x, s=1.0) = sum(logpdf.(Normal.(0.0, s), x))

# `density(at)` is the log density of the constrained model, `sigma` aside,
# where `at(name)` reads one RK coordinate.
function check_lengths(brmi, label, n, density)
    rk, problem = consumer_problem(brmi)
    names = coordinate_names(rk.model.layout)
    @test length(names) == n
    oracle = function (u)
        at(name) = u[coordinate(names, Symbol(name))]
        sigma = exp(at("sigma"))
        logpdf(Exponential(1.0), sigma) + log(sigma) + density(at, sigma)
    end
    stan = consumer_stan(brmi, "component-argument-" * label; mod=ComponentArgumentLengths)
    transport = brm_coordinate_transport(rk,
        SBBRMI(brmi; mod=ComponentArgumentLengths, total_groups=()),
        BridgeStan.param_unc_names(stan.model))
    for u in (zeros(n), collect(range(-0.4, 0.6; length=n)))
        value, gradient = check_consumer_point(problem, u, oracle)
        stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model,
            brm_rk_point_to_stan(transport, u); propto=false)
        @test value ≈ brm_stan_logdensity_to_rk(transport, u, stan_value)
        @test gradient ≈ brm_stan_gradient_to_rk(transport, u, stan_gradient)
        @test brm_check_coordinate_transport(transport, rk, stan.model, u).max_error < 1e-10
    end
end

@stestset "an expression argument sizes a component's declarations at model scope" begin
    check_lengths(ComponentArgumentLengths.model_scope(ROWS), "model", 1 + 3 + 3 + 4,
        (at, sigma) -> begin
            z = [at("z.loc.$k") for k in 1:3]
            u = [at("u.inner.loc.$k") for k in 1:3]
            W = [at("w.W.$j.$k") for j in 1:2, k in 1:2]
            mean = z[ROWS.g] ./ 3 .+ u[ROWS.g] ./ 3 .+ (W' * [1.0, -1.0])[ROWS.h]
            normals(z) + normals(u) + normals(W, 0.8) +
                sum(logpdf.(Normal.(mean, sigma), ROWS.y))
        end)
end

@stestset "an expression argument sizes a component's declarations in a cell" begin
    check_lengths(ComponentArgumentLengths.cell(CELL_ROWS), "cell", 1 + 2 * 3,
        (at, sigma) -> sum(eachindex(CELL_ROWS.y)) do i
            z = [at("z.loc.$i.$k") for k in 1:3]
            normals(z) + sum(logpdf.(Normal.(z[CELL_ROWS.g[i]] ./ 3, sigma), CELL_ROWS.y[i]))
        end)
end

@stestset "a Dirichlet's size from an expression is the literal's program" begin
    written = ComponentArgumentLengths.simplex(ROWS)
    literal = ComponentArgumentLengths.literal_simplex(ROWS)
    @test coordinate_names(RKBRMI(written).model.layout) ==
        coordinate_names(RKBRMI(literal).model.layout)
    sb(brmi) = SBBRMI(brmi; mod=ComponentArgumentLengths, total_groups=())
    @test stan_code(sb(written)) == stan_code(sb(literal))
    @test stan_data(sb(written))[:z_component_p_alpha_n] == 3
end

# A length is a number of declarations, so it cannot depend on a draw.
@stestset "a model value and a fraction stay refused as a length" begin
    refused = r"needs a nonnegative integer length `n` computed from literals and data"
    for brmi in (ComponentArgumentLengths.model_value(ROWS),
            ComponentArgumentLengths.model_value_cell(CELL_ROWS),
            ComponentArgumentLengths.fractional(ROWS))
        @test_throws refused SBBRMI(brmi; mod=ComponentArgumentLengths)
        @test_throws refused RKBRMI(brmi)
    end
end

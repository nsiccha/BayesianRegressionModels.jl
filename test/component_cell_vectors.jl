# test/component_cell_vectors.jl — a BRM component that declares a vector or a
# matrix, called in a `@plate` cell, on both backends.
#
# The declared size is a literal argument, a scalar field of the data or a
# `constant(...)`, or an expression over the argument, as at model scope. Every
# cell draws its own declarations. Each model is checked against an independent density written
# with Distributions, on RKBRMI and on the compiled Stan program at the point
# `brm_coordinate_transport` pairs with RK's.
#
# Run: julia --startup-file=no --project=test test/component_cell_vectors.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module ComponentCellVectors
using BayesianRegressionModels
using BayesianRegressionModels: Normal, Exponential

@brm function effects(m)
    loc[1:m] .~ Normal.(0.0, 1.0)
    log_scale[1:m] .~ Normal.(0.0, 0.5)
    return loc .* exp.(log_scale)
end

# The declared length is an expression over the argument.
@brm function contrasts(levels)
    loc[1:(levels - 1)] .~ Normal.(0.0, 1.0)
    log_scale[1:(levels - 1)] .~ Normal.(0.0, 0.5)
    return loc .* exp.(log_scale)
end

# A data-only vector argument, computed from the scalar the call passes.
@brm function scaled(m, s)
    loc[1:m] .~ Normal.(0.0, s .* [1.0, 2.0, 3.0])
    return loc
end

@brm function nested(m)
    inner ~ effects(m)
    shift ~ Normal(0.0, 0.7)
    return inner .+ shift
end

@brm function named(m)
    loc[1:m] .~ Normal.(0.0, 1.0)
    log_tau ~ Normal(0.0, 0.3)
    return (; loc, tau=exp(log_tau))
end

@brm function table(m)
    W[1:m, 1:2] .~ Normal.(0.0, 0.8)
    return W * [1.0, -1.0]
end

data_width(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ effects(n_groups)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end

literal_width(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ effects(3)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end

expression_width(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ contrasts(n_levels)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end

constant_width(data) = @brm data begin
    width = constant(maximum(levels))
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ effects(width)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end

nested_cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ nested(n_groups)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end

named_cell(data) = @brm data begin
    @plate for i in eachindex(y)
        z ~ named(n_groups)
        y[i] .~ Normal.(z.loc[g[i]] .+ t[i], z.tau)
    end
end

matrix_cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ table(n_groups)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end

# Two calls of one component in a cell, of different widths.
two_calls(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ effects(n_groups)
        w ~ effects(2)
        y[i] .~ Normal.(z[g[i]] .+ w[1] .- w[2] .+ t[i], sigma)
    end
end

scaled_cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ scaled(3, prior_scale)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end
end

# Two cells with unequal row counts, three groups each.
const CELLS = (; t=[[0.1, 0.5, 0.9, 1.3, 0.2, 0.8], [0.4, 1.1]],
    g=[[1, 2, 3, 1, 2, 3], [2, 1]], y=[[0.3, -0.1, 0.4, 0.2, 0.0, 0.5], [0.1, -0.2]],
    n_groups=3)

normals(x, s=1.0) = sum(logpdf.(Normal.(0.0, s), x))

# The latents and their prior density in one cell; `read(field, k...)` is the
# cell's coordinate of that declaration.
function effects_cell(read, call, m)
    loc = [read("$call.loc", k) for k in 1:m]
    log_scale = [read("$call.log_scale", k) for k in 1:m]
    loc .* exp.(log_scale), normals(loc) + normals(log_scale, 0.5)
end

# The whole unconstrained density: `cell(read)` gives one cell's group effects,
# its prior density and its observation scale (`nothing`: the shared `sigma`).
function reference(names, data, cell; shared=true)
    function (u)
        at(name) = u[coordinate(names, Symbol(name))]
        lp, sigma = 0.0, NaN
        if shared
            sigma = exp(at("sigma"))
            lp += logpdf(Exponential(1.0), sigma) + log(sigma)
        end
        for i in eachindex(data.y)
            read(field, k...) = at(join((field, i, k...), "."))
            z, prior, scale = cell(read)
            lp += prior + sum(logpdf.(Normal.(z[data.g[i]] .+ data.t[i],
                something(scale, sigma)), data.y[i]))
        end
        lp
    end
end

function check_cell_model(brmi, label, n, cell; data=CELLS, shared=true)
    rk, problem = consumer_problem(brmi)
    names = coordinate_names(rk.model.layout)
    @test length(names) == n
    oracle = reference(names, data, cell; shared)
    stan = consumer_stan(brmi, "component-cell-" * label; mod=ComponentCellVectors)
    @test BridgeStan.param_unc_num(stan.model) == n
    transport = brm_coordinate_transport(rk,
        SBBRMI(brmi; mod=ComponentCellVectors, total_groups=()),
        BridgeStan.param_unc_names(stan.model))
    for u in (zeros(n), collect(range(-0.4, 0.6; length=n)))
        value, gradient = check_consumer_point(problem, u, oracle)
        stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model,
            brm_rk_point_to_stan(transport, u); propto=false)
        @test value ≈ brm_stan_logdensity_to_rk(transport, u, stan_value)
        @test gradient ≈ brm_stan_gradient_to_rk(transport, u, stan_gradient)
        @test brm_check_coordinate_transport(transport, rk, stan.model, u).max_error < 1e-10
    end
    rk, stan
end

const three_effects = read -> (effects_cell(read, "z", 3)..., nothing)

@stestset "a declared vector's length from data, a literal or an expression" begin
    n = 1 + 2 * 2 * 3
    check_cell_model(ComponentCellVectors.data_width(CELLS), "data", n, three_effects)
    check_cell_model(ComponentCellVectors.literal_width(CELLS), "literal", n, three_effects)
    check_cell_model(ComponentCellVectors.expression_width(merge(CELLS, (; n_levels=4))),
        "expression", n, three_effects)
    leveled = merge(CELLS, (; levels=[1, 3, 2]))
    check_cell_model(ComponentCellVectors.constant_width(leveled), "constant", n, three_effects)
end

@stestset "nested calls, named returns, matrices and two calls in one cell" begin
    check_cell_model(ComponentCellVectors.nested_cell(CELLS), "nested", 1 + 2 * 7, read -> begin
        z, prior = effects_cell(read, "z.inner", 3)
        shift = read("z.shift")
        z .+ shift, prior + normals(shift, 0.7), nothing
    end)
    check_cell_model(ComponentCellVectors.named_cell(CELLS), "named", 2 * 4, read -> begin
        loc = [read("z.loc", k) for k in 1:3]
        log_tau = read("z.log_tau")
        loc, normals(loc) + normals(log_tau, 0.3), exp(log_tau)
    end; shared=false)
    check_cell_model(ComponentCellVectors.two_calls(CELLS), "two", 1 + 2 * (6 + 4), read -> begin
        z, prior = effects_cell(read, "z", 3)
        w, other = effects_cell(read, "w", 2)
        z .+ w[1] .- w[2], prior + other, nothing
    end)
end

@stestset "a declared matrix in a component's cell" begin
    check_cell_model(ComponentCellVectors.matrix_cell(CELLS), "matrix", 1 + 2 * 6, read -> begin
        W = [read("z.W", j, k) for j in 1:3, k in 1:2]
        W * [1.0, -1.0], normals(W, 0.8), nothing
    end)
end

# The enclosing model holds the component's data. A frozen replay keeps it, and
# a refit replay computes it from the scalar data the new frame gives.
@stestset "replay of the data a component's cell owns" begin
    data = merge(CELLS, (; prior_scale=0.5))
    at_scale(s) = read -> begin
        loc = [read("z.loc", k) for k in 1:3]
        loc, sum(logpdf.(Normal.(0.0, s .* [1.0, 2.0, 3.0]), loc)), nothing
    end
    check_cell_model(ComponentCellVectors.scaled_cell(data), "scaled", 1 + 2 * 3, at_scale(0.5);
        data)

    wider = merge(data, (; prior_scale=2.0))
    build(d) = SBBRMI(ComponentCellVectors.scaled_cell(d); mod=ComponentCellVectors,
        total_groups=())
    fit = build(data)
    path(name) = joinpath(mkpath(joinpath(tempdir(), "brm-rk-consumer")), name * ".stan")
    density(sb, name, u) = BridgeStan.log_density(
        StanBlocks.stan_instantiate(sb; path=path(name)).model, u; propto=false)
    u = collect(range(-0.4, 0.6; length=7))
    frozen = density(build(data), "component-cell-replay-fit", u)
    refitted = density(build(wider), "component-cell-replay-wide", u)
    @test !isapprox(frozen, refitted)
    @test density(reprocess(fit, wider), "component-cell-replay-frozen", u) ≈ frozen
    @test density(reprocess(fit, wider; freeze_constants=false),
        "component-cell-replay-refit", u) ≈ refitted
    # A refit replay's own replay starts from its values.
    again = reprocess(reprocess(fit, wider; freeze_constants=false), data)
    @test density(again, "component-cell-replay-again", u) ≈ refitted

    # More groups: a refit replay declares the wider vectors.
    sized(d) = SBBRMI(ComponentCellVectors.data_width(d); mod=ComponentCellVectors,
        total_groups=())
    more = merge(CELLS, (; g=[[1, 2, 4, 1, 2, 3], [2, 4]], n_groups=4))
    replay = StanBlocks.stan_instantiate(reprocess(sized(CELLS), more; freeze_constants=false);
        path=path("component-cell-replay-more")).model
    fresh = StanBlocks.stan_instantiate(sized(more);
        path=path("component-cell-replay-more-fresh")).model
    @test BridgeStan.param_unc_num(replay) == BridgeStan.param_unc_num(fresh) == 1 + 2 * 8
    v = collect(range(-0.4, 0.6; length=17))
    @test BridgeStan.log_density(replay, v; propto=false) ≈
        BridgeStan.log_density(fresh, v; propto=false)
end

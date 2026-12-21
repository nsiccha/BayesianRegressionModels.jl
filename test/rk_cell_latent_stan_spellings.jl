# test/rk_cell_latent_stan_spellings.jl — a cell latent written in StanBlocks'
# language, on RKBRMI.
#
# A cell body is Julia on RKBRMI (brm-use kernel "Cell bodies are Julia"; user
# principle `julian-model-syntax`). Two StanBlocks spellings of a cell latent
# each have a Julia declaration with the same latent and the same priors:
# `z ~ std_normal(; n = K)` is the declared cell vector
# `z[1:K] .~ Normal.(0.0, 1.0)`, and a call of an `@slic` submodel is a call of
# a BRM component (`@brm function`) with the submodel's body in Julia. RKBRMI
# refuses the StanBlocks spellings and names that declaration; it binds the
# Julia ones with one coordinate per entry per cell and the stated priors
# (snag `bind-a-synthetic-886a4aea`).
#
# Run: julia --startup-file=no --project=test test/rk_cell_latent_stan_spellings.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

const toy_effects = @slic begin
    loc ~ std_normal(; n=m)
    log_scale ~ normal(0.0, 0.5; n=m)
    return loc .* exp.(log_scale)
end

# The same submodel as a BRM component: its body in Julia.
@brm function toy_component(m)
    loc[1:m] .~ Normal.(0.0, 1.0)
    log_scale[1:m] .~ Normal.(0.0, 0.5)
    return loc .* exp.(log_scale)
end

# Two cells with unequal row counts, three groups each.
const DATA = (; t=[[0.1, 0.5, 0.9, 1.3, 0.2, 0.8], [0.4, 1.1]],
    g=[[1, 2, 3, 1, 2, 3], [2, 1]], y=[[0.3, -0.1, 0.4, 0.2, 0.0, 0.5], [0.1, -0.2]],
    n_groups=3)

submodel_cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ toy_effects(; m=n_groups)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end

keyword_cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ std_normal(; n=n_groups)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end

normal_keyword_cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ normal(0.0, 2.0; n=n_groups)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end

lognormal_keyword_cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ lognormal(0.0, 1.0; n=n_groups)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end

declared_cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z[1:n_groups] .~ Normal.(0.0, 1.0)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end

component_cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        z ~ toy_component(n_groups)
        y[i] .~ Normal.(z[g[i]] .+ t[i], sigma)
    end
end

# The full log density on the unconstrained scale, from each cell's group
# effects `z[i]`: `sigma = exp(u_sigma)` with its log Jacobian, the latents'
# priors (`prior(i, v)`, the cell's coordinates `v`) and the likelihood.
function oracle(u, sigma_at, effects, prior)
    log_sigma = u[sigma_at]
    sigma = exp(log_sigma)
    lp = logpdf(Exponential(1.0), sigma) + log_sigma
    for i in eachindex(DATA.y)
        z, lp_i = effects(u, i), prior(u, i)
        lp += lp_i
        lp += sum(logpdf.(Normal.(z[DATA.g[i]] .+ DATA.t[i], sigma), DATA.y[i]))
    end
    lp
end

@stestset "StanBlocks spellings of a cell latent name their Julia declaration" begin
    @test_throws "calls a StanBlocks `@slic` submodel" RKBRMI(submodel_cell(DATA))
    @test_throws "`@brm function toy_effects(…) … end`" RKBRMI(submodel_cell(DATA))
    @test_throws "`z ~ toy_effects(…)`" RKBRMI(submodel_cell(DATA))
    @test_throws "`z[1:n_groups] .~ Normal.(0.0, 1.0)`" RKBRMI(keyword_cell(DATA))
    @test_throws "`z[1:n_groups] .~ Normal.(0.0, 2.0)`" RKBRMI(normal_keyword_cell(DATA))
    @test_throws "`z[1:n_groups] .~ F.(…)` with the Distributions family `F`" RKBRMI(
        lognormal_keyword_cell(DATA))
end

@stestset "the declared cell vector: one Normal(0, 1) coordinate per entry per cell" begin
    rk, problem = consumer_problem(declared_cell(DATA))
    names = coordinate_names(rk.model.layout)
    @test length(names) == 1 + 2 * DATA.n_groups
    sigma_at = coordinate(names, :sigma)
    at(i, k) = coordinate(names, Symbol("z.$i.$k"))
    effects(u, i) = [u[at(i, k)] for k in 1:DATA.n_groups]
    prior(u, i) = sum(logpdf.(Normal(0.0, 1.0), effects(u, i)))
    target(u) = oracle(u, sigma_at, effects, prior)
    for u in (zeros(length(names)), collect(range(-0.4, 0.6; length=length(names))))
        check_consumer_point(problem, u, target)
    end
end

@stestset "a BRM component in the cell: the submodel's own coordinates and priors" begin
    rk, problem = consumer_problem(component_cell(DATA))
    names = coordinate_names(rk.model.layout)
    @test length(names) == 1 + 2 * 2 * DATA.n_groups
    sigma_at = coordinate(names, :sigma)
    part(u, i, field) = [u[coordinate(names, Symbol("z.$field.$i.$k"))] for k in 1:DATA.n_groups]
    effects(u, i) = part(u, i, :loc) .* exp.(part(u, i, :log_scale))
    prior(u, i) = sum(logpdf.(Normal(0.0, 1.0), part(u, i, :loc))) +
        sum(logpdf.(Normal(0.0, 0.5), part(u, i, :log_scale)))
    target(u) = oracle(u, sigma_at, effects, prior)
    for u in (zeros(length(names)), collect(range(-0.4, 0.6; length=length(names))))
        check_consumer_point(problem, u, target)
    end
end

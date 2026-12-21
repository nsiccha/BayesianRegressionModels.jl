# test/component_plain_hsgp.jl — an `hsgp` term over a data column in the body
# of a plain component (not a collection member).
#
# The term's mode counts and boundary are model settings with no data column in
# the calling program. The call names them as fit-role inputs that twin
# themselves, as a collection member's do. Before BRM 0.2.469 RKBRMI failed to
# build such a model with an internal `KeyError: key :hsgp_x_modes not found`
# (`_rk_submodel_rhs!`).
#
# The call only scopes the term: everything is that of the same term written
# inline. Toy data only.
# RUN: julia --project=test test/component_plain_hsgp.jl
using Test, Random
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, Distributions
using StanBlocks
using DifferentiationInterface: AutoEnzyme
import Enzyme, LogDensityProblems
include(joinpath(@__DIR__, "testset_filter.jl"))
const BRM = BayesianRegressionModels
const EXT = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)

@brm function smooth_level(x)
    level ~ 1 + hsgp(x; k=4)
    return level
end

called(data) = @brm(data, begin
    mu ~ smooth_level(x)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end)
inline(data) = @brm(data, begin
    mu ~ 1 + hsgp(x; k=4)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end)

const TRAIN = let rng = Xoshiro(20261129), n = 24
    (; y=randn(rng, n), x=randn(rng, n))
end
# Inside the training data's basis interval: a replay past it is refused.
const FUTURE = let rng = Xoshiro(5), n = 10
    (; y=randn(rng, n), x=0.8 .* randn(rng, n))
end

density(backend, u, preset=:sampler) =
    Base.invokelatest(prepare_query(backend.model, EXT._rk_translated(backend), preset), u)

# The inline model's coordinate for each of the call's: the call scopes the
# term under `mu.`, and the component's intercept is its local `level`'s.
function inline_order(called_backend, inline_backend)
    names = coordinate_names(called_backend.model.layout)
    inline_names = coordinate_names(inline_backend.model.layout)
    @test length(names) == length(inline_names)
    map(names) do name
        text = string(name)
        inline_name = text == "mu.level_Intercept" ? :mu_Intercept :
            Symbol(replace(text, r"^mu\." => ""))
        something(findfirst(==(inline_name), inline_names))
    end
end

function same_density(called_backend, inline_backend, order; presets=(:sampler,))
    rng = Xoshiro(7)
    for _ in 1:3
        u = 0.4 .* randn(rng, length(order))
        v = similar(u)
        v[order] = u
        for preset in presets
            @test isequal(density(called_backend, u, preset), density(inline_backend, v, preset))
        end
    end
end

@stestset "a plain component's hsgp term is the term written inline" begin
    rk, inline_rk = RKBRMI(called(TRAIN)), RKBRMI(inline(TRAIN))
    order = inline_order(rk, inline_rk)
    @test any(n -> startswith(string(n), "mu.hsgp_x.beta_raw."), coordinate_names(rk.model.layout))
    same_density(rk, inline_rk, order; presets=(:sampler, :prior, :likelihood))
    # The settings travel as the inline term's do.
    @test rk_bound_data(rk)[Symbol("mu.hsgp_x.modes")] == rk_bound_data(inline_rk)[Symbol("hsgp_x.modes")]
    @test rk_bound_data(rk)[Symbol("mu.hsgp_x.rho_floor")] ==
        rk_bound_data(inline_rk)[Symbol("hsgp_x.rho_floor")]
    # The Stan backend builds it too.
    @test SBBRMI(called(TRAIN); mod=@__MODULE__, total_groups=()) isa SBBRMI
end

# The sampler's problem names every record of the call in the calling program,
# also one that says its levels are not correlated. Before BRM 0.3.102 it failed
# with `MethodError: no method matching _brm_rk_scoped_name(::Tuple{Symbol}, ::Bool)`.
@brm function smooth_outer(x)
    inner ~ smooth_level(x)
    return inner
end
@brm function smooth_groups(x, g)
    L ~ LKJCholesky(3, 2.0)
    level ~ 1 + hsgp(x; k=3, by=g, cor=L)
    return level
end
nested(data) = @brm(data, begin
    mu ~ smooth_outer(x)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end)
grouped(data) = @brm(data, begin
    mu ~ smooth_groups(x, g)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end)
grouped_inline(data) = @brm(data, begin
    L ~ LKJCholesky(3, 2.0)
    mu ~ 1 + hsgp(x; k=3, by=g, cor=L)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end)

@stestset "a component's hsgp term can be sampled ($name)" for (name, component, model) in (
        ("plain", called, inline), ("in a nested component", nested, inline),
        ("correlated levels", grouped, grouped_inline))
    data = (; TRAIN..., g=repeat(["a", "b", "c"], 8))
    problem_of(rk) = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    rk, inline_rk = RKBRMI(component(data)), RKBRMI(model(data))
    left, right = problem_of(rk), problem_of(inline_rk)
    # The call's path in front of each name, and its own intercept's name.
    local_name(name) = replace(string(name), r"^mu\.(inner\.)?level_" => "mu_", r"^mu\.(inner\.)?" => "")
    inline_names = string.(coordinate_names(inline_rk.model.layout))
    order = [findfirst(==(local_name(n)), inline_names) for n in coordinate_names(rk.model.layout)]
    @test sort(order) == 1:length(inline_names)
    for scale in (0.0, 0.4)
        u = scale .* randn(Xoshiro(3), length(order))
        v = similar(u)
        v[order] = u
        value, gradient = LogDensityProblems.logdensity_and_gradient(left, u)
        inline_value, inline_gradient = LogDensityProblems.logdensity_and_gradient(right, v)
        @test value ≈ inline_value rtol=1e-12
        @test gradient ≈ inline_gradient[order] rtol=1e-9
    end
end

@stestset "a plain component's hsgp term replays on new rows with its fitted basis" begin
    rk, inline_rk = RKBRMI(called(TRAIN)), RKBRMI(inline(TRAIN))
    order = inline_order(rk, inline_rk)
    replay = reprocess(rk, FUTURE)
    same_density(replay, reprocess(inline_rk, FUTURE), order)
    # A data-free backend from the fitted state is the replay.
    data_free = RKBRMI(called(FUTURE), brm_fitted_state(rk))
    u = 0.3 .* randn(Xoshiro(11), length(order))
    @test isequal(density(data_free, u), density(replay, u))
    # Refitting on the new rows changes the basis.
    @test !isapprox(density(RKBRMI(called(FUTURE)), u), density(replay, u))
end

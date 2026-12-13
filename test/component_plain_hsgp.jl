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

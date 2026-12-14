# Omitted responses can leave entire law blocks for RKPPL to draw after the fit.
# Their standard overlay must reach those calls as well as fitted calls.
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, Random
include(joinpath(@__DIR__, "testset_filter.jl"))
const BRM = BayesianRegressionModels
const EXT = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)

@stestset "generated overlays keep their draws out of the fitted layout" begin
    # No likelihood term reads `first` or `second`: they are generated.
    main = quote
        fitted ~ scaled(2.0)
        y ~ Normal(fitted, 1.0)
        first ~ scaled(3.0)
        second ~ scaled(4.0)
        innovation = second.z
    end
    centred = :(scaled(s) = begin
        value ~ Normal(0, s)
        return value
    end)
    overlay = BRM._RKLawOverlay(Any[:(z ~ Normal(0, 1)), :(value = s * z)])
    law = BRM._RKEmittedProgram([centred], main, Pair{Symbol,Any}[],
        Dict{Symbol,Any}(), Dict{Symbol,Any}(:scaled => overlay))
    noncentred = :(scaled(s) = begin
        z ~ Normal(0, 1)
        value = s * z
        return value
    end)
    control = BRM._RKEmittedProgram([noncentred], main)
    bound = EXT._rk_target_model(EXT._RKProgram(law))() | (; y=0.3)
    reference = EXT._rk_target_model(EXT._RKProgram(control))() | (; y=0.3)
    built = build_kernel(bound)
    @test built.layout.total == 1
    @test Symbol("second.z") in authored_roles(bound).generated
    @test coordinate_names(built.layout) == coordinate_names(build_kernel(reference).layout)
    generated = prepare_generated(bound)
    expected = prepare_generated(reference)
    @test generated([0.25], Xoshiro(17)) == expected([0.25], Xoshiro(17))
end

@brm function generated_smooth(x)
    mu ~ 0 + hsgp(x; k=3, extrapolate=:clamp, anchor=0.0)
    length_scale(mu, hsgp(x)) ~ Uniform(length_scale_floor, 2.0)
    return mu
end

const DATA = (; x=collect(range(-1.0, 1.0; length=12)),
    g=repeat(1:3, 4), kept=sin.(1:12))
const MODELS = [
    "HSGP" => data -> @brm(data, begin
        a ~ Normal(0, 1)
        kept .~ Normal.(a .+ x, 1)
        mu ~ 0 + hsgp(x; k=3, extrapolate=:clamp, anchor=0.0)
        length_scale(mu, hsgp(x)) ~ Uniform(length_scale_floor, 2.0)
        y .~ Normal.(mu, 1)
    end),
    "group effects" => data -> @brm(data, begin
        a ~ Normal(0, 1)
        kept .~ Normal.(a .+ x, 1)
        mu ~ 0 + (1 | g)
        y .~ Normal.(mu, 1)
    end),
    "component" => data -> @brm(data, begin
        a ~ Normal(0, 1)
        kept .~ Normal.(a .+ x, 1)
        mu ~ generated_smooth(x)
        y .~ Normal.(mu, 1)
    end),
]

@stestset "completed law blocks retain non-centred coordinates" begin
    for (label, model) in MODELS
        @testset "$label" begin
            fit = RKBRMI(model(DATA))
            U = reshape([-0.5, 0.1, 0.8], 1, :)
            @test fit.model.layout.total == size(U, 1)
            batch = rk_generated_draws(fit, U; seed=19)
            replay = rk_generated_replay(fit, batch)
            reference = BRM._rk_with_noncentred_bodies() do
                old = RKBRMI(model(DATA))
                rk_generated_replay(old, rk_generated_draws(old, U; seed=19))
            end
            @test coordinate_names(replay.backend.model.layout) ==
                coordinate_names(reference.backend.model.layout)
            @test replay.points == reference.points
            @test all(isfinite, replay.points)
            @test rk_draw_values(fit, batch, (:a,)).a == vec(U)
            @test rk_generated_replay(fit, rk_generated_draws(fit, U; seed=19)).points == replay.points
            @test rk_generated_replay(fit, rk_generated_draws(fit, U; seed=23)).points != replay.points
            full = RKBRMI(model(merge(DATA, (; y=zeros(length(DATA.x))))))
            @test coordinate_names(replay.backend.model.layout) == coordinate_names(full.model.layout)
            @test rk_draw_values(fit, batch, (:mu,)).mu ==
                rk_draw_values(full, replay.points, (:mu,)).mu
            dense = reprocess(fit, (; x=collect(range(-1.2, 1.2; length=18)),
                g=repeat(1:3, 6)))
            dense_replay = rk_generated_replay(dense, batch)
            @test dense_replay.points == replay.points
            @test all(length(v) == 18 for v in rk_draw_values(dense, batch, (:mu,)).mu)
        end
    end
end

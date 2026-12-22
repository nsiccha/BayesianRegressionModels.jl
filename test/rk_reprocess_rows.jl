# test/rk_reprocess_rows.jl: frozen replays between equal and unequal row counts.
#
# A model with several outcome tables generates one program whatever the tables'
# row counts (RKPPL 0.2.127), so every replay here evaluates on the fit's graph.
# Before, equal and unequal counts gave two programs, and a replay that crossed
# between them could not use that graph (snag `prepare-the-firs-2a9a383d`). The
# oracle is a fresh fit on the design: the model freezes no value of an outcome
# table, so both have the same coordinates, density and gradient.
#
# Run: julia --project=test test/rk_reprocess_rows.jl ["testset name part"]
using Test, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))
include(joinpath(@__DIR__, "rk_replay_support.jl"))

# Ratings and events on a fixed `cdar` calendar. Each table holds its observed
# days only, so it is empty before its first outcome.
tables(rated, happened) = (; day=collect(1.0:4.0), id=fill("A", 4), A=[1.0 0.0; 0.2 0.5],
    loading=0.9, cuts=[-0.8, 0.6],
    ri=collect(Int, rated), rbase=0.1 .* collect(Float64, rated),
    rating=Int[mod1(d, 3) for d in rated], hi=Int[mod1(d, 3) for d in rated],
    ei=collect(Int, happened), ebase=-0.2 .* collect(Float64, happened),
    event=Int[mod(d, 2) for d in happened])
two_outcomes(d) = @brm d begin
    u[1:2] .~ Normal.(0, 1)
    b = A * u
    latent ~ 0 + cdar(day; by=id)
    sd(latent, cdar(day)) = 0.6
    ar(latent, cdar(day)) = 0.7
    reta = rbase .+ b[1] .+ (loading .* latent[ri])
    rating .~ coarsened.(Ordinal.(Cumulative(), LogitLink(), reta, Ref(cuts)), hi)
    eeta = ebase .+ b[2] .+ (loading .* latent[ei])
    event .~ BernoulliLogit.(eeta)
end
const NONE = Int[]

names_of(rk) = coordinate_names(rk.model.layout)
value_and_gradient(rk, u) = LogDensityProblems.logdensity_and_gradient(
    rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse)), u)
function check_replay(replay, design, u)
    fresh = RKBRMI(two_outcomes(design))
    @test names_of(replay) == names_of(fresh)
    value, gradient = value_and_gradient(replay, u)
    expected, slope = value_and_gradient(fresh, u)
    @test value ≈ expected rtol=1e-12
    @test gradient ≈ slope rtol=1e-10
    for eta in (:reta, :eeta)
        @test graph_value(replay, eta, u) ≈ graph_value(fresh, eta, u) rtol=1e-12
    end
end

@stestset "the first rows of empty tables" begin
    fit = RKBRMI(two_outcomes(tables(NONE, NONE)))
    for design in (tables([1], NONE), tables(1:3, [2]))
        replay = reprocess(fit, design)
        @test replay.model === fit.model
        check_replay(replay, design, point(fit))
    end
end

@stestset "filled tables between equal and unequal row counts" begin
    equal, unequal = tables(1:2, 3:4), tables(1:3, 3:4)
    for (fitted, design) in ((equal, unequal), (unequal, equal))
        fit = RKBRMI(two_outcomes(fitted))
        replay = reprocess(fit, design)
        @test replay.model === fit.model
        check_replay(replay, design, point(fit))
    end
end

@stestset "any row counts keep the fit's graph" begin
    designs = (tables(NONE, NONE), tables([1], NONE), tables(NONE, 2:4),
        tables(1:4, 1:4), tables(1:3, 3:4))
    for fitted in (tables(1:2, 3:4), tables(1:3, 3:4))
        fit = RKBRMI(two_outcomes(fitted))
        @test all(design -> reprocess(fit, design).model === fit.model, designs)
    end
end

@stestset "a design without its responses predicts on other row counts" begin
    fit = RKBRMI(two_outcomes(tables(1:2, 3:4)))
    u = point(fit)
    design = tables(1:3, 3:4)
    replay = reprocess(fit, Base.structdiff(design, NamedTuple{(:event,)}))
    @test replay.model === fit.model
    @test graph_value(replay, :eeta, u) ≈
        graph_value(RKBRMI(two_outcomes(design)), :eeta, u) rtol=1e-12
    @test_throws "event" value_and_gradient(replay, u)
end

@stestset "a stored fit replays on other row counts" begin
    design = tables([1], NONE)
    template = two_outcomes(tables(NONE, NONE))
    fit = RKBRMI(template)
    stored = RKBRMI(template, brm_fitted_state(fit))
    replay = reprocess(stored, design)
    @test replay.model === stored.model
    check_replay(replay, design, point(fit))
end

# A cell whose only data column is its response. The fitted program loops over the
# response's own port (`eachindex(y_cell_input_y)`), so a design without the response
# needs the port's length: BRM binds one entry per row of the design, without values.
#
# Oracle: the same law outside the cell or, for cells of several entries, in a cell that
# also reads a data column of zeros and so loops over that. Both have the same
# coordinates, so one draw and one seed give the same predictor and the same predictions.
#
# `fitted_state_programs/cell_lengths_0.3.160.jls` holds the fitted states and programs
# as commit 3af44953d exported them, which refused these designs. That commit calls
# itself 0.3.160 and landed as 0.3.166. Regenerate the file by running this one with
# --write-fixture there.
using Test, Random, Serialization, Distributions, BayesianRegressionModels
using ReactiveKernels, ReactiveKernelsPPL
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))
include(joinpath(@__DIR__, "rk_density.jl"))

module Cells
using BayesianRegressionModels, Distributions
twice(x) = 2.0 * x
entry(d) = @brm d begin
    a ~ 1 + x
    @plate for i in eachindex(a); y[i] ~ Normal(a[i], 0.5); end
end
scaled(d) = @brm d begin
    a ~ 1 + x
    @plate for i in eachindex(a); y[i] ~ Normal(2.0 * a[i], 0.5); end
end
called(d) = @brm d begin
    a ~ 1 + x
    @plate for i in eachindex(a); y[i] ~ Normal(twice(a[i]), 0.5); end
end
several(d) = @brm d begin
    a ~ 1 + x
    @plate for i in eachindex(a); y[i] .~ Normal.(2.0 .* a[i], 0.5); end
end
entry_control(d) = @brm d begin
    a ~ 1 + x
    y .~ Normal.(a, 0.5)
end
scaled_control(d) = @brm d begin
    a ~ 1 + x
    y .~ Normal.(2.0 .* a, 0.5)
end
several_control(d) = @brm d begin
    a ~ 1 + x
    @plate for i in eachindex(a); y[i] .~ Normal.(2.0 .* a[i] .+ zero_[i], 0.5); end
end
# Refused: the cell reads the response's values beside observing them.
residual(d) = @brm d begin
    a ~ 1 + x
    @plate for i in eachindex(a)
        y[i] ~ Normal(2.0 * a[i], 0.5)
        r[i] = y[i] - 2.0 * a[i]
    end
end
end

const NUMBERS = [0.1, 0.2, 0.3, 0.4]
const ARRAYS = [[0.1, 0.2], [0.3], [0.2], [0.4, 0.1]]
const MODELS = (
    entry=(Cells.entry, Cells.entry_control, NUMBERS),
    scaled=(Cells.scaled, Cells.scaled_control, NUMBERS),
    called=(Cells.called, Cells.scaled_control, NUMBERS),
    several=(Cells.several, Cells.several_control, ARRAYS))
design(x) = (; x, zero_=zero(x))
const ROWS = design([-1.0, 0.5, 0.0, 1.5])
# Fewer and more rows than the fit.
const DESIGNS = (design([0.0, 1.0]), design([0.3, -0.7, 1.1, 0.2, 2.0, -1.4]))
const LOOP = "eachindex(y_cell_input_y)"
const FIXTURE = joinpath(@__DIR__, "fitted_state_programs", "cell_lengths_0.3.160.jls")

if ARGS == ["--write-fixture"]
    @assert pkgversion(BRM) == v"0.3.160"
    serialize(FIXTURE, Dict(name => (; state=brm_fitted_state(rk), source=rkppl_source(rk))
        for (name, (model, _, y)) in pairs(MODELS) for rk in (RKBRMI(model((; ROWS..., y))),)))
    exit()
end

predictions(rk, u) = prepare_predictive(rk.model, rk_bound_plan(rk))(u, Xoshiro(17)).y
function check_predictions(rk, control, U)
    @test rk_draw_values(rk, U, (:a,)).a ≈ rk_draw_values(control, U, (:a,)).a
    for u in eachcol(U)
        drawn = predictions(rk, u)
        @test drawn ≈ predictions(control, u)
        @test all(cell -> all(isfinite, cell), drawn)
    end
end

for name in keys(MODELS)
    @stestset "a fit predicts a design without its response: $name" begin
        model, control, y = MODELS[name]
        fit, reference = RKBRMI(model((; ROWS..., y))), RKBRMI(control((; ROWS..., y)))
        # Positive control: this program takes its length from the response, the other does not.
        @test occursin(LOOP, rkppl_source(fit))
        @test !occursin(LOOP, rkppl_source(reference))
        @test coordinate_names(fit.model.layout) == coordinate_names(reference.model.layout)
        U = randn(Xoshiro(5), fit.model.layout.total, 3)
        stored = deserialize(FIXTURE)[name]
        @test rkppl_source(fit) == stored.source
        opened = RKBRMI(model((; ROWS..., y)), stored.state)
        for new in DESIGNS
            expected = reprocess(reference, new)
            for rk in (fit, opened)
                replay = reprocess(rk, new)
                @test replay.model === rk.model
                @test length(only(rk_draw_values(replay, U[:, 1:1], (:a,)).a)) == length(new.x)
                check_predictions(replay, expected, U)
                # Nothing stands in for the response itself.
                @test_throws ReactiveKernelsPPL.ContractValidationError rk_density(replay, U[:, 1])
            end
        end
    end
end

for name in keys(MODELS)
    @stestset "a model without its response gives prior draws: $name" begin
        model, control, _ = MODELS[name]
        ranks = name === :several ? (y=1,) : (;)
        prior, reference = RKBRMI(model(ROWS)), RKBRMI(control(ROWS))
        draws, expected = (rk_prior_draws(rk, 3; seed=1) for rk in (prior, reference))
        for new in (ROWS, DESIGNS...)
            replay(rk, batch) = rk_generated_replay(reprocess(rk, new), batch;
                response_cell_ranks=ranks)
            target, oracle = replay(prior, draws), replay(reference, expected)
            @test target.points ≈ oracle.points
            check_predictions(target.backend, oracle.backend, target.points)
        end
    end
end

@stestset "a cell that reads its response's values needs the response" begin
    fit = RKBRMI(Cells.residual((; ROWS..., y=NUMBERS)))
    # Positive control: with the response, the same design replays and has its residuals.
    new = first(DESIGNS)
    y = [0.7, -0.2]
    u = [0.3, -0.4]
    @test only(rk_draw_values(reprocess(fit, (; new..., y)), reshape(u, :, 1), (:r,)).r) ≈
        y .- 2.0 .* (u[1] .+ u[2] .* new.x)
    @test_throws "omits response `y`" reprocess(fit, new)
end

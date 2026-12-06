# Requires the collection fitted-state export repair (collection-fitte-0303fcc6).
# An earlier spelling supplies the independent continuation oracle throughout.
include(joinpath(@__DIR__, "rk_law_cell_fixture.jl"))
# Each testset is selectable through `BRM_TEST_FILTER`: the streaming one
# alone runs for about an hour.
include(joinpath(@__DIR__, "testset_filter.jl"))
using LogDensityProblems

const CELL_WINDOW = (; subject=reverse(CELL_DATA.subject), y=[-0.15, 0.05, 0.25],
    records=reverse(CELL_DATA.records))
const CELL_MODELS = (("scalar", scalar_collection),
    ("correlated Student-t", joint_collection))
function cell_state_bytes(state)
    io = IOBuffer()
    Serialization.serialize(io, state)
    take!(io)
end
cell_saved(state) = Serialization.deserialize(IOBuffer(cell_state_bytes(state)))

@stestset "collection fitted states replay across their law overlays" begin
    for (label, model) in CELL_MODELS
        @testset "$label" begin
            old = older_cells(() -> RKBRMI(model(CELL_DATA)))
            state = cell_saved(older_cells(() -> brm_fitted_state(old)))
            original = cell_state_bytes(state)
            current = RKBRMI(model(CELL_DATA))
            @test BRM._rk_program_law_era(state.program) <= 6
            @test state.program != brm_fitted_state(current).program
            replay = RKBRMI(model(CELL_WINDOW), state)
            reference = older_cells(() -> RKBRMI(model(CELL_WINDOW), state))
            @test cell_era(replay) == 7
            @test coordinate_names(replay.model.layout) == coordinate_names(reference.model.layout)
            a = rk_logdensity_problem(replay; ad_backend=CELL_AD)
            b = rk_logdensity_problem(reference; ad_backend=CELL_AD)
            rng = Xoshiro(95)
            for _ in 1:3
                u = 0.2 .* randn(rng, length(state.coordinates))
                @test isequal(LogDensityProblems.logdensity_and_gradient(a, u),
                    LogDensityProblems.logdensity_and_gradient(b, u))
            end
            @test cell_state_bytes(state) == original
            reopened = RKBRMI(model(CELL_WINDOW), cell_saved(brm_fitted_state(replay)))
            @test cell_era(reopened) == 7
        end
    end
end

@stestset "collection streaming carries continue across their law overlays" begin
    for (label, model) in CELL_MODELS
        @testset "$label" begin
            initial = older_cells(() -> brm_svi_fit(model(CELL_DATA);
                subject_group=:subject, ad_backend=CELL_AD, rng=Xoshiro(96),
                CELL_OPT..., max_iterations=4, ndraws=0))
            carry = cell_saved(older_cells(() -> brm_svi_checkpoint(initial)))
            @test BRM._rk_program_law_era(carry.preprocessing.program) <= 6
            update(; kwargs...) = brm_svi_fit(carry, model(CELL_WINDOW);
                ad_backend=CELL_AD, rng=Xoshiro(97), CELL_OPT...,
                max_iterations=4, ndraws=0, kwargs...)
            reference = older_cells(update)
            fit = update()
            @test svi_same_run(brm_svi_optimizer_checkpoint(fit).run,
                brm_svi_optimizer_checkpoint(reference).run)
            next = brm_svi_checkpoint(fit)
            @test BRM._rk_program_law_era(next.preprocessing.program) == 7
            @test next.source_id != carry.source_id
            @test next.globals == carry.globals
            stopped = brm_svi_optimizer_checkpoint(older_cells(() -> update(; stop_after=2)))
            resumed = brm_svi_resume(model(CELL_WINDOW), stopped; ad_backend=CELL_AD, ndraws=0)
            @test svi_same_run(brm_svi_optimizer_checkpoint(resumed).run,
                brm_svi_optimizer_checkpoint(fit).run)
        end
    end
end

@stestset "collection GaussianBlockLaplace carries continue across their law overlays" begin
    for (label, model) in CELL_MODELS
        @testset "$label" begin
            method = GaussianBlockLaplace(averaging_window=2, carry_draws=8, carry_rank=2)
            initial = older_cells(() -> brm_svi_fit(model(CELL_DATA);
                subject_group=:subject, ad_backend=CELL_AD, rng=Xoshiro(98),
                laplace=method, family=LowRankGlobal(2), max_iterations=4, ndraws=0))
            carry = cell_saved(older_cells(() -> brm_svi_checkpoint(initial)))
            @test BRM._rk_program_law_era(carry.preprocessing.program) <= 6
            update(; kwargs...) = brm_svi_fit(carry, model(CELL_WINDOW);
                ad_backend=CELL_AD, rng=Xoshiro(99), max_iterations=4, ndraws=3, kwargs...)
            reference = older_cells(update)
            fit = update()
            @test isequal(fit.draws, reference.draws)
            @test isequal(fit.diagnostics.elbo, reference.diagnostics.elbo)
            next = brm_svi_checkpoint(fit)
            @test BRM._rk_program_law_era(next.preprocessing.program) == 7
            @test next.source_id != carry.source_id
            stopped = brm_svi_optimizer_checkpoint(older_cells(() -> update(; stop_after=2, ndraws=0)))
            resume() = brm_svi_resume(model(CELL_WINDOW), stopped; ad_backend=CELL_AD, ndraws=3)
            resumed = resume()
            resumed_older = older_cells(resume)
            @test isequal(resumed.draws, resumed_older.draws)
            @test isequal(resumed.diagnostics.elbo, resumed_older.diagnostics.elbo)
        end
    end
end

# An optimizer written before collection cells stated their laws must retain
# its random stream, variational state and Adam history after the overlay edit.
include(joinpath(@__DIR__, "rk_law_cell_fixture.jl"))

@testset "collection optimizers continue across their law overlays" begin
    for (label, model) in (("scalar", scalar_collection),
            ("correlated Student-t", joint_collection))
        @testset "$label" begin
            old = older_cells(() -> brm_nlme_model(RKBRMI(model(CELL_DATA));
                subject_group=:subject, ad_backend=CELL_AD))
            current = brm_nlme_model(RKBRMI(model(CELL_DATA));
                subject_group=:subject, ad_backend=CELL_AD)
            @test cell_era(old.backend) <= 6
            @test cell_era(current.backend) == 7
            stopped = older_cells(() -> brm_svi_fit(old; rng=Xoshiro(71),
                CELL_OPT..., stop_after=3, ndraws=0))
            checkpoint = brm_svi_optimizer_checkpoint(stopped)
            @test !BRM._brm_svi_same_binding(current.backend, checkpoint.identity)
            reference = older_cells(() -> brm_svi_resume(old, checkpoint;
                stop_after=3, ndraws=0))
            resumed = brm_svi_resume(current, checkpoint; stop_after=3, ndraws=0)
            @test svi_same_run(brm_svi_optimizer_checkpoint(resumed).run,
                brm_svi_optimizer_checkpoint(reference).run)
            @test BRM._brm_svi_same_binding(current.backend,
                brm_svi_optimizer_checkpoint(resumed).identity)
        end
    end
end

# An optimizer written before collection cells stated their laws must retain
# its random stream, variational state and Adam history after the overlay edit.
include(joinpath(@__DIR__, "nlme_svi_fixture.jl"))
using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme
const BRM = BayesianRegressionModels
const CELL_AD = AutoEnzyme(; mode=Enzyme.Reverse)
const CELL_OPT = (; batch_size=2, window=20, min_windows=6, patience=3,
    polish_windows=4, max_iterations=3000, stationarity=false, centering=nothing)
const CELL_DATA = (; subject=["s1", "s2", "s3"], y=[0.1, -0.2, 0.3],
    records=[(id=:a, g=["b", "a", "b"]),
        (id=:b, g=["a", "c", "b", "c"]), (id=:c, g=["c", "a"])])

@brm function checkpoint_scalar_cell(record)
    value ~ 0 + (1 | q | record.g)
    return sum(value)
end
@brm function checkpoint_joint_student_cell(record)
    a ~ 0 + (1 | q | record.g)
    b ~ 0 + (1 | q | record.g)
    ranef(:, q) ~ TDist(4)
    return sum(a + b)
end
scalar_collection(data) = @brm data begin
    mu ~ 1 + (1 | subject)
    for record in records
        blocks[record.id] ~ checkpoint_scalar_cell(record)
    end
    y ~ Normal(mu + blocks, 1)
end
joint_collection(data) = @brm data begin
    mu ~ 1 + (1 | subject)
    for record in records
        blocks[record.id] ~ checkpoint_joint_student_cell(record)
    end
    y ~ Normal(mu + blocks, 1)
end
older_cells(f) = BRM._RKLawEra(6)(f)
cell_era(rk) = BRM._rk_program_law_era(
    BRM._rk_program_statements(BRM._rk_retained_program(rk)))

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

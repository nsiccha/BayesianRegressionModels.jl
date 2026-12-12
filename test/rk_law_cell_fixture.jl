# Shared collection models for optimizer, fitted-state and carry continuation.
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
    y .~ Normal.(mu + blocks, 1)
end
joint_collection(data) = @brm data begin
    mu ~ 1 + (1 | subject)
    for record in records
        blocks[record.id] ~ checkpoint_joint_student_cell(record)
    end
    y .~ Normal.(mu + blocks, 1)
end
older_cells(f) = BRM._RKLawEra(6)(f)
cell_era(rk) = BRM._rk_program_law_era(
    BRM._rk_program_statements(BRM._rk_retained_program(rk)))

# test/precompile_workload.jl — the model of the opt-in precompile workload builds.
#
# RUN: julia --project=test test/precompile_workload.jl
#
# An environment that sets `precompile_workload = true` for this package builds
# the model of `ext/rk_workload.jl` while the ReactiveKernels extension's image
# is written. The preference is off here, as by default, so only this file runs
# the model: without it, a change that breaks the model would first show as a
# failed image build in the environments that switched the workload on.
using Test
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL

const BRM = BayesianRegressionModels
const WORKLOAD = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)._RKWorkload

@testset "the workload follows the preference and is off without one" begin
    preferences = Base.get_preferences(Base.PkgId(BRM).uuid)
    @test BRM._WORKLOADS === get(preferences, "precompile_workload", false)
end

@testset "the workload's model builds and has a point to start from" begin
    backend = WORKLOAD.build()
    @test backend isa RKBRMI
    names = coordinate_names(backend.model.layout)
    @test length(names) == 51
    start = Base.invokelatest(BRM._rk_preparation_point, backend)
    @test length(start) == length(names)
    @test all(isfinite, start)
end

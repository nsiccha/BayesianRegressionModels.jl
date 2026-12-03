# Run alone: checks loading before any other file imports TreeArrays.
using Test, BayesianRegressionModels

@testset "summary extension loading" begin
    @test Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsTreeArraysExt) === nothing
    error = try
        brm_summarize_draws(reshape(1:4, 4, 1))
    catch err
        err
    end
    @test error isa ErrorException
    @test occursin("using TreeArrays", sprint(showerror, error))
end

using TreeArrays
@testset "summary extension loaded" begin
    @test only(brm_summarize_draws(reshape(1:4, 4, 1); probs=[0.5])).upper_1 == 2.0
end

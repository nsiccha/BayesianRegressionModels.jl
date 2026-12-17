# Preparation/source checks can run before the producer authoring form lands.
# Runtime density/gradient/replay acceptance is in rk_bounded_runtime.jl.
using Test, BayesianRegressionModels, Distributions
include(joinpath(@__DIR__, "rk_bounded_fixtures.jl"))
const BRM = BayesianRegressionModels

function bounded_emission(builder, data=bounded_data)
    before = deepcopy(data)
    emitted = BRM._rk_emit_ast(BRM._brm_rk_plan(builder(data)))
    @test isequal(data, before)
    source = sprint(Base.show_unquoted, emitted.main)
    @test Meta.parse(source) isa Expr
    source
end

@testset "declaration support retains visible family kernels" begin
    @test occursin("scale ~ restricted(Normal(0.0, 1.0), 0.0, Inf)",
        bounded_emission(bounded_normal_builder))
    @test occursin("invdf ~ restricted(Exponential(0.125), 0.0, 0.5)",
        bounded_emission(bounded_df_builder))
    @test occursin("location ~ restricted(Normal(0.0, 1.0), -Inf, 0.5)",
        bounded_emission(bounded_upper_builder))
    @test occursin("value ~ restricted(StudentT(6.0, 0.0, 1.0), -0.5, 1.5)",
        bounded_emission(bounded_student_prior_builder))
    @test occursin("value ~ restricted(Beta(2.0, 3.0), -1.0, 0.8)",
        bounded_emission(bounded_beta_builder))
    @test_throws ErrorException BRM._brm_rk_plan(bounded_live_builder(bounded_data))
    for builder in (bounded_scalar_array_builder, bounded_scalar_df_builder)
        @test !occursin("restricted", bounded_emission(builder))
    end
    normalized = bounded_emission(bounded_normalized_builder)
    @test occursin("HalfNormal", normalized)
    @test !occursin("restricted", normalized)
end

@testset "observed scalar bounds and attributed rejection" begin
    # Bounds read from data are program inputs, read by name (user principle
    # `0ikeidi`, BRM 0.2.211): every pair is one program. Their values reach
    # the density in rk_bounded_runtime.jl.
    sources = map(((0.0, 1.5), (0.2, 2.0), (-Inf, Inf))) do (lo, hi)
        data = merge(bounded_data, (; lower_bound=lo, upper_bound=hi))
        bounded_emission(bounded_data_builder, data)
    end
    @test allequal(sources)
    @test occursin("scale ~ restricted(Normal(0.0, 1.0), lower_bound, upper_bound)",
        first(sources))
    for (lo, hi) in ((0.5, 0.5), (1.0, 0.5), (NaN, 1.0),
            (Inf, Inf), (0.0, -Inf), ([0.0, 0.1], 1.0), (false, 1.0))
        data = merge(bounded_data, (; lower_bound=lo, upper_bound=hi))
        before = deepcopy(data)
        message = try
            BRM._brm_rk_plan(bounded_data_builder(data))
            ""
        catch error
            sprint(showerror, error)
        end
        @test occursin("parameter `scale`", message)
        @test isequal(data, before)
    end
    invalid = @brm bounded_data begin
        scale ~ Normal(0.0, 1.0; lower=0.0, unrelated=2.0)
        y .~ Normal.(0.0, scale)
    end
    @test_throws ErrorException BRM._brm_rk_plan(invalid)
end

# A data vector in a plain `~` prior's bounds is no evidence that the name is a
# response with its column omitted (snag `rk-vector-for-sc-910d07cf`): whatever
# else the data hold, one draw takes one bound per side. One bound per element
# is the declared vector's, and a broadcast response keeps a bound per row.
@testset "a data vector bounds elements and rows, never one draw" begin
    vector_bound = (; lower_bound=[0.0, 0.1, 0.2], upper_bound=1.0)
    for data in (merge(bounded_data, vector_bound), vector_bound)
        @test !(:scale in BRM._rk_omitted_responses(bounded_data_builder(data)))
        @test_throws "parameter `scale` lower bound" BRM._brm_rk_plan(bounded_data_builder(data))
    end
    restricted_builder = @brm begin
        scale ~ restricted(Normal(0.0, 1.0), lower_bound, upper_bound)
        y .~ Normal.(0.0, scale)
    end
    @test_throws "parameter `scale` lower bound" BRM._brm_rk_plan(
        restricted_builder(merge(bounded_data, vector_bound)))

    declared_builder = @brm begin
        scale[1:3] .~ Normal.(0.0, 1.0; lower=lower_bound, upper=upper_bound)
        y .~ Normal.(0.0, scale)
    end
    @test occursin("restricted.(Normal.(0.0, 1.0), lower_bound, upper_bound)",
        bounded_emission(declared_builder, merge(bounded_data, vector_bound)))

    row_builder = @brm begin
        location ~ Normal(0.0, 1.0)
        z .~ Normal.(location, 1.0; lower=lower_bound)
        y .~ Normal.(location, 1.0)
    end
    @test BRM._rk_omitted_responses(row_builder(merge(bounded_data, vector_bound))) == (:z,)
end

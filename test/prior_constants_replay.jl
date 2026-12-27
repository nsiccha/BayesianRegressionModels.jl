# test/prior_constants_replay.jl: `reprocess` on SBBRMI of the constants a prior
# ships in the data block: a Dirichlet's concentration, a `MvNormal`'s mean and
# scale, a data expression used as an argument, the codes and bounds of a
# `family_by`. BRM computes them, so they are no columns of the new data. A
# frozen replay keeps them, also when it emits the model again for new groups;
# a refit replay computes them again.
#
# Run: julia --project=test test/prior_constants_replay.jl
using Test, BayesianRegressionModels, StanBlocks, Distributions

stan(data, source) = SBBRMI(brm(data, source; mod=@__MODULE__); mod=@__MODULE__, total_groups=())
constants(sb, name) = Dict(k => v for (k, v) in sb.data if startswith(string(k), name * "_"))

@testset "every constant of a prior replays" begin
    data = (; x=[0.1, 0.4, -0.3], y=zeros(3), m0=[0.5, 1.0], S0=[1.0 0.2; 0.2 2.0],
        w=[1.0, 2.0], code=[1, 2], low=[-1.0, 0.5])
    new = merge(data, (; x=[0.7, 0.8], y=zeros(2)))
    for (prior, keys) in (
            "s ~ Dirichlet([1.0, 2.0])" => [:s_alpha],
            "s ~ Dirichlet(2, 1.5)" => [:s_alpha],
            "s ~ MvNormal(2 .* m0, S0)" => [:s_mu, :s_n, :s_scale],
            "s ~ MvNormal(m0, S0)" => [:s_n, :s_scale],
            "s ~ MvNormal([0.5, 1.0], [0.3, 0.4])" => [:s_mu, :s_n, :s_scale],
            "s[1:2] .~ Normal.(2 .* w, 1.0)" => [:s_arg1, :s_n],
            "s[1:2] .~ family_by.(3 .- code, Normal.(0.0, 1.0), truncated.(LogNormal.(0.0, 1.0), low, Inf))" =>
                [:s_code, :s_lower_2, :s_n],
            "eachrow(s[1:2, 1:3]) .~ Dirichlet(3, 1.0)" => [:s_m, :s_n, :s_rows_alpha])
        a, b = startswith(prior, "eachrow") ? ("s[1, 1]", "s[2, 3]") : ("s[1]", "s[2]")
        sb = stan(data, "$prior\nmu = $a .+ $b .* x\ny .~ Normal.(mu, 1.0)")
        @test issubset(keys, Base.keys(sb.data))
        replay = reprocess(sb, new)
        @test constants(replay, "s") == constants(sb, "s")
        @test replay.model.model == sb.model.model
        # A replay is itself replayed.
        @test constants(reprocess(replay, data), "s") == constants(sb, "s")
    end
end

@testset "frozen constants keep the fit's, refitted ones read the new data" begin
    data = (; x=[0.1, 0.4, -0.3, 0.2], g=["a", "a", "b", "b"], y=zeros(4), w=[1.0, 2.0])
    sb = stan(data, """
        s[1:2] .~ Normal.(2 .* w, 1.0)
        r ~ 0 + (1 | g)
        mu = s[1] .+ s[2] .* x .+ r
        y .~ Normal.(mu, 1.0)""")
    new = (; x=[0.7, 0.8], g=["a", "b"], y=zeros(2), w=[5.0, 6.0])
    @test reprocess(sb, new).data[:s_arg1] == [2.0, 4.0]
    @test reprocess(sb, merge(new, (; g=["a", "c"])); resample_groups=:g).data[:s_arg1] == [2.0, 4.0]
    refit = reprocess(sb, new; freeze_constants=false)
    @test refit.data[:s_arg1] == [10.0, 12.0]
    @test StanBlocks.stan_code(refit) == StanBlocks.stan_code(sb)
    @test reprocess(refit, merge(new, (; w=[0.0, 0.0]))).data[:s_arg1] == [10.0, 12.0]
end

# The codes of a response belong to its rows, so a replay evaluates them there.
@testset "the codes of a family_by response follow the new rows" begin
    data = (; x=[0.1, 0.4, -0.3], y=ones(3), code=[1, 2, 1])
    sb = stan(data, "mu ~ 1 + x\ny .~ family_by.(3 .- code, Normal.(mu, 1.0), Normal.(mu, 2.0))")
    @test sb.data[:y_code] == [2, 1, 2]
    @test reprocess(sb, (; x=[0.7, 0.8], y=ones(2), code=[2, 2])).data[:y_code] == [1, 1]
    @test_throws "outside 1:2" reprocess(sb, (; x=[0.7, 0.8], y=ones(2), code=[2, 7]))
end

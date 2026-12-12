using Test
using BayesianRegressionModels
using Distributions
using LogDensityProblems
using StanBlocks

const BRM = BayesianRegressionModels
const BridgeStan = StanBlocks.BridgeStan
include(joinpath(@__DIR__, "stan_pushforward.jl"))

@testset "Dirichlet concentration calls retain sampled hyperparameters" begin
    data = (; category=[1, 3, 2], y=[0.1, 0.7, 0.4])
    symmetric = @brm begin
        concentration ~ Exponential(2.0)
        share ~ Dirichlet(3, concentration)
        y .~ Normal.(share[category], 0.2)
    end
    heterogeneous = @brm begin
        concentration ~ Exponential(2.0)
        share ~ Dirichlet([concentration, 1.0, concentration + 1.0])
        y .~ Normal.(share[category], 0.2)
    end
    alphas = (c -> fill(c, 3), c -> [c, 1.0, c + 1.0])
    cache = mkpath(joinpath(tempdir(), "brm-hierarchical-simplex"))
    for (builder, alpha) in zip((symmetric, heterogeneous), alphas)
        code = StanBlocks.stan_code(SBBRMI(builder(data)))
        @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
        @test occursin("simplex[", code)
        descriptor = brm_descriptor(builder, data; mod=@__MODULE__, highlights=())
        problem = brm_execute(descriptor, :instantiate;
            path=joinpath(cache, string(descriptor.id) * ".stan"))
        # One concentration and a 3-simplex (two free coordinates).
        @test LogDensityProblems.dimension(problem) == 3
        # StanBlocks (0.2.58+, `stanblocks-use` §4) samples a simplex whose
        # concentration is sampled in its log-space stick frame: `share` is a
        # transformed parameter of `share_free`, and the model block adds the
        # density of `share_free`, the frame's Jacobian included. So Stan's
        # density is the law pushed through Stan's own map, and `jacobian =
        # false` drops only the concentration's log transform (snag
        # `matrix-parameter-27e7d911`).
        physical(u) = Dict(zip(BridgeStan.param_names(problem.model; include_tp=true),
            BridgeStan.param_constrain(problem.model, u; include_tp=true)))
        shares(v) = [v["share.$k"] for k in 1:3]
        law(v) = logpdf(Exponential(2.0), v["concentration"]) +
            logpdf(Dirichlet(alpha(v["concentration"])), shares(v)) +
            sum(logpdf.(Normal.(shares(v)[data.category], 0.2), data.y))
        independent(v) = [v["concentration"]; shares(v)[1:2]]
        for raw in (zeros(3), [0.4, -0.3, 0.2])
            v = physical(raw)
            c = v["concentration"]
            @test sum(shares(v)) ≈ 1
            # The sampled concentration reaches the Dirichlet at every draw.
            lp = BridgeStan.log_density(problem.model, raw; propto=false, jacobian=true)
            @test lp ≈ law(v) + log_jacobian(u -> independent(physical(u)), raw) atol=1e-7
            @test BridgeStan.log_density(problem.model, raw; propto=false, jacobian=false) ≈
                lp - log(c) atol=1e-10
        end
    end
end

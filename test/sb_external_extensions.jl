# Public, synthetic consumer of the Stan backend after its extension move.
# Run: julia --project=test test/run.jl sb_external_extensions
using Test, BayesianRegressionModels, StanBlocks, LogDensityProblems
using Distributions: Normal, logpdf

module ExternalStanConsumer
using BayesianRegressionModels, StanBlocks
import BayesianRegressionModels: _sb_submodel_rhs!
using BayesianRegressionModels: getargs, name

const shifted_value = @slic begin
    delta ~ normal(0.0, 1.0)
    return x + delta
end
function shifted_term end
function _sb_submodel_rhs!(stmts, data, target::Symbol, ::typeof(shifted_term), rhs)
    column = only(getargs(rhs))
    key = name(column)
    data[key] = parent(parent(column))
    push!(stmts, :($target ~ $shifted_value(; x=$key)))
    :claimed
end

# A caller-owned family: no BRM likelihood method or extension-module import.
@deffun begin
    @lpxf toy_normal_lpdf(y::vector[n], mu::real, sigma::real)::real =
        normal_lpdf(y, mu, sigma)
    toy_normal_lpdfs(y::vector[n], mu::real, sigma::real)::vector[n] =
        normal_lpdfs(y, mu, sigma)
    toy_normal_rng(vector[n], mu::real, sigma::real)::vector[n] = begin
        out::vector[n]
        for i in 1:n
            out[i] = normal_rng(mu, sigma)
        end
        out
    end
end

builder = @brm begin
    sigma ~ Exponential(1.0)
    mu ~ shifted_term(x)
    y ~ toy_normal(mu, sigma)
end
native_builder = @brm begin
    sigma ~ Exponential(1.0)
    mu ~ shifted_term(x)
    y .~ Normal.(mu, sigma)
end
end

const Consumer = ExternalStanConsumer
const BRM = BayesianRegressionModels
const BS = StanBlocks.BridgeStan
const training = (; x=0.4, y=[-0.2, 0.3, 0.9])
const direct = SBBRMI(Consumer.builder(training); mod=Consumer)
const direct_code = StanBlocks.stan_code(direct)

@testset "external term and direct custom family after extension extraction" begin
    @test Base.get_extension(BRM, :BayesianRegressionModelsStanBlocksExt) !== nothing
    @test Consumer._sb_submodel_rhs! === BRM._sb_submodel_rhs!
    @test occursin("toy_normal_lpdf", direct_code)
    @test occursin("toy_normal_lpdfs", direct_code)
    @test occursin("y_gen = toy_normal_vector_rng", direct_code)
    @test StanBlocks.stanc_check(direct_code; warn_pedantic=false).ok
    @test BRM.stan_data(direct)[:x] == training.x
    replay = reprocess(direct, (; x=1.2, y=[0.1, 0.2, 0.8]))
    @test StanBlocks.stan_code(replay) == direct_code
    @test BRM.stan_data(replay)[:x] == training.x
    replay = reprocess(direct, (; x=1.2, y=[0.1, 0.2, 0.8]); freeze_constants=false)
    @test StanBlocks.stan_code(replay) == direct_code
    @test BRM.stan_data(replay)[:x] == 1.2
    @test BRM.stan_data(direct)[:x] == training.x
end

# Historical forwarding methods are private. This comparison proves that
# removing one which only emits the family's own name changes no program/data.
# The counter ensures this is a real before/after dispatch comparison.
@eval Consumer begin
    import BayesianRegressionModels: _sb_lik_family!, _sb_lik_stan!
    const legacy_calls = Ref(0)
    function _sb_lik_family!(stmts, target, ::typeof(toy_normal), args, data)
        legacy_calls[] += 1
        _sb_lik_stan!(stmts, target, :toy_normal, args, data)
    end
end

@testset "a redundant private family forwarder emits the same program" begin
    legacy = SBBRMI(Consumer.builder(training); mod=Consumer)
    @test Consumer.legacy_calls[] > 0
    @test StanBlocks.stan_code(legacy) == direct_code
    @test BRM.stan_data(legacy) == BRM.stan_data(direct)
end

@testset "custom scalar-location family preserves density, gradients and outputs" begin
    native = SBBRMI(Consumer.native_builder(training); mod=Consumer)
    problem = StanBlocks.stan_instantiate(direct.model)
    oracle = StanBlocks.stan_instantiate(native.model)
    @test LogDensityProblems.dimension(problem) == 2 # sigma and the term's delta
    @test BS.param_unc_names(problem.model) == BS.param_unc_names(oracle.model)
    for q in ([0.0, 0.0], [0.2, -0.4], [-0.5, 0.7])
        @test BS.log_density(problem.model, q; propto=false, jacobian=true) ≈
            BS.log_density(oracle.model, q; propto=false, jacobian=true)
        _, gradient = LogDensityProblems.logdensity_and_gradient(problem, q)
        _, reference = LogDensityProblems.logdensity_and_gradient(oracle, q)
        @test gradient ≈ reference
        names = BS.param_names(problem.model; include_tp=true, include_gq=true)
        values = BS.param_constrain(problem.model, q; include_tp=true,
            include_gq=true, rng=BS.StanRNG(problem.model, 412))
        pointwise = values[findall(n -> startswith(n, "y_likelihood."), names)]
        predicted = values[findall(n -> startswith(n, "y_gen."), names)]
        @test length(pointwise) == length(training.y)
        @test length(predicted) == length(training.y)
        @test all(isfinite, pointwise) && all(isfinite, predicted)
        sigma = values[only(findall(==("sigma"), names))]
        delta = values[only(findall(n -> occursin("delta", n), names))]
        @test pointwise ≈ logpdf.(Normal(training.x + delta, sigma), training.y)
    end
end

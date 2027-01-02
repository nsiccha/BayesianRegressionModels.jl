# test/generated_names.jl — the names of formula terms over expressions (snag
# `generated-coeffi-c98cc61c`, user decision `07y2wc6`).
#
# `zscale(log(w))` is `zscale_log_w` on every Julia build and in every process.
# The name used to hash the function object. A function of a module defined at
# run time is another object in every process, so two such modules holding the
# same source stand for two processes here. Public synthetic models only.
#
# Run: julia --project=test test/generated_names.jl
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test
using BayesianRegressionModels, Distributions, Statistics
using StanBlocks
using ReactiveKernels, ReactiveKernelsPPL
const BRM = BayesianRegressionModels

const FRAME = (; w=[1.0, 2.0, 4.0, 3.0, 5.5], v=[0.5, 1.5, 0.2, 0.7, 1.0],
    g=[1, 1, 2, 2, 2], age=[30.0, 45.0], y=[0.1, 0.4, 0.2, 0.9, 1.1])
const NEW = (; w=[1.5, 2.5], v=[0.3, 0.9], g=[1, 2], age=[30.0, 45.0], y=[0.0, 0.0])

stanc_ok(sb) = StanBlocks.stanc_check(StanBlocks.stan_code(sb); warn_pedantic=false).ok
labels(brmi) = popcoefnames(brmi, :mu)[2:end]

@testset "an expression is spelled in words" begin
    term_labels(term) = labels(brm(FRAME, quote
        sigma ~ Exponential(1)
        mu ~ 1 + $term
        y .~ Normal.(mu, sigma)
    end; mod=@__MODULE__))
    spelled(term) = only(term_labels(term))
    @test spelled(:(zscale(log(w)))) === :zscale_log_w
    @test spelled(:(standardize(log(w / 10 + 1)))) === :standardize_log_w_div_10_plus_1
    @test spelled(:(log(w))) === :log_w
    @test spelled(:(w / 10)) === :w_div_10
    @test spelled(:(w^2)) === :w_pow_2
    @test term_labels(:(w * v)) == [:w, :v, :int_w_x_v]
    @test spelled(:(protect(w * v))) === :protect_w_times_v
    @test spelled(:(center(w - 2.5))) === :center_w_minus_2_5
    @test spelled(:(exp(-w))) === :exp_minus_w
    @test spelled(:(1 / w)) === :expr_1_div_w
    @test spelled(:(zscale(log(w)) & v)) === :int_zscale_log_w_x_v
    # A term over one column keeps its name.
    @test spelled(:(zscale(w))) === :zscale_w
    @test spelled(:(standardize(age)[g])) === :standardize_age_g
    @test spelled(:(standardize(log(age))[g])) === :standardize_log_age_g
end

@testset "every spelled term builds on both backends" begin
    builder = @brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + w / 10 + v^2 + 1 / w + exp(-v) + zscale(log(w)) & v + standardize(log(age))[g]
        y .~ Normal.(mu, sigma)
    end
    sb = SBBRMI(builder(FRAME); mod=@__MODULE__)
    @test stanc_ok(sb)
    @test sb.data[:w_div_10] == FRAME.w ./ 10
    @test sb.data[:expr_1_div_w] == 1 ./ FRAME.w
    @test reprocess(sb, NEW).data[:v_pow_2] == NEW.v .^ 2
    @test RKBRMI(builder(FRAME)) isa RKBRMI
end

module FirstProcess
shrink(x) = x / (1 + x)
end
module SecondProcess
shrink(x) = x / (1 + x)
end
shrunk(shrink) = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + zscale(shrink(w)) + shrink(v)
    effect(mu, zscale_shrink_w) ~ Normal(0, 0.5)
    y .~ Normal.(mu, sigma)
end

@testset "the name does not depend on the function object" begin
    first_, second_ = shrunk(FirstProcess.shrink), shrunk(SecondProcess.shrink)
    @test hash(FirstProcess.shrink) != hash(SecondProcess.shrink)
    @test labels(first_(FRAME)) == labels(second_(FRAME)) == [:zscale_shrink_w, :shrink_v]
    a, b = SBBRMI(first_(FRAME); mod=@__MODULE__), SBBRMI(second_(FRAME); mod=@__MODULE__)
    @test StanBlocks.stan_code(a) == StanBlocks.stan_code(b)
    @test Set(keys(a.preproc)) == Set(keys(b.preproc))
    ra, rb = RKBRMI(first_(FRAME)), RKBRMI(second_(FRAME))
    @test [r.name for r in brm_transform_constants(ra)] ==
          [r.name for r in brm_transform_constants(rb)] == [:zscale_shrink_w]
    # A state exported by the one replays in the other.
    replay = RKBRMI(second_(NEW), brm_fitted_state(ra))
    @test brm_transform_constants(replay, :zscale_shrink_w) ==
          brm_transform_constants(ra, :zscale_shrink_w)
end

@testset "a function without a name gets a fixed code" begin
    unnamed(f) = only(labels((@brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + f(w)
        y .~ Normal.(mu, sigma)
    end)(FRAME)))
    a, b, c = unnamed(x -> x / (1 + x)), unnamed(x -> x / (1 + x)), unnamed(x -> x / (2 + x))
    @test a === b !== c
    @test occursin(r"^function_[0-9a-f]{8}_w$", String(a))
end

const SHARED = "would be named `zscale_log_w_div_10_plus_1`"
const TAKEN = "already uses `zscale_w` for a data column or a declaration"

@testset "a name that already means something else is refused" begin
    column = merge(FRAME, (; zscale_w=[9.0, 7.0, 8.0, 6.0, 5.0]))
    for builder in (
            (@brm begin
                sigma ~ Exponential(1)
                mu ~ 1 + zscale(w) + zscale_w
                y .~ Normal.(mu, sigma)
            end),
            (@brm begin
                sigma ~ Exponential(1)
                mu ~ 1 + zscale_w + zscale(w)
                y .~ Normal.(mu, sigma)
            end))
        @test_throws TAKEN SBBRMI(builder(column); mod=@__MODULE__)
        @test_throws "collides with raw column `zscale_w`" RKBRMI(builder(column))
    end
    # A column the model does not read takes no name.
    free = @brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + zscale(w)
        y .~ Normal.(mu, sigma)
    end
    @test stanc_ok(SBBRMI(free(column); mod=@__MODULE__))
    @test RKBRMI(free(column)) isa RKBRMI

    parameter = @brm begin
        sigma ~ Exponential(1)
        zscale_w ~ Normal(0, 1)
        mu ~ 1 + zscale(w)
        y .~ Normal.(mu .+ zscale_w, sigma)
    end
    @test_throws TAKEN SBBRMI(parameter(FRAME); mod=@__MODULE__)
    @test_throws TAKEN RKBRMI(parameter(FRAME))

    # `log_w = log.(w)` beside the term `log(w)`, with the assignment read in
    # the likelihood or as a term.
    for assigned in (
            (@brm begin
                log_w = log.(w)
                sigma ~ Exponential(1)
                mu ~ 1 + log(w)
                y .~ Normal.(mu .+ log_w, sigma)
            end),
            (@brm begin
                log_w = log.(w)
                sigma ~ Exponential(1)
                mu ~ 1 + log_w + log(w)
                y .~ Normal.(mu, sigma)
            end))
        @test_throws "rename" SBBRMI(assigned(FRAME); mod=@__MODULE__)
        @test_throws "rename" RKBRMI(assigned(FRAME))
    end
    # Without such a term the assignment keeps its name.
    assignment = @brm begin
        log_w = log.(w)
        sigma ~ Exponential(1)
        mu ~ 1 + w
        y .~ Normal.(mu .+ log_w, sigma)
    end
    @test stanc_ok(SBBRMI(assignment(FRAME); mod=@__MODULE__))
    @test RKBRMI(assignment(FRAME)) isa RKBRMI
end

@testset "two expressions of one spelling are refused, one shared term is not" begin
    across = @brm begin
        log(sigma) ~ 1 + zscale(log(w / 10 + 1))
        mu ~ 1 + zscale(log(w) / 10 + 1)
        y .~ Normal.(mu, sigma)
    end
    @test_throws SHARED SBBRMI(across(FRAME); mod=@__MODULE__)
    @test_throws SHARED RKBRMI(across(FRAME))

    # The same term in two predictors is one column, on RKBRMI also when the term
    # stages an intermediate value.
    shared = @brm begin
        log(sigma) ~ 1 + zscale(log(w)) + log(v) + zscale(w) & v + zscale(log(v)) & log(w)
        mu ~ 1 + zscale(log(w)) + log(v) + zscale(w) & v + zscale(log(v)) & log(w)
        y .~ Normal.(mu, sigma)
    end
    @test stanc_ok(SBBRMI(shared(FRAME); mod=@__MODULE__))
    @test [r.name for r in brm_transform_constants(RKBRMI(shared(FRAME)))] ==
          [:zscale_log_v, :zscale_log_w, :zscale_w]
end

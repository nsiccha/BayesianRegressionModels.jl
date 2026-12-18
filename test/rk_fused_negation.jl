# RUN: julia --project=test test/rk_fused_negation.jl
#
# RKBRMI writes a model value's unary negation as the broadcast `(-).(x)`, so
# it fuses with the dotted calls around it: `exp.(-exp.(v))` computes
# `exp(-exp(v[i]))` entry by entry. Before 0.3.17 it wrote `-x`, a separate
# array, which ReactiveKernels computes as a value of its own. The derivative
# of each piece then multiplies the overflowing `exp(v)` by the underflowed
# `exp(-exp(v))`, so the gradient was NaN wherever `exp(v)` overflows, though
# the model's density is finite and smooth there. Enzyme's stable derivative of
# `exp(-exp(x))` applies where it sees the composition (Enzyme snag
# `differentiate-m-c8094039`); BRM snag `saturated-expone-1cd0597f` found it
# lost on the model-scope spelling. test/laplace_mode_overflow.jl checks the
# sparse Laplace on the same model.
using Test, BayesianRegressionModels, Distributions, LogDensityProblems
using ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))

const SATURATED = @brm begin
    shift ~ Normal(0, 1)
    field[1:n] .~ Normal.(0, 1)
    prediction = exp.(-exp.(shift .+ baseline .+ field[idx]))
    y .~ Normal.(prediction, noise)
end
const SATURATED_DATA = (; n=2, idx=[1, 2], baseline=[-10.0, 0.0], y=[0.0, 0.4],
    noise=[0.05, 0.2])
const FUSED_AD = AutoEnzyme(; mode=Enzyme.Reverse)

# The model's log density, written out: coordinates are `shift`, `field.1`, `field.2`.
function saturated_density(u)
    (; baseline, y, noise) = SATURATED_DATA
    shift, field = u[1], u[2:3]
    logpdf(Normal(), shift) + sum(logpdf.(Normal(), field)) +
        sum(logpdf.(Normal.(exp.(-exp.(shift .+ baseline .+ field)), noise), y))
end

strip_lines(x) = x
strip_lines(x::Expr) = Expr(x.head, Any[strip_lines(a) for a in x.args if !(a isa LineNumberNode)]...)

@stestset "a model value's negation fuses with the dotted calls around it" begin
    rk = RKBRMI(SATURATED(SATURATED_DATA))
    @test BRM._rk_layout_coordinate_names(rk) == [:shift, Symbol("field.1"), Symbol("field.2")]
    main = rkppl_source(rk; part=:main)
    @test occursin("prediction = exp.((-).(exp.(shift .+ baseline .+ field[idx])))", main)
    # The printed program parses back to the one RKBRMI runs.
    parsed = Meta.parse("begin\n" * main * "\nend")
    @test isequal(strip_lines(BRM._brm_normalize_docs(parsed)),
        strip_lines(BRM._brm_normalize_docs(BRM._rk_retained_program(rk).main)))

    problem = rk_logdensity_problem(rk; ad_backend=FUSED_AD)
    # Where nothing saturates, the density and its gradient are the model's.
    u = [0.1, 0.2, -0.3]
    value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
    @test value ≈ saturated_density(u)
    eps = 1e-6
    fd = [(saturated_density(u .+ eps .* (1:3 .== k)) -
           saturated_density(u .- eps .* (1:3 .== k))) / 2eps for k in 1:3]
    @test gradient ≈ fd rtol=1e-6
    # At shift 1000 `exp(shift + …)` overflows and both means round to zero:
    # the observations are constant, and only the priors' scores remain.
    u = [1000.0, 0.3, -0.2]
    value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
    @test value ≈ saturated_density(u)
    @test gradient == [-1000.0, -0.3, 0.2]
end

@stestset "a fitted state written with the earlier `-x` replays as `(-).(x)`" begin
    rk = RKBRMI(SATURATED(SATURATED_DATA))
    state = brm_fitted_state(rk)
    # Before 0.3.17 the statement read `exp.(-(exp.(…)))`; nothing else differed.
    unfuse(x) = x
    unfuse(x::Expr) = Meta.isexpr(x, :., 2) && x.args[1] === :- &&
            Meta.isexpr(x.args[2], :tuple, 1) ?
        Expr(:call, :-, unfuse(only(x.args[2].args))) : Expr(x.head, map(unfuse, x.args)...)
    earlier(s) = startswith(s, "statement: ") ?
        "statement: " * BRM._rk_program_text(unfuse(Meta.parse(chopprefix(s, "statement: ")))) : s
    program = map(earlier, state.program)
    @test setdiff(program, state.program) ==
        ["statement: prediction = exp.(-(exp.((shift .+ baseline) .+ field[idx])))"]
    replay = RKBRMI(SATURATED(SATURATED_DATA), BRM._rk_with_fitted_program(state, program))
    @test brm_fitted_state(replay).program == state.program
    u = [0.4, -0.1, 0.7]
    @test LogDensityProblems.logdensity(rk_logdensity_problem(replay; ad_backend=FUSED_AD), u) ==
        LogDensityProblems.logdensity(rk_logdensity_problem(rk; ad_backend=FUSED_AD), u)
    # Any other change of the statement is still a different program, which the
    # replay refuses: the fit's draws apply only where the program is the fit's.
    other = map(s -> replace(s, "exp.((-).(exp." => "exp.((-).(log."), state.program)
    @test other != state.program
    @test_throws "emits this model differently from this one" RKBRMI(
        SATURATED(SATURATED_DATA), BRM._rk_with_fitted_program(state, other))
end

# A negation written inside the response itself, over a formula predictor. The
# response's arguments are lowered apart from model values, and ReactiveKernelsPPL
# before 0.2.70 refused `(-).(eta)` there, so these models did not build from 0.3.17 on
# although the same model with the value named first did.
const RESPONSE_DATA = (; x=[-1.0, 0.0, 1.0, 2.0], w=28.0, t=[3.0, 8.0, 9.0, 2.0],
    hi=[4.5, 9.5, 10.5, 3.5], b=[0, 1, 1, 0])
const RESPONSE_NEGATIONS = let (; w, t, hi, b) = RESPONSE_DATA
    [
        "exponential scale" => ((@brm begin
            eta ~ 1 + x
            t .~ Exponential.(w .* exp.(-eta))
        end), eta -> sum(logpdf.(Exponential.(w .* exp.(-eta)), t))),
        "interval-censored exponential scale" => ((@brm begin
            eta ~ 1 + x
            t .~ interval_censored.(Exponential.(w .* exp.(-eta)), hi)
        end), eta -> sum(log.(cdf.(Exponential.(w .* exp.(-eta)), hi) .-
            cdf.(Exponential.(w .* exp.(-eta)), t)))),
        "normal location" => ((@brm begin
            eta ~ 1 + x
            t .~ Normal.(exp.(-eta), 1.0)
        end), eta -> sum(logpdf.(Normal.(exp.(-eta), 1.0), t))),
        "complementary log-log probability" => ((@brm begin
            eta ~ 1 + x
            b .~ Bernoulli.(-expm1.(-exp.(eta)))
        end), eta -> sum(logpdf.(Bernoulli.(-expm1.(-exp.(eta))), b))),
        "normal location, nested" => ((@brm begin
            eta ~ 1 + x
            t .~ Normal.(exp.(-exp.(eta)), 1.0)
        end), eta -> sum(logpdf.(Normal.(exp.(-exp.(eta)), 1.0), t))),
    ]
end

# Both coefficients of `eta ~ 1 + x` have the default standard normal prior.
response_density(loglikelihood, u) =
    sum(logpdf.(Normal(), u)) + loglikelihood(u[1] .+ u[2] .* RESPONSE_DATA.x)

@stestset "a response negates a model value inline" begin
    @testset "$name" for (name, (model, loglikelihood)) in RESPONSE_NEGATIONS
        rk = RKBRMI(model(RESPONSE_DATA))
        @test occursin("(-).(", rkppl_source(rk; part=:main))
        problem = rk_logdensity_problem(rk; ad_backend=FUSED_AD)
        for u in ([0.2, -0.3], [-0.4, 0.1])
            value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
            @test value ≈ response_density(loglikelihood, u)
            eps = 1e-6
            fd = [(response_density(loglikelihood, u .+ eps .* (1:2 .== k)) -
                   response_density(loglikelihood, u .- eps .* (1:2 .== k))) / 2eps for k in 1:2]
            @test gradient ≈ fd rtol=1e-6
        end
    end
end

@stestset "a response's inline `exp.(-exp.(eta))` keeps a finite gradient" begin
    rk = RKBRMI((@brm begin
        eta ~ 1 + x
        t .~ Normal.(exp.(-exp.(eta)), 1.0)
    end)(RESPONSE_DATA))
    problem = rk_logdensity_problem(rk; ad_backend=FUSED_AD)
    # `exp(1000 + …)` overflows in every row and every mean rounds to zero: only
    # the priors' scores remain.
    u = [1000.0, 0.5]
    value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
    @test value ≈ sum(logpdf.(Normal(), u)) + sum(logpdf.(Normal(), RESPONSE_DATA.t))
    @test gradient == [-1000.0, -0.5]
end

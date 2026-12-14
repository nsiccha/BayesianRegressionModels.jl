# RUN: julia --project=test test/rk_fused_negation.jl
#
# RKBRMI writes a model value's unary negation as the broadcast `(-).(x)`, so
# it fuses with the dotted calls around it: `exp.(-exp.(v))` computes
# `exp(-exp(v[i]))` entry by entry. Through 0.3.7 it wrote `-x`, a separate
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
    # Through 0.3.7 the statement read `exp.(-(exp.(…)))`; nothing else differed.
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

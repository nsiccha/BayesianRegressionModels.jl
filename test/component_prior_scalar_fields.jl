# A component's prior may compute an argument from a scalar data input
# (`LogNormal(log(entry.guess), 1)`). RKBRMI reads the input by name there, as it
# does a bare one, so one program serves every value (user principle `0ikeidi`).
# It formerly wrote the computed number into the program: the members of a
# record collection with different values then had different programs, which was
# refused (snag `rkbrmi-on-a-reco-b90735f3`).
#
# Oracles: the density and gradient of each model from Distributions alone, and
# the program text across values. A fitted state saved with the number in its
# program replays as this BRM's own export does; its text below is the one BRM
# 0.3.47 exported.
#
# Run: julia --startup-file=no --project=test test/component_prior_scalar_fields.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module ComponentPriorScalarFields
using BayesianRegressionModels, Distributions
@brm function bare(entry); scale ~ LogNormal(entry.guess, 1); return scale; end
@brm function called(entry); scale ~ LogNormal(log(entry.guess), 1); return scale; end
@brm function doubled(entry); scale ~ LogNormal(2 * entry.guess, 1); return scale; end
@brm function named(entry); m = log(entry.guess); scale ~ LogNormal(m, 1); return scale; end
@brm function bounded(entry); scale ~ Normal(0, 1; lower=log(entry.guess)); return scale; end
@brm function cut(entry); scale ~ truncated(Normal(0, 1); lower=log(entry.guess)); return scale; end
@brm function uniform(entry); scale ~ Uniform(0, 2 * entry.guess); return scale; end
@brm function live(entry)
    a ~ Normal(0, 1)
    scale ~ LogNormal(a + log(entry.guess), 1)
    return scale
end
@brm function livecut(entry)
    a ~ Normal(0, 1)
    scale ~ truncated(Normal(0, 1); lower=a + log(entry.guess))
    return scale
end
@brm function elements(entry); z[1:2] .~ Normal.(log(entry.guess), 1); return sum(z); end
@brm function plain(g); scale ~ LogNormal(log(g), 1); return scale; end
members(component) = brm(Expr(:block,
    Expr(:for, :(entry = records), Expr(:block, :(blocks[entry.id] ~ $component(entry)))),
    :(y .~ Normal.(blocks, 1))); mod=@__MODULE__)
single(argument) = brm(quote
    s ~ plain($argument)
    y .~ Normal.(0, s)
end; mod=@__MODULE__)
end
const CPS = ComponentPriorScalarFields

const Y = [0.1, 0.2]
record_data(a, b) = (; y=Y, records=[(id=:a, guess=a), (id=:b, guess=b)])
single_data(g) = (; y=Y, guess=g)
program(rk) = BRM._rk_program_statements(BRM._rk_emit_ast(rk.plan))
observed(scale) = sum(logpdf.(Normal.(scale, 1), Y))

# Each member's value and log Jacobian at its coordinate, then its prior.
positive(u) = (exp(u), u)
above(lo) = u -> (lo + exp(u), u)
within(lo, hi) = u -> (uniform_value(u, lo, hi), uniform_logjac(u, lo, hi))
function member_density(transform, prior, guesses)
    u -> begin
        parts = [transform(g)(x) for (g, x) in zip(guesses, u)]
        sum(logpdf(prior(g), value) + jacobian for (g, (value, jacobian)) in zip(guesses, parts)) +
            observed(first.(parts))
    end
end
# `Normal(0, 1; lower)` keeps the family's density, `truncated` renormalizes it.
const MEMBER_FORMS = (
    bare = (_ -> positive, g -> LogNormal(g, 1)),
    called = (_ -> positive, g -> LogNormal(log(g), 1)),
    doubled = (_ -> positive, g -> LogNormal(2g, 1)),
    named = (_ -> positive, g -> LogNormal(log(g), 1)),
    bounded = (g -> above(log(g)), _ -> Normal(0, 1)),
    cut = (g -> above(log(g)), g -> truncated(Normal(0, 1); lower=log(g))),
    uniform = (g -> within(0, 2g), g -> Uniform(0, 2g)))

@stestset "members with different values share one program" begin
    for (form, (transform, prior)) in pairs(MEMBER_FORMS)
        @testset "$form" begin
            backends = map(((0.5, 2.0), (3.0, 0.25), (0.5, 0.5))) do guesses
                rk, problem = consumer_problem(CPS.members(form)(record_data(guesses...)))
                check_consumer_point(problem, [0.3, -0.4], member_density(transform, prior, guesses))
                rk
            end
            @test allequal(map(program, backends))
        end
    end
    # A prior that also reads a parameter, in its argument and in its bound.
    for (form, value, prior) in (
            (:live, (_, u) -> exp(u), shift -> LogNormal(shift, 1)),
            (:livecut, (shift, u) -> shift + exp(u), shift -> truncated(Normal(0, 1); lower=shift)))
        @testset "$form" begin
            backends = map(((0.5, 2.0), (3.0, 0.25))) do guesses
                rk, problem = consumer_problem(CPS.members(form)(record_data(guesses...)))
                names = string.(coordinate_names(rk.model.layout))
                a, scale = findall(contains(r"\ba\b"), names), findall(contains("scale"), names)
                @test length(a) == length(scale) == 2
                check_consumer_point(problem, [0.3, -0.4, 0.2, 0.1], function (u)
                    shifts = u[a] .+ log.(guesses)
                    scales = value.(shifts, u[scale])
                    sum(logpdf.(Normal(0, 1), u[a])) + observed(scales) +
                        sum(logpdf.(prior.(shifts), scales)) + sum(u[scale])
                end)
                rk
            end
            @test allequal(map(program, backends))
        end
    end
    # An elementwise prior: each member has two elements and returns their sum.
    @testset "elements" begin
        backends = map(((0.5, 2.0), (3.0, 0.25))) do guesses
            rk, problem = consumer_problem(CPS.members(:elements)(record_data(guesses...)))
            @test rk.model.layout.total == 4
            # Coordinates 1:2 are the first member's elements, 3:4 the second's.
            check_consumer_point(problem, [0.3, -0.4, 0.2, 0.1], function (u)
                z = (u[1:2], u[3:4])
                sum(sum(logpdf.(Normal(log(g), 1), x)) for (g, x) in zip(guesses, z)) +
                    observed(sum.(z))
            end)
            rk
        end
        @test allequal(map(program, backends))
    end
end

@stestset "a component on its own reads its scalar input" begin
    density(g) = u -> logpdf(LogNormal(log(g), 1), exp(only(u))) + only(u) +
        sum(logpdf.(Normal(0, exp(only(u))), Y))
    backends = map((0.5, 2.0)) do g
        rk, problem = consumer_problem(CPS.single(:guess)(single_data(g)))
        check_consumer_point(problem, [0.3], density(g))
        rk
    end
    @test allequal(map(program, backends))
    # A literal argument is the call's, not the component's: one definition.
    literal, problem = consumer_problem(CPS.single(0.5)(single_data(0.5)))
    check_consumer_point(problem, [0.3], density(0.5))
    definitions(rk) = filter(startswith("definition: "), program(rk))
    @test definitions(literal) == definitions(first(backends))
    # A frozen replay still refuses a design that changes the prior.
    @test reprocess(first(backends), single_data(0.5)) isa RKBRMI
    @test_throws "prior input: guess" reprocess(first(backends), single_data(0.7))
end

# A state of 0.3.47 is this BRM's with the number in the definition's prior, as
# that version exported it for a guess of 0.5 everywhere.
const SAVED_PRIORS = (
    plain = (CPS.single(:guess), single_data, "log(g)" => "-0.6931471805599453"),
    called = (CPS.members(:called), g -> record_data(g, g), "log(entry_guess)" => "-0.6931471805599453"),
    live = (CPS.members(:live), g -> record_data(g, g), "a + log(entry_guess)" => "a + log(0.5)"))
# Before 0.3.55 a saved program did not list the component inputs its priors read.
old_program(state, read, number) = [replace(line, read => number) for line in state.program
    if !startswith(line, "component prior input: ")]
with_program(state, program) = BRM.BRMFittedState(map(
    f -> f === :program ? program : getfield(state, f), fieldnames(BRM.BRMFittedState))...)
function refusal(f)
    try
        f()
        ""
    catch err
        sprint(showerror, err)
    end
end

@stestset "a state saved with the number in its program" begin
    for (name, (build, data, (read, number))) in pairs(SAVED_PRIORS)
        @testset "$name" begin
            design = data(0.5)
            fit = RKBRMI(build(design))
            state = brm_fitted_state(fit)
            respell(text) = with_program(state, old_program(state, read, text))
            saved = respell(number)
            @test count(splat(!=), zip(saved.program, state.program)) == 1
            replayed = RKBRMI(build(design), saved)
            @test isequal(rk_bound_data(replayed), rk_bound_data(RKBRMI(build(design), state)))
            @test coordinate_names(replayed.model.layout) == coordinate_names(fit.model.layout)
            @test brm_fitted_state(replayed).program == state.program
            u = [0.3 - 0.2i for i in eachindex(state.coordinates)]
            densities = map((replayed, fit)) do rk
                LogDensityProblems.logdensity_and_gradient(rk_logdensity_problem(rk;
                    ad_backend=AutoEnzyme(; mode=Enzyme.Reverse)), u)
            end
            @test first(densities) == last(densities)
            # Another number, in the program or from the design, is another prior.
            refused = "RK data-free replay: the new data changes the fitted RK program"
            @test occursin(refused, refusal(() -> RKBRMI(build(design), respell("0.25"))))
            @test occursin(refused, refusal(() -> RKBRMI(build(data(0.7)), saved)))
        end
    end
    # Members that differ have no such spelling: the replay's own refusal, not
    # the member comparison's.
    build, data, (read, number) = SAVED_PRIORS.called
    state = brm_fitted_state(RKBRMI(build(data(0.5))))
    saved = with_program(state, old_program(state, read, number))
    message = refusal(() -> RKBRMI(build(record_data(0.5, 2.0)), saved))
    @test occursin("RK data-free replay: the saved program lacks a component prior input", message)
    @test !occursin("different programs", message)
end

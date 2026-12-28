# test/rk_fitted_state_undotted_laws.jl — a fitted state of a model whose law has
# no dots over a vector, or reads a list of vectors, still opens.
#
# BRM 0.3.160 accepted `y .~ Normal.(loc, addprop(loc, a, b))` over a list of
# vectors, and `y[i] ~ Normal(loc[i], addprop(loc[i], a, b))` over a vector in a
# cell. Julia has neither law, and a back end of a new fit refuses them now. A fit
# that was stored with such a declaration opens with that declaration.
#
# `fitted_state_programs/undotted_laws_0.3.160.jls` holds complete exports of the
# models below from BRM 0.3.160 (9e094c8f). Regenerate it by running this file on
# that revision with `--write-fixture`. Compare the saved fits on new rows
# against the densities below and the corresponding dotted declarations.
# New fits follow Julia's scalar law rule (user decision 020nslb).
#
# A Stan fit has no stored form of its own. `stan_as_stored` builds one as BRM did
# before the refusal, and its replays are compared with those of the dotted model.
#
# Run: julia --startup-file=no --project=test test/rk_fitted_state_undotted_laws.jl
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using Serialization

module UndottedLaws
using BayesianRegressionModels, Distributions
over_list(d) = @brm d begin
    log_k ~ Normal(0, 1)
    a ~ Exponential(1)
    b ~ Exponential(1)
    @plate for i in eachindex(t)
        loc[i] = dose[i] .* exp.(-exp(log_k) .* t[i])
    end
    y .~ Normal.(loc - reference, addprop(loc, a, b))
end
in_cell(d) = @brm d begin
    log_k ~ Normal(0, 1)
    a ~ Exponential(1)
    b ~ Exponential(1)
    @plate for i in eachindex(t)
        loc[i] = dose[i] .* exp.(-exp(log_k) .* t[i])
        y[i] ~ Normal(loc[i], addprop(loc[i], a, b))
    end
end
in_cell_dotted(d) = @brm d begin
    log_k ~ Normal(0, 1)
    a ~ Exponential(1)
    b ~ Exponential(1)
    @plate for i in eachindex(t)
        loc[i] = dose[i] .* exp.(-exp(log_k) .* t[i])
        y[i] .~ Normal.(loc[i], addprop(loc[i], a, b))
    end
end
by_subject(d) = @brm d begin
    log_k ~ 1 + (1 | subject)
    a ~ Exponential(1)
    b ~ Exponential(1)
    @plate for i in eachindex(log_k)
        loc[i] = dose[i] .* exp.(-exp(log_k[i]) .* t[i])
        y[i] ~ Normal(loc[i], addprop(loc[i], a, b))
    end
end
by_subject_dotted(d) = @brm d begin
    log_k ~ 1 + (1 | subject)
    a ~ Exponential(1)
    b ~ Exponential(1)
    @plate for i in eachindex(log_k)
        loc[i] = dose[i] .* exp.(-exp(log_k[i]) .* t[i])
        y[i] .~ Normal.(loc[i], addprop(loc[i], a, b))
    end
end
bounded(d) = @brm d begin
    log_k ~ Normal(0, 1)
    @plate for i in eachindex(t)
        loc[i] = dose[i] .* exp.(-exp(log_k) .* t[i])
        y[i] ~ censored(Normal(loc[i], 0.5); lower=lloq[i])
    end
end
bounded_dotted(d) = @brm d begin
    log_k ~ Normal(0, 1)
    @plate for i in eachindex(t)
        loc[i] = dose[i] .* exp.(-exp(log_k) .* t[i])
        y[i] .~ censored.(Normal.(loc[i], 0.5), lloq[i], nothing)
    end
end
end

# The lowest reading of a subject is at its limit of quantification.
readings(lengths, subject=string.("s", eachindex(lengths))) = begin
    y = [[0.3 + 0.05 * mod1(j + k, 4) for k in 1:n] for (j, n) in enumerate(lengths)]
    (; subject, t=[[0.4k for k in 1:n] for n in lengths], dose=[1.0 + 0.2j for j in eachindex(lengths)], y,
        reference=[[0.01 * mod1(j + k, 3) for k in 1:n] for (j, n) in enumerate(lengths)],
        lloq=[fill(minimum(v), length(v)) for v in y])
end
const training = readings([3, 1, 4])
const fixture = joinpath(@__DIR__, "fitted_state_programs", "undotted_laws_0.3.160.jls")
const OLD = (; UndottedLaws.over_list, UndottedLaws.in_cell, UndottedLaws.bounded, UndottedLaws.by_subject)
const DOTTED = (; in_cell=UndottedLaws.in_cell_dotted, bounded=UndottedLaws.bounded_dotted,
    by_subject=UndottedLaws.by_subject_dotted)

if ARGS == ["--write-fixture"]
    @assert pkgversion(BayesianRegressionModels) == v"0.3.160"
    serialize(fixture, map(build -> brm_fitted_state(RKBRMI(build(training))), OLD))
    exit()
end

# Only a test run should register the test filter, which reads ARGS.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

curve(d, log_k) = [d.dose[j] .* exp.(-exp(log_k) .* d.t[j]) for j in eachindex(d.t)]
scales(a, b) = logpdf(Exponential(), a) + log(a) + logpdf(Exponential(), b) + log(b)
additive_proportional(d, shift) = (log_k, a, b) -> begin
    loc = curve(d, log_k)
    logpdf(Normal(), log_k) + scales(a, b) + sum(eachindex(d.y)) do j
        sum(logpdf.(Normal.(loc[j] .- shift[j], sqrt.(a^2 .+ (b .* loc[j]) .^ 2)), d.y[j]))
    end
end
left_censored(d) = log_k -> begin
    loc = curve(d, log_k)
    logpdf(Normal(), log_k) + sum(eachindex(d.y)) do j
        sum(y == l ? logcdf(Normal(m, 0.5), l) : logpdf(Normal(m, 0.5), y)
            for (m, y, l) in zip(loc[j], d.y[j], d.lloq[j]))
    end
end
no_shift(d) = map(zero, d.t)
const oracles = (;
    over_list=(d, u) -> additive_proportional(d, d.reference)(u.log_k, exp(u.a), exp(u.b)),
    in_cell=(d, u) -> additive_proportional(d, no_shift(d))(u.log_k, exp(u.a), exp(u.b)),
    bounded=(d, u) -> left_censored(d)(u.log_k))

@testset "a stored fit of `$name` opens, and a new fit is refused" for name in keys(oracles)
    build, state = OLD[name], deserialize(fixture)[name]
    @test_throws "Julia" RKBRMI(build(training))
    for rows in (training, readings([2, 1, 4, 2]))
        replay = RKBRMI(build(rows), state)
        names = Symbol.(BayesianRegressionModels._rk_layout_coordinate_names(replay))
        @test string.(names) == string.(state.coordinates)
        @test sort(names) == (name === :bounded ? [:log_k] : [:a, :b, :log_k])
        problem = rk_logdensity_problem(replay; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        n = length(names)
        shifted = n == 1 ? [-0.4] : collect(range(-0.4, 0.3; length=n))
        for u in (zeros(n), shifted)
            check_consumer_point(problem, u, v -> oracles[name](rows, NamedTuple{Tuple(names)}(Tuple(v))))
        end
        # The opened fit is stored again and opens again.
        again = RKBRMI(build(rows), brm_fitted_state(replay))
        @test isequal(rk_bound_data(again), rk_bound_data(replay))
    end
end

const newcomers = readings([2, 3], ["n1", "n2"])

@testset "the dotted cell `$name` is the stored model" for name in keys(DOTTED)
    state = deserialize(fixture)[name]
    opened, dotted = RKBRMI(OLD[name](training), state), RKBRMI(DOTTED[name](training), state)
    @test isequal(rk_bound_data(opened), rk_bound_data(dotted))
    @test brm_fitted_state(RKBRMI(DOTTED[name](training))).coordinates == state.coordinates
end

@testset "an opened fit replays onto new subjects" begin
    state = deserialize(fixture).by_subject
    onto(build) = reprocess(RKBRMI(build(training), state), newcomers; resample_groups=:subject)
    old, dotted = onto(UndottedLaws.by_subject), onto(UndottedLaws.by_subject_dotted)
    @test isequal(rk_bound_data(old), rk_bound_data(dotted))
    @test coordinate_names(old.model.layout) == coordinate_names(dotted.model.layout)
end

stan_as_stored(f) = BayesianRegressionModels._brm_with_stan_replay(f)
same_stan(a, b) = stan_code(a) == stan_code(b) && isequal(stan_data(a), stan_data(b))

@testset "a Stan fit of `$name` replays, and a new fit is refused" for name in keys(DOTTED)
    old, new = OLD[name], DOTTED[name]
    backend(build, rows) = SBBRMI(build(rows); mod=UndottedLaws)
    @test_throws "Julia has no `Normal`" backend(old, training)
    stored, dotted = stan_as_stored(() -> backend(old, training)), backend(new, training)
    @test same_stan(stored, dotted)
    rows = readings([2, 1, 4])
    @test same_stan(reprocess(stored, rows), reprocess(dotted, rows))
    if name === :by_subject
        onto(sb; kw...) = reprocess(sb, newcomers; resample_groups=:subject, kw...)
        @test same_stan(onto(stored), onto(dotted))
        # Fitted anew on the new rows, it is a new fit.
        @test_throws "Julia has no `Normal`" onto(stored; freeze_constants=false)
        plan(build) = generative_plan(build, training; mod=UndottedLaws)
        old_plan = stan_as_stored(() -> plan(old))
        @test stan_code(generative_plan(old_plan, newcomers).model) ==
            stan_code(generative_plan(plan(new), newcomers).model)
    end
    # A replay does not open the door for the next new fit.
    @test_throws "Julia has no `Normal`" backend(old, training)
end

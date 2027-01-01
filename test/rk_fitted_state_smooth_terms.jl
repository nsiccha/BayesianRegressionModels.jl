# test/rk_fitted_state_smooth_terms.jl — a fitted state exported before 0.2.441
# from a model with smooth terms replays on this BRM.
#
# 0.2.441 rewrote the program RKBRMI emits for smooth terms: a predictor that is
# one smooth term gives the term its name, an `hsgp` term is two statements over
# one fitted value (`<id>_basis`) where it was five over three, its settings are
# inputs of their own, and each graph is written once for any number of axes
# (src/rk_smooth_program.jl). That is no rewrite of single statements, so
# `_rk_stored_statement` cannot bridge it. BRM plans and emits the older
# spelling again instead, compares it whole with the stored program, and
# converts the state (src/rk_smooth_replay.jl).
#
# `fitted_state_programs/smooth_terms_0.2.424.jls` holds complete format-2
# exports of the models below from BRM 0.2.424 (3dfa94d1), the release before
# the rewrite. Regenerate it by running that revision's test file with
# `--write-fixture`. Oracle: each replays, its converted state is the state this
# BRM exports from the same fit, value for value up to rounding (`same_value`),
# and the replay has the fit's density on the training rows and the training
# fit's replay on new rows.
#
# Run: julia --startup-file=no --project=test test/rk_fitted_state_smooth_terms.jl

using Test, Serialization, Distributions, BayesianRegressionModels
using ReactiveKernels, ReactiveKernelsPPL
const BRM = BayesianRegressionModels
const fixture = joinpath(@__DIR__, "fitted_state_programs", "smooth_terms_0.2.424.jls")

const N = 30
const DATA = (;
    t = [0.3 * j for j in 1:N],
    x = [sin(1.3 * j) for j in 1:N],
    z = [0.8 * cos(0.37 * j) for j in 1:N],
    east = [1.2 * cos(0.9 * j) for j in 1:N],
    north = [1.1 * sin(0.4 * j) for j in 1:N],
    month = Float64[mod1(j, 12) for j in 1:N],
    g = repeat(["a", "b", "c"], N ÷ 3),
    subject = repeat(["s1", "s2", "s3", "s4", "s5"]; inner = N ÷ 5),
    keep = [j % 4 != 0 for j in 1:N],
    pos = [mod1(3j, N) for j in 1:N],
    trials = fill(25, N),
    hits = [mod(7j, 19) + 2 for j in 1:N],
    y = [0.4 * sin(2.1 * j) + 0.1 * j / N + 1.5 for j in 1:N],
    k2 = (4, 3), box2 = ((-1.6, 1.6), (-1.5, 1.5)),
    k3 = (3, 2, 2), box3 = ((-1.6, 1.6), (-1.5, 1.5), (-1.2, 1.2)),
    harmonics = 3, months = 12.0, phi_location = 3.0, phi_scale = 1.5,
    # one location per level of `g`
    sx = [0.0, 0.5, 1.0], sy = [1.0, 0.25, 0.6])

const MODELS = Dict{Symbol,Any}()
# An automatic interval, in a sum.
MODELS[:interval] = @brm begin
    mu ~ 1 + x + hsgp(t; k=5)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
# A predictor that is the term alone: the term takes its name.
MODELS[:one_term_fixed_two_axes] = @brm begin
    mu ~ 0 + hsgp(x, z; k=k2, domain=box2, iso=false)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
MODELS[:linear_projection] = @brm begin
    mu ~ 1 + t + hsgp(t; k=5, orthogonal_to=:linear)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
MODELS[:clamped] = @brm begin
    mu ~ 1 + hsgp(t; k=4, extrapolate=:clamp)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
MODELS[:anchored_one_term] = @brm begin
    mu ~ 0 + hsgp(t; k=4, anchor=1.0)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
MODELS[:masked_intercept_projection] = @brm begin
    mu ~ 1 + hsgp(t; k=4, rows=keep, orthogonal_to=:intercept)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
MODELS[:periodic_anchored_masked] = @brm begin
    mu ~ 0 + hsgp(month; k=harmonics, cov=:periodic, period=months, anchor=3.0, rows=keep)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
# Groups: one projection per level over two axes, and a per-level linear one.
MODELS[:by_group_two_axes_intercept] = @brm begin
    mu ~ 1 + hsgp(x, z; k=(3, 3), by=g, orthogonal_to=:intercept)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
MODELS[:by_group_linear] = @brm begin
    mu ~ 1 + x + hsgp(x; k=4, by=g, orthogonal_to=:linear)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
MODELS[:hyper_by_group] = @brm begin
    mu ~ 1 + hsgp(t; k=3, by=g)
    log(length_scale(hsgp(t))) ~ 1 + (1 | g)
    log(sd(hsgp(t))) ~ 1 + (1 | g)
    y .~ Normal.(mu, 1)
end
# A coordinate field: the planner keys its level map by the term's name.
MODELS[:coordinate_field_one_term] = @brm begin
    mu ~ 0 + hsgp(t; k=4, by=g, cor=multigroup((sx, sy), 2.0; k=2))
    length_scale(mu, hsgp(t)) = 0.8
    sd(mu, hsgp(t)) = 0.7
    y .~ Normal.(mu, 1.0)
end
# Two predictors, each a sum that holds a term over the same axis.
MODELS[:repeat_in_sums] = @brm begin
    mu ~ 1 + x + hsgp(t; k=4)
    log(err) ~ 1 + hsgp(t; k=3)
    y .~ Normal.(mu, err)
end
# A one-term tensor spline beside another over the same axes.
MODELS[:tensor_spline_one_term_and_repeat] = @brm begin
    surface ~ 0 + t2(x, z)
    log(err) ~ 1 + t2(x, z)
    mu = 1.5 .+ surface
    y .~ Normal.(mu, err)
end
# Fields over space and space-time with a seasonal wave: three one-term
# predictors over the same two axes, a three-axis anisotropic one, and a sum of
# a periodic and a trend term.
MODELS[:fields] = @brm begin
    place ~ 0 + hsgp(east, north; k=k2, domain=box2, orthogonal_to=:intercept) + (1 | subject)
    season_cos ~ 0 + hsgp(east, north; k=k2, domain=box2, orthogonal_to=:intercept)
    season_sin ~ 0 + hsgp(east, north; k=k2, domain=box2, orthogonal_to=:intercept)
    change ~ 0 + hsgp(east, north, z; iso=false, k=k3, domain=box3, orthogonal_to=:intercept)
    when ~ 1 + hsgp(month; k=harmonics, cov=:periodic, period=months) + hsgp(t; k=4)
    wave_cos = cos.(2π .* month ./ months)
    wave_sin = sin.(2π .* month ./ months)
    season = season_cos[pos] .* wave_cos + season_sin[pos] .* wave_sin
    p = logistic.(when + place[pos] + season + change[pos])
    phi ~ LogNormal(phi_location, phi_scale)
    hits .~ BetaBinomial2.(trials, p, phi)
end

if ARGS == ["--write-fixture"]
    @assert pkgversion(BRM) == v"0.2.424"
    # One model at a time, so an interrupted run continues where it stopped.
    states = isfile(fixture) ? deserialize(fixture) : Dict{Symbol,Any}()
    for (name, build) in MODELS
        haskey(states, name) && continue
        states[name] = brm_fitted_state(RKBRMI(build(DATA)))
        serialize(fixture, states)
    end
    exit()
end

# After the fixture writer: the filter reads every argument as a testset name.
include(joinpath(@__DIR__, "testset_filter.jl"))
const STATES = deserialize(fixture)

# The file's numbers were computed on the machine that wrote it, and this BRM's
# on the one that runs the test. Projections and spline bases go through BLAS and
# LAPACK, whose last digits depend on the processor, so floating-point numbers
# agree up to rounding, relative to their array. Types, shapes and everything
# else agree exactly.
const ROUNDING = 1e-12
close_numbers(a, b) = isapprox(a, b; rtol=ROUNDING, nans=true)
same_value(a, b) = typeof(a) == typeof(b) && isequal(a, b)
same_value(a::Tuple, b::Tuple) = length(a) == length(b) && all(splat(same_value), zip(a, b))
same_value(a::AbstractFloat, b::AbstractFloat) = typeof(a) == typeof(b) && close_numbers(a, b)
same_value(a::AbstractArray, b::AbstractArray) = typeof(a) == typeof(b) && axes(a) == axes(b) &&
    (eltype(a) <: AbstractFloat ? close_numbers(a, b) : all(splat(same_value), zip(a, b)))
density(rk, u) = Base.invokelatest(
    prepare_query(rk.model, rk_bound_plan(rk), :sampler), u)
# A state as `state` with another stored program.
with_program(state, program) = BRM.BRMFittedState(map(f -> f === :program ? program :
    getfield(state, f), fieldnames(BRM.BRMFittedState))...)
# Rows `rows` of the training data: a design with fewer rows that keeps every
# column's meaning (`pos` indexes the rows, so it follows them).
function rows_of(data, rows)
    position = Dict(row => i for (i, row) in enumerate(rows))
    NamedTuple{keys(data)}(map(keys(data)) do name
        value = data[name]
        value isa AbstractVector && length(value) == N || return value
        name === :pos ? [get(position, value[row], 1) for row in rows] : value[rows]
    end)
end

@stestset "stored and computed values agree up to rounding only" begin
    value = ([1, 2], [0.5, -3.0], [[1.0, 2.0], [4.0]])
    @test same_value(value, ([1, 2], [0.5, prevfloat(-3.0)], [[1.0, nextfloat(2.0)], [4.0]]))
    # A change of a millionth, another integer, type, shape or length is another value.
    for other in (([1, 2], [0.5, -3.0], [[1.0, 2.0], [4.0 * (1 + 1e-6)]]),
            ([1, 3], [0.5, -3.0], [[1.0, 2.0], [4.0]]),
            ([1.0, 2.0], [0.5, -3.0], [[1.0, 2.0], [4.0]]),
            ([1, 2], [0.5 -3.0], [[1.0, 2.0], [4.0]]),
            ([1, 2], [0.5, -3.0], [[1.0, 2.0]]),
            ([1, 2], [0.5, -3.0]))
        @test !same_value(value, other)
    end
end

@stestset "a state exported before 0.2.441 replays as this BRM's own export" begin
    # Positive control: the fixture holds every model, in the older spelling.
    @test sort!(collect(keys(STATES))) == sort!(collect(keys(MODELS)))
    for (name, build) in MODELS
        old = STATES[name]
        fit = RKBRMI(build(DATA))
        current = brm_fitted_state(fit)
        @test old.format == current.format
        @test old.program != current.program
        replay = RKBRMI(build(DATA), old)
        converted = replay.fitted.state
        @test converted.declaration == current.declaration
        @test converted.program == current.program
        if name === :periodic_anchored_masked
            @test any(s -> occursin("ReactiveKernels.rk_logbesselix(", s), converted.program)
        end
        @test converted.coordinates == current.coordinates ==
            BRM._rk_layout_coordinate_names(replay)
        # The fitted values, regrouped and renamed, are the ones this BRM fits.
        @test keys(converted.fitted.values) == keys(current.fitted.values)
        for key in keys(current.fitted.values)
            @test same_value(converted.fitted.values[key], current.fitted.values[key])
        end
        @test converted.fitted.inputs == current.fitted.inputs
        @test converted.fit_inputs == current.fit_inputs
        @test converted.fitted_reads == current.fitted_reads
        @test converted.fit_twins == current.fit_twins
        @test Set(k for k in keys(converted.fits) if first(k) !== :brm_version) ==
              Set(k for k in keys(current.fits) if first(k) !== :brm_version)
        @test BRM._rk_fitted_state_version(converted) === nothing
        @test BRM._rk_fitted_state_version(current) == pkgversion(BRM)
        # The fit's density at a draw, on the training rows and from the state alone.
        u = collect(range(-0.2, 0.3; length=length(current.coordinates)))
        @test same_value(density(replay, u), density(fit, u))
        # New rows: the replay from the older state is the replay on the training fit.
        design = rows_of(DATA, 4:21)
        @test same_value(density(RKBRMI(build(design), old), u),
            density(reprocess(fit, design), u))
        # It exports again as this BRM's state.
        again = brm_fitted_state(replay)
        @test again.program == current.program
        @test BRM._rk_fitted_state_version(again) == pkgversion(BRM)
        @test all(key -> same_value(again.fitted.values[key], current.fitted.values[key]),
            keys(current.fitted.values))
    end
end

@stestset "the names an older state used are the ones the changelog lists" begin
    old, new = STATES[:fields], brm_fitted_state(RKBRMI(MODELS[:fields](DATA)))
    # A one-term predictor's coordinates were named for the term's axes, with a
    # serial on a repeat; now they have the predictor's name.
    @test Symbol("hsgp_east_north_2.rho_iso") in old.coordinates
    @test Symbol("season_cos.rho_iso") in new.coordinates
    @test !any(name -> startswith(string(name), "hsgp_east_north_"), new.coordinates)
    # A term in a sum keeps its name.
    @test Symbol("hsgp_t.rho_iso") in old.coordinates && Symbol("hsgp_t.rho_iso") in new.coordinates
    # Three fitted values per term became one.
    @test haskey(old.fitted.values, :hsgp_t_fit) && haskey(old.fitted.values, :hsgp_t_modes)
    @test new.fitted.values.hsgp_t_basis isa Tuple{Vector{Int},Vector{Float64},Vector{Float64}}
    @test same_value(new.fitted.values.hsgp_t_basis[2:3],
        ([old.fitted.values.hsgp_t_fit[1]], [old.fitted.values.hsgp_t_fit[2]]))
    # A repeat in a sum was numbered; now it is named for its predictor.
    old, new = STATES[:repeat_in_sums], brm_fitted_state(RKBRMI(MODELS[:repeat_in_sums](DATA)))
    @test Symbol("hsgp_t_2.sigma") in old.coordinates
    @test Symbol("hsgp_log_err_t.sigma") in new.coordinates
end

@stestset "an older program is recognised whole" begin
    @test BRM._rk_explicit_declaration("μ = 1.5 .+ surface", "μ = 1.5 + surface")
    @test !BRM._rk_explicit_declaration("μ = 1.5 .+ surface", "μ = 15 + surface")
    @test !BRM._rk_explicit_declaration("μ = x.a", "μ = xa")
    @test !BRM._rk_explicit_declaration("μ = \".+\"", "μ = \"+\"")
    @test !BRM._rk_explicit_declaration("μ = helper.(x)", "μ = helper(x)")
    @test !BRM._rk_explicit_declaration("μ = x + a", "μ = x .+ a")
    old = STATES[:interval]
    # One statement that is neither spelling's: the state is refused, by the
    # current program's first differing statement.
    at = findfirst(statement -> occursin("brm_hsgp_fit_graph(t_fit", statement), old.program)
    @test at !== nothing
    tampered = with_program(old, [i == at ? replace(statement, "t_fit" => "x_fit") : statement
        for (i, statement) in enumerate(old.program)])
    @test_throws "emits this model differently" RKBRMI(MODELS[:interval](DATA), tampered)
    # The historical Bessel expression must also match, including its factor.
    periodic = STATES[:periodic_anchored_masked]
    changed = [replace(s, "log(2) + log(besselix(" => "log(3) + log(besselix(")
        for s in periodic.program]
    @test changed != periodic.program
    @test_throws "emits this model differently" RKBRMI(MODELS[:periodic_anchored_masked](DATA),
        with_program(periodic, changed))
    # Even with an identical stored program, only the newly explicit
    # broadcasts may differ in the declaration.
    for (name, change) in ((:interval, "Normal(" => "LogNormal("),
            (:coordinate_field_one_term, "1.0)" => "10)"),
            (:fields, "cos.(" => "other.("))
        state = STATES[name]
        declaration = replace(state.declaration, change)
        @test declaration != state.declaration
        altered = BRM.BRMFittedState((f === :declaration ? declaration : getfield(state, f)
            for f in fieldnames(BRM.BRMFittedState))...)
        @test_throws "exported from another model" RKBRMI(MODELS[name](DATA), altered)
    end
    # Another model's state is refused by its declaration.
    @test_throws "exported from another model" RKBRMI(MODELS[:clamped](DATA), old)
end

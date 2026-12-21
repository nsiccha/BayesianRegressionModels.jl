# RKBRMI interval rows open below: an `interval_censored` response row whose
# value (the interval's lower end) is `-Inf` contributes `log P(Y <= upper)`, as
# an `Inf` upper end contributes `log P(Y > y)` (`rk_infinite_censoring_bounds.jl`).
# One response mixes rows open below, closed intervals, rows open above and a
# row open on both sides. Snag rkbrmi-interval-d8f52fad: RKBRMI refused the
# `-Inf` rows ("response `y` must be finite").
#
# Each accepted case checks, on the model RKBRMI builds:
# - the full log density against an independent Distributions.jl oracle, and
#   the native Enzyme Reverse gradient against the oracle's central differences;
# - the pointwise rows against the oracle's rows;
# - for the single-family formula models, SBBRMI's compiled Stan density and
#   gradient.
#
# Run: julia --startup-file=no --project=test test/rk_interval_open_below.jl [filter...]
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

const OPEN_BELOW_X = [-1.0, -0.5, 0.0, 0.4, 0.9, 1.3]
# Rows 1 and 6 are open below, row 3 open on both sides, row 4 open above.
const OPEN_BELOW_Y = [-Inf, 0.3, -Inf, 1.0, 0.2, -Inf]
const OPEN_BELOW_HI = [0.5, 1.2, Inf, Inf, 0.9, -0.2]
const OPEN_BELOW_N = [2, 1, 3, 1, 2, 1]
open_below_data(; kwargs...) = merge((; x=OPEN_BELOW_X, y=OPEN_BELOW_Y,
    hi=OPEN_BELOW_HI, n=OPEN_BELOW_N), (; kwargs...))

# A row's evidence, written out independently of BRM and RKPPL.
open_below_row(d, y, hi) = y == -Inf ? (hi == Inf ? 0.0 : logcdf(d, hi)) :
    hi == Inf ? logccdf(d, y) : logdiffcdf(d, hi, y)

const OPEN_BELOW_NORMAL = @brm begin
    mu ~ 1 + x
    effect(mu, :) ~ Normal(0.0, 1.0)
    sigma ~ Exponential(1.0)
    y .~ interval_censored.(Normal.(mu, sigma), hi)
end
const OPEN_BELOW_WEIGHTED = @brm begin
    mu ~ 1 + x
    effect(mu, :) ~ Normal(0.0, 1.0)
    sigma ~ Exponential(1.0)
    y .~ weighted.(interval_censored.(Normal.(mu, sigma), hi), fweights(n))
end
const OPEN_BELOW_STUDENT = @brm begin
    mu ~ 1 + x
    effect(mu, :) ~ Normal(0.0, 1.0)
    sigma ~ Exponential(1.0)
    y .~ interval_censored.(LocationScale.(mu, sigma, TDist(4.0)), hi)
end
# An intercept-only predictor takes its row count from the response column,
# which reads none of its values.
const OPEN_BELOW_INTERCEPT = @brm begin
    mu ~ 1
    effect(mu, :) ~ Normal(0.0, 1.0)
    sigma ~ Exponential(1.0)
    y .~ interval_censored.(Normal.(mu, sigma), hi)
end
const OPEN_BELOW_MIXTURE = @brm begin
    mu ~ 1 + x
    other ~ 1
    effect(mu, :) ~ Normal(0.0, 1.0)
    effect(other, :) ~ Normal(2.0, 0.5)
    y .~ interval_censored.(MixtureModel.(vcat.(Normal.(mu, 0.8), Normal.(other, 0.8)),
        Ref([0.4, 0.6])), hi)
end
const OPEN_BELOW_SCALAR = @brm begin
    mu ~ Normal(0.0, 2.0)
    log_sigma ~ Normal(0.0, 1.0)
    y .~ interval_censored.(Normal(mu, exp(log_sigma)), hi)
end

# Normal(0, 1) coefficients (intercept, then `x`) and sigma ~ Exponential(1) on
# its log scale, with the log Jacobian.
function open_below_formula_oracle(names, law; weights=ones(length(OPEN_BELOW_Y)))
    ia = coordinate(names, Symbol("pop_mu.beta_pop.1"))
    ib = coordinate(names, Symbol("pop_mu.beta_pop.2"))
    is = coordinate(names, :sigma)
    rows(u) = [weights[i] * open_below_row(law(u[ia] + u[ib] * OPEN_BELOW_X[i], exp(u[is])),
        OPEN_BELOW_Y[i], OPEN_BELOW_HI[i]) for i in eachindex(OPEN_BELOW_Y)]
    density(u) = logpdf(Normal(), u[ia]) + logpdf(Normal(), u[ib]) +
        logpdf(Exponential(1.0), exp(u[is])) + u[is] + sum(rows(u))
    density, rows
end
function open_below_scalar_oracle(names)
    im, il = coordinate(names, :mu), coordinate(names, :log_sigma)
    rows(u) = [open_below_row(Normal(u[im], exp(u[il])), OPEN_BELOW_Y[i], OPEN_BELOW_HI[i])
        for i in eachindex(OPEN_BELOW_Y)]
    density(u) = logpdf(Normal(0.0, 2.0), u[im]) + logpdf(Normal(), u[il]) + sum(rows(u))
    density, rows
end

function open_below_intercept_oracle(names)
    ia, is = coordinate(names, :mu_Intercept), coordinate(names, :sigma)
    rows(u) = [open_below_row(Normal(u[ia], exp(u[is])), OPEN_BELOW_Y[i], OPEN_BELOW_HI[i])
        for i in eachindex(OPEN_BELOW_Y)]
    density(u) = logpdf(Normal(), u[ia]) + logpdf(Exponential(1.0), exp(u[is])) + u[is] +
        sum(rows(u))
    density, rows
end
function open_below_mixture_oracle(names)
    ia = coordinate(names, Symbol("pop_mu.beta_pop.1"))
    ib = coordinate(names, Symbol("pop_mu.beta_pop.2"))
    io = coordinate(names, :other_Intercept)
    rows(u) = map(eachindex(OPEN_BELOW_Y)) do i
        y, hi = OPEN_BELOW_Y[i], OPEN_BELOW_HI[i]
        LogExpFunctions.logaddexp(
            log(0.4) + open_below_row(Normal(u[ia] + u[ib] * OPEN_BELOW_X[i], 0.8), y, hi),
            log(0.6) + open_below_row(Normal(u[io], 0.8), y, hi))
    end
    density(u) = logpdf(Normal(), u[ia]) + logpdf(Normal(), u[ib]) +
        logpdf(Normal(2.0, 0.5), u[io]) + sum(rows(u))
    density, rows
end

open_below_points(n) = (zeros(n), fill(0.2, n), collect(range(-0.3, 0.4; length=n)))
open_below_mapping(names) =
    [name => replace(string(name), "pop_mu.beta_pop" => "pop_mu_beta_pop",
        "mu_Intercept" => "pop_mu_beta_pop.1") for name in names]

const OPEN_BELOW_CASES = (
    ("Normal", OPEN_BELOW_NORMAL, names -> open_below_formula_oracle(names, Normal), true),
    ("frequency weights", OPEN_BELOW_WEIGHTED,
        names -> open_below_formula_oracle(names, Normal; weights=OPEN_BELOW_N), true),
    ("Student-t", OPEN_BELOW_STUDENT,
        names -> open_below_formula_oracle(names, (m, s) -> LocationScale(m, s, TDist(4.0))), true),
    ("intercept only", OPEN_BELOW_INTERCEPT, open_below_intercept_oracle, true),
    ("mixture beside an intercept-only predictor", OPEN_BELOW_MIXTURE,
        open_below_mixture_oracle, false),
    ("scalar location", OPEN_BELOW_SCALAR, open_below_scalar_oracle, false))

@stestset "interval rows open below" begin
    for (label, builder, make_oracle, compare_stan) in OPEN_BELOW_CASES
        @testset "$label" begin
            data = open_below_data()
            before = deepcopy(data)
            brmi = builder(data)
            backend, problem = consumer_problem(brmi)
            names = coordinate_names(backend.model.layout)
            density, rows = make_oracle(names)
            pointwise = prepare_query(backend.model, rk_bound_plan(backend), :pointwise)
            stan = compare_stan ? consumer_stan(brmi, "interval-open-below-" * label) : nothing
            for u in open_below_points(length(names))
                value, gradient = check_consumer_point(problem, u, density)
                @test isfinite(value) && all(isfinite, gradient)
                @test collect(Base.invokelatest(pointwise, u).y) ≈ rows(u) atol=1e-10 rtol=1e-10
                stan === nothing || check_consumer_stan(problem, stan,
                    open_below_mapping(names), backend, u)
            end
            @test isequal(data, before)
        end
    end
end

# A model fitted on closed rows replays onto rows open below: `reprocess` binds
# the new columns under the same gates.
@stestset "a replay onto open-below data" begin
    fit = RKBRMI(OPEN_BELOW_NORMAL(open_below_data(; y=[-1.0, 0.3, -0.5, 1.0, 0.2, -1.0])))
    replay = reprocess(fit, open_below_data())
    names = coordinate_names(replay.model.layout)
    @test names == coordinate_names(fit.model.layout)
    problem = rk_logdensity_problem(replay; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    density, _ = open_below_formula_oracle(names, Normal)
    for u in open_below_points(length(names))
        value, gradient = check_consumer_point(problem, u, density)
        @test isfinite(value) && all(isfinite, gradient)
    end
end

@stestset "interval rows that are not open below stay refused" begin
    refused(data) = try
        RKBRMI(OPEN_BELOW_NORMAL(data)); ""
    catch err
        sprint(showerror, err)
    end
    # Only `-Inf` marks a row open below; `Inf` and `NaN` name no interval.
    for value in (Inf, NaN)
        y = copy(OPEN_BELOW_Y)
        y[2] = value
        @test occursin("must be finite, or `-Inf` on an interval row open below",
            refused(open_below_data(; y)))
    end
    # An upper end is open only at `Inf`: `-Inf` there leaves no interval.
    hi = copy(OPEN_BELOW_HI)
    hi[1] = -Inf
    @test occursin("column `hi` is a response's upper bound: each entry must be " *
        "finite, or `Inf`", refused(open_below_data(; hi)))
    # A row open below still needs its upper end above it.
    y = copy(OPEN_BELOW_Y)
    y[2] = 1.5
    @test occursin("requires response < upper every row", refused(open_below_data(; y)))
    # An ordinary response keeps the finite rule.
    plain = @brm begin
        mu ~ 1 + x
        sigma ~ Exponential(1.0)
        y .~ Normal.(mu, sigma)
    end
    message = try
        RKBRMI(plain((; x=OPEN_BELOW_X, y=OPEN_BELOW_Y))); ""
    catch err
        sprint(showerror, err)
    end
    @test occursin("response `y` must be finite", message)
    @test !occursin("open below", message)
end

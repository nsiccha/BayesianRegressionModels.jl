# test/r2d2_constant_columns.jl — an R2D2 budget refuses a population column
# that is constant on the data the model is built on.
#
# Run: julia --project=test test/r2d2_constant_columns.jl
# Set BRM_R2D2_RUNTIME=0 to skip the density probes (BridgeStan and RK).
#
# R2D2 divides each allocated coefficient's prior variance by its design
# column's sample variance. A column with one value on every row (here an
# indicator that is 0 throughout) has variance 0, so its prior scale is
# infinite and the model's log density is -Inf at every point: before this
# check SBBRMI and RKBRMI built such a model silently and every sampler
# initialization failed (snag `sbbrmi-fit-of-a-1428e80b`). A model built on
# that data now fails at construction, naming the column. A frozen replay or a
# rebuild from a fit evaluates the fitted draws on other rows, where a constant
# column is ordinary (a prediction schedule with one level), and is not checked.

using Test
using BayesianRegressionModels
using StanBlocks
using LogDensityProblems
using ReactiveKernels, ReactiveKernelsPPL
using Enzyme, ADTypes
using Distributions: Beta, Normal

const RUNTIME = get(ENV, "BRM_R2D2_RUNTIME", "1") != "0"
const CACHE = joinpath(tempdir(), "brm-r2d2-constant-columns")

const N_G = 6
const PER = 4
const N = N_G * PER
frame(x2; g=repeat(1:N_G, inner=PER)) = (; g,
    x1=collect(range(-1, 1; length=length(g))), x2,
    z1=sin.(1:length(g)),
    y=Int.(isodd.(1:length(g))), w=Int.(iseven.((1:length(g)) .÷ 2)))
# `x2` is 0 on every row; `varied` is the same design with `x2` observed.
const CONSTANT = frame(zeros(N))
const FRACTIONAL = frame(fill(0.1, N))
const VARIED = frame(Float64.(isodd.((1:N) .÷ 3)))

flat = @brm begin
    lp ~ 1 + x1 + x2 + (1 | p | g)
    lq ~ 1 + z1 + (1 | p | g)
    effect(lp, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
    effect(lq, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
    y .~ BernoulliLogit.(lp)
    w .~ BernoulliLogit.(lq)
end
# The escape the error names: a per-column Normal leaves the allocation.
escaped = @brm begin
    lp ~ 1 + x1 + x2 + (1 | p | g)
    lq ~ 1 + z1 + (1 | p | g)
    effect(lp, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
    effect(lq, :) ~ r2d2(R2=Beta(1, 1), alpha=0.5)
    effect(lp, x2) ~ Normal(0, 1)
    y .~ BernoulliLogit.(lp)
    w .~ BernoulliLogit.(lq)
end
joint = @brm begin
    lp ~ 1 + x1 + x2 + (1 | p | g)
    lq ~ 1 + z1 + (1 | p | g)
    sd(:, p) ~ r2d2(R2=Beta(1, 1), include=(:population,))
    y .~ BernoulliLogit.(lp)
    w .~ BernoulliLogit.(lq)
end

refusal(f) = try
    f()
    nothing
catch err
    sprint(showerror, err)
end

function names_the_column(message; joint=false)
    @test message !== nothing
    message === nothing && return
    @test occursin("population column(s) `x2` of `lp`", message)
    @test occursin("sample variance 0", message)
    @test !occursin("`x1`", message)
    if joint
        @test occursin("include=(:population, ...)", message)
        @test occursin("drop the column from `lp`'s formula", message)
    else
        @test occursin("`effect(lp, x2) ~ Normal(0, s)`", message)
    end
end

function stan_density(sb)
    code = StanBlocks.stan_code(sb)
    mkpath(CACHE)
    problem = StanBlocks.stan_instantiate(sb.model;
        path=joinpath(CACHE, string(hash(code)) * ".stan"))
    q = [0.03 * ((i % 7) - 3) for i in 1:LogDensityProblems.dimension(problem)]
    LogDensityProblems.logdensity_and_gradient(problem, q)
end

function rk_density(rk)
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    q = [0.03 * ((i % 7) - 3) for i in 1:LogDensityProblems.dimension(problem)]
    LogDensityProblems.logdensity_and_gradient(problem, q)
end

# Only a column of present numbers is judged. A model-valued column (a gathered
# latent field, a covariate computed from parameters: `missing` placeholders on
# RK) or a partly observed `mi(...)` covariate has its variance computed by the
# program, per draw (`test/shared_latent_fields.jl` builds an RK R2D2 budget
# over one).
@testset "the check judges only columns of present numbers" begin
    constant = BayesianRegressionModels._brm_constant_design_column
    @test constant(zeros(5)) && constant([1.0]) && !constant([0.0, 1.0])
    @test constant(fill(0.1, 3))
    @test !constant([0.1, nextfloat(0.1), 0.1])
    @test !constant(fill(missing, 4)) && !constant([1.0, missing, 1.0]) &&
        !constant(nothing)
end

@testset "SBBRMI refuses a constant R2D2 column at construction" begin
    names_the_column(refusal(() -> SBBRMI(flat(CONSTANT))))
    names_the_column(refusal(() -> SBBRMI(flat(FRACTIONAL))))
    names_the_column(refusal(() -> SBBRMI(joint(CONSTANT))); joint=true)
    # A builder-backed plan is a construction on its own data too.
    names_the_column(refusal(() -> generative_plan(flat, CONSTANT)))

    sb = SBBRMI(escaped(CONSTANT))
    @test StanBlocks.stan.transpiles(sb.model)
    if RUNTIME
        value, gradient = stan_density(sb)
        @test isfinite(value)
        @test all(isfinite, gradient)
    end
end

@testset "SBBRMI replays and rebuilds of a fit do not judge their rows" begin
    sb = SBBRMI(flat(VARIED))
    @test refusal(() -> reprocess(sb, CONSTANT)) === nothing
    @test refusal(() -> reprocess(sb, CONSTANT; resample_groups=[:g])) === nothing
    plan = generative_plan(flat, VARIED)
    schedule = frame(zeros(8); g=repeat([N_G + 1, N_G + 2], inner=4))
    @test refusal(() -> generative_plan(plan, schedule)) === nothing
    # Control: the same schedule as a model's own data is refused.
    names_the_column(refusal(() -> generative_plan(flat, schedule)))
    # `freeze_constants=false` rebuilds the program on the new rows, as a fit
    # on them would (brm-use reprocessing): it is judged by them.
    names_the_column(refusal(() ->
        reprocess(sb, CONSTANT; resample_groups=[:g], freeze_constants=false)))
end

@testset "RKBRMI refuses a constant R2D2 column at construction" begin
    names_the_column(refusal(() -> RKBRMI(flat(CONSTANT))))
    names_the_column(refusal(() -> RKBRMI(joint(CONSTANT))); joint=true)
    names_the_column(refusal(() -> RKBRMI(joint(FRACTIONAL))); joint=true)

    rk = RKBRMI(escaped(CONSTANT))
    if RUNTIME
        value, gradient = rk_density(rk)
        @test isfinite(value)
        @test all(isfinite, gradient)
    end

    fitted = RKBRMI(flat(VARIED))
    replay = reprocess(fitted, CONSTANT)
    if RUNTIME
        # The frozen replay keeps the fit's column variances.
        value, _ = rk_density(replay)
        @test isfinite(value)
    end
    names_the_column(refusal(() -> reprocess(fitted, CONSTANT; freeze_constants=false)))
    # The joint budget's frozen replay keeps them too. `freeze_constants=false`
    # rebuilds on the new rows, so it is judged by them.
    jointly = RKBRMI(joint(VARIED))
    frozen = reprocess(jointly, CONSTANT)
    if RUNTIME
        value, _ = rk_density(frozen)
        @test isfinite(value)
    end
    names_the_column(refusal(() ->
        reprocess(jointly, CONSTANT; freeze_constants=false)); joint=true)
end

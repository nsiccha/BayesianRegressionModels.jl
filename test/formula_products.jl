# `x * z` of two columns in a formula is `x + z + x & z`, as in R, also for
# factors, transformed and completed columns and inside a group block. A product
# with one number, and everything inside a call, stays Julia arithmetic.
using Test
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using StanBlocks
using Distributions
using Statistics: mean

const BRM = BayesianRegressionModels
const N = 24
const DATA = (; x=[sin(1.3i) for i in 1:N], z=[cos(0.7i) for i in 1:N],
    w=[2 + sin(0.9i) for i in 1:N], g=[mod1(i, 3) for i in 1:N],
    h=[mod1(cld(i, 3), 2) for i in 1:N], s=[mod1(cld(i, 4), 6) for i in 1:N],
    slope=2.0, y=[0.3sin(i) for i in 1:N])

model(formula; data=DATA, before="") = BRM.brm(data,
    "$(before)mu ~ $formula\ny .~ Normal.(mu, 1.0)"; mod=@__MODULE__)
formula_of(brmi) = string(last(getargs(linear_predictor_op(brmi, :mu), 2)))
stan(brmi) = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
# The predictor at coefficients 0.1, 0.2, …; without a sampled scale they are the
# model's only coordinates.
function mu_of(rk, brmi)
    design = BRM._brm_simple_population_design(:mu,
        last(getargs(linear_predictor_op(brmi, :mu), 2)),
        BRM._brm_backend_context(brmi).data, :y; required=true)
    prepare_query(rk.model, rk_bound_plan(rk), (:mu,))(0.1 .* (1:size(design.matrix, 2)))
end
rk_labels(rk) = [t.label for t in only(BRM._rk_regression(rk.plan).predictors).terms]

const SAME = (
    ("1 + x * z", "1 + x + z + x & z"),
    # A term the formula has already is not added again.
    ("1 + x + x * z", "1 + x + z + x & z"),
    ("1 + x * z + z & x", "1 + x + z + x & z"),
    ("1 + x * z + x * w", "1 + x + z + x & z + w + x & w"),
    ("1 + log(w) * z", "1 + log(w) + z + log(w) & z"),
    ("1 + zscale(x) * z", "1 + zscale(x) + z + zscale(x) & z"),
    ("1 + x * g", "1 + x + g + x & g"),
    ("1 + g * h", "1 + g + h + g & h"),
    ("0 + g * h", "0 + g + h + g & h"),
    # Three columns: main effects, then products of two, then of three.
    ("1 + x * z * w", "1 + x + z + w + x & z + x & w + z & w + x & z & w"),
    ("1 + (x * z) * w", "1 + x + z + x & z + w + x & w + z & w + x & z & w"),
    # A product of products, and of a sum, as in R.
    ("1 + x * z & w", "1 + x & w + z & w + x & z & w"),
    ("1 + (x + w) * z", "1 + x + w + z + x & z + w & z"),
)
# Both back ends read the expanded formula. They are compared on one formula of
# each kind: numeric columns, a factor's slopes, two factors, three columns.
const BUILT = ("1 + x * z", "1 + x * g", "0 + g * h", "1 + x * z * w")
@testset "x * z is its main effects and interaction" begin
    for (short, long) in SAME
        @testset "$short" begin
            brmi, written = model(short), model(long)
            @test formula_of(brmi) == formula_of(written) == "($long)"
            @test popcoefnames(brmi, :mu) == popcoefnames(written, :mu)
            short in BUILT || continue
            sb = stan(brmi)
            @test StanBlocks.stan_code(sb) == StanBlocks.stan_code(stan(written))
            rk, rk_written = RKBRMI(brmi), RKBRMI(written)
            @test rk_labels(rk) == rk_labels(rk_written)
            @test mu_of(rk, brmi) == mu_of(rk_written, written)
        end
    end
end

@testset "a group block expands its products" begin
    for (short, long) in (("(1 + x * z | s)", "(1 + x + z + x & z | s)"),
                          ("(1 + x * z | p | s)", "(1 + x + z + x & z | p | s)"),
                          ("(x * z || s)", "(x + z + x & z || s)"),
                          ("(1 + x * g | s)", "(1 + x + g + x & g | s)"))
        brmi, written = model("1 + $short"), model("1 + $long")
        @test formula_of(brmi) == formula_of(written)
        occursin("| p |", short) || occursin("g", short) || continue
        @test StanBlocks.stan_code(stan(brmi)) == StanBlocks.stan_code(stan(written))
        margins(m) = [m.coefficient for b in RKBRMI(m).plan.ranef_buckets for m in b.margins]
        @test margins(brmi) == margins(written)
    end
end

@testset "arithmetic with one number, and inside a call, is unchanged" begin
    for (formula, label, column) in (
            ("1 + x * 2", :x_times_2, 2 .* DATA.x),
            ("1 + slope * x", :slope_times_x, 2 .* DATA.x),
            ("1 + mean(w) * x", :mean_w_times_x, sum(DATA.w) / N .* DATA.x),
            ("1 + protect(x * z)", :protect_x_times_z, DATA.x .* DATA.z),
            ("1 + protect(2 * x * z)", :protect_2_times_x_times_z, 2 .* DATA.x .* DATA.z))
        brmi = model(formula)
        @test popcoefnames(brmi, :mu) == [:Intercept, label]
        @test rk_labels(RKBRMI(brmi)) == [:Intercept, label]
        @test stan(brmi).data[label] ≈ column
    end
    for formula in ("1 + center(slope * x)", "1 + x + offset(slope * z)", "1 + log(w * w)")
        @test formula_of(model(formula)) == "($formula)"
    end
end

@testset "products a formula cannot read are refused" begin
    # A number beside several columns: as columns it adds nothing.
    for formula in ("1 + 2 * x * z", "1 + slope * x * z", "1 + (x + 1) * z")
        @test_throws "protect(" model(formula)
    end
    @test_throws "`x^2`" model("1 + x * x")
    # A sampled coefficient times a column is no term.
    sampled = model("1 + b * x"; before="b ~ Normal(0, 1)\n")
    @test_throws ErrorException stan(sampled)
    @test_throws ErrorException RKBRMI(sampled)
end

@testset "priors, descriptions and a replay read the expanded terms" begin
    brmi = model("1 + x * g\neffect(mu, x) ~ Normal(0, 0.5)\neffect(mu, x & g) ~ Normal(0, 0.25)")
    rk, sb = RKBRMI(brmi), stan(brmi)
    priors = Dict(p.addressee => p.args for p in rk.plan.population_priors)
    @test priors[:x] == (0.0, 0.5)
    @test priors[:int_x_x_g_lvl_2] == priors[:int_x_x_g_lvl_3] == (0.0, 0.25)
    for backend in (rk, sb)
        report = brm_description(backend)
        @test report.complete
        @test any(e -> occursin("int\\_x\\_x\\_g\\_lvl\\_3", e), report.equations)
    end
    rows = findall(>(1), DATA.g)
    subset = merge(map(c -> c isa AbstractVector ? c[rows] : c, DATA), (; slope=2.0))
    @test mu_of(reprocess(rk, subset), brmi) ≈ mu_of(rk, brmi)[rows]
    @test reprocess(sb, subset).data[:int_x_x_g_lvl_3] == sb.data[:int_x_x_g_lvl_3][rows]
end

@testset "completed and computed columns" begin
    data = (; DATA..., v=[i % 7 == 0 ? missing : DATA.x[i] for i in 1:N])
    law = "mi(v) .~ Normal.(0.0, 1.0)\n"
    for (short, long) in (("1 + v * z", "1 + v + z + v & z"), ("1 + v * g", "1 + v + g + v & g"))
        brmi, written = model(short; data, before=law), model(long; data, before=law)
        @test StanBlocks.stan_code(stan(brmi)) == StanBlocks.stan_code(stan(written))
        @test rk_labels(RKBRMI(brmi)) == rk_labels(RKBRMI(written))
    end
    computed = model("1 + v2 * z"; before="v2 = 2 .* x\n")
    @test formula_of(computed) == "(1 + v2 + z + v2 & z)"
    # One number the model computes from data scales the column.
    @test formula_of(model("1 + m * z"; before="m = mean(x)\n")) == "(1 + m * z)"
end

@testset "a concise class formula and a merged fragment" begin
    data = (; DATA..., k=[mod1(cld(i, 2), 3) for i in 1:N])
    concise(formula) = BRM.brm(data, "k .~ CategoricalLogit.(@brm($formula))"; mod=@__MODULE__)
    @test StanBlocks.stan_code(stan(concise("1 + x * z"))) ==
        StanBlocks.stan_code(stan(concise("1 + x + z + x & z")))
    unbound = @brm begin
        mu ~ 1 + x * z
        y .~ Normal.(mu, 1.0)
    end
    @test formula_of(unbound(DATA)) == "(1 + x + z + x & z)"
end

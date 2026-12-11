# test/dotted_operators.jl — dotted arithmetic in model-scope formulas.
#
# Run: julia --project=test test/dotted_operators.jl   (no sampling)
#
# Arithmetic on row-aligned vectors keeps the 0.2.x elementwise behavior.
# Decision `0iefgns` admitted the dotted spellings `.* ./ .+ .- .^` for
# these operands in assignments and likelihoods; every other dotted operator
# followed (decision `0qvzfus`). Matrix-vector assignments have separate
# coverage in matrix_vector_assignment.jl.

using Test
using BayesianRegressionModels, StanBlocks
using Distributions: Normal, Exponential, Gamma
using Statistics: mean

const dotted_df = (x=collect(1.0:8), y=[2.1, 3.0, 3.9, 5.2, 5.8, 7.1, 7.9, 9.0])

dotted_stan(brmi) = StanBlocks.stan_code(SBBRMI(brmi; mod=@__MODULE__).model)
dotted_line(code, needle) =
    only(filter(line -> occursin(needle, line), split(code, '\n'))) |> strip
dotted_stanc_ok(code) = StanBlocks.stanc_check(code; warn_pedantic=false).ok
dotted_error(expr) = try
    Core.eval(@__MODULE__, expr)
    nothing
catch err
    err
end

@testset "dotted multiplicative composition (2PL shape)" begin
    dot = @brm dotted_df begin
        a ~ 1 + x
        theta ~ 1 + x
        b ~ 1 + x
        eta = a .* (theta .- b)
        y ~ Normal(eta, sigma)
        sigma ~ Exponential(1)
    end
    plain = @brm dotted_df begin
        a ~ 1 + x
        theta ~ 1 + x
        b ~ 1 + x
        eta = a * (theta - b)
        y ~ Normal(eta, sigma)
        sigma ~ Exponential(1)
    end
    # `.*` normalizes to `*` at parse time.
    @test getf(getargs(parent(dot.operations.eta))[2]) === (*)
    dot_code, plain_code = dotted_stan(dot), dotted_stan(plain)
    @test dotted_line(dot_code, " eta =") == "vector[x_n] eta = (a .* (theta - b));"
    # Exact alias: the whole emitted program matches the plain spelling.
    @test dot_code == plain_code
    @test dotted_stanc_ok(dot_code)
end

@testset "remaining dotted arithmetic operators" begin
    cases = (
        (:(a .+ b), :(a + b), "(a + b)"),
        (:(a .- b), :(a - b), "(a - b)"),
        (:(a ./ b), :(a / b), "(a ./ b)"),
        (:(a .^ 2), :(a ^ 2), "(a ^ 2)"),
        (:(.-a), :(-a), "(-a)"),
    )
    model(rhs) = Core.eval(@__MODULE__, :(@brm dotted_df begin
        a ~ 1 + x
        b ~ 1 + x
        eta = $rhs
        y ~ Normal(eta, sigma)
        sigma ~ Exponential(1)
    end))
    for (dotted, plain, stan) in cases
        code = dotted_stan(model(dotted))
        @test dotted_line(code, " eta =") == "vector[x_n] eta = $stan;"
        @test code == dotted_stan(model(plain))
        @test dotted_stanc_ok(code)
    end
end

@testset "a dotted likelihood argument (snag brm-broadcast-in-e3c18ba8)" begin
    # Cell means and sums of squares: a sum of squares is sigma^2 times a
    # chi-square with n - 1 degrees of freedom.
    cells = (g=repeat(1:4, inner=3), mittel=collect(range(-1.0, 1.0; length=12)),
             streuung=collect(range(0.2, 2.0; length=12)), halb_fg=fill(4.5, 12))
    dot = @brm cells begin
        mu ~ 1 + (1 | g)
        log(sigma) ~ 1 + (1 | g)
        mittel ~ Normal(mu, sigma)
        streuung ~ Gamma(halb_fg, 2 .* sigma .^ 2)
    end
    plain = @brm cells begin
        mu ~ 1 + (1 | g)
        log(sigma) ~ 1 + (1 | g)
        mittel ~ Normal(mu, sigma)
        streuung ~ Gamma(halb_fg, 2 * sigma ^ 2)
    end
    dot_code = dotted_stan(dot)
    @test dotted_line(dot_code, "streuung ~") ==
        "streuung ~ gamma(halb_fg, (1.0 ./ (2 .* (sigma ^ 2))));"
    @test dot_code == dotted_stan(plain)
    @test dotted_stanc_ok(dot_code)
end

@testset "every dotted operator is Julia's broadcast and keeps its spelling" begin
    # Model code follows Julia (user decision
    # `BayesianRegressionModels:snag.rkbrmi-data-matr-1e10eb6b/decisions/2026-12-11T14-15-43-216-0qvzfus`):
    # a dotted operator broadcasts whichever operator it dots, so the
    # comparisons and `.%` are admitted like `.* ./ .+ .- .^`.
    for (rhs, printed) in ((:(a .% 2), "rem.(a, 2)"), (:(a .== b), "a .== b"),
            (:(a .>= b), "a .>= b"), (:(.!(a .> b)), ".!(a .> b)"))
        model = Core.eval(@__MODULE__, :(@brm dotted_df begin
            a ~ 1 + x
            b ~ 1 + x
            flag = $rhs
            y ~ Normal(a, sigma)
            sigma ~ Exponential(1)
        end))
        @test occursin("flag = $printed", sprint(show, model))
    end
end

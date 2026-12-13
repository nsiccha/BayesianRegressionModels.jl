# test/dotted_operators.jl — dotted arithmetic in model-scope formulas.
#
# Run: julia --project=test test/dotted_operators.jl   (no sampling)
#
# Model code follows Julia (decision `0qvzfus`): a dotted operator broadcasts,
# and an undotted one means what Julia makes of it, so an entrywise operation
# Julia does not define without a dot (`v * w`, `v ^ 2` on vectors) is refused
# when the model is built. Decision `0iefgns` admitted the dotted spellings
# `.* ./ .+ .- .^` in assignments and likelihoods; every other dotted operator
# followed. Matrix-vector assignments have separate coverage in
# matrix_vector_assignment.jl.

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
# The message a model's build is refused with, or `nothing` when it builds.
dotted_refusal(build) = try
    build()
    nothing
catch err
    err isa ArgumentError || rethrow()
    sprint(showerror, err)
end

@testset "dotted multiplicative composition (2PL shape)" begin
    dot = @brm dotted_df begin
        a ~ 1 + x
        theta ~ 1 + x
        b ~ 1 + x
        eta = a .* (theta .- b)
        y .~ Normal.(eta, sigma)
        sigma ~ Exponential(1)
    end
    # Julia has no `*` of two vectors.
    plain = dotted_refusal(() -> @brm dotted_df begin
        a ~ 1 + x
        theta ~ 1 + x
        b ~ 1 + x
        eta = a * (theta - b)
        y .~ Normal.(eta, sigma)
        sigma ~ Exponential(1)
    end)
    @test plain !== nothing && occursin("Write `a .* (theta - b)`", plain)
    # The node is the product, and remembers that it was written dotted.
    @test getf(getargs(parent(dot.operations.eta))[2]) === (*)
    dot_code = dotted_stan(dot)
    @test dotted_line(dot_code, " eta =") == "vector[x_n] eta = (a .* (theta - b));"
    @test dotted_stanc_ok(dot_code)
end

@testset "remaining dotted arithmetic operators" begin
    # The undotted spelling is what Julia makes of it: the same entrywise
    # operation for `+`, `-` and unary `-`, refused for `^` of a vector, and
    # the whole-array `/` (test/julia_syntax_refusals.jl) for two vectors.
    cases = (
        (:(a .+ b), :(a + b), "(a + b)", :same),
        (:(a .- b), :(a - b), "(a - b)", :same),
        (:(a ./ b), :(a / b), "(a ./ b)", :whole),
        (:(a .^ 2), :(a ^ 2), "(a .^ 2)", :refused),
        (:(.-a), :(-a), "(-a)", :same),
    )
    model(rhs) = Core.eval(@__MODULE__, :(@brm dotted_df begin
        a ~ 1 + x
        b ~ 1 + x
        eta = $rhs
        y .~ Normal.(eta, sigma)
        sigma ~ Exponential(1)
    end))
    for (dotted, plain, stan, undotted) in cases
        code = dotted_stan(model(dotted))
        @test dotted_line(code, " eta =") == "vector[x_n] eta = $stan;"
        undotted === :same && @test code == dotted_stan(model(plain))
        undotted === :refused && @test dotted_refusal(() -> model(plain)) !== nothing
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
        mittel .~ Normal.(mu, sigma)
        streuung .~ Gamma.(halb_fg, 2 .* sigma .^ 2)
    end
    # Julia has no `^` of a vector.
    plain = dotted_refusal(() -> @brm cells begin
        mu ~ 1 + (1 | g)
        log(sigma) ~ 1 + (1 | g)
        mittel .~ Normal.(mu, sigma)
        streuung .~ Gamma.(halb_fg, 2 * sigma ^ 2)
    end)
    @test plain !== nothing && occursin("Write `sigma .^ 2`", plain)
    dot_code = dotted_stan(dot)
    @test dotted_line(dot_code, "streuung ~") ==
        "streuung ~ gamma(halb_fg, (1.0 ./ (2 .* (sigma .^ 2))));"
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
            y .~ Normal.(a, sigma)
            sigma ~ Exponential(1)
        end))
        @test occursin("flag = $printed", sprint(show, model))
    end
end

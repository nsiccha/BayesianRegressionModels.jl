# Run: julia --startup-file=no --project=test test/description_dotted_calls.jl
#
# A dotted model-scope call `f.(args...)` is described, and hooked, as the
# function it applies to each entry, as in a `@plate` cell (snag
# dotted-stanblock-0e4c5660). BRM keeps its own entrywise node for `exp.(v)`
# and `logistic.(v)`; every other dotted callable (StanBlocks' `inv_logit`, a
# qualified name, an alias, a model's own function) was a coverage gap named
# after BRM's broadcast marker. A dotted function of a whole array (`sum.(v)`)
# stays a gap: its built-in description is that of the undotted call.
using Test, BayesianRegressionModels, Distributions
using StanBlocks
using StanBlocks: inv_logit
using LogExpFunctions: LogExpFunctions

module DottedHelpers
using StanBlocks
const my_exp = exp
@deffun begin
    half_saturation(x::real, k::real)::real = x / (x + k)
    weighted_total(x::real, a::real, b::real, c::real)::real = x + a + b + c
end
end
using .DottedHelpers: my_exp, half_saturation, weighted_total

# Independent toy data: no downstream case-study model or data.
const DOTTED_DATA = (; x=[-1.0, 0.0, 1.0], y=[0.2, 0.5, 0.8])

_dotted_description(model; kwargs...) =
    brm_description(SBBRMI(model; mod=@__MODULE__); kwargs...)
_dotted_calls(r, f) = filter(c -> c.kind === :call && c.callable === f, brm_description_components(r))
_has_equation(r, s) = any(e -> occursin(s, e), r.equations)
# BRM's broadcast marker is no model notation, and neither is its record.
_names_marker(r) = occursin("BRMBroadcastCall", brm_description_markdown(r)) ||
    occursin("broadcast=true", brm_description_markdown(r))

# Each model, the function its dotted call applies, and the equation fragment
# that function's description writes.
const DOTTED_CASES = (
    (label="StanBlocks' inv_logit", callable=inv_logit, math="\\frac{1}{1+\\exp\\left(-",
     model=@brm(DOTTED_DATA, begin
         a ~ Normal(0, 1)
         s ~ Exponential(1)
         g = inv_logit.(a .* x)
         y .~ Normal.(g, s)
     end)),
    (label="an argument of a law", callable=inv_logit, math="\\frac{1}{1+\\exp\\left(-",
     model=@brm(DOTTED_DATA, begin
         a ~ Normal(0, 1)
         s ~ Exponential(1)
         y .~ Normal.(2 .* inv_logit.(a .* x) .+ 1, s)
     end)),
    (label="an offset", callable=inv_logit, math="\\frac{1}{1+\\exp\\left(-",
     model=@brm(DOTTED_DATA, begin
         mu ~ 1 + offset(inv_logit.(x))
         s ~ Exponential(1)
         y .~ Normal.(mu, s)
     end)),
    (label="a qualified name", callable=LogExpFunctions.logistic, math="\\operatorname{logit}^{-1}\\left(",
     model=@brm(DOTTED_DATA, begin
         a ~ Normal(0, 1)
         s ~ Exponential(1)
         g = LogExpFunctions.logistic.(a .* x)
         y .~ Normal.(g, s)
     end)),
    (label="an alias", callable=exp, math="\\exp\\left(",
     model=@brm(DOTTED_DATA, begin
         a ~ Normal(0, 1)
         s ~ Exponential(1)
         g = my_exp.(a .* x)
         y .~ Normal.(g, s)
     end)),
)

@testset "a dotted call is described as the function it applies" begin
    for case in DOTTED_CASES
        @testset "$(case.label)" begin
            sb = SBBRMI(case.model; mod=@__MODULE__)
            code = stan_code(sb)
            for texts in (description_texts(), description_texts(:de))
                r = brm_description(sb; texts)
                @test r.complete
                @test isempty(r.diagnostics)
                @test _has_equation(r, case.math)
                @test !_names_marker(r)
                @test only(_dotted_calls(r, case.callable)).keywords == (; broadcast=true)
            end
            @test stan_code(sb) == code
        end
    end
end

@testset "a qualified name reads as the plain one" begin
    plain = @brm DOTTED_DATA begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        g = logistic.(a .* x)
        y .~ Normal.(g, s)
    end
    @test _dotted_description(DOTTED_CASES[4].model).equations == _dotted_description(plain).equations
end

@testset "a model's own dotted function is hooked by that function" begin
    models = (
        scope=@brm(DOTTED_DATA, begin
            a ~ Exponential(1)
            s ~ Exponential(1)
            g = half_saturation.(exp.(x), a)
            y .~ Normal.(g, s)
        end),
        cell=@brm(DOTTED_DATA, begin
            a ~ Exponential(1)
            s ~ Exponential(1)
            @plate for i in eachindex(y)
                y[i] ~ Normal(sum(half_saturation.(exp.(x), a)), s)
            end
        end))
    for model in models
        # Without a hook it is a gap, named after the function.
        gap = _dotted_description(model)
        @test !gap.complete
        @test startswith(only(gap.diagnostics), "No scientific description for half_saturation at")
        @test !_names_marker(gap)
        @test _has_equation(gap, "half\\_saturation}\\left(\\exp\\left(\\mathrm{x}\\right), \\mathrm{a}\\right)")
        hook = c -> BRMDescriptionFragment(prose=("Half-saturation of each entry.",), covers=(c.id,))
        hooked = _dotted_description(model; hooks=(half_saturation => hook,))
        @test hooked.complete
        @test "Half-saturation of each entry." in hooked.prose
    end
end

@testset "a line-broken equation writes no broadcast keyword" begin
    # Nested expressions of a long equation become definitions; only an equation
    # whose own arguments are long is broken into one line per argument.
    model = @brm DOTTED_DATA begin
        the_first_rather_long_parameter_name ~ Exponential(1)
        the_second_rather_long_parameter_name ~ Exponential(1)
        the_third_rather_long_parameter_name ~ Exponential(1)
        s ~ Exponential(1)
        g = weighted_total.(x, the_first_rather_long_parameter_name,
            the_second_rather_long_parameter_name, the_third_rather_long_parameter_name)
        y .~ Normal.(g, s)
    end
    r = _dotted_description(model)
    @test _has_equation(r, "\\begin{aligned}\\mathrm{g}&=\\mathrm{weighted\\_total}\\bigl(")
    @test !_names_marker(r)
end

@testset "a dotted function of a whole array stays a gap" begin
    # `sum.(v)` of a vector of numbers is `v`, never its total.
    dotted = @brm DOTTED_DATA begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        g = sum.(a .* x)
        y .~ Normal.(g, s)
    end
    # BRM does not follow what an entry of this vector holds, so the Stan build is
    # refused. A separate assignment on a data column is evaluated in Julia and can
    # be described.
    @test_throws "does not know what each entry of `v` holds in `sum.(v)`" SBBRMI(dotted; mod=@__MODULE__)
    data_only = @brm DOTTED_DATA begin
        s ~ Exponential(1)
        g = sum.(x)
        y .~ Normal.(g, s)
    end
    r = _dotted_description(data_only)
    @test !r.complete
    @test only(r.diagnostics) == "No scientific description for sum. at (:assignment, :g, :expression)"
    @test _has_equation(r, "\\mathrm{g}=\\mathrm{sum.}\\left(")
    @test occursin("`sum.`", first(split(brm_description_markdown(r), "\n\n")))
    total = @brm DOTTED_DATA begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        g = sum(a .* x)
        y .~ Normal.(g, s)
    end
    t = _dotted_description(total)
    @test t.complete
    @test _has_equation(t, "\\mathrm{g}=\\mathrm{sum}\\left(")
end

# Julia's undotted `M ^ 2`, `exp(M)` and `M * A * A` of matrices are the matrix
# power, the matrix exponential and the matrix product, other values than the
# dotted calls. Each case holds both models, the Stan call of the undotted one
# and the equation of each.
const MATRIX_DATA = (; A=[0.1 0.2; 0.3 0.4], y=[0.2, 0.5])
const MATRIX_CASES = (
    (label="matrix power", callable=^, stan="matrix_power(", text=:matrix_power,
     math=unit -> "\\mathrm{N}=\\operatorname{pow}_{\\mathrm{$unit}}\\left(\\mathrm{M}, 2\\right)",
     entrywise="\\mathrm{N}={\\mathrm{M}}^{2}",
     whole=@brm(MATRIX_DATA, begin
         a ~ Normal(0, 1)
         s ~ Exponential(1)
         M = a .* A
         N = M ^ 2
         y .~ Normal.(N[1, 1], s)
     end),
     dotted=@brm(MATRIX_DATA, begin
         a ~ Normal(0, 1)
         s ~ Exponential(1)
         M = a .* A
         N = M .^ 2
         y .~ Normal.(N[1, 1], s)
     end)),
    (label="matrix exponential", callable=exp, stan="matrix_exp(", text=:matrix_exponential,
     math=unit -> "\\mathrm{N}=\\operatorname{exp}_{\\mathrm{$unit}}\\left(\\mathrm{M}\\right)",
     entrywise="\\mathrm{N}=\\exp\\left(\\mathrm{M}\\right)",
     whole=@brm(MATRIX_DATA, begin
         a ~ Normal(0, 1)
         s ~ Exponential(1)
         M = a .* A
         N = exp(M)
         y .~ Normal.(N[1, 1], s)
     end),
     dotted=@brm(MATRIX_DATA, begin
         a ~ Normal(0, 1)
         s ~ Exponential(1)
         M = a .* A
         N = exp.(M)
         y .~ Normal.(N[1, 1], s)
     end)),
    (label="product of three matrices", callable=*, stan="((M * A) * A)", text=:matrix_product,
     math=_ -> "\\mathrm{N}=\\left(\\mathrm{M} \\cdot \\mathrm{A} \\cdot \\mathrm{A}\\right)",
     entrywise="\\mathrm{N}=\\left(\\left(\\mathrm{M} \\odot \\mathrm{A}\\right) \\odot \\mathrm{A}\\right)",
     whole=@brm(MATRIX_DATA, begin
         a ~ Normal(0, 1)
         s ~ Exponential(1)
         M = a .* A
         N = M * A * A
         y .~ Normal.(N[1, 1], s)
     end),
     dotted=@brm(MATRIX_DATA, begin
         a ~ Normal(0, 1)
         s ~ Exponential(1)
         M = a .* A
         N = M .* A .* A
         y .~ Normal.(N[1, 1], s)
     end)),
)

@testset "a matrix function is described apart from its dotted call" begin
    for case in MATRIX_CASES, (texts, unit) in
            ((description_texts(), "matrix"), (description_texts(:de), "Matrix"))
        @testset "$(case.label), $(texts.locale)" begin
            sentence = getproperty(texts.texts, case.text)
            whole = SBBRMI(case.whole; mod=@__MODULE__)
            @test occursin(case.stan, stan_code(whole))
            r = brm_description(whole; texts)
            @test r.complete
            @test isempty(r.diagnostics)
            @test _has_equation(r, case.math(unit))
            @test count(==(sentence), r.prose) == 1
            @test !occursin("BRMJuliaCall", brm_description_markdown(r))
            @test !occursin("whole_array", brm_description_markdown(r))
            @test only(filter(c -> haskey(c.keywords, :whole_array),
                brm_description_components(r))).callable === case.callable

            dotted = SBBRMI(case.dotted; mod=@__MODULE__)
            @test !occursin(case.stan, stan_code(dotted))
            e = brm_description(dotted; texts)
            @test e.complete
            @test _has_equation(e, case.entrywise)
            @test !(sentence in e.prose)
        end
    end
end

@testset "a matrix function is hooked by its function" begin
    for case in MATRIX_CASES
        # The hook is given both calls and tells them apart by the keyword.
        hook = c -> get(c.keywords, :whole_array, false) ?
            BRMDescriptionFragment(prose=("Of the whole matrix.",), covers=(c.id,)) : nothing
        hooked = _dotted_description(case.whole; hooks=(case.callable => hook,))
        @test hooked.complete
        @test "Of the whole matrix." in hooked.prose
        @test !("Of the whole matrix." in
            _dotted_description(case.dotted; hooks=(case.callable => hook,)).prose)
    end
end

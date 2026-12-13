# Run: julia --startup-file=no --project=test test/description_link_callables.jl
#
# The logit link and the logistic sigmoid are described as the functions the
# fitted model evaluates (todo 17cgg7z, from snag built-the-suppli-c84cd377):
#
# - `logit(p) ~ 1 + x` declares p through LogExpFunctions' `logit`, the
#   log-odds log(p/(1-p)); a cell's `logit(w[i])` is the same function. An
#   included SLIC model's `logit` is Stan's builtin of that name, the same
#   log-odds.
# - A cell's value-position `logistic(eta[i])` is LogExpFunctions' sigmoid,
#   emitted as Stan's `inv_logit`. StanBlocks binds `logistic` to Stan's
#   two-parameter logistic distribution, which a cell reaches only as a family
#   (the right side of `~`); there it keeps that meaning, and stays a coverage
#   gap until a law describes it.
using Test, BayesianRegressionModels, Distributions
using StanBlocks
using LogExpFunctions: LogExpFunctions

# Independent toy data: no downstream case-study model or data.
const LINK_DATA = (; trials=[3, 8, 5, 11], hits=[1, 4, 2, 7], x=[-0.8, 0.2, 0.7, 1.4],
    w=[0.2, 0.45, 0.6, 0.85], y=[0.3, -1.1, 0.8, 2.0], u=[[0.1, -0.3], [0.4, 0.2], [-0.6, 0.9], [1.2, 0.0]])

_link_calls(r, f) = filter(c -> c.kind === :call && c.callable === f, brm_description_components(r))
_has_eq(r, s) = any(e -> occursin(s, e), r.equations)

# An included SLIC model: its body is StanBlocks' own code, so its `logit` and
# `inv_logit` are Stan's builtins (as in test/description_bindings.jl).
module LinkSlicTerm
using BayesianRegressionModels, StanBlocks
function link_term end
const cell = @slic begin
    offset ~ std_normal()
    return logit(share) .+ inv_logit(offset)
end
function BayesianRegressionModels._sb_submodel_rhs!(stmts, data, target::Symbol, ::typeof(link_term), rhs)
    input = only(getargs(rhs)); key = name(input)
    data[key] = collect(parent(parent(input)))
    push!(stmts, Expr(:call, :~, target, Expr(:call, cell, Expr(:parameters, Expr(:kw, :share, key)))))
    :done
end
end
const link_term = LinkSlicTerm.link_term

# Each model, its callables that must be described, and an equation fragment
# each must render.
const LINK_CASES = (
    (label="formula logit(p) ~ 1 + x",
     model=@brm(LINK_DATA, begin
         logit(p) ~ 1 + x
         phi ~ Exponential(0.5)
         hits .~ BetaBinomial2.(trials, p, phi)
     end),
     callables=(LogExpFunctions.logit,), math=("\\operatorname{logit}\\left(",)),
    (label="cell logistic(eta[i])",
     model=@brm(LINK_DATA, begin
         eta ~ 1 + x
         phi ~ Exponential(0.5)
         @plate for i in eachindex(hits)
             hits[i] ~ BetaBinomial2(trials[i], logistic(eta[i]), phi)
         end
     end),
     callables=(LogExpFunctions.logistic,), math=("\\operatorname{logit}^{-1}\\left(",)),
    (label="cell logistic.(u[i]) and logit(w[i])",
     model=@brm(LINK_DATA, begin
         sigma ~ Exponential(1)
         @plate for i in eachindex(y)
             y[i] ~ Normal(sum(logistic.(u[i])) + logit(w[i]), sigma)
         end
     end),
     callables=(LogExpFunctions.logistic, LogExpFunctions.logit),
     math=("\\operatorname{logit}^{-1}\\left(", "\\operatorname{logit}\\left(")),
)

@testset "logit and logistic are described as the model evaluates them" begin
    for case in LINK_CASES
        @testset "$(case.label)" begin
            sb = SBBRMI(case.model)
            code, data = stan_code(sb), deepcopy(sb.data)
            d = brm_descriptor(sb)
            en = brm_description(d)
            de = brm_description(d; texts=description_texts(:de))
            for r in (en, de)
                @test r.complete
                @test isempty(r.diagnostics)
                @test !occursin("No scientific description", brm_description_markdown(r))
                for f in case.callables
                    @test !isempty(_link_calls(r, f))
                end
                for s in case.math
                    @test _has_eq(r, s)
                end
                # Never Stan's two-parameter logistic distribution.
                @test isempty(_link_calls(r, StanBlocks.stan.builtin.logistic))
            end
            # A law's parameter-convention label is localized, so the
            # languages' equations agree in number, not text.
            @test length(en.equations) == length(de.equations)
            @test en.model_id == de.model_id == d.id
            @test map(p -> p.id, en.priors) == map(p -> p.id, de.priors)
            # The description leaves the prepared model unchanged.
            @test stan_code(sb) == code
            @test isequal(sb.data, data)
        end
    end
end

@testset "the cell's logistic is the sigmoid the Stan program evaluates" begin
    sb = SBBRMI(LINK_CASES[2].model)
    @test occursin("inv_logit(", stan_code(sb))
    r = brm_description(sb)
    call = only(_link_calls(r, LogExpFunctions.logistic))
    @test length(call.arguments) == 1
end

@testset "a cell's inv_logit stays StanBlocks' own" begin
    # `inv_logit` has no Julia binding a cell rewrites: it is Stan's builtin.
    model = @brm(LINK_DATA, begin
        sigma ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(inv_logit(x[i]) + logit(w[i]), sigma)
        end
    end)
    r = brm_description(SBBRMI(model))
    @test r.complete
    @test !isempty(_link_calls(r, StanBlocks.stan.builtin.inv_logit))
    @test _has_eq(r, "\\frac{1}{1+\\exp\\left(-")
    @test _has_eq(r, "\\operatorname{logit}\\left(")
end

@testset "StanBlocks' own logit in an included SLIC model" begin
    data = (; w=LINK_DATA.w, y=LINK_DATA.y)
    model = @brm data begin
        mu ~ link_term(w)
        y .~ Normal.(mu, 1.0)
    end
    sb = SBBRMI(model; mod=@__MODULE__, total_groups=())
    # The term itself is the consumer's to describe; its body's calls are not.
    r = brm_description(sb; hooks=(link_term => c -> BRMDescriptionFragment(covers=(c.id,)),))
    @test r.complete
    @test isempty(r.diagnostics)
    call = only(_link_calls(r, StanBlocks.stan.builtin.logit))
    @test startswith(brm_description_math(call, call), "\\operatorname{logit}\\left(")
    @test !isempty(_link_calls(r, StanBlocks.stan.builtin.inv_logit))
end

@testset "qualified LogExpFunctions names are the same functions" begin
    model = @brm(LINK_DATA, begin
        sigma ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(LogExpFunctions.logistic(x[i]) + LogExpFunctions.logit(w[i]), sigma)
        end
    end)
    sb = SBBRMI(model)
    @test occursin("inv_logit(", stan_code(sb))
    r = brm_description(sb)
    @test r.complete
    @test !isempty(_link_calls(r, LogExpFunctions.logistic))
    @test !isempty(_link_calls(r, LogExpFunctions.logit))
    @test isempty(_link_calls(r, StanBlocks.stan.builtin.logistic))
end

@testset "a cell's logistic family stays Stan's logistic distribution" begin
    # On the right of `~`, `logistic(location, scale)` is the family the Stan
    # program scores (`_sb_cell_family`), not the sigmoid. No law describes it
    # yet, so it stays a reported gap rather than a wrong description.
    model = @brm(LINK_DATA, begin
        sigma ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] ~ logistic(x[i], sigma)
        end
    end)
    sb = SBBRMI(model)
    @test occursin("logistic_lpdf(", stan_code(sb)) || occursin("~ logistic(", stan_code(sb))
    @test !occursin("inv_logit(", stan_code(sb))
    r = brm_description(sb)
    family = only(_link_calls(r, StanBlocks.stan.builtin.logistic))
    @test length(family.arguments) == 2
    @test isempty(_link_calls(r, LogExpFunctions.logistic))
    @test !r.complete
    @test any(d -> startswith(d, "No scientific description for logistic at"), r.diagnostics)
end

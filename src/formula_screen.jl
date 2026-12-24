# The screen for model text that somebody typed, and the names it may call. A web
# app that builds a model from typed text evaluates it, so it checks the text here
# first (`brm_formula_violation`). This file uses nothing from the package:
# test/formula_security.jl loads it alone.
#
# THIS IS A SAFETY CHECK. A name enters `_BRM_FORMULA_CALLS` only if calling it
# just calculates from its arguments. A function that calls one of its arguments,
# runs a body, or reads names of the module the model is built in stays out, and
# so does one that reads or writes files. Every name BRM exports for formulas is
# either in that list or, with the reason, in `_BRM_FORMULA_EXCLUSIONS`;
# test/formula_security.jl holds the exports against both.

const _BRM_FORMULA_CALLS = Set{Symbol}([
    # Arithmetic, comparison and Julia's broadcast spellings of them.
    :(+), :(-), :(*), :(/), :(^), :(|), :(||), :(&),
    :(==), :(!=), :(<), :(>), :(<=), :(>=),
    Symbol(".+"), Symbol(".-"), Symbol(".*"), Symbol("./"), Symbol(".^"), Symbol(".%"),
    Symbol(".=="), Symbol(".!="), Symbol(".<"), Symbol(".>"), Symbol(".<="), Symbol(".>="),
    # Elementary functions and links.
    :log, :log2, :log10, :log1p, :exp, :exp2, :expm1,
    :sqrt, :hypot, :cbrt, :abs, :abs2, :sign, :floor, :ceil, :round,
    :sin, :cos, :tan, :asin, :acos, :atan,
    :min, :max, :clamp, :mod, :rem, :div,
    :logistic, :logit, :softmax, :logsumexp, :logexpm1, :log1pexp, :log1mexp,
    :normcdf, :norminvcdf,
    # Shapes and data. `Ref(p)` gives every row the whole of an argument, and
    # `vcat.(...)` holds each row's mixture components.
    :length, :unique, :sort, :size, :eltype, :nrow, :ncol, :Ref, :vcat, :groups,
    # Distributions.
    :Normal, :Poisson, :Binomial, :BinomialLogit, :Bernoulli, :BernoulliLogit, :Beta, :Gamma,
    :Exponential, :Cauchy, :TDist, :LocationScale, :LogNormal, :Weibull,
    :NegativeBinomial, :NegativeBinomial2, :BetaBinomial, :BetaBinomial2,
    :Geometric, :Laplace, :Uniform, :Logistic, :Gumbel, :Rayleigh, :Frechet, :Erlang,
    :Arcsine, :Chi, :Chisq, :NormalCanon, :SkewNormal, :SkewedExponentialPower,
    :MvNormal, :MixtureModel, :Dirichlet, :Multinomial, :DirichletMultinomial,
    :InverseGamma, :InverseGaussian, :VonMises, :CircularVonMises, :Pareto,
    :OrderedLogistic, :Ordinal, :Cumulative, :StoppingRatio,
    :LogitLink, :ProbitLink, :CloglogLink, :Categorical, :CategoricalLogit,
    :ZeroInflatedPoisson, :HurdlePoisson, :SkewDoubleExponential, :TruncatedNormal,
    :LKJCholesky, :LKJCovarianceFactor, :MvNormalCholesky, :Flat, :Horseshoe, :r2d2,
    :AR1Normal, :HiddenMarkov, :family_by, :product_distribution, :logpdf,
    # Evidence and weights around a distribution.
    :truncated, :censored, :restricted, :interval_censored, :coarsened,
    :primary_censored, :double_interval_censored, :censored_pmf,
    :weighted, :weights, :aweights, :fweights, :pweights, :uweights,
    :Weights, :AnalyticWeights, :FrequencyWeights, :ProbabilityWeights,
    # Formula terms and groupings.
    :zscale, :center, :standardize, :factor, :offset, :protect, :addprop,
    :s, :t2, :gp, :hsgp, :cov_by, :multigroup, :gmrf, :car, :cdar, :ar, :dar, :rw,
    :mo, :mo1, :mi, :me, :mm, :gr,
])

const _BRM_FORMULA_EXCLUSIONS = Dict{Symbol,String}(
    :constant => "evaluates names of the module the model is built in, as in `constant(ENV)`",
    :kernel => "runs the body of its `do` block",
    :ragged => "is only an input of `kernel(...) do`",
    :ode_rk45 => "calls the function given as its first argument",
    :ode_bdf => "calls the function given as its first argument",
    :effect => "names a prior; the screen admits it on the left of a statement only",
    :assign => "is a tag inside a parsed model and is never written",
    :doublepipe => "is a tag inside a parsed model and is never written",
    :sb_group_demo => "demonstrates a backend mechanism",
    :sb_group_clamped_demo => "demonstrates a backend mechanism",
    :AbstractWeights => "is an abstract type",
    :OrdinalStructure => "is an abstract type",
    :OrdinalLink => "is an abstract type",
    :UnitWeights => "needs a type parameter; `uweights` makes one",
    :FamilyBy => "is what `family_by` returns",
    :PrimaryCensored => "is what `primary_censored` returns",
    :DoubleIntervalCensored => "is what `double_interval_censored` returns",
)

"""
    brm_formula_calls() -> Set{Symbol}

The names that typed model text may call: arithmetic, elementary functions,
distributions and BRM's formula terms. Each one only calculates from its
arguments. The set is a fresh copy, so an application can add functions of its
own and pass the result as `calls=` to [`brm_formula_violation`](@ref). Add only
functions that do nothing but calculate from their arguments.

The names are looked up in the module that builds the model. That module has to
bind them to what BRM exports, as `using BayesianRegressionModels` does.
"""
brm_formula_calls() = copy(_BRM_FORMULA_CALLS)

"""
    BRMFormulaViolation(kind, found, msg)

Why [`brm_formula_violation`](@ref) refuses a model text. `msg` is written for
the author of the text and `found` holds the refused name or expression. An
application with its own wording can go by `kind`:

- `:call`: a function that is not among the allowed names
- `:callee`: a call of something other than a bare name, as `Base.exit()`
- `:macro`: a macro other than a nested `@brm`
- `:address`: a prior address that does not stand on the left of a statement
- `:statement`: a statement, block or assignment in the wrong place
- `:expression`: any other Julia syntax that a formula does not use
"""
struct BRMFormulaViolation <: Exception
    kind::Symbol
    found::Any
    msg::String
end
Base.showerror(io::IO, e::BRMFormulaViolation) = print(io, "BRMFormulaViolation: ", e.msg)

"""
    brm_formula_violation(source; calls=brm_formula_calls()) -> Union{Nothing,BRMFormulaViolation}

Check a model that somebody typed before building it: `nothing` if it is safe to
build, else the first violation, which can be thrown. `source` is the parsed
text, as `Meta.parse("begin\\n\$text\\nend")` returns it, and it is not evaluated.
Build the model from the same text.

Model text is Julia code that runs when the model is built. The check admits
calls of the names in `calls` only, written as bare names, and refuses
everything else that would run other code: qualified names, computed functions,
interpolation, assignments to an index, function definitions, and all macros but
a nested `@brm`. That includes `@plate` and `@scan`, whose bodies are ordinary
Julia statements.
"""
brm_formula_violation(source; calls=_BRM_FORMULA_CALLS) =
    _brm_screen(source, calls, false, true)

const _BRM_SCREEN_STATEMENTS = (:~, Symbol(".~"))

# Heads of a prior address, `sd(mu, g, x) ~ Exponential(1)`. They are admitted
# only on the left of a statement, where `@brm` turns the address into quoted
# names and never calls the head. Anywhere else the head would be a Julia call
# in this module, where `cor` is Statistics' function and `effect` is BRM's.
const _BRM_SCREEN_ADDRESS_HEADS = (:effect, :sd, :cor, :length_scale)
_brm_screen_address(x) = Meta.isexpr(x, :call) && x.args[1] in _BRM_SCREEN_ADDRESS_HEADS

# Keep `:.` out of this set. Only the broadcast-call shape with a bare
# allowlisted name and a tuple of arguments is admitted below.
const _BRM_SCREEN_HEADS = Set{Symbol}([
    :block, :call, :(=), :(||), :tuple, :vect, :ref,
    :kw, :parameters, :(...),
    :comparison, :&&,
])
# Julia parses `effect(mu, x) = 0.5` as a short function definition and wraps
# its value in a block that the author did not write.
_brm_screen_definition_value(lhs, value) = if _brm_screen_address(lhs) && Meta.isexpr(value, :block)
    written = filter(v -> !(v isa LineNumberNode), value.args)
    length(written) == 1 ? only(written) : value
else
    value
end
_brm_screen_indexing(x) = x isa Expr && (x.head === :ref || any(_brm_screen_indexing, x.args))
function _brm_screen(x, calls, inside_nested_brm::Bool, statement::Bool=false)
    x isa Union{Number, AbstractString, Symbol, LineNumberNode,
                Nothing, Bool, QuoteNode} && return nothing
    x isa Expr || return nothing
    if x.head == :macrocall
        x.args[1] === Symbol("@brm") ||
            return BRMFormulaViolation(:macro, x.args[1],
                "macro calls are not allowed in formulas (got $(x.args[1]))")
        inside_nested_brm &&
            return BRMFormulaViolation(:macro, x,
                "a nested predictor formula cannot contain another nested `@brm`")
        length(x.args) == 3 ||
            return BRMFormulaViolation(:macro, x,
                "nested `@brm` requires exactly one parenthesized predictor expression")
        payload = x.args[3]
        if payload isa Expr &&
           (payload.head == :block || payload.head == :(=) ||
            (payload.head == :call && !isempty(payload.args) && payload.args[1] in _BRM_SCREEN_STATEMENTS))
            return BRMFormulaViolation(:statement, payload,
                "nested `@brm(...)` accepts one predictor expression, not a block or statement")
        end
        return _brm_screen(payload, calls, true)
    end
    x.head in (:cmd, :string) &&
        return BRMFormulaViolation(:expression, x,
            "`$(x.head)` expressions are not allowed in formulas")
    (x.head == :quote || x.head == :$) &&
        return BRMFormulaViolation(:expression, x,
            "quote/interpolation expressions are not allowed in formulas")
    if x.head === :.
        # Julia parses Normal.(mu, sigma) as (:. Normal (:tuple mu sigma)).
        # A field reference has a quoted name in place of that tuple.
        length(x.args) == 2 && Meta.isexpr(x.args[2], :tuple) ||
            return BRMFormulaViolation(:callee, x, "qualified references are not allowed in formulas")
        fname, args = x.args
        fname isa Symbol && fname in calls ||
            return BRMFormulaViolation(fname isa Symbol ? :call : :callee, fname,
                "broadcast calls must use a bare allowlisted function name (got `$fname`)")
        return _brm_screen(args, calls, inside_nested_brm)
    elseif x.head == :call
        fname = x.args[1]
        if fname in _BRM_SCREEN_STATEMENTS
            statement && length(x.args) == 3 ||
                return BRMFormulaViolation(:statement, x, "a model statement must be a top-level formula line")
        elseif fname in _BRM_SCREEN_ADDRESS_HEADS
            return BRMFormulaViolation(:address, fname,
                "`$fname(...)` names a prior and must stand on the left of a statement, " *
                "as in `sd(mu, g) ~ Exponential(1)`")
        elseif fname isa Symbol && fname ∉ calls
            return BRMFormulaViolation(:call, fname,
                "function `$fname` is not in the formula allowlist. " *
                "Allowed: arithmetic, math, distributions, DSL operators.")
        end
        # Qualified/dotted calls (`Module.func(args…)`) are never allowlisted:
        # `fname` is an `Expr(:., …)`, not a Symbol, so the check above cannot
        # see it. Reject it explicitly (belt-and-suspenders alongside `:.`
        # being absent from `_BRM_SCREEN_HEADS`) with a clear message.
        if fname isa Expr && fname.head === :.
            return BRMFormulaViolation(:callee, fname,
                "qualified/dotted calls are not allowed in formulas (got `$fname`). " *
                "Use a bare allowlisted function name.")
        end
        # A computed callee is executable Julia while @brm constructs its IR.
        # In particular, a block callee can assign through a module binding
        # before returning its function. The formula-local walk skips call
        # heads, so those bindings are not converted to data columns. Admit
        # only the bare function names whose behavior the allowlist covers.
        fname isa Symbol || return BRMFormulaViolation(:callee, fname,
            "formula calls must use a bare allowlisted function name (got `$fname`)")
    end
    x.head ∉ _BRM_SCREEN_HEADS &&
        return BRMFormulaViolation(:expression, x,
            "expression type `:$(x.head)` is not allowed in formulas")
    # Statements stand on their own lines. A block or an indexed assignment
    # inside an expression is Julia that runs while the model is built. The names
    # in it are data columns, which refuse the assignment, but the screen does not
    # rely on that. `(name = terms)` still names a formula's term.
    x.head === :block && !statement &&
        return BRMFormulaViolation(:statement, x, "a block cannot stand inside a formula expression")
    x.head === :(=) && _brm_screen_indexing(x.args[1]) &&
        return BRMFormulaViolation(:statement, x, "indexed assignments are not allowed in formulas")
    # The left side of `address ~ prior`, `address .~ law` or `address = value`.
    target = !statement ? 0 : x.head === :(=) ? 1 :
             x.head === :call && x.args[1] in _BRM_SCREEN_STATEMENTS ? 2 : 0
    for (i, arg) in pairs(x.args)
        parts = i == target && _brm_screen_address(arg) ? arg.args[2:end] :
                i == 2 && target == 1 ? (_brm_screen_definition_value(x.args[1], arg),) : (arg,)
        for part in parts
            v = _brm_screen(part, calls, inside_nested_brm, statement && x.head === :block)
            v === nothing || return v
        end
    end
    nothing
end

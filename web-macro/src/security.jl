# DOs in dependency order. Every feature is a focused @dynamicstruct:
# - Backend/data lives on `AppData`: `dataset`, `run(text, ns)` with its pipeline
#   data, `step_chain` / `compute_steps` for polling_fetchindex, `context` for
#   per-request namespace/run bundles.
# - UI/HTML lives on the routes structs: `PipelineRoutes` owns the formula
#   editor page, per-step render dispatch, and `context!`; the `@include
#   examples` sub-struct owns the examples list/detail/mark routes plus the
#   `entries`/`find`/`find_by_slug`/`persist!` operations that construct
#   ExampleEntry instances with the right `__parent__` for URL construction.
struct FormulaSecurityError <: Exception
    msg::String
end
Base.showerror(io::IO, e::FormulaSecurityError) = print(io, "FormulaSecurityError: ", e.msg)

const _MODEL_STATEMENTS = (:~, Symbol(".~"))
_ALLOWED_CALLS = Set{Symbol}([
    :(+), :(-), :(*), :(/), :(^), :(|), :(||), :(&),
    :(==), :(!=), :(<), :(>), :(<=), :(>=),
    :log, :log2, :log10, :log1p, :exp, :exp2, :expm1,
    :sqrt, :hypot, :cbrt, :abs, :abs2, :sign, :floor, :ceil, :round,
    :sin, :cos, :tan, :asin, :acos, :atan,
    :min, :max, :clamp, :mod, :rem, :div,
    :logistic, :logit, :softmax, :logsumexp,
    :log_abs_tanh, :log_square_tanh,
    :Normal, :Poisson, :Binomial, :BinomialLogit, :Bernoulli, :BernoulliLogit, :Beta, :Gamma,
    :Exponential, :Cauchy, :TDist, :LocationScale, :LogNormal, :Weibull,
    :NegativeBinomial, :NegativeBinomial2, :BetaBinomial, :BetaBinomial2,
    :Geometric, :Laplace, :Uniform,
    :MvNormal, :MixtureModel, :Dirichlet,
    :InverseGamma, :InverseGaussian, :VonMises, :CircularVonMises, :Pareto,
    :OrderedLogistic, :Ordinal, :Cumulative, :StoppingRatio,
    :LogitLink, :ProbitLink, :CloglogLink, :Categorical, :CategoricalLogit,
    :zscale, :center, :standardize, :factor, :offset, :protect,
    :s, :bs, :t2, :gp, :hsgp, :ar, :dar, :ar1, :mo, :mo1, :mi,
    :cbind, :mvbind, :mm, :gr, :dp, :me, :centered,
    :Horseshoe, :ZeroInflatedPoisson, :HurdlePoisson, :weighted,
    :length, :unique, :sort, :size, :eltype, :nrow, :ncol,
    # BRM 0.3.0's per-row laws: the law wrappers, `Ref(p)` for an argument every
    # row receives whole, and `vcat.(...)` for each row's mixture components.
    :truncated, :censored, :interval_censored, :Ref, :vcat,
    :SkewDoubleExponential, :LKJCholesky,
    # Julia's broadcast spellings of arithmetic and comparison.
    Symbol(".+"), Symbol(".-"), Symbol(".*"), Symbol("./"), Symbol(".^"), Symbol(".%"),
    Symbol(".=="), Symbol(".!="), Symbol(".<"), Symbol(".>"), Symbol(".<="), Symbol(".>="),
])

# Heads of a prior address, `sd(mu, g, x) ~ Exponential(1)`. They are admitted
# only on the left of a statement, where `@brm` turns the address into quoted
# names and never calls the head. Anywhere else the head would be a Julia call
# in this module, where `cor` is Statistics' function and `effect` is BRM's.
const _PRIOR_ADDRESS_HEADS = (:effect, :sd, :cor, :length_scale)
_is_prior_address(x) = Meta.isexpr(x, :call) && x.args[1] in _PRIOR_ADDRESS_HEADS

# Keep `:.` out of this set. Only the broadcast-call shape with a bare
# allowlisted name and a tuple of arguments is admitted below.
_SAFE_HEADS = Set{Symbol}([
    :block, :call, :(=), :(||), :tuple, :vect, :ref,
    :kw, :parameters, :(...),
    :comparison, :&&,
])
# Julia parses `effect(mu, x) = 0.5` as a short function definition and wraps
# its value in a block that the author did not write.
_definition_value(lhs, value) = if _is_prior_address(lhs) && Meta.isexpr(value, :block)
    written = filter(v -> !(v isa LineNumberNode), value.args)
    length(written) == 1 ? only(written) : value
else
    value
end
_has_indexing(x) = x isa Expr && (x.head === :ref || any(_has_indexing, x.args))
walk(x) = _walk(x, false, true)
_walk(x, inside_nested_brm::Bool, statement::Bool=false) = begin
    x isa Union{Number, AbstractString, Symbol, LineNumberNode,
                Nothing, Bool, QuoteNode} && return nothing
    x isa Expr || return nothing
    if x.head == :macrocall
        x.args[1] === Symbol("@brm") ||
            return FormulaSecurityError(
                "macro calls are not allowed in formulas (got $(x.args[1]))")
        inside_nested_brm &&
            return FormulaSecurityError(
                "a nested predictor formula cannot contain another nested `@brm`")
        length(x.args) == 3 ||
            return FormulaSecurityError(
                "nested `@brm` requires exactly one parenthesized predictor expression")
        payload = x.args[3]
        if payload isa Expr &&
           (payload.head == :block || payload.head == :(=) ||
            (payload.head == :call && !isempty(payload.args) && payload.args[1] in _MODEL_STATEMENTS))
            return FormulaSecurityError(
                "nested `@brm(...)` accepts one predictor expression, not a block or statement")
        end
        return _walk(payload, true)
    end
    x.head in (:cmd, :string) &&
        return FormulaSecurityError(
            "`$(x.head)` expressions are not allowed in formulas")
    (x.head == :quote || x.head == :$) &&
        return FormulaSecurityError(
            "quote/interpolation expressions are not allowed in formulas")
    if x.head === :.
        # Julia parses Normal.(mu, sigma) as (:. Normal (:tuple mu sigma)).
        # A field reference has a quoted name in place of that tuple.
        length(x.args) == 2 && Meta.isexpr(x.args[2], :tuple) ||
            return FormulaSecurityError("qualified references are not allowed in formulas")
        fname, args = x.args
        fname isa Symbol && fname in _ALLOWED_CALLS ||
            return FormulaSecurityError(
                "broadcast calls must use a bare allowlisted function name (got `$fname`)")
        return _walk(args, inside_nested_brm)
    elseif x.head == :call
        fname = x.args[1]
        if fname in _MODEL_STATEMENTS
            statement && length(x.args) == 3 ||
                return FormulaSecurityError("a model statement must be a top-level formula line")
        elseif fname in _PRIOR_ADDRESS_HEADS
            return FormulaSecurityError(
                "`$fname(...)` names a prior and must stand on the left of a statement, " *
                "as in `sd(mu, g) ~ Exponential(1)`")
        elseif fname isa Symbol && fname ∉ _ALLOWED_CALLS
            return FormulaSecurityError(
                "function `$fname` is not in the formula allowlist. " *
                "Allowed: arithmetic, math, distributions, DSL operators.")
        end
        # Qualified/dotted calls (`Module.func(args…)`) are never allowlisted:
        # `fname` is an `Expr(:., …)`, not a Symbol, so the check above cannot
        # see it. Reject it explicitly (belt-and-suspenders alongside `:.`
        # being absent from `_SAFE_HEADS`) with a clear message.
        if fname isa Expr && fname.head === :.
            return FormulaSecurityError(
                "qualified/dotted calls are not allowed in formulas (got `$fname`). " *
                "Use a bare allowlisted function name.")
        end
        # A computed callee is executable Julia while @brm constructs its IR.
        # In particular, a block callee can assign through a module binding
        # before returning its function. The formula-local walk skips call
        # heads, so those bindings are not converted to data columns. Admit
        # only the bare function names whose behavior the allowlist covers.
        fname isa Symbol || return FormulaSecurityError(
            "formula calls must use a bare allowlisted function name (got `$fname`)")
    end
    x.head ∉ _SAFE_HEADS &&
        return FormulaSecurityError(
            "expression type `:$(x.head)` is not allowed in formulas")
    # Statements stand on their own lines. A block or an indexed assignment
    # inside an expression is Julia that runs while the model is built. The names
    # in it are data columns, which refuse the assignment, but the screen does not
    # rely on that. `(name = terms)` still names a formula's term.
    x.head === :block && !statement &&
        return FormulaSecurityError("a block cannot stand inside a formula expression")
    x.head === :(=) && _has_indexing(x.args[1]) &&
        return FormulaSecurityError("indexed assignments are not allowed in formulas")
    # The left side of `address ~ prior`, `address .~ law` or `address = value`.
    target = !statement ? 0 : x.head === :(=) ? 1 :
             x.head === :call && x.args[1] in _MODEL_STATEMENTS ? 2 : 0
    for (i, arg) in pairs(x.args)
        parts = i == target && _is_prior_address(arg) ? arg.args[2:end] :
                i == 2 && target == 1 ? (_definition_value(x.args[1], arg),) : (arg,)
        for part in parts
            v = _walk(part, inside_nested_brm, statement && x.head === :block)
            v === nothing || return v
        end
    end
    nothing
end

# A law whose family is chosen by data (snag prior-family-cho-6d86788a, user
# pick on decision 0isrc0g): one compiled program serves every choice, because
# the backends score each family on the entries its code selects rather than
# writing the chosen family into the program.

"""
    family_by(code, D1, D2, …)

The law `Dk` for `k = code`: a family chosen by integer data. `code` is in
`1:K` for `K` laws, Julia's 1-based convention, as `Categorical` uses it. The
laws share one variate form and value support (all continuous, or all
discrete).

Inside `@brm` it is a law like any other, so it goes wherever a law goes, and a
change of `code` rebinds data instead of compiling a new program:

```julia
p ~ family_by(k, LogNormal(a, b), Gamma(c, d), Normal(e, f))
params[1:n] .~ restricted.(family_by.(code, LogNormal.(m, s), Gamma.(m, s),
                                      Normal.(m, s)), lo, hi)
y .~ family_by.(model, Poisson.(mu), NegativeBinomial2.(mu, phi))
```

A scalar `code` selects one law for a scalar statement or for every entry of a
vector one; a vector `code` selects per entry (per row, for a response). Each entry has its selected
law's support, narrowed by any bounds a `restricted` or `truncated` wrapper
gives. The backends score each family only on the entries its code selects,
so an argument a family does not read where it is not selected is never
evaluated there.

Evaluated in plain Julia, `family_by(code, D1, D2, …)` returns a
[`FamilyBy`](@ref) that holds every law and delegates to the selected one.
"""
function family_by end

"""
    FamilyBy{S,C} <: UnivariateDistribution{S}

The law [`family_by`](@ref) returns in plain Julia: `components[code]`, with
every component kept. Density, distribution function, support, moments and
draws delegate to the selected component.
"""
struct FamilyBy{S<:Distributions.ValueSupport,C<:Tuple} <: Distributions.Distribution{Univariate,S}
    code::Int
    components::C
end

function family_by(code::Integer, components::Distributions.UnivariateDistribution...)
    K = length(components)
    K >= 1 || throw(ArgumentError("family_by needs at least one law"))
    code isa Bool && throw(ArgumentError(
        "family_by: the code must be an integer in 1:$K, got the Bool $code"))
    1 <= code <= K || throw(ArgumentError(
        "family_by: the code must be in 1:$K, got $code"))
    supports = unique(map(Distributions.value_support ∘ typeof, components))
    length(supports) == 1 || throw(ArgumentError(
        "family_by: the laws must share one value support (all continuous " *
        "or all discrete), got $(join(supports, ", "))"))
    FamilyBy{only(supports),typeof(components)}(Int(code), components)
end
family_by(code, components...) = throw(ArgumentError(
    "family_by(code, D1, D2, …) takes an integer code and univariate laws, " *
    "got $(typeof(code)) and $(join(map(typeof, components), ", "))"))

_family_by_selected(d::FamilyBy) = d.components[d.code]

for f in (:logpdf, :pdf, :cdf, :logcdf, :ccdf, :logccdf, :quantile,
          :cquantile, :invlogcdf, :invlogccdf)
    @eval Distributions.$f(d::FamilyBy, x::Real) = Distributions.$f(_family_by_selected(d), x)
end
for f in (:minimum, :maximum, :mean, :var, :std, :median, :mode)
    @eval Distributions.$f(d::FamilyBy) = Distributions.$f(_family_by_selected(d))
end
Distributions.insupport(d::FamilyBy, x::Real) = Distributions.insupport(_family_by_selected(d), x)
Base.rand(rng::Random.AbstractRNG, d::FamilyBy) = rand(rng, _family_by_selected(d))
Distributions.params(d::FamilyBy) = (d.code, d.components)
Base.show(io::IO, d::FamilyBy) =
    print(io, "family_by(", d.code, ", ", join(map(repr, d.components), ", "), ")")

brm_distribution_type(::typeof(family_by)) = FamilyBy

# The laws after the code share one variate form and value support; the code
# itself is data, not a law.
function _brm_distribution_shape(::Type{<:FamilyBy}, args)
    length(args) >= 2 || error(
        "BRM preparation: `family_by(code, D1, D2, …)` needs a code and at least one law")
    laws = args[2:end]
    shapes = map(laws) do law
        law isa ExprColumn || error(
            "BRM preparation: every law of `family_by` is a distribution call, got `$law`")
        shape = _brm_distribution_shape(law)
        isnothing(shape) && error(
            "BRM preparation: `family_by` law `$law` is not a distribution BRM knows")
        shape
    end
    all(==(first(shapes)), shapes) || error(
        "BRM preparation: the laws of `family_by` must share one variate form and " *
        "value support (all continuous or all discrete)")
    first(shapes)
end

# ---- Shared by both backends -------------------------------------------------

# A prepared prior that is a `family_by` law: bare, with declaration bounds
# (`restricted(family_by(…), lo, hi)` arrives as `family_by(…; lower, upper)`),
# or normalized by `truncated`.
_brm_is_family_by(_) = false
_brm_is_family_by(prior::_BRMPreparedExpr) = prior.callable === family_by ||
    (prior.callable === truncated && !isempty(prior.args) &&
     first(prior.args) isa _BRMPreparedExpr && first(prior.args).callable === family_by)

# The code and laws of a prepared `family_by` prior, with its bounds moved
# into every law: per entry, `truncated(family_by(c, A, B), l, u)` is
# `family_by(c, truncated(A, l, u), truncated(B, l, u))`, and a declaration
# bound narrows the selected law's support alike.
function _brm_family_by_parts(prior::_BRMPreparedExpr, target; prefix)
    if prior.callable === truncated
        inner = first(prior.args)
        bounds = length(prior.args) == 3 && isempty(prior.kwargs) ?
            (; lower=prior.args[2], upper=prior.args[3]) :
            length(prior.args) == 1 && all(in((:lower, :upper)), keys(prior.kwargs)) ?
            prior.kwargs : error("$prefix: `$target` takes `truncated(family_by(…), lower, upper)` " *
                "or `truncated(family_by(…); lower, upper)`")
        wrap = law -> _BRMPreparedExpr(truncated, (law,), bounds)
    else
        inner = prior
        bounds = (; (k => v for (k, v) in pairs(prior.kwargs) if k in (:lower, :upper))...)
        wrap = law -> isempty(bounds) ? law :
            _BRMPreparedExpr(law.callable, law.args, merge(law.kwargs, bounds))
    end
    all(in((:lower, :upper)), keys(inner.kwargs)) || error(
        "$prefix: `$target ~ family_by(…)` takes no keywords besides bounds")
    length(inner.args) >= 2 || error(
        "$prefix: `$target ~ family_by(code, D1, D2, …)` needs a code and at least one law")
    code, laws = first(inner.args), map(_brm_family_by_restricted_law, inner.args[2:end])
    for law in laws
        law isa _BRMPreparedExpr && law.callable isa Union{Type,typeof(truncated)} ||
            error("$prefix: every law of `$target ~ family_by(…)` is a distribution " *
                "call such as `Normal(a, b)`, got `$(_brm_family_by_text(law))`")
        if !isempty(bounds) && (law.callable === truncated ||
                any(in((:lower, :upper)), keys(law.kwargs)))
            error("$prefix: `$target`: bound either the whole `family_by` law or each " *
                "of its laws, not both")
        end
    end
    (; code, laws=map(wrap, laws))
end
# A law of `family_by` takes `restricted(D, lower, upper)` as a prior does: the
# declaration-bound form `D(…; lower, upper)` (`_brm_restricted_law`), an
# infinite end left open.
_brm_family_by_restricted_law(law) = law
function _brm_family_by_restricted_law(law::_BRMPreparedExpr)
    law.callable === restricted || return law
    base, bounds = length(law.args) == 3 && isempty(law.kwargs) ?
        (law.args[1], (; lower=law.args[2], upper=law.args[3])) :
        length(law.args) == 1 && all(in((:lower, :upper)), keys(law.kwargs)) ?
        (only(law.args), law.kwargs) : error("BRM preparation: `restricted` takes a " *
            "distribution and its bounds, `restricted(D, lower, upper)` or `restricted(D; lower, upper)`")
    base isa _BRMPreparedExpr && !any(in((:lower, :upper)), keys(base.kwargs)) || error(
        "BRM preparation: `restricted(D, ...)` needs a distribution call `D(args...)` " *
        "without `lower`/`upper` keywords of its own")
    open = (; (k => v for (k, v) in pairs(bounds)
        if !(v isa Real && v == (k === :lower ? -Inf : Inf)))...)
    _BRMPreparedExpr(base.callable, base.args, merge(base.kwargs, open))
end
_brm_family_by_text(x::_BRMPreparedExpr) = string(x.callable, "(…)")
_brm_family_by_text(x::_BRMPreparedRef) = string(x.name)
_brm_family_by_text(x) = repr(x)

# The code's value checked against `K` laws: one integer in `1:K`, or for a
# declared vector of `n` elements one per element. `n === nothing` is a scalar
# parameter or a response row, which takes one integer.
# In a `@plate` cell, `family_by` is an observation's law. A cell latent's
# law is one family per cell: its declaration (support, transform) is that
# family's, which a code cannot choose there. The same model declares the
# latents as one vector outside the cell, whose law family_by chooses per
# entry, and reads an entry in each cell.
_brm_cell_latent_family_by_error(prefix, kernel, lhs) = error(
    "$prefix: kernel `$kernel` cell latent `$lhs`: in a `@plate` cell `family_by` chooses " *
    "an observation's law (`y[i] ~ family_by(code[i], …)`), not a cell latent's. Declare " *
    "the latents as a vector outside the cell, `$(lhs)[1:n] .~ family_by.(code, D1.(…), " *
    "D2.(…))`, and read `$(lhs)[i]` in the cell")

function _brm_family_by_check_code(target, value, K, n; prefix)
    integer(x) = x isa Integer && !(x isa Bool)
    if integer(value)
        1 <= value <= K || error("$prefix: the `family_by` code of `$target` is $value, " *
            "outside 1:$K (one per law, in the order written)")
        return value
    end
    value isa AbstractVector && all(integer, value) || error(
        "$prefix: the `family_by` code of `$target` must be integer data " *
        "(an integer, or a vector of integers), got $(typeof(value))")
    n === nothing && error("$prefix: `$target` is one value, so its `family_by` code is " *
        "one integer, got a vector of $(length(value))")
    length(value) == n || error("$prefix: the `family_by` code of `$target` has " *
        "$(length(value)) entries, not one per element ($n)")
    bad = findfirst(c -> !(1 <= c <= K), value)
    bad === nothing || error("$prefix: the `family_by` code of `$target` is $(value[bad]) " *
        "at entry $bad, outside 1:$K (one per law, in the order written)")
    value
end

# A law's own support, before any bounds: from the family itself, read with
# unit arguments (`_brm_total_family_support`), except where it depends on the
# arguments (`Uniform`), which the caller supplies.
_brm_family_by_natural_support(law::_BRMPreparedExpr, target; prefix) =
    _brm_family_by_natural_support(law.callable, law.args, target; prefix)
_brm_family_by_natural_support(law::ExprColumn, target; prefix) =
    _brm_family_by_natural_support(getf(law), getargs(law), target; prefix)
_brm_family_by_natural_support(law, target; prefix) = error(
    "$prefix: `$target`: every `family_by` law is a distribution call, got `$law`")
function _brm_family_by_natural_support(f, args, target; prefix)
    f === Flat && return (-Inf, Inf)
    f === Uniform && return nothing
    if f === LocationScale
        base = last(args)
        base isa Union{_BRMPreparedExpr,ExprColumn} ||
            error("$prefix: `$target`: a `family_by` law `LocationScale(μ, σ, D)` needs D a distribution call")
        lo, hi = _brm_family_by_natural_support(base, target; prefix)
        isinf(lo) && isinf(hi) || error(
            "$prefix: `$target`: a `family_by` law `LocationScale(μ, σ, D)` needs D on the whole real line")
        return (-Inf, Inf)
    end
    f isa Type || error("$prefix: `$target`: `family_by` law `$f` is not a distribution type")
    Float64.(_brm_total_family_support(f, target))
end

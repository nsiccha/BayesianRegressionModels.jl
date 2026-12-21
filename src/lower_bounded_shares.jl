# Lower-bounded completion laws retain their normalization independently of
# the shares geometry. The first numeric argument is the effective lower
# support; the remaining arguments belong to the authored base family.
struct _BRMLowerLaw{F,N,A<:Tuple}
    args::A
end
(::Type{_BRMLowerLaw{F,N}})(args...) where {F,N} =
    _BRMLowerLaw{F,N,typeof(args)}(args)
Base.minimum(d::_BRMLowerLaw) = first(d.args)
Base.maximum(::_BRMLowerLaw) = Inf
function Distributions.logpdf(d::_BRMLowerLaw{F,N}, x::Real) where {F,N}
    lo, args = first(d.args), Base.tail(d.args)
    x >= lo && isfinite(lo) || return -Inf
    base = F(args...)
    # At the base support's lower endpoint the surviving probability is
    # exactly one. Keep that constant explicit, including its zero derivative.
    normalizer = N && lo > minimum(base) ? logccdf(base, lo) : zero(x)
    logpdf(base, x) - normalizer
end

_brm_lower_family(::Any) = false
_brm_lower_family(::Type{<:_BRMLowerLaw}) = true
_brm_lower_normalized(::Type{<:_BRMLowerLaw{F,N}}) where {F,N} = N
_brm_lower_base(::Type{<:_BRMLowerLaw{F}}) where {F} = F

# As with grouped shares, put a standard normal on the unconstrained
# coordinate and observe the exact density remainder. This changes only the
# prior/likelihood split: x = lo + exp(z), with log-Jacobian z. `A` is the
# law's arity (`-1` when not stated), so a graph adapter
# (`ext/rk_distribution_graphs.jl`) can state the signature.
struct _BRMLowerEntryWeight{F,A} end
_BRMLowerEntryWeight{F}() where {F} = _BRMLowerEntryWeight{F,-1}()
function (::_BRMLowerEntryWeight{F})(z, x, args...) where {F}
    logpdf(F(args...), x) + z + (z * z + log(2pi)) / 2
end

# Any other continuous univariate completion law, non-centered: the law's own
# support transform carries a standard normal draw to its value, `x = T(z)`, by
# the standard unconstraining maps read from the law's support at the point
# (the identity on the real line, `lo + exp(z)` above a lower bound,
# `hi - exp(z)` below an upper one, `lo + (hi - lo) * logistic(z)` on an
# interval). Each entry observes the exact density remainder
# `logpdf(law, x) + log|T'(z)| - log N(z; 0, 1)`. These are the coordinates the
# centred lowering samples (and SBBRMI's unconstrained entries), so the density
# is the centred one; only the prior/likelihood split differs, which puts a law
# that reads the units' draws into their units' conditionals.
#
# `Vararg{Any,N}` specializes on the arguments' count: a bare `args...`
# leaves the law's constructor dispatched at run time.
struct _BRMSupportEntryValue{F} end
(::_BRMSupportEntryValue{F})(z, args::Vararg{Any,N}) where {F,N} =
    first(_brm_support_transform(F(args...), z))
struct _BRMSupportEntryWeight{F} end
function (::_BRMSupportEntryWeight{F})(z, x, args::Vararg{Any,N}) where {F,N}
    d = F(args...)
    logpdf(d, x) + last(_brm_support_transform(d, z)) + (z * z + log(2pi)) / 2
end
# `(T(z), log|T'(z)|)` for the support of `d`.
function _brm_support_transform(d, z)
    lo, hi = minimum(d), maximum(d)
    if isfinite(lo) && isfinite(hi)
        width = hi - lo
        (lo + width * LogExpFunctions.logistic(z),
            log(width) - LogExpFunctions.log1pexp(-z) - LogExpFunctions.log1pexp(z))
    elseif isfinite(lo)
        (lo + exp(z), z)
    elseif isfinite(hi)
        (hi - exp(z), z)
    else
        (z, zero(z))
    end
end

function _brm_lower_parts(f, args, kwargs)
    f in (truncated, restricted) || return nothing
    length(args) in (1, 3) || error("@brm: a bounded completion needs a base law and lower/upper bounds")
    all(k -> k in (:lower, :upper), keys(kwargs)) || error(
        "@brm: a bounded completion takes only lower/upper keywords")
    length(args) == 3 && !isempty(kwargs) && error(
        "@brm: a bounded completion cannot mix positional and keyword bounds")
    lo, hi = length(args) == 3 ? args[2:3] :
        (get(kwargs, :lower, nothing), get(kwargs, :upper, nothing))
    # A model writes an open endpoint as `nothing` in a positional
    # broadcast. Before preparation that literal is an unbound name.
    lo, hi = _brm_normalize_response_bound(lo), _brm_normalize_response_bound(hi)
    (hi === nothing || hi === Inf) || error(
        "@brm: shares with a finite upper bound need a box-constrained simplex; " *
        "the lower-bounded shares geometry requires an open upper end")
    lo === nothing && (lo = -Inf)
    (; base=first(args), lower=lo, normalized=f === truncated)
end
_brm_lower_parts(d::ExprColumn) = _brm_lower_parts(getf(d), getargs(d), getkwargs(d))
_brm_lower_parts(d::_BRMPreparedExpr) = _brm_lower_parts(d.callable, d.args, d.kwargs)

function _brm_cell_lower_parts(law, scope)
    f = _sb_cell_binding(scope, first(law.args))
    f in (truncated, restricted) || return nothing
    law = _brm_cell_bound_arguments(f, law)
    args, kwargs = Any[], Pair{Symbol,Any}[]
    for arg in law.args[2:end]
        if Meta.isexpr(arg, :parameters)
            append!(kwargs, (a.args[1] => a.args[2] for a in arg.args))
        elseif Meta.isexpr(arg, :kw)
            push!(kwargs, arg.args[1] => arg.args[2])
        else
            push!(args, arg)
        end
    end
    _brm_lower_parts(f, Tuple(args), (; kwargs...))
end

function _brm_lower_floor(F)
    F isa Type && F <: ContinuousUnivariateDistribution || error(
        "@brm: a bounded completion needs a continuous univariate base family")
    # These supports do not depend on the base law's sampled arguments.
    # Inferring a support from unit arguments silently gives the wrong map
    # for, for example, Pareto with a live scale or a shifted distribution.
    F in (Normal, Cauchy, TDist, Logistic, Laplace, Gumbel) && return -Inf
    F in (LogNormal, Gamma, Exponential, Weibull, InverseGamma,
        InverseGaussian, Rayleigh, Chi, Chisq, FDist, BetaPrime) && return 0.
    error("@brm: lower-bounded completions need a registered fixed, open-upper " *
        "base support; `$F` may have finite or parameter-dependent endpoints")
end
_brm_effective_lower(lo::Real, floor::Real) = max(lo, floor)
_brm_effective_lower(lo, floor::Real) = max.(lo, floor)
# Recorded sources (`@_brm_source`), as are the maps below that the RK
# geometries of lower-bounded shares call, so that `cpp_source` translates them.
@_brm_source _brm_lower_at(lo::Real, j) = lo
@_brm_source _brm_lower_at(lo, j) = lo[j]
@_brm_source _brm_lower_slice(lo::Real, rows) = lo
@_brm_source _brm_lower_slice(lo, rows) = view(lo, rows)
@_brm_source _brm_lower_sum(lo::Real, n) = n * lo
@_brm_source _brm_lower_sum(lo, n) = sum(lo)

function _rk_lower_completion_law(d::_BRMPreparedExpr)
    spec = _brm_lower_parts(d)
    spec === nothing && return d
    base = spec.base
    base isa _BRMPreparedExpr && isempty(base.kwargs) || error(
        "RK backend: a bounded completion needs a positional base distribution call")
    floor = _brm_lower_floor(base.callable)
    lower = floor == -Inf ? spec.lower : spec.lower isa Real ? max(spec.lower, floor) :
        _BRMPreparedExpr(_brm_effective_lower, (spec.lower, floor), (;))
    _BRMPreparedExpr(_BRMLowerLaw{base.callable,spec.normalized},
        (lower, base.args...), (;))
end

function _brm_validate_lower_completion(plan, lo)
    lo isa Real || length(lo) == length(plan.values) || throw(DimensionMismatch(
        "mi($(plan.source)): lower bounds must have one entry per response row"))
    all(isfinite, lo isa Real ? (lo,) : lo) || throw(ArgumentError(
        "mi($(plan.source)): lower bounds must be finite"))
    for j in plan.observed_indices
        plan.values[j] >= _brm_lower_at(lo, j) || throw(ArgumentError(
            "mi($(plan.source)): observed row $j lies below its lower bound $(_brm_lower_at(lo, j))"))
    end
    _brm_mi_grouped(plan.totals) || return nothing
    t = plan.totals
    rows = plan.missing_indices[t.nfree+1:end]
    start = 1
    for (k, stop) in enumerate(t.ends)
        lower = lo isa Real ? lo : view(lo, rows[start:stop])
        _brm_lower_shares_valid(t.residuals[k], lower, stop-start+1) || throw(ArgumentError(
            "mi($(plan.source))::shares: group $k has residual $(t.residuals[k]) " *
            "and lower-bound sum $(_brm_lower_sum(lower, stop-start+1)); " *
            "multiple missing entries require positive slack, a singleton requires nonnegative slack"))
        start = stop + 1
    end
    nothing
end
function _brm_validate_positive_residuals(plan)
    _brm_mi_grouped(plan.totals) || return nothing
    all(>(0), plan.totals.residuals) || throw(ArgumentError(
        "mi($(plan.source))::shares: the positive law requires positive group residuals"))
    nothing
end

function _rk_validate_lower_completion(plan, distribution, columns)
    _brm_lower_family(distribution.callable) || return nothing
    lower = first(distribution.args)
    refs = _brm_prepared_references(lower)
    all(r -> haskey(columns, r), refs) || return nothing
    values = (; (r => columns[r] for r in refs)...)
    lo = [_brm_eval_prepared_expr(lower, values, j) for j in eachindex(plan.values)]
    _brm_validate_lower_completion(plan, lo)
end

# A singleton is exactly its residual, including an endpoint admitted by the
# law. With two or more entries the slack must be strictly positive: there is
# no full-dimensional continuous simplex at zero slack.
@_brm_source function _brm_lower_shares_valid(total, lo, n)
    slack = total - _brm_lower_sum(lo, n)
    isfinite(slack) && (n == 1 ? slack >= 0 : slack > 0)
end
# No early return: a recorded source takes none inside a loop.
@_brm_source function _brm_lower_grouped_valid(ends, residuals, lo)
    start, valid = 1, true
    for (k, stop) in enumerate(ends)
        valid = valid && _brm_lower_shares_valid(residuals[k],
            _brm_lower_slice(lo, start:stop), stop-start+1)
        start = stop + 1
    end
    valid
end
@_brm_source function _brm_shares_values(y::AbstractVector, total::Real, lo)
    n = length(y) + 1
    n == 1 && return [total + zero(eltype(y))]
    slack = total - _brm_lower_sum(lo, n)
    # Outside the proposal domain provide finite values; the law and Jacobian
    # reject the point before evaluating logarithms at the empty simplex.
    slack > 0 && isfinite(slack) || return [zero(eltype(y)) +
        (isfinite(_brm_lower_at(lo, j)) ? _brm_lower_at(lo, j) : 0.) for j in 1:n]
    _brm_shares_values(y, slack) .+ lo
end
@_brm_source function _brm_lower_shares_logjac(y, total, lo)
    n = length(y) + 1
    _brm_lower_shares_valid(total, lo, n) || return -Inf
    n == 1 && return zero(eltype(y))
    slack = total - _brm_lower_sum(lo, n)
    sum(_brm_shares_log_values(y, slack)) - log(slack)
end
function _brm_shares_coordinates(x, lo)
    if length(x) == 1
        x[1] >= _brm_lower_at(lo, 1) || throw(ArgumentError(
            "a singleton shares value must respect its lower bound"))
        return Float64[]
    end
    all(>(0), x .- lo) || throw(ArgumentError(
        "shares values must be strictly above their row lower bounds"))
    _brm_shares_coordinates(x .- lo)
end
@_brm_source function _brm_grouped_shares_values(y::AbstractVector, ends, residuals, lo)
    out = similar(y, last(ends))
    start, coordinate = 1, 1
    for (k, stop) in enumerate(ends)
        n = stop - start + 1
        out[start:stop] = _brm_shares_values(view(y, coordinate:coordinate+n-2),
            residuals[k], _brm_lower_slice(lo, start:stop))
        start, coordinate = stop + 1, coordinate + n - 1
    end
    out
end
function _brm_grouped_shares_coordinates(x, ends, lo)
    out = Float64[]
    start = 1
    for stop in ends
        append!(out, _brm_shares_coordinates(view(x, start:stop), _brm_lower_slice(lo, start:stop)))
        start = stop + 1
    end
    out
end
@_brm_source function _brm_lower_grouped_logjac(y, ends, residuals, lo)
    result = zero(eltype(y))
    start, coordinate = 1, 1
    for (k, stop) in enumerate(ends)
        n = stop - start + 1
        result += _brm_lower_shares_logjac(view(y, coordinate:coordinate+n-2),
            residuals[k], _brm_lower_slice(lo, start:stop))
        start, coordinate = stop + 1, coordinate + n - 1
    end
    result
end

# Bounds are ordinary law arguments, so replay and live parameter dependencies
# travel through the same graph as the distribution's location and scale.
struct _BRMLowerShares{F,A<:Tuple,L,T}
    args::A
    lower::L
    total::T
end
(::Type{_BRMLowerShares{F}})(n, total, lo, args...) where {F} =
    _BRMLowerShares{F,typeof(args),typeof(lo),typeof(total)}(args, lo, total)
struct _BRMLowerGroupedShares{F,A<:Tuple,L,E,R}
    args::A
    lower::L
    ends::E
    residuals::R
end
(::Type{_BRMLowerGroupedShares{F}})(ends, residuals, lo, args...) where {F} =
    _BRMLowerGroupedShares{F,typeof(args),typeof(lo),typeof(ends),typeof(residuals)}(
        args, lo, ends, residuals)

function (::_BRMGroupShareWeight{F})(z, x, total, lo, args::Vararg{Any,N}) where {F<:_BRMLowerLaw,N}
    _brm_lower_shares_valid(total, lo, length(x)) || return -Inf
    weight = _brm_lower_shares_logjac(z, total, lo)
    for j in eachindex(x)
        weight += logpdf(F(_brm_lower_at(lo, j), _brm_shares_entries(args, j)...), x[j])
    end
    for c in eachindex(z)
        weight += z[c]^2 / 2 + log(2π) / 2
    end
    weight
end


function _sb_lower_cell_coordinates(lhs, spec, bounded, scope)
    F = _sb_cell_binding(scope, first(bounded.base.args))
    floor = _brm_lower_floor(F)
    call = _sb_cell_family(bounded.base, scope)
    family = _sb_stan_family(first(call.args))
    lower = _sb_cell_value(bounded.lower, scope)
    floor == -Inf || (lower = Expr(:call, :fmax, floor, lower))
    total = _sb_cell_value(spec.total, scope)
    coordinates = _brm_total_coordinates_name(lhs)
    lower_name = Symbol(lhs, :_lower)
    excess_name = Symbol(lhs, :_shares_excess)
    Any[_sb_shares_flat_coordinates(coordinates, Any[lower, call.args[2:end]...]),
        _sb_shares_total_evidence(lhs, total, Expr(:call, brm_lower_cell_total,
            coordinates, family, Int(bounded.normalized), lower, call.args[2:end]...)),
        Expr(:(=), lower_name, Expr(:call, brm_lower_vector, lower,
            Expr(:call, :+, Expr(:call, :num_elements, coordinates), 1))),
        Expr(:(=), excess_name, Expr(:call, :-,
            Expr(:call, brm_lower_cell_values, coordinates, total, lower_name), lower_name)),
        Expr(:(=), lhs, Expr(:call, brm_lower_cell_from_excess, excess_name, total, lower_name))]
end

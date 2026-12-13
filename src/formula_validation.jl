_brm_interval_literal(x::Real) = Float64(x)
_brm_interval_literal(x::NamedColumn) = begin
    parent(x) isa MissingColumn && name(x) in (:pi, :π) || error(
        "CircularVonMises: `interval` must be a compile-time numeric pair; " *
        "got formula symbol `$(name(x))`")
    Float64(pi)
end
function _brm_interval_literal(x::ExprColumn)
    args = getargs(x)
    length(args) == 1 && getf(x) === (-) && return -_brm_interval_literal(args[1])
    length(args) == 1 && getf(x) === (+) && return _brm_interval_literal(args[1])
    error("CircularVonMises: `interval` must be a compile-time numeric pair; got $(x)")
end
_brm_interval_literal(x) = error(
    "CircularVonMises: `interval` must be a compile-time numeric pair; got $(typeof(x))")

function _brm_circular_interval(kwargs)
    interval = get(kwargs, :interval, (-Float64(pi), Float64(pi)))
    interval isa Tuple && length(interval) == 2 || error(
        "CircularVonMises: `interval` must be a 2-tuple `(lo, hi)`, got $(repr(interval))")
    lo, hi = map(_brm_interval_literal, interval)
    all(isfinite, (lo, hi)) && lo < hi || error(
        "CircularVonMises: `interval` endpoints must be finite with lo < hi, got $(repr((lo, hi)))")
    isapprox(hi - lo, 2 * Float64(pi); rtol=8eps(Float64), atol=8eps(Float64)) || error(
        "CircularVonMises: `interval` must have length 2pi, got $(hi - lo)")
    (lo, hi)
end

function _check_term_kwargs(::Type{<:CircularVonMises}, kwargs)
    unknown = filter(!=(:interval), keys(kwargs))
    isempty(unknown) || error(
        "CircularVonMises: unsupported keyword(s): $(join(unknown, ", ")); " *
        "the only supported keyword is `interval`")
    _brm_circular_interval(kwargs)
    nothing
end

function _check_term_kwargs(::Type{<:Ordinal}, kwargs)
    allowed = (:discrimination, :per_threshold)
    unknown = filter(k -> k ∉ allowed, keys(kwargs))
    isempty(unknown) || error(
        "Ordinal: unsupported keyword(s): $(join(unknown, ", ")); " *
        "supported keywords are `discrimination` and `per_threshold`")
    nothing
end

function _check_term_kwargs(::typeof(gp), kw)
    allowed = (:cov, :iso, :jitter, :period)
    unknown = filter(k -> k ∉ allowed, keys(kw))
    isempty(unknown) || error(
        "gp: exact GP accepts only `cov`, `iso`, `jitter`, and `period`; unsupported keyword(s): $(join(unknown, ", ")). " *
        "Use `hsgp(...; k=..., c=..., by=...)` for the Hilbert-space approximation.")
    cov = _brm_gp_cov(kw, :gp)
    _brm_gp_period(kw, :gp, cov; bound=false)
    _brm_gp_iso(kw, :gp)
    jitter = get(kw, :jitter, 1e-9)
    jitter isa Real && isfinite(jitter) && jitter > 0 || error(
        "gp: `jitter` must be a finite positive real, got $(repr(jitter))")
    nothing
end

function _check_term_kwargs(::typeof(hsgp), kw)
    allowed = (:cov, :iso, :k, :c, :by, :cor, :domain, :orthogonal_to, :period,
               :centeredness, :extrapolate, :anchor, :rows, :at, :multiply,
               :periodic)
    unknown = filter(k -> k ∉ allowed, keys(kw))
    isempty(unknown) || error(
        "hsgp: unsupported keyword(s): $(join(unknown, ", ")); " *
        "supported keywords are `cov`, `iso`, `k`, `c`, `by`, `cor`, `domain`, " *
        "`orthogonal_to`, `period`, `centeredness`, `extrapolate`, `anchor`, " *
        "`rows`, `at`, `multiply`, and `periodic`")
    # `cor=` correlates the levels of `by` (src/level_correlation.jl).
    haskey(kw, :cor) && !haskey(kw, :by) && error(
        "hsgp: `cor=` correlates the levels of the `by=` grouping; give " *
        "`hsgp(x...; by=g, cor=Omega)` a `by=`")
    # `cov = cov_by(code, …)`: checked here for its kernels and the options they
    # all take; its code is data, read once the declaration is bound.
    choice = _brm_hsgp_kernel_choice(kw; bound=false)
    if choice !== nothing
        haskey(kw, :periodic) && error(
            "hsgp: `periodic=` combines spatial squared-exponential axes with one " *
            "periodic axis and takes no `cov=`; `cov_by(…)` chooses the kernel of " *
            "an ordinary `hsgp` term")
        get(kw, :cor, nothing) isa ExprColumn{typeof(multigroup)} && error(
            "hsgp: `cov = cov_by(…)` with `cor=multigroup(...)` is not supported: " *
            "the multigroup coherence is derived for the squared-exponential " *
            "kernel alone; correlate the levels with `cor=Omega` or a known " *
            "correlation matrix")
        haskey(kw, :centeredness) && error(
            "hsgp: `cov = cov_by(…)` does not take `centeredness=`: partial " *
            "centering is built for the squared-exponential spectrum alone")
        if _brm_hsgp_cyclic(choice)
            for key in (:by, :orthogonal_to, :extrapolate)
                haskey(kw, key) && error(
                    "hsgp: `cov = cov_by(…)` lists `:periodic`, whose cosine/sine " *
                    "basis does not take `$key=`; list only the sine-basis kernels " *
                    "to use it")
            end
            _brm_gp_iso(kw, :hsgp) || error(
                "hsgp: `cov = cov_by(…)` lists `:periodic`, which has one axis and " *
                "one length scale; `iso=false` has no meaning there")
        end
        _brm_gp_period(kw, :hsgp, first(choice.kernels); bound=false)
        _brm_gp_iso(kw, :hsgp)
        return nothing
    end
    cov = _brm_gp_cov(kw, :hsgp)
    # The multigroup coherence is the squared-exponential kernel's
    # (src/level_correlation.jl); a Matérn term's levels take `cor=Omega` or a
    # known correlation matrix.
    _brm_hsgp_matern(cov) && get(kw, :cor, nothing) isa ExprColumn{typeof(multigroup)} &&
        error("hsgp: `cov=$(repr(cov))` with `cor=multigroup(...)` is not " *
              "supported: the multigroup coherence is derived for the " *
              "squared-exponential kernel; correlate a Matérn term's levels with " *
              "`cor=Omega` or a known correlation matrix")
    if haskey(kw, :periodic)
        cov === :exp_quad || error(
            "hsgp: `periodic=` combines spatial squared-exponential axes " *
            "with one periodic axis; omit `cov=`")
        _brm_gp_period(kw, :hsgp, :periodic; bound=false)
    else
        _brm_gp_period(kw, :hsgp, cov; bound=false)
    end
    _brm_gp_iso(kw, :hsgp)
    nothing
end

# `rw(time; order, sum_to_zero)`: the order of the differences that are
# innovations (1 or 2) and how the level is pinned (zero start, or the
# intrinsic walk with a soft sum-to-zero). One reader for every backend.
function _brm_rw_options(kw)
    unknown = filter(k -> k ∉ (:order, :sum_to_zero), keys(kw))
    isempty(unknown) || error(
        "rw: unsupported keyword(s): $(join(unknown, ", ")); supported keywords " *
        "are `order` (1 or 2) and `sum_to_zero` (Bool)")
    order = get(kw, :order, 1)
    order isa Integer && !(order isa Bool) && order in (1, 2) || error(
        "rw: `order` must be the literal 1 or 2, got $(repr(order))")
    sum_to_zero = get(kw, :sum_to_zero, false)
    sum_to_zero isa Bool || error(
        "rw: `sum_to_zero` must be the literal `true` or `false`, got $(repr(sum_to_zero))")
    (; order=Int(order), sum_to_zero)
end
_check_term_kwargs(::typeof(rw), kw) = (_brm_rw_options(kw); nothing)

function _check_term_kwargs(::typeof(t2), kw)
    allowed = (:k, :basis, :full)
    unknown = filter(k -> k ∉ allowed, keys(kw))
    isempty(unknown) || error(
        "t2: unsupported keyword(s): $(join(unknown, ", ")); " *
        "supported keywords are `k`, `basis`, and `full`")
    _brm_t2_options(kw; bound=false)
    nothing
end

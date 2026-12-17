_brm_gp_matrix(axes::Tuple) = Matrix{Float64}(hcat(axes...))

# A hyper-predictor is evaluated once per level in the same order as the
# basis weights. On a replay the rows may omit levels or arrive in any order.
function _brm_hyper_level_values(column, raw, group, levels, idx; fitted=nothing)
    what = "HSGP hyper-predictor: `$column` grouped by `$group`"
    values = Vector{Float64}(undef, length(levels))
    filled = falses(length(levels))
    if fitted !== nothing
        positions = Dict(label => i for (i, label) in enumerate(fitted.levels))
        for (i, label) in enumerate(levels)
            j = get(positions, label, 0)
            j == 0 && continue
            values[i] = fitted.values[j]
            filled[i] = true
        end
    end
    if raw !== nothing
        raw isa AbstractVector && length(raw) == length(idx) || throw(ArgumentError(
            "$what needs one numeric value per row ($(length(idx)) rows)"))
        for (g, x) in zip(idx, raw)
            x isa Real && isfinite(Float64(x)) || throw(ArgumentError(
                "$what needs a finite number at level $(repr(levels[g]))"))
            if filled[g] && values[g] != Float64(x)
                throw(ArgumentError("$what must be constant within each level. " *
                    "Level $(repr(levels[g])) has values $(values[g]) and $x. " *
                    (fitted === nothing ? "" : "Use `freeze_constants=false` to refit.")))
            end
            values[g] = x
            filled[g] = true
        end
    end
    absent = findfirst(!, filled)
    isnothing(absent) || throw(ArgumentError(
        "$what has no value for level $(repr(levels[absent]))"))
    values
end

_brm_hyper_columns(plans) = unique(Symbol[c for p in plans for c in p.slopes])
_brm_hyper_slope_role(hyper, column) = Symbol(hyper, :_slope_, column)

# An approximation setting (`k`, `c`) is a number the model reads: a literal, or
# a scalar or per-axis vector data field (or `name = constant(expr)`) holding
# it, so one declaration serves every setting (user principle `0ikeidi`).
_brm_axis_option_value(value) =
    value isa NamedColumn && parent(value) isa DataColumn ? parent(parent(value)) : value

function _brm_axis_option(label::Symbol, key::Symbol, value, n_axes::Int, pred, expectation::String)
    value = _brm_axis_option_value(value)
    value isa NamedColumn && error(
        "sbimpl: `$label(...; $key=$(name(value)))` reads `$(name(value))`, which holds " *
        "no data value here; pass it as a data field or declare it " *
        "`$(name(value)) = constant(expr)`")
    values = value isa Tuple || value isa AbstractVector ?
        Tuple(map(_brm_axis_option_value, value)) : ntuple(_ -> value, n_axes)
    length(values) == n_axes || error(
        "sbimpl: `$label(...; $key=...)` needs one value per axis ($n_axes), got $(length(values))")
    all(pred, values) || error(
        "sbimpl: `$label(...; $key=...)` expects $expectation, got $values")
    values
end

# A frozen replay keeps the fitted basis or support, which a setting's value
# sized; a design holding another value of that setting's data field asks for
# another one, which only a fresh build makes. Literal settings cannot differ.
function _brm_check_frozen_setting(term::Symbol, key::Symbol, value)
    frozen = _brm_frozen_replay()
    frozen === nothing && return nothing
    for item in (value isa Tuple ? value : (value,))
        item isa NamedColumn && parent(item) isa DataColumn || continue
        field = name(item)
        (field in frozen.resample || !haskey(frozen.training, field)) && continue
        fitted, fresh = frozen.training[field], parent(parent(item))
        isequal(fitted, fresh) || throw(ArgumentError(
            "`$term(...; $key=$field)`: the new data holds $field = $(repr(fresh)), but " *
            "the fit used $field = $(repr(fitted)). A frozen replay keeps the fitted " *
            "$term; rebuild, or reprocess with freeze_constants=false"))
    end
    nothing
end

# The data fields a term's numeric settings read, each with the value the fit
# used: what a replay that keeps the fitted term checks its data against.
function _brm_setting_fields(kw, keys)
    fields = Pair{Symbol,Any}[]
    for key in keys
        value = get(kw, key, nothing)
        for item in (value isa Tuple ? value : (value,))
            item isa NamedColumn && parent(item) isa DataColumn &&
                push!(fields, name(item) => parent(parent(item)))
        end
    end
    Tuple(fields)
end

# Declaration-level provenance of a smooth term's numeric settings (`k`, `c`,
# `period`, `domain`, `anchor`, `cov_by` code) for first-fit C++ data entries
# (`src/rk_cpp_data.jl`). Each scalar entry is `(:field, sym)` for a bound data
# field or `(:literal, val)` for a literal; an axis setting backed by a vector
# data field is `(:vector, sym)`.
function _brm_scalar_option_source(raw)
    if raw isa NamedColumn && parent(raw) isa DataColumn
        return (:field, name(raw))
    end
    (:literal, raw)
end

function _brm_axis_option_source(raw, n_axes::Int)
    if raw isa NamedColumn && parent(raw) isa DataColumn
        val = parent(parent(raw))
        val isa AbstractVector && return (:vector, name(raw))
        return ntuple(_ -> (:field, name(raw)), n_axes)
    elseif raw isa Tuple
        return Tuple(_brm_scalar_option_source(item) for item in raw)
    elseif raw isa AbstractVector
        return Tuple((:literal, item) for item in raw)
    end
    ntuple(_ -> (:literal, raw), n_axes)
end

function _brm_domain_pair_source(item)
    if item isa NamedColumn && parent(item) isa DataColumn
        val = parent(parent(item))
        if val isa AbstractVector && length(val) == 2
            return ((:index, name(item), 1), (:index, name(item), 2))
        end
        return nothing
    elseif (item isa Tuple || item isa AbstractVector) && length(item) == 2
        return (_brm_scalar_option_source(item[1]), _brm_scalar_option_source(item[2]))
    end
    nothing
end

function _brm_hsgp_domain_source(kw, n_axes::Int)
    haskey(kw, :domain) || return nothing
    raw = kw[:domain]
    if n_axes == 1
        if raw isa NamedColumn && parent(raw) isa DataColumn
            pair = _brm_domain_pair_source(raw)
            return pair === nothing ? nothing : (pair,)
        elseif (raw isa Tuple || raw isa AbstractVector) && length(raw) == 2 &&
                !(first(raw) isa Tuple || first(raw) isa AbstractVector)
            pair = _brm_domain_pair_source(raw)
            return pair === nothing ? nothing : (pair,)
        end
    end
    if (raw isa Tuple || raw isa AbstractVector) && length(raw) == n_axes
        pairs = Tuple(_brm_domain_pair_source(item) for item in raw)
        any(isnothing, pairs) && return nothing
        return pairs
    end
    nothing
end

function _brm_hsgp_setting_sources(kw, n_axes::Int, choice)
    k = _brm_axis_option_source(get(kw, :k, 20), n_axes)
    c = haskey(kw, :domain) ? nothing : _brm_axis_option_source(get(kw, :c, 1.5), n_axes)
    period = haskey(kw, :period) ? _brm_scalar_option_source(kw[:period]) : nothing
    domain = _brm_hsgp_domain_source(kw, n_axes)
    anchor = haskey(kw, :anchor) ? _brm_axis_option_source(kw[:anchor], n_axes) : nothing
    cov_code = choice === nothing ? nothing :
        (choice.source === nothing ? (:literal, choice.code) : (:field, choice.source))
    (; k, c, period, domain, anchor, cov_code)
end

function _brm_t2_k_source(kw)
    _brm_axis_option_source(get(kw, :k, 5), 2)
end

_brm_hsgp_options(kw, n_axes::Int) = begin
    for key in (:k, :c, :domain, :period, :anchor)
        _brm_check_frozen_setting(:hsgp, key, get(kw, key, nothing))
    end
    # `k = 0` empties the basis: the term adds zero (decision 0a7g2lw).
    K = _brm_axis_option(:hsgp, :k, get(kw, :k, 20), n_axes,
        x -> x isa Integer && !(x isa Bool) && x >= 0, "nonnegative integers")
    c = _brm_axis_option(:hsgp, :c, get(kw, :c, 1.5), n_axes,
        x -> x isa Real && isfinite(x) && x > 1, "finite real values greater than 1")
    Tuple(Int(x) for x in K), Tuple(Float64(x) for x in c)
end

# Whether a term reads its basis size from the data (a data field or
# `constant(expr)`), so that one program serves every size, `k = 0` and
# `k = 1` included.
function _brm_hsgp_data_k(kw)
    value = get(kw, :k, nothing)
    any(item -> item isa NamedColumn, value isa Tuple ? value : (value,))
end

# Partial-centering coordinates are defined per tensor-product basis weight.
# A scalar is convenient for the two endpoints while a vector lets a pilot fit
# choose a different geometry for every spectral frequency.
function _brm_hsgp_centeredness(kw, n_basis::Int)
    raw = get(kw, :centeredness, 0.0)
    if raw isa NamedColumn
        backing = parent(raw)
        backing isa DataColumn || error(
            "hsgp: a named `centeredness` value must be backed by model data")
        raw = parent(backing)
    end
    values = if raw isa Real && !(raw isa Bool)
        fill(Float64(raw), n_basis)
    elseif raw isa Tuple || raw isa AbstractVector
        length(raw) == n_basis || error(
            "hsgp: `centeredness` needs one value per basis weight " *
            "($n_basis), got $(length(raw))")
        all(x -> x isa Real && !(x isa Bool), raw) || error(
            "hsgp: `centeredness` values must be real numbers")
        Float64[raw...]
    else
        error("hsgp: `centeredness` expects a real scalar or vector, got $(typeof(raw))")
    end
    all(x -> isfinite(x) && 0 <= x <= 1, values) || error(
        "hsgp: `centeredness` values must be finite and lie in [0, 1]")
    values
end

# `domain` is the actual compact interval used by the HSGP eigenfunctions,
# unlike `c`, which expands a domain inferred from raw training data. A latent
# axis has no Julia-time values from which to infer that interval, so it must
# supply one explicitly. Variadic raw HSGPs may supply one pair per axis.
function _brm_hsgp_domain_fits(kw, n_axes::Int; required::Bool=false)
    if !haskey(kw, :domain)
        required && error(
            "sbimpl: `hsgp(...)` over a model-derived axis requires an explicit " *
            "fixed `domain=(lower, upper)`; its sampled values do not exist " *
            "while the HSGP basis is being configured")
        return nothing
    end
    haskey(kw, :c) && error(
        "sbimpl: `hsgp(...; domain=...)` fixes the approximation boundary " *
        "directly and cannot also specify the data-derived expansion factor `c`")

    raw = _brm_axis_option_value(kw[:domain])
    raw isa Tuple && (raw = map(_brm_axis_option_value, raw))
    is_pair(x) = (x isa Tuple || x isa AbstractVector) && length(x) == 2 &&
                 all(v -> v isa Real && isfinite(v), x)
    pairs = if n_axes == 1 && is_pair(raw)
        (raw,)
    elseif (raw isa Tuple || raw isa AbstractVector) && length(raw) == n_axes &&
           all(is_pair, raw)
        Tuple(raw)
    else
        expectation = n_axes == 1 ? "`(lower, upper)`" :
            "one `(lower, upper)` pair per axis"
        error("sbimpl: `hsgp(...; domain=...)` expects $expectation, got $(repr(raw))")
    end

    ntuple(n_axes) do j
        lower, upper = Float64.(pairs[j])
        lower < upper || error(
            "sbimpl: `hsgp(...; domain=...)` needs lower < upper on axis $j, " *
            "got ($lower, $upper)")
        ((lower + upper) / 2, (upper - lower) / 2)
    end
end

function _brm_hsgp_orthogonal_to(kw, n_axes::Int)
    value = get(kw, :orthogonal_to, nothing)
    if value isa NamedColumn || value isa Tuple
        entries = value isa Tuple ? value : (value,)
        !isempty(entries) && all(x -> x === :intercept || x isa NamedColumn, entries) || error(
            "hsgp: a grouping projection accepts data columns and an optional `:intercept`, " *
            "for example `orthogonal_to=(:intercept, year, cell)`")
        return any(x -> x isa NamedColumn, entries) ? :groups : :intercept
    end
    (isnothing(value) || value === :linear || value === :intercept) || error(
        "sbimpl: `hsgp(...; orthogonal_to=...)` supports `:intercept` and " *
        "`:linear`, or a tuple of grouping columns with an optional `:intercept`; got $(repr(value))")
    value === :linear && n_axes != 1 && error(
        "sbimpl: `hsgp(...; orthogonal_to=:linear)` currently supports exactly " *
        "one predictor axis, got $n_axes; `orthogonal_to=:intercept` centers " *
        "the basis of any number of axes")
    value
end

_brm_gp_iso(kw, label::Symbol) = begin
    iso = get(kw, :iso, true)
    iso isa Bool || error("sbimpl: `$label(...; iso=...)` expects Bool, got $(typeof(iso))")
    iso
end

const _BRM_GP_COVARIANCES = (:exp_quad, :periodic)

# The Matérn kernels of the Hilbert-space term and their smoothness `nu`, under
# brms's names (decision 0l5dowx). They share the exp-quad sine basis; only the
# spectral weight of each basis function differs
# (`StatisticalPreparation.hsgp_matern_sqrt_spd`). brms also spells Matérn 1/2
# `:exponential`, which names the same kernel here.
const _BRM_HSGP_MATERN_NU = (; matern12=0.5, matern32=1.5, matern52=2.5)
const _BRM_HSGP_COVARIANCE_ALIASES = (; exponential=:matern12)
const _BRM_HSGP_COVARIANCES = (_BRM_GP_COVARIANCES..., keys(_BRM_HSGP_MATERN_NU)...)

_brm_hsgp_matern(cov) = cov isa Symbol && haskey(_BRM_HSGP_MATERN_NU, cov)
_brm_hsgp_matern_nu(cov::Symbol) = _BRM_HSGP_MATERN_NU[cov]

# The log of the d-dimensional Matérn spectral density's constant factor:
# `S(omega) = sigma^2 * exp(c) * prod(rho) * (2nu + sum_j rho_j^2 omega_j^2)^-(nu + d/2)`
# with `c = d log 2 + (d/2) log pi + log Gamma(nu + d/2) - log Gamma(nu) + nu log(2nu)`
# (Solin & Särkkä 2020; `StatisticalPreparation.hsgp_matern_sqrt_spd`).
# `@_brm_source`, so that function's ReactiveKernels translations read it.
@_brm_source _brm_hsgp_matern_log_constant(nu::Real, d::Integer) =
    d * log(2.0) + (d / 2) * log(pi) + SpecialFunctions.loggamma(nu + d / 2) -
    SpecialFunctions.loggamma(nu) + nu * log(2nu)
_brm_hsgp_cov_name(cov) = cov isa Symbol && haskey(_BRM_HSGP_COVARIANCE_ALIASES, cov) ?
    _BRM_HSGP_COVARIANCE_ALIASES[cov] : cov

# `cov = cov_by(code, K1, K2, …)` (snag hsgp-runtime-cov-2c2f6299, decision
# 0a7g2lw): the listed literal kernels and the integer `code` in `1:K` that
# selects one, read from the data as `k` is. A term is prepared as its selected
# kernel's (its basis, weights and floor, so every per-kernel reader below sees
# that kernel); the backends emit one program for every listed kernel and read
# the selection as data. `source` names the data field holding the code
# (`nothing` for a literal code). A data-free declaration (`bound=false`) has no
# code yet; it is checked for everything but the code's value, and `code` is 0.
struct _BRMHSGPKernelChoice
    kernels::Tuple{Vararg{Symbol}}
    code::Int
    source::Union{Nothing,Symbol}
end
_brm_hsgp_selected(choice::_BRMHSGPKernelChoice) = choice.kernels[choice.code]
_brm_hsgp_cyclic(choice::_BRMHSGPKernelChoice) = :periodic in choice.kernels
_brm_hsgp_cyclic(::Nothing) = false

_brm_is_cov_by(value) = value isa ExprColumn && getf(value) === cov_by

function _brm_hsgp_kernel_choice(kw; bound::Bool=true)
    value = get(kw, :cov, nothing)
    _brm_is_cov_by(value) || return nothing
    isempty(getkwargs(value)) || error(
        "hsgp: `cov_by(code, K1, K2, …)` takes no keywords")
    args = getargs(value)
    length(args) >= 2 || error(
        "hsgp: `cov = cov_by(code, K1, K2, …)` needs a code and at least one kernel")
    kernels = map(Base.tail(args)) do kernel
        canonical = _brm_hsgp_cov_name(kernel isa QuoteNode ? kernel.value : kernel)
        canonical isa Symbol && canonical in _BRM_HSGP_COVARIANCES || error(
            "hsgp: `cov_by(code, …)` lists literal kernels, " *
            join(("`$(repr(c))`" for c in _BRM_HSGP_COVARIANCES), ", ") *
            " (and `:exponential`, brms's name for `:matern12`), got $(repr(kernel))")
        canonical
    end
    allunique(kernels) || error(
        "hsgp: `cov_by(code, …)` lists each kernel once, got " *
        join(map(repr, kernels), ", "))
    raw = first(args)
    source = raw isa NamedColumn ? name(raw) : nothing
    code = _brm_axis_option_value(raw)
    if code isa NamedColumn
        bound && error(
            "hsgp: `cov = cov_by($(name(code)), …)` reads `$(name(code))`, which holds " *
            "no data value here; pass it as a data field or declare it " *
            "`$(name(code)) = constant(expr)`")
        return _BRMHSGPKernelChoice(Tuple(kernels), 0, source)
    end
    # A whole-number float (a code passed from R, say) is that integer.
    code isa Real && !(code isa Bool) && isfinite(code) && isinteger(code) || error(
        "hsgp: the code of `cov = cov_by(code, …)` must be one integer, got $(repr(code))")
    1 <= code <= length(kernels) || error(
        "hsgp: the `cov_by` code is $code, outside 1:$(length(kernels)) (one per " *
        "listed kernel, in the order written)")
    _brm_check_frozen_setting(:hsgp, :cov, raw)
    _BRMHSGPKernelChoice(Tuple(kernels), Int(code), source)
end

# The kernels a term may run: those it lists, or its one literal kernel.
function _brm_hsgp_kernels(kw; bound::Bool=true)
    choice = _brm_hsgp_kernel_choice(kw; bound)
    choice === nothing ? (_brm_gp_cov(kw, :hsgp),) : choice.kernels
end

# The data field holding a `cov_by` code, with the value the fit used.
function _brm_hsgp_kernel_setting_fields(kw)
    value = get(kw, :cov, nothing)
    _brm_is_cov_by(value) || return ()
    code = first(getargs(value))
    code isa NamedColumn && parent(code) isa DataColumn || return ()
    (name(code) => parent(parent(code)),)
end

_brm_gp_cov(kw, label::Symbol) = begin
    if _brm_is_cov_by(get(kw, :cov, nothing))
        label === :hsgp || error(
            "sbimpl: `$label(...; cov=cov_by(…))`: a kernel chosen by data is " *
            "available on the Hilbert-space approximation, `hsgp(...; cov=cov_by(…))`")
        return _brm_hsgp_selected(_brm_hsgp_kernel_choice(kw))
    end
    cov = get(kw, :cov, :exp_quad)
    if label === :hsgp
        cov = _brm_hsgp_cov_name(cov)
        cov in _BRM_HSGP_COVARIANCES || error(
            "sbimpl: `hsgp(...; cov=...)` supports " *
            join(("`$(repr(c))`" for c in _BRM_HSGP_COVARIANCES), ", ") *
            " (and `:exponential`, brms's name for `:matern12`), got $(repr(cov))")
        return cov
    end
    _brm_hsgp_matern(_brm_hsgp_cov_name(cov)) && error(
        "sbimpl: `$label(...; cov=$(repr(cov)))`: the exact GP supports " *
        "`:exp_quad` and `:periodic`; the Matérn kernels are available on the " *
        "Hilbert-space approximation, `hsgp(...; cov=$(repr(cov)))`")
    cov in _BRM_GP_COVARIANCES || error(
        "sbimpl: `$label(...; cov=...)` supports " *
        join(("`$(repr(c))`" for c in _BRM_GP_COVARIANCES), " and ") *
        ", got $(repr(cov))")
    cov
end

# `period` is the periodic kernel's formula constant: required with
# `cov=:periodic`, meaningless (and refused) otherwise.
# A `cov_by` that lists `:periodic` reads `period` whichever kernel its code
# selects, so one program serves every code.
function _brm_gp_period(kw, label::Symbol, cov::Symbol; bound=true)
    choice = label === :hsgp ? _brm_hsgp_kernel_choice(kw; bound) : nothing
    if choice === nothing ? cov !== :periodic : !_brm_hsgp_cyclic(choice)
        haskey(kw, :period) && error(
            "sbimpl: `$label(...; period=...)` is meaningful only with " *
            "`cov=:periodic`" * (choice === nothing ? " (got `cov=$(repr(cov))`)" :
                " or a `cov_by` that lists it"))
        return nothing
    end
    haskey(kw, :period) || error(
        "sbimpl: `$label(...; cov=$(choice === nothing ? ":periodic" : "cov_by(…, :periodic, …)"))` " *
        "requires a numeric `period=` " *
        "formula constant (the kernel's period on the axis's own scale)")
    period = _brm_axis_option_value(kw[:period])
    # A component's data-free inventory can inspect its declaration before
    # the individual record supplies the period. Preparation checks the value.
    !bound && period isa NamedColumn && parent(period) isa _BRMComponentInput && return period
    (period isa Real && !(period isa Bool) && isfinite(period) && period > 0) || error(
        "sbimpl: `$label(...; period=...)` expects a finite positive numeric " *
        "formula constant, got $(repr(period))")
    Float64(period)
end

# `extrapolate` says what replay does with an axis value outside the basis the
# term was fitted on (decision 1fk9b29). `:error` (the default) refuses it: past
# `center ± L` the sine basis wraps around and evaluates a different point.
# `:clamp` holds the curve constant beyond the fitted data range instead.
# A periodic basis has no interval, so the keyword means nothing there.
const _BRM_HSGP_EXTRAPOLATE = (:error, :clamp)

function _brm_hsgp_extrapolate(kw, cov::Symbol)
    haskey(kw, :extrapolate) && (cov === :periodic ||
        _brm_hsgp_cyclic(_brm_hsgp_kernel_choice(kw; bound=false))) && error(
        "sbimpl: `hsgp(...; cov=$(cov === :periodic ? ":periodic" : "cov_by(…, :periodic, …)"))` " *
        "does not accept `extrapolate=`: the periodic basis has no interval to leave")
    value = get(kw, :extrapolate, :error)
    value in _BRM_HSGP_EXTRAPOLATE || error(
        "sbimpl: `hsgp(...; extrapolate=...)` supports `:error` and `:clamp`, " *
        "got $(repr(value))")
    value
end

# `anchor=x0` makes the term `f(x) - f(x0)`: zero at `x0` exactly. One value per
# axis; a scalar serves a one-dimensional term.
function _brm_hsgp_anchor(kw, n_axes::Int)
    haskey(kw, :anchor) || return nothing
    raw = _brm_axis_option_value(kw[:anchor])
    raw isa Tuple && (raw = map(_brm_axis_option_value, raw))
    values = if raw isa Real && !(raw isa Bool)
        n_axes == 1 || error(
            "sbimpl: `hsgp(...; anchor=...)` over $n_axes axes needs one value " *
            "per axis, got $(repr(raw))")
        (raw,)
    elseif (raw isa Tuple || raw isa AbstractVector) && length(raw) == n_axes &&
           all(v -> v isa Real && !(v isa Bool), raw)
        Tuple(raw)
    else
        error("sbimpl: `hsgp(...; anchor=...)` expects " *
              (n_axes == 1 ? "a number" : "one number per axis ($n_axes)") *
              ", got $(repr(raw))")
    end
    all(isfinite, values) || error(
        "sbimpl: `hsgp(...; anchor=...)` must be finite, got $(repr(raw))")
    Tuple(Float64(v) for v in values)
end

# The anchor is evaluated on the basis, so it must lie inside a fixed
# `domain=`; a data-derived interval is widened to contain it instead.
function _brm_check_hsgp_anchor(domain_fits, anchor; prefix)
    (isnothing(domain_fits) || isnothing(anchor)) && return nothing
    for (j, value) in enumerate(anchor)
        center, half_width = domain_fits[j]
        abs(value - center) <= half_width || error(
            "$prefix: `hsgp(...; anchor=...)` value $value on axis $j lies " *
            "outside its fixed domain ($(center - half_width), $(center + half_width))")
    end
    nothing
end

# `rows=mask` names a Bool (or 0/1) data column: only those rows carry the
# predictor. The basis interval and validity floor are fitted from them, and
# every other row contributes 0 whatever value its axis holds.
_brm_hsgp_rows_column(kw) = get(kw, :rows, nothing)

function _brm_hsgp_row_mask(raw, n::Int, source)
    raw isa AbstractVector || error(
        "sbimpl: `hsgp(...; rows=$source)` expects a Bool data column, got $(typeof(raw))")
    length(raw) == n || error(
        "sbimpl: `hsgp(...; rows=$source)` has $(length(raw)) rows but the " *
        "axis has $n")
    all(v -> v isa Bool || (v isa Real && (v == 0 || v == 1)), raw) || error(
        "sbimpl: `hsgp(...; rows=$source)` must hold Bool (or 0/1) values")
    BitVector(Bool.(raw))
end

# An axis's values as Float64. Rows outside a `rows=` mask carry no predictor
# value, so they may hold `missing`; it reads as an inert 0.0, since their
# basis rows are zeroed.
_brm_axis_values(raw, ::Nothing, _label) = collect(Float64, raw)
function _brm_axis_values(raw, mask::AbstractVector{Bool}, label)
    length(raw) == length(mask) || error(
        "$label has $(length(raw)) rows but its `rows=` mask has $(length(mask))")
    map(raw, mask) do value, carried
        ismissing(value) || return Float64(value)
        carried && error(
            "$label is missing in a row its `rows=` mask marks as carrying the predictor")
        0.0
    end
end

# The `rows=` mask of a raw-axis HSGP term: its source column and Bool rows.
function _brm_hsgp_rows(kw, term, context)
    column = _brm_hsgp_rows_column(kw)
    isnothing(column) && return nothing
    source, raw = _brm_term_data(:hsgp, column, context)
    args = getargs(term)
    n = isempty(args) ? 0 : length(last(_brm_term_data(:hsgp, first(args), context)))
    (; source, mask=_brm_hsgp_row_mask(raw, n, source))
end

# The axes a basis interval is fitted to: the term's masked axes, or on a
# frozen replay the training data's masked axes (`_brm_fit_source`).
function _brm_hsgp_training_axes(sources, axes::Tuple, rows, fitted_axes::Tuple)
    _brm_frozen_replay() === nothing && return fitted_axes
    raw = Tuple(_brm_fit_source(source, axis) for (source, axis) in zip(sources, axes))
    mask = isnothing(rows) ? nothing : _brm_hsgp_row_mask(
        _brm_fit_source(rows.source, rows.mask), length(first(raw)), rows.source)
    training = Tuple(_brm_axis_values(axis, mask, "training axis `$source`")
        for (source, axis) in zip(sources, raw))
    _brm_hsgp_masked_axes(training, mask)
end

_brm_hsgp_masked_axes(axes::Tuple, mask::Nothing) = axes
_brm_hsgp_masked_axes(axes::Tuple, mask::AbstractVector{Bool}) =
    map(axis -> axis[mask], axes)

# The training data range of each axis: where `extrapolate=:clamp` holds the
# curve constant on replay. A term fitted on no rows (an empty axis with an
# explicit `domain=`) clamps to that domain instead.
function _brm_hsgp_support(axes::Tuple, fits)
    ntuple(length(axes)) do j
        axis = axes[j]
        isempty(axis) || return (Float64(minimum(axis)), Float64(maximum(axis)))
        center, L = fits[j]
        (center - L, center + L)
    end
end

# Replay a frozen fit on new axis values. Inside the basis interval the
# approximation holds; past it the sines wrap around, so `:error` refuses and
# `:clamp` maps every value into the fitted data range first. Rows outside a
# `rows=` mask are never evaluated and need no check.
function _brm_hsgp_replay_axes(axes::Tuple, fits, support, extrapolate::Symbol,
                               mask=nothing; prefix="BRM replay", names=nothing,
                               fixed_domain::Bool=false)
    extrapolate === :clamp && return ntuple(length(axes)) do j
        lo, hi = support[j]
        clamp.(axes[j], lo, hi)
    end
    for j in eachindex(axes)
        center, L = fits[j]
        lower, upper = center - L, center + L
        for (i, value) in pairs(axes[j])
            (isnothing(mask) || mask[i]) || continue
            lower <= value <= upper && continue
            label = isnothing(names) ? "axis $j" : "`$(names[j])`"
            where = fixed_domain ? "its fixed domain" : "the fitted basis interval"
            error("$prefix: `hsgp` $label value $value lies outside $where " *
                  "($lower, $upper); past it the basis wraps " *
                  "around and evaluates a different point. Keep replay values " *
                  "inside it, or declare `hsgp(...; extrapolate=:clamp)` to hold " *
                  "the curve constant beyond the fitted data range.")
        end
    end
    axes
end



# HSGP fit/apply split. The scalar methods reproduce the historical 1D basis;
# the tuple methods form its tensor product for variadic `hsgp(x...)`.
# An `anchor` must lie inside the basis interval to be evaluated there, so it
# widens the half-width exactly as a training value would; the center stays
# the training mean.
_brm_fit_hsgp(raw::AbstractVector{<:Real}, K::Integer, c::Real; anchor=nothing) = begin
    K >= 0 || error("hsgp: k must be >= 0 (got $K)")
    c > 1  || error("hsgp: c must be > 1 (got $c)")
    mu, deviation = _brm_hsgp_fitted_center(raw,
        !isnothing(anchor) && !isempty(raw) && anchor != first(raw))
    isnothing(anchor) || (deviation = max(deviation, abs(anchor - mu)))
    L = c * deviation
    (mu, L)
end
# The center and deviation (`_brm_hsgp_center_deviation`) of the values a basis
# interval is fitted from, which must be some, and not all equal unless an
# anchor elsewhere widens the interval. Degeneracy is a property of the values,
# not of the computed half-width: the mean of n equal values can round an ulp
# away from them, which leaves a half-width of pure rounding noise and a basis
# scaled by 1/sqrt(L). `@_brm_source`, as are the two below: the one-axis
# `StatisticalPreparation.hsgp_basis` translation reads them too.
@_brm_source function _brm_hsgp_fitted_center(raw, anchored_elsewhere)
    length(raw) > 0 || error("hsgp: no rows to fit the basis interval from; an \
        axis that can be empty needs an explicit `domain=(lower, upper)`")
    _brm_hsgp_all_isequal(raw) && !anchored_elsewhere && error("hsgp: degenerate \
        input (all x equal): a basis interval fitted from the data needs two \
        distinct axis values. Declare `hsgp(...; domain=(lower, upper))` to fix \
        the interval; a `reprocess` with `freeze_constants=true` keeps the \
        fitted model's")
    _brm_hsgp_center_deviation(raw)
end
# `allequal(raw)`: every value `isequal` to the first, `isequal` written as
# the comparisons it makes: NaNs are equal, and equal values are the same
# unless they are zeros of opposite signs, which `1 / a == 1 / b` tells apart
# (`Inf` against `-Inf`). ReactiveKernels translates neither `isequal` nor
# `signbit` to C++ (ReactiveKernels snag `cpp-source-jax-s-3b9a0201`).
@_brm_source function _brm_hsgp_all_isequal(raw)
    same = true
    for i in 2:length(raw)
        a = raw[i]
        b = raw[1]
        same = same & ((isnan(a) & isnan(b)) | ((a == b) & (1 / a == 1 / b)))
    end
    same
end
# The mean of an axis's values and their largest distance from it, the
# data-derived basis interval before its boundary factor (`maximum(abs, raw
# .- mu)`, value for value).
@_brm_source function _brm_hsgp_center_deviation(raw)
    mu = sum(raw) / length(raw)
    deviation = abs(raw[1] - mu)
    for i in 2:length(raw)
        deviation = max(deviation, abs(raw[i] - mu))
    end
    (mu, deviation)
end
# A basis row is a function of its axis value alone, so a repeated value is
# evaluated once and its rows gather that row: the same bits as evaluating
# every row. `rows` is `nothing` when every value is distinct.
function _brm_distinct_axis(raw::AbstractVector{<:Real})
    values = unique!(sort!(collect(raw)))
    length(values) == length(raw) && return raw, nothing
    index = Dict(zip(values, eachindex(values)))
    values, [index[x] for x in raw]
end
_brm_gather_rows(PHI, ::Nothing) = PHI
_brm_gather_rows(PHI, rows) = PHI[rows, :]

function _brm_hsgp_axis_basis(c::Tuple, values::AbstractVector{<:Real}, K::Integer)
    mu, L = c
    x_c = values .- mu
    lambda = [(k * pi / (2 * L))^2 for k in 1:K]
    PHI = zeros(length(values), K)
    inv_sqrt_L = 1 / sqrt(L)
    for k in 1:K, i in eachindex(x_c)
        PHI[i, k] = inv_sqrt_L * sin(sqrt(lambda[k]) * (x_c[i] + L))
    end
    PHI, lambda
end

_brm_apply_hsgp(c::Tuple, raw::AbstractVector{<:Real}, K::Integer) = begin
    values, rows = _brm_distinct_axis(raw)
    PHI, lambda = _brm_hsgp_axis_basis(c, values, K)
    _brm_gather_rows(PHI, rows), lambda
end

_brm_fit_hsgp(axes::Tuple, K::Tuple, c::Tuple; anchor=nothing) =
    ntuple(j -> _brm_fit_hsgp(axes[j], K[j], c[j];
        anchor=isnothing(anchor) ? nothing : anchor[j]), length(axes))

# The weight threshold `w` in the validity bound below. 100 is the value the
# reference port uses; it is not reachable from the formula.
const _BRM_HSGP_WEIGHT_THRESHOLD = 100.0

# Riutort-Mayol et al. (2022) bound where the Hilbert-space approximation stops
# representing the kernel: with `k` basis functions on a domain of half-width
# `L`, a length scale below
#
#     (4L/pi) * sqrt(log(w) / (k^2 - 1))
#
# is not approximated, and the model silently becomes a GP nobody asked for --
# it still transpiles, still samples, still returns finite draws. Both inputs
# are known here, so `hsgp` declares `rho` with this as its lower bound by
# DEFAULT (decision 13keyez).
#
# It is passed as DATA rather than baked into the emitted Stan because `L`
# comes from the covariate: a `reprocess` with `freeze_constants=false`
# re-fits the basis on new data, and a literal would leave the bound describing
# the OLD basis while `PHI`/`omega2` describe the new one.
#
# `k == 1` has no usable floor (`k^2 - 1 == 0` puts the bound at infinity), so
# that degenerate basis stays unbounded rather than emitting an
# impossible-to-satisfy declaration.
_brm_hsgp_rho_lower(fit::Tuple, K::Integer) = begin
    K > 1 || return 0.0
    _, L = fit
    (4 * L / pi) * sqrt(log(_BRM_HSGP_WEIGHT_THRESHOLD) / (K^2 - 1))
end

# A Matérn kernel's floor is the exp-quad floor above times the ratio of the
# kernels' basis-size constants in Riutort-Mayol et al. (2023, eqs. 22, 24 and
# 26: the length scale `const * L / k` below which `k` functions miss the
# covariance by more than 1% in total variation): 1.75 for exp-quad, 2.65 for
# Matérn 5/2, 3.42 for Matérn 3/2 (decision 0l5dowx). The rule above stays the
# exp-quad calibration, and a rougher kernel needs proportionally longer length
# scales. The paper has no Matérn 1/2 constant; 8.88 is its own criterion
# (eq. 21, lags within the half-range) evaluated for nu = 1/2 and scaled by
# the factor (1.02) by which that evaluation falls short of the published
# three. `test/hsgp_matern.jl` re-derives all four.
const _BRM_HSGP_FLOOR_CONSTANTS = (; exp_quad=1.75, matern52=2.65, matern32=3.42,
                                   matern12=8.88)
_brm_hsgp_floor_factor(cov::Symbol) =
    _BRM_HSGP_FLOOR_CONSTANTS[cov] / _BRM_HSGP_FLOOR_CONSTANTS.exp_quad

# Per-axis bounds for the anisotropic spelling; the isotropic one shares a
# single `rho` across every axis, so it must satisfy the STRICTEST of them.
_brm_hsgp_rho_lowers(fits::Tuple, K::Tuple, cov::Symbol=:exp_quad) =
    [_brm_hsgp_floor_factor(cov) * _brm_hsgp_rho_lower(fits[j], K[j])
     for j in eachindex(fits)]

_brm_hsgp_rho_lower_data(fits::Tuple, K::Tuple, iso::Bool, cov::Symbol=:exp_quad) =
    iso ? maximum(_brm_hsgp_rho_lowers(fits, K, cov)) : _brm_hsgp_rho_lowers(fits, K, cov)

# One axis is its own basis; a tensor basis multiplies each row's per-axis
# entries, read from the bases of the distinct values of each axis.
function _brm_apply_hsgp(fits::Tuple, axes::Tuple, K::Tuple)
    n_axes = length(axes)
    length(fits) == n_axes == length(K) || error("hsgp: internal axis-count mismatch")
    if n_axes == 1
        PHI, lambda = _brm_apply_hsgp(only(fits), only(axes), only(K))
        return PHI, reshape(lambda, :, 1)
    end
    distinct = ntuple(j -> _brm_distinct_axis(axes[j]), n_axes)
    axis_basis = ntuple(j -> _brm_hsgp_axis_basis(fits[j], distinct[j][1], K[j]), n_axes)
    n_obs = length(first(axes))
    n_basis = prod(K)
    PHI = Matrix{Float64}(undef, n_obs, n_basis)
    omega2 = Matrix{Float64}(undef, n_basis, n_axes)
    for (b, I) in enumerate(CartesianIndices(K))
        for i in 1:n_obs
            value = 1.0
            for axis in 1:n_axes
                rows = distinct[axis][2]
                value *= axis_basis[axis][1][isnothing(rows) ? i : rows[i], I[axis]]
            end
            PHI[i, b] = value
        end
        for axis in 1:n_axes
            omega2[b, axis] = axis_basis[axis][2][I[axis]]
        end
    end
    PHI, omega2
end

# Periodic Hilbert-space basis: `k` harmonics of the fundamental angular
# frequency `2pi / period`, `2k` columns -- cosines first, then sines -- with
# no centering, boundary factor, or domain. `harmonics` is the per-column
# harmonic index the Stan-side spectral weight reads.
function _brm_apply_hsgp_periodic(period::Real, raw::AbstractVector{<:Real},
                                 K::Integer)
    K >= 0 || error("hsgp: k must be >= 0 (got $K)")
    period > 0 || error("hsgp: period must be positive (got $period)")
    PHI, rows = _brm_hsgp_periodic_rows_of_distinct(raw, K, 2pi / period)
    _brm_gather_rows(PHI, rows)
end
# The periodic basis at the distinct values of `raw`, and the rows that gather
# it back (`_brm_distinct_axis`).
function _brm_hsgp_periodic_rows_of_distinct(raw, K, w0)
    values, rows = _brm_distinct_axis(raw)
    (_brm_hsgp_periodic_columns(values, K, w0), rows)
end
# The periodic basis at each of `values`: column `j` is `cos(w0 * j * v)`,
# column `K + j` is `sin(w0 * j * v)`. `@_brm_source`: the one-axis
# `StatisticalPreparation.hsgp_periodic_basis` translation reads it too.
@_brm_source function _brm_hsgp_periodic_columns(values, K, w0)
    PHI = zeros(length(values), 2 * K)
    for j in 1:K
        for i in 1:length(values)
            angle = w0 * j * values[i]
            PHI[i, j] = cos(angle)
            PHI[i, K + j] = sin(angle)
        end
    end
    PHI
end

# No `Float64[v...]`: splatting a vector into an array literal dispatches at run
# time, and a ReactiveKernels program computing this basis (the sparse Laplace's
# data prefix) is refused for that under `type_stability = :error`.
_brm_hsgp_periodic_harmonics(K::Integer) =
    Float64.(repeat(1:K, 2))

# The periodic analogue of `_brm_hsgp_rho_lower`, by the SAME amplitude-ratio
# rule: the exp-quad floor is the length scale at which the k-th basis
# function's spectral amplitude (sqrt of the spectral density) has fallen to
# 1/w of the first's -- `S(omega_k)/S(omega_1) = w^-2`, which is exactly what
# `(4L/pi) sqrt(log(w)/(k^2-1))` solves. The periodic basis has amplitude
# q_j = sigma sqrt(2 exp(-a) I_j(a)) with a = 1/rho^2, so the same rule reads
# `I_k(a)/I_1(a) = w^-2`. That ratio is monotone in `a` and has no closed
# form, so it is solved by bisection on the exponentially scaled Bessel
# functions (`besselix`, which never overflows). Unlike exp-quad the floor
# depends on `k` alone: there is no data-derived domain, so `reprocess` with
# either `freeze_constants` reproduces it exactly. `k == 1` stays unbounded
# for the same reason as the exp-quad case (no truncated harmonic to bound).
function _brm_hsgp_periodic_rho_lower(K::Integer)
    K > 1 || return 0.0
    target = _BRM_HSGP_WEIGHT_THRESHOLD^-2
    ratio(loga) = let a = exp(loga)
        SpecialFunctions.besselix(K, a) / SpecialFunctions.besselix(1, a) - target
    end
    # AMOS refuses |z| beyond ~1e8 (argument-reduction accuracy), and the
    # solution sits at a ~ (k^2 - 1) / (2 log(w^2)) — far inside this bracket
    # for any usable k.
    lo, hi = log(1e-12), log(1e7)
    ratio(lo) < 0 < ratio(hi) || error(
        "hsgp: internal periodic validity-floor bracket failed for k=$K")
    for _ in 1:200
        mid = (lo + hi) / 2
        ratio(mid) < 0 ? (lo = mid) : (hi = mid)
    end
    1 / sqrt(exp((lo + hi) / 2))
end

# `log(besselix(nu, x)) = log(I_nu(x)) - x` for an order `nu >= 0` and `x > 0`,
# finite where `besselix` itself underflows: the log-space counterpart of Stan's
# `log_modified_bessel_first_kind(nu, x) - x`. Where `besselix` is a normal
# float this is `log(besselix(nu, x))` exactly, so its value and its derivative
# (Enzyme's `besselix` rule) are those of the plain form. `besselix` reaches
# zero once `log(I_nu(x)) - x` falls below about -700.9 (AMOS's underflow
# limit), which happens only at an order large against `x`: the periodic HSGP
# harmonics at a long length scale (a small `x = 1 / rho^2`). There the plain
# form's value is still right (`exp(log(0)) = 0`), but its derivative is
# `besselix' / besselix = 0 / 0`, a NaN that reaches every gradient
# coordinate the weight depends on (snag `hsgp-periodic-sq-692127c8`). The power
# series `I_nu(x) = (x/2)^nu / Gamma(nu + 1) * sum_m (x^2/4)^m / (m! (nu + 1)_m)`
# (DLMF 10.25.2) is then summed with its leading factor taken out in log
# space; every term is positive, so the sum is accurate to rounding. The sum
# is rescaled into `shift` before it can overflow, which it would near the
# underflow boundary at orders of a few thousand. Against a 512-bit series
# oracle this branch is within 5e-15 (relative, of the log) at orders 1 to
# 3000 and `x` from 1e-12 to 1e5, and continuous with the plain branch at
# the switch. ReactiveKernels' `jax_source` and `cpp_source` translate it as
# RK's own `rk_logbesselix` (BRM's RK extension; ReactiveKernels 0.1.613),
# which has derivatives on every backend: JAX's reverse mode cannot
# differentiate this series' data-dependent `while` loop.
function _brm_log_besselix(nu::Real, x::Real)
    b = SpecialFunctions.besselix(nu, x)
    b >= floatmin(Float64) && return log(b)
    q = x * x / 4
    term = one(q)
    total = term
    shift = zero(q)
    m = 0
    while term > eps(Float64) * total
        m += 1
        term *= q / (m * (nu + m))
        total += term
        if total > 1e200
            shift += log(total)
            term /= total
            total = one(total)
        end
    end
    return nu * log(x / 2) - x - SpecialFunctions.loggamma(nu + 1) + shift + log(total)
end

# Periodic HSGP spectral scale in log domain: `s_j = sigma * sqrt(2 *
# exp(-a) * I_j(a))` with `a = 1 / rho^2` (Riutort-Mayol et al. 2023,
# "periodic kernel"). `besselix` IS the exponentially scaled `exp(-a) *
# I_j(a)`, so the Stan emission's `-a/2 + log(I_j(a))/2` pair collapses to
# `log(besselix(j, a))/2` with no overflow at small `rho` (large `a`), and
# `_brm_log_besselix` keeps it finite where `besselix` underflows at large
# `rho`; the BridgeStan gate in `test/gp_hsgp_periodic.jl` pins the Stan side
# to this value at 1e-9. The online adaptive-centering path differentiates
# through this (Enzyme 0.13 ships the `besselix` recurrence rule): one
# formula, every consumer, including `StatisticalPreparation`'s periodic
# weights.
function _brm_hsgp_periodic_log_scale(harmonic::Real, sigma::Real, rho::Real)
    a = inv(rho^2)
    log(sigma) + (log(2) + _brm_log_besselix(harmonic, a)) / 2
end

# `orthogonal_to=` constrains an exp-quad basis `PHI` by a projection fitted on
# the rows the term is fitted on. `:intercept` subtracts every column's mean,
# so the term sums to zero over those rows for any weights; `:linear` (one
# axis) also projects every centered column off the centered axis. At a
# constant axis the linear direction is the intercept, so centering alone is
# the well-defined limiting projection. The fit is a preparation constant: a
# frozen replay applies the training projection to its rows, so the term is the
# same function there. `values` are the axis values of `PHI`'s rows; the
# element type follows the inputs, so a model-derived axis projects its draws.
_brm_hsgp_projection_fit(::Nothing, _PHI, _values) = nothing
_brm_hsgp_projection_fit(orthogonal::Symbol, PHI, values::Tuple) =
    _brm_hsgp_projection_fit(Val(orthogonal), PHI, values)

function _brm_hsgp_projection_fit(::Val{:intercept}, PHI::AbstractMatrix,
                                  _values::Tuple)
    size(PHI, 1) > 0 || error(
        "hsgp: `orthogonal_to` fits its projection on the rows the term is " *
        "fitted on, and this term has none")
    T = float(eltype(PHI))
    column_means = map(1:size(PHI, 2)) do b
        phi = collect(T, @view PHI[:, b])
        sum(phi) / length(phi)
    end
    (; orthogonal=:intercept, column_means)
end

function _brm_hsgp_projection_fit(::Val{:linear}, PHI::AbstractMatrix,
                                  values::Tuple)
    x = only(values)
    size(PHI, 1) == length(x) || error(
        "hsgp: internal orthogonalization row-count mismatch")
    (; column_means) = _brm_hsgp_projection_fit(Val(:intercept), PHI, values)
    xc = collect(float(eltype(x)), x)
    axis_mean = sum(xc) / length(xc)
    xc .-= axis_mean
    axis_ss = sum(abs2, xc)
    slopes = map(1:size(PHI, 2)) do b
        phi = collect(float(eltype(PHI)), @view PHI[:, b])
        phi .-= column_means[b]
        axis_ss > 0 ? dot(xc, phi) / axis_ss : zero(eltype(phi))
    end
    (; orthogonal=:linear, column_means, axis_mean, axis_ss, slopes)
end

# With `by=g` the projection is fitted per level (decision 15hn91t): each
# level's statistics on that level's rows, and every row projected with its own
# level's, so each level's field sums to zero over its rows (and with
# `:linear` has no trend in the axis there) for any weights. `group` is
# `(; idx, levels)`, each row's level code and the levels' labels; `nothing`
# for an ungrouped term.
_brm_hsgp_projection_fit(orthogonal, PHI, values, ::Nothing) =
    _brm_hsgp_projection_fit(orthogonal, PHI, values)
_brm_hsgp_projection_fit(::Nothing, _PHI, _values, ::NamedTuple) = nothing

function _brm_hsgp_projection_fit(orthogonal::Symbol, PHI::AbstractMatrix,
                                  values::Tuple, group::NamedTuple)
    length(group.idx) == size(PHI, 1) || error(
        "hsgp: internal per-level projection row-count mismatch")
    per_level = map(eachindex(group.levels)) do level
        rows = findall(==(level), group.idx)
        isempty(rows) && error(
            "hsgp: `orthogonal_to=$(repr(orthogonal))` with `by=` fits each " *
            "level's projection on that level's rows, and level " *
            "`$(group.levels[level])` has none" *
            " (every row of it is outside the term's `rows=`)")
        _brm_hsgp_projection_fit(orthogonal, PHI[rows, :],
                                 map(value -> value[rows], values))
    end
    (; orthogonal, per_level)
end

_brm_hsgp_project(::Nothing, PHI, _values) = PHI
function _brm_hsgp_project(projection::NamedTuple, PHI::AbstractMatrix, values::Tuple)
    haskey(projection, :per_level) && error(
        "hsgp: internal error — a per-level projection for an ungrouped term")
    _brm_hsgp_project(Val(projection.orthogonal), projection, PHI, values)
end
_brm_hsgp_project(projection, PHI, values, ::Nothing) =
    _brm_hsgp_project(projection, PHI, values)
_brm_hsgp_project(::Nothing, PHI, _values, ::NamedTuple) = PHI

function _brm_hsgp_project(projection::NamedTuple, PHI::AbstractMatrix,
                           values::Tuple, group::NamedTuple)
    haskey(projection, :per_level) || error(
        "hsgp: internal error — an ungrouped projection for a `by=` term")
    (; per_level) = projection
    length(group.idx) == size(PHI, 1) || error(
        "hsgp: internal per-level projection row-count mismatch")
    blocks = map(sort!(unique(group.idx))) do level
        level in eachindex(per_level) || error(
            "hsgp: internal error — row level $level has no fitted projection " *
            "($(length(per_level)) fitted levels)")
        rows = findall(==(level), group.idx)
        rows => _brm_hsgp_project(per_level[level], PHI[rows, :],
                                  map(value -> value[rows], values))
    end
    T = promote_type(float(eltype(PHI)), (eltype(last(block)) for block in blocks)...)
    out = Matrix{T}(undef, size(PHI))
    for (rows, projected) in blocks
        out[rows, :] = projected
    end
    out
end

function _brm_hsgp_project(::Val{:intercept}, projection, PHI::AbstractMatrix,
                           _values::Tuple)
    (; column_means) = projection
    length(column_means) == size(PHI, 2) || error(
        "hsgp: internal projection column-count mismatch")
    T = promote_type(float(eltype(PHI)), eltype(column_means))
    out = Matrix{T}(undef, size(PHI))
    for b in 1:size(PHI, 2)
        phi = collect(T, @view PHI[:, b])
        phi .-= column_means[b]
        out[:, b] = phi
    end
    out
end

function _brm_hsgp_project(::Val{:linear}, projection, PHI::AbstractMatrix,
                           values::Tuple)
    (; column_means, axis_mean, axis_ss, slopes) = projection
    x = only(values)
    size(PHI, 1) == length(x) && length(column_means) == size(PHI, 2) || error(
        "hsgp: internal orthogonalization shape mismatch")
    T = promote_type(float(eltype(PHI)), float(eltype(x)), eltype(column_means),
                     typeof(axis_mean))
    xc = collect(T, x)
    xc .-= axis_mean
    out = Matrix{T}(undef, size(PHI))
    for b in 1:size(PHI, 2)
        phi = collect(T, @view PHI[:, b])
        phi .-= column_means[b]
        axis_ss > 0 && (phi .-= xc .* slopes[b])
        out[:, b] = phi
    end
    out
end

# The projection a frozen replay applies: the one its preparation recorded.
function _brm_hsgp_frozen_projection(record, orthogonal; prefix)
    isnothing(orthogonal) && return nothing
    projection = get(record, :projection, nothing)
    isnothing(projection) && error(
        "$prefix: this `hsgp(...; orthogonal_to=$(repr(orthogonal)))` fit " *
        "carries no fitted projection, so a frozen replay cannot evaluate " *
        "its function on new rows; rebuild the fit, or replay with " *
        "`freeze_constants=false` to re-fit the projection on the new rows")
    projection.orthogonal === orthogonal || error(
        "$prefix: internal error — recorded `hsgp` projection is " *
        "$(repr(projection.orthogonal)), the formula declares $(repr(orthogonal))")
    projection
end

# The `group` a `by=` term's projection is fitted and applied with: every row's
# level code and the levels (`nothing` for an ungrouped term).
_brm_hsgp_projection_group(::Nothing) = nothing
_brm_hsgp_projection_group(by::NamedTuple) = (; by.idx, by.levels)

_brm_hsgp_masked_group(::Nothing, _mask) = nothing
_brm_hsgp_masked_group(group::NamedTuple, ::Nothing) = group
_brm_hsgp_masked_group(group::NamedTuple, mask) = (; idx=group.idx[mask], group.levels)

# Classify whether a one-axis coordinate vector lies on a finite evenly spaced
# grid (`n >= 2`) without snapping irregular points. Returns `(is_uniform, x0, dx)`
# with `x0 = Float64(x[1])` and `dx = (Float64(x[n]) - x0) / (n - 1)` so reversed
# (`dx < 0`) and constant (`dx == 0`) grids are preserved cleanly. Empty and
# singleton vectors return `is_uniform = false` (their direct evaluation is O(M)).
@_brm_source function brm_hsgp_uniform_grid(x::AbstractVector{<:Real})
    n = length(x)
    x0 = n >= 1 ? Float64(x[1]) : 0.0
    x1 = n >= 2 ? Float64(x[n]) : x0
    dx = n >= 2 ? (x1 - x0) / (n - 1) : 0.0
    ok = (n >= 2) & isfinite(x0) & isfinite(x1) & isfinite(dx)
    # Compare offsets on the scale of the span. A large origin must not
    # make a visibly irregular grid look uniform.
    tol = 32.0 * 2.220446049250313e-16 * abs(x1 - x0)
    if ok
        for j in 1:n
            v = Float64(x[j])
            ok = ok & isfinite(v) & (abs((v - x0) - (j - 1) * dx) <= tol)
        end
    end
    (ok, x0, dx)
end

# Whether evaluating a basis on a uniform grid by chirp-z transforms is expected
# to cost less than a product with its stored matrix. `entries` is the matrix's
# size. A transform takes `modes` coefficients to `points` grid points, work that
# grows as `N * log(N)` for `N = points + modes`; there is one per group of a
# `by=` term, and one for an ungrouped term (`groups = 0`). In gradients of whole
# formula models one unit of that work cost as much as 125 matrix entries while
# the matrix fitted the processor's cache, and as much as 34 beyond about 2
# million entries (16 MB). A grouped term reads its matrix row by row, each with
# its group's weights: beyond half a million entries a unit cost as much as 20.
@_brm_source function brm_hsgp_transform_pays(entries::Integer, points::Integer,
        modes::Integer, groups::Integer)
    N = Float64(points + modes)
    stored = Float64(entries)
    large = groups > 0 ? stored > 5.0e5 : stored > 2.0e6
    unit = large ? (groups > 0 ? 20.0 : 34.0) : 125.0
    stored > unit * Float64(max(groups, 1)) * N * log(max(N, 2.0))
end

# Classify whether every entry of a one-axis coordinate vector `x` (length `n`)
# lies on a single shared finite uniform grid `x0 .+ (0:(T - 1)) .* dx` of length
# `T >= 2` with `G * T <= 4 * n`, so grouped (`by=`) evaluation stays linear in
# `n` and never falls into O(G * n * log(n)) work. Handles direct uniform grids
# as well as panel-by-group, interleaved, permuted, and repeated grids without
# sorting, hash tables, or snapping. Returns `(is_uniform, x0, dx, T, pos)`.
@_brm_source function brm_hsgp_shared_uniform_grid(x::AbstractVector{<:Real}, G::Integer)
    n = length(x)
    gcount = Int(G)
    direct = brm_hsgp_uniform_grid(x)
    use_direct = direct[1] & (gcount >= 1) & (gcount <= 4)
    ok = use_direct
    x0 = use_direct ? direct[2] : 0.0
    dx = use_direct ? direct[3] : 0.0
    T = use_direct ? n : 0
    pos = use_direct ? Int[j for j in 1:n] : zeros(Int, 0)
    if !use_direct && n >= 2 && gcount >= 1
        x_min = Float64(x[1])
        x_max = x_min
        all_fin = isfinite(x_min)
        for j in 2:n
            v = Float64(x[j])
            all_fin = all_fin & isfinite(v)
            x_min = v < x_min ? v : x_min
            x_max = v > x_max ? v : x_max
        end
        if all_fin && x_max > x_min
            x_next = x_max
            for j in 1:n
                v = Float64(x[j])
                if v > x_min && v < x_next
                    x_next = v
                end
            end
            dx_raw = x_next - x_min
            span = x_max - x_min
            cand = isfinite(dx_raw) & (dx_raw > 0.0) & isfinite(span)
            T_float = cand ? (span / dx_raw + 1.0) : 0.0
            max_T = div(4 * n, gcount)
            cand = cand & isfinite(T_float) & (T_float >= 2.0) &
                (T_float <= Float64(max_T) + 0.5)
            T_cand = cand ? Int(floor(T_float + 0.5)) : 0
            cand = cand & (T_cand >= 2) & (T_cand <= max_T) &
                (abs(T_float - Float64(T_cand)) <= 1e-9 * Float64(T_cand))
            dx_cand = cand ? (span / Float64(T_cand - 1)) : 0.0
            tol = 32.0 * 2.220446049250313e-16 * span
            if cand
                for j in 1:n
                    v = Float64(x[j])
                    kf = (v - x_min) / dx_cand
                    k = Int(floor(kf + 0.5))
                    good = (k >= 0) & (k < T_cand) &
                        (abs((v - x_min) - Float64(k) * dx_cand) <= tol)
                    cand = cand & good
                end
            end
            if cand
                ok = true
                x0 = x_min
                dx = dx_cand
                T = T_cand
                pos = Int[Int(floor((Float64(x[j]) - x_min) / dx_cand + 0.5)) + 1 for j in 1:n]
            end
        end
    end
    ok ? (true, x0, dx, T, pos) : (false, 0.0, 0.0, 0, zeros(Int, 0))
end

# Accumulate row weights `w` onto a shared uniform grid of length `T` indexed by
# `pos`, used for grouped (`by=`) projection fitting without materializing an
# n x M basis matrix.
@_brm_source function brm_hsgp_scatter_sum(w::AbstractVector{Float64},
        pos::AbstractVector{Int}, T::Integer)
    out = zeros(Float64, Int(T))
    for i in 1:length(w)
        out[pos[i]] += w[i]
    end
    out
end


# ==============================================================================

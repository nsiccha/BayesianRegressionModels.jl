# src/adaptive_centering_scales.jl — an HSGP cell's floored log scale from its
# exported scale record (`adaptive_centering_cells`), as one function that
# ReactiveKernels' `jax_source` and `cpp_source` translate. A package that maps
# the cells outside BRM calls it instead of writing BRM's spectra a second time.
# The formulas are the ones the native map uses (`_adaptive_hsgp_log_scale`,
# `_adaptive_hsgp_level_log_scale`): the scalar definitions they share are
# `@_brm_source` ones.

# The spectra by code in a table.
const _ADAPTIVE_SCALE_SPECTRA = (exp_quad=1, matern=2, periodic=3, space_periodic=4)

# One hyperparameter record in the form every kind has: a constrained coordinate
# (0 a known value), or a predicted log value.
_adaptive_scale_hyper(h) = _adaptive_scale_hyper(h, Val(get(h, :kind, :bounded)))
_adaptive_scale_hyper(h, ::Val{:bounded}) = (; predicted=0, h.coordinate, h.lower,
    h.upper, intercept=0, sd=(; coordinate=0, lower=0.0, upper=0.0), z=0, slopes=())
_adaptive_scale_hyper(h, ::Val{:log_predictor}) = (; predicted=1, coordinate=0,
    lower=1.0, upper=1.0, h.intercept, h.sd, h.z, slopes=())
_adaptive_scale_hyper(h, ::Val{:log_linear_predictor}) = (; predicted=1, coordinate=0,
    lower=1.0, upper=1.0, h.intercept, h.sd, h.z, slopes=Tuple(h.slopes))
_adaptive_scale_hyper(_, ::Val{K}) where {K} = throw(ArgumentError(
    "adaptive_centering_scale_table: unknown hyperparameter kind $(repr(K))"))

"""
    adaptive_centering_scale_table(scales; float_type=Float64) -> table

The scale records of HSGP cells, `scale` of [`adaptive_centering_cells`](@ref)'s
`family = :hsgp` rows, packed as a named tuple of numeric vectors and matrices:
the second argument of [`adaptive_centering_log_scale`](@ref), whose third is a
record's position in `scales`. Pass every record's cells together; a
hyperparameter several cells read is stored once. `float_type` is the element
type of the real arrays. A record of another family, and a spectrum or
hyperparameter kind the function has no formula for, raises an `ArgumentError`.
"""
function adaptive_centering_scale_table(scales; float_type::Type{T}=Float64) where {T<:AbstractFloat}
    hypers = NamedTuple[]
    position = Dict{Any,Int}()
    column(h) = get!(position, h) do
        push!(hypers, _adaptive_scale_hyper(h))
        length(hypers)
    end
    n = length(scales)
    all(s -> haskey(s, :spectrum), scales) || throw(ArgumentError(
        "adaptive_centering_scale_table: a scale record names no spectrum; pass the " *
        "`scale` of HSGP cells only"))
    width = maximum(s -> length(s.omega2), scales; init=0)
    spectrum, n_axes, sigma, period = (zeros(Int, n) for _ in 1:4)
    length_scale = zeros(Int, n, max(width, 1))
    omega2 = zeros(T, n, max(width, 1))
    harmonic, nu, matern_log_constant, rho_floor = zeros(T, n), ones(T, n), zeros(T, n), zeros(T, n)
    for (p, s) in enumerate(scales)
        haskey(_ADAPTIVE_SCALE_SPECTRA, s.spectrum) || throw(ArgumentError(
            "adaptive_centering_scale_table: unknown spectrum $(repr(s.spectrum))"))
        axes_ = length(s.omega2)
        rhos = map(column, s.length_scales)
        cyclic = s.spectrum in (:periodic, :space_periodic)
        # The spatial axes read one length scale each or share the first; a
        # spatial × periodic record's second is the period's.
        expected = s.spectrum === :periodic ? (1,) : s.spectrum === :space_periodic ? (2,) :
            (1, axes_)
        length(rhos) in expected && (axes_ == 0) == (s.spectrum === :periodic) ||
            throw(ArgumentError("adaptive_centering_scale_table: a $(repr(s.spectrum)) record " *
                "has $(length(rhos)) length scales and $axes_ squared frequencies"))
        spectrum[p], n_axes[p], sigma[p] = _ADAPTIVE_SCALE_SPECTRA[s.spectrum], axes_, column(s.sigma)
        for a in 1:axes_
            length_scale[p, a] = rhos[cyclic || length(rhos) == 1 ? 1 : a]
            omega2[p, a] = s.omega2[a]
        end
        if cyclic
            period[p], harmonic[p] = last(rhos), s.harmonic
        end
        if s.spectrum === :matern
            nu[p], matern_log_constant[p] = s.nu, s.matern_log_constant
        end
        rho_floor[p] = get(s, :rho_floor, 0.0)
    end
    H = length(hypers)
    S = max(maximum(h -> length(h.slopes), hypers; init=0), 1)
    slope_coordinate = zeros(Int, H, S)
    slope_lower, slope_upper, slope_value = (zeros(T, H, S) for _ in 1:3)
    for (h, r) in enumerate(hypers), (j, slope) in enumerate(r.slopes)
        slope_coordinate[h, j] = slope.coordinate
        slope_lower[h, j], slope_upper[h, j], slope_value[h, j] = slope.lower, slope.upper, slope.value
    end
    (; spectrum, n_axes, sigma, length_scale, period, omega2, harmonic, nu,
       matern_log_constant, rho_floor,
       predicted=Int[h.predicted for h in hypers], coordinate=Int[h.coordinate for h in hypers],
       lower=T[h.lower for h in hypers], upper=T[h.upper for h in hypers],
       intercept=Int[h.intercept for h in hypers], sd=Int[h.sd.coordinate for h in hypers],
       sd_lower=T[h.sd.lower for h in hypers], sd_upper=T[h.sd.upper for h in hypers],
       z=Int[h.sd.coordinate == 0 ? 0 : h.z for h in hypers],
       slope_coordinate, slope_lower, slope_upper, slope_value)
end

# Hyperparameter `h`'s predicted log value (`_adaptive_hsgp_predicted_log`).
@_brm_source function _adaptive_table_predicted_log(x, table, h)
    value = zero(eltype(x))
    if table.intercept[h] > 0
        value += x[table.intercept[h]]
    end
    for j in axes(table.slope_coordinate, 2)
        i = table.slope_coordinate[h, j]
        if i > 0
            lower = table.slope_lower[h, j]
            slope = isfinite(lower) ? _adaptive_constrain(x[i], lower, table.slope_upper[h, j]) : x[i]
            value += table.slope_value[h, j] * slope
        end
    end
    if table.z[h] > 0
        value += _adaptive_constrain(x[table.sd[h]], table.sd_lower[h], table.sd_upper[h]) * x[table.z[h]]
    end
    value
end

@_brm_source function _adaptive_table_log_sigma(x, table, h)
    if table.predicted[h] == 0
        log(_adaptive_hsgp_hyper(x, table.coordinate[h], table.lower[h], table.upper[h]))
    else
        _adaptive_table_predicted_log(x, table, h)
    end
end

# A predicted length scale is floored, as `_adaptive_hsgp_level_rho` floors it.
@_brm_source function _adaptive_table_length_scale(x, table, p, h)
    if table.predicted[h] == 0
        _adaptive_hsgp_hyper(x, table.coordinate[h], table.lower[h], table.upper[h])
    else
        max(exp(_adaptive_table_predicted_log(x, table, h)), table.rho_floor[p])
    end
end

"""
    adaptive_centering_log_scale(x, table, p)
    adaptive_centering_log_scale(x, scale::NamedTuple)

The floored log scale `log s` of an HSGP cell at the unconstrained point `x`, the
number [`adaptive_centering_problem`](@ref) maps the cell with: record `p` of an
[`adaptive_centering_scale_table`](@ref), or one cell's `scale` record of
[`adaptive_centering_cells`](@ref), whose docstring states the formulas. For a
grouped level cell it is the level's scale before its correlation with the
others.

The `table` form is a function of numeric arrays. ReactiveKernels translates it
from source in `jax_source` and `cpp_source`, so a kernel can call it in place
of its own copy of the spectra. It has that source once ReactiveKernelsPPL is
loaded, as it is wherever there is an [`RKBRMI`](@ref). Called in Julia, it
computes in `Float64` also for a `Float32` point and table; convert the result
where a kernel needs the narrower type.

```julia
hsgp = filter(c -> c.family === :hsgp, adaptive_centering_cells(rk).cells)
table = adaptive_centering_scale_table([c.scale for c in hsgp])
adaptive_centering_log_scale(x, table, 1)      # the first HSGP cell's log scale
```
"""
@_brm_source function adaptive_centering_log_scale(x, table, p)
    value = _adaptive_table_log_sigma(x, table, table.sigma[p])
    if table.spectrum[p] == 2
        log_rho = zero(value)
        spread = 2 * table.nu[p] + zero(value)
        for a in axes(table.omega2, 2)
            if a <= table.n_axes[p]
                rho = _adaptive_table_length_scale(x, table, p, table.length_scale[p, a])
                log_rho += log(rho)
                spread += rho * rho * table.omega2[p, a]
            end
        end
        value = _adaptive_hsgp_matern_log_scale(value, table.matern_log_constant[p], log_rho,
            table.nu[p], table.n_axes[p], spread)
    else
        for a in axes(table.omega2, 2)
            if a <= table.n_axes[p]
                rho = _adaptive_table_length_scale(x, table, p, table.length_scale[p, a])
                value = _adaptive_hsgp_axis_log_scale(value, rho, table.omega2[p, a])
            end
        end
        if table.period[p] > 0
            rho = _adaptive_table_length_scale(x, table, p, table.period[p])
            value += _brm_hsgp_periodic_log_scale(table.harmonic[p], one(value), rho)
        end
    end
    _adaptive_hsgp_floor(value)
end

adaptive_centering_log_scale(x, scale::NamedTuple) =
    adaptive_centering_log_scale(x, adaptive_centering_scale_table((scale,)), 1)

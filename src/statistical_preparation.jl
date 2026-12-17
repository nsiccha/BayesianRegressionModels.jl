# Adopted from RKPPL smooth_bases.jl at e005f231c1feb93e4eb1c636f238ccb02fc1cb9e.
# Input SHA256: 17be19680d104c30182cda3cd5cb4229a35d5e7cb6ace81af8fe76b4d033cd39.
# Model preparation belongs to BRM; shared fitted spline primitives below are
# the same ones used by BRM's Stan backend.
module StatisticalPreparation
using LinearAlgebra, Statistics, SpecialFunctions
const BRM = parentmodule(@__MODULE__)
const _HSGP_SQRT2PI = 2.5066282746310002
_rk_spline_fail(message) = error("BRM statistical preparation: " * message)
_rk_fit_spline(args...; kwargs...) = BRM._brm_fit_spline(args...; kwargs...)
_rk_apply_spline(fit, x) = BRM._brm_apply_spline(fit, x)
_rk_fit_cr_spline(args...; kwargs...) = BRM._brm_fit_cr_spline(args...; kwargs...)
_rk_apply_cr_spline(args...) = BRM._brm_apply_cr_spline(args...)
_rk_canonical_column_signs(M) = BRM._brm_canonical_column_signs(M)
_rk_row_tensor(A, B) = BRM._brm_row_tensor(A, B)
_hsgp_axis_fit(x, c, _name, _where) = BRM._brm_fit_hsgp(x, 1, c)
BRM.@_brm_source _hsgp_lambda(k, L) = (k * pi / (2L))^2
_hsgp_axis_floor(k, L) = BRM._brm_hsgp_rho_lower((0.0, L), k)
_hsgp_periodic_rho_lower(k) = BRM._brm_hsgp_periodic_rho_lower(k)
_grouping_levels(g) = BRM._rk_grouping_levels(g)
_declared_codes(g, pool) = Int[findfirst(isequal(x), pool) for x in g]
function _rk_tps_projection(E, T, k)
    q = size(T, 2)
    eig_E = eigen(Symmetric(E))
    keep = sortperm(abs.(eig_E.values); rev=true)[1:k]
    U = eig_E.vectors[:, keep]
    D = eig_E.values[keep]

    Z = nullspace(transpose(T) * U)
    size(Z, 2) == k - q || _rk_spline_fail(
        "could not isolate the $q-dimensional TPS null space")

    S = Symmetric(transpose(Z) * Diagonal(D) * Z)
    eig_S = eigen(S)
    penalty_scale = maximum(abs, eig_S.values)
    penalty_scale > 0 || _rk_spline_fail("`s(x)` produced a zero range-space penalty")
    tol = penalty_scale * eps(Float64) * 100
    minimum(eig_S.values) >= -tol || _rk_spline_fail(
        "`s(x)` produced a non-positive range-space penalty")
    penalty_values = max.(eig_S.values, tol)
    penalty_whitener = eig_S.vectors * Diagonal(inv.(sqrt.(penalty_values)))
    range_projection = _rk_canonical_column_signs(U * Z * penalty_whitener)

    return range_projection
end

function _rk_t2_raw_blocks(margins, axes_...)
    d = length(axes_)
    parts = map(_rk_apply_cr_spline, margins, axes_)
    NN = reduce(_rk_row_tensor, first.(parts))
    # Range before null, with the last margin varying fastest. At d=2
    # this is exactly the historical rr, rn, nr ordering.
    blocks = map((2^d - 1):-1:1) do mask
        selected = map(1:d) do j
            parts[j][iszero(mask & (1 << (d - j))) ? 1 : 2]
        end
        reduce(_rk_row_tensor, selected)
    end
    return (Matrix(NN[:, 2:end]), blocks...)
end

_rk_block_center(A::AbstractMatrix) = vec(sum(A; dims=1)) ./ size(A, 1)
_rk_center_block(A::AbstractMatrix, center) = A .- reshape(center, 1, :)

function _rk_fit_t2(axes_::AbstractVector{<:Real}...;
                    k::Tuple=ntuple(_ -> 5, length(axes_)))
    length(k) == length(axes_) || _rk_spline_fail("one k per tensor margin is required")
    all(x -> length(x) == length(first(axes_)), axes_) ||
        _rk_spline_fail("tensor margins must have equal lengths")
    margins = map((x, kk) -> _rk_fit_cr_spline(x; k=kk), axes_, k)
    raw = _rk_t2_raw_blocks(margins, axes_...)
    fixed_center = _rk_block_center(first(raw))
    (; margins, fixed_center, k)
end

function _rk_apply_t2(fit, axes_::AbstractVector{<:Real}...)
    raw = _rk_t2_raw_blocks(fit.margins, axes_...)
    (_rk_center_block(first(raw), fit.fixed_center), Base.tail(raw)...)
end

"""
    tps_basis(x; k = 10) -> (X, Z)

Thin-plate regression spline basis over the data vector `x` with basis
dimension `k` (`k > 2`, at least `k` distinct values of `x`).

- `X` (`n × 1`): the unpenalized null space, the centered linear column.
  The constant column is left out; the model's intercept owns it.
- `Z` (`n × (k - 2)`): the penalized range space, whitened so that an iid
  `Normal(0, sd)` coefficient prior is the smoothing penalty.

Use these matrices with BRM's `rkppl_model(:penalized_smooth)` or
explicit coefficient declarations and ordinary matrix multiplication.
"""
function tps_basis(x::AbstractVector{<:Real}; k::Integer = 10)
    X, Z = _rk_apply_spline(_rk_fit_spline(x; k = Int(k)), x)
    return (Matrix{Float64}(X), Matrix{Float64}(Z))
end

"""
    tps_basis(x, z; k = 10) -> (X, Z)

Isotropic two-dimensional thin-plate regression spline. The radial kernel
is `r^2 log(r) / (8pi)` (zero at `r = 0`), with null space `(1, x, z)`.
`X` contains the two centered linear columns; `Z` has `k - 3` whitened
penalized columns. Requires `k > 3`, at least `k` distinct locations and
a full-rank polynomial null space. Use with [`penalized_smooth`](@ref).
"""
function tps_basis(x::AbstractVector{<:Real}, z::AbstractVector{<:Real};
        k::Integer = 10)
    length(x) == length(z) || throw(DimensionMismatch("TPS axes must have equal lengths"))
    points = hcat(Float64.(x), Float64.(z))
    all(isfinite, points) || _rk_spline_fail("TPS locations must be finite")
    k > 3 || _rk_spline_fail("two-axis TPS needs k > 3")
    length(unique(eachrow(points))) >= k || _rk_spline_fail("TPS needs at least k distinct locations")
    centered = points .- mean(points; dims=1)
    T = hcat(ones(length(x)), centered)
    rank(T) == 3 || _rk_spline_fail("two-axis TPS needs non-collinear locations")
    E = Matrix{Float64}(undef, length(x), length(x))
    for j in axes(E, 2), i in axes(E, 1)
        r2 = sum(abs2, centered[i, :] .- centered[j, :])
        E[i, j] = iszero(r2) ? 0.0 : r2 * log(r2) / (16pi)
    end
    projection = _rk_tps_projection(E, T, Int(k))
    return (centered, E * projection)
end

"""
    cr_basis(x; k = 10) -> (X, Z)

Natural cubic regression spline, using quantile knots and the integrated
squared-second-derivative penalty. `X` is the centered linear null column
(the constant is omitted); `Z` has `k - 2` whitened range columns.
"""
function cr_basis(x::AbstractVector{<:Real}; k::Integer = 10)
    N, R = _rk_apply_cr_spline(_rk_fit_cr_spline(x; k=Int(k)), x)
    return (Matrix(N[:, 2:2]), Matrix(R))
end

"""
    t2_basis(axes...; k = 5) -> (X, penalized_blocks...)

Tensor-product (`t2`) cubic regression spline basis over one or more data
vectors. `k` is one integer for every margin, or one per margin, each `> 2`.
For `d` margins, `X` has `2^d - 1` centered null-space products (the
constant product is omitted). The `2^d - 1` penalized blocks follow
descending binary masks, with range = 1 and null = 0, the first margin
the most significant bit. Each block takes its own smoothing sd; within
a block the last margin varies fastest. One margin returns `(X, Z)`.

For two margins:

- `X` (`n × 3`): the unpenalized null-space products, column-centered (the
  constant product is left out; the model's intercept owns it).
- `Zrr`, `Zrn`, `Znr`: the three penalized blocks (range × range, range ×
  null, null × range), of widths `(k1-2)(k2-2)`, `2(k1-2)` and `2(k2-2)`,
  each penalized by its own smoothing sd.

Use these matrices with BRM's `rkppl_model(:t2_smooth)` or explicit
coefficient declarations, giving each penalized block its own scale.
"""
function t2_basis(axes_::AbstractVector{<:Real}...; k = 5)
    isempty(axes_) && throw(ArgumentError("t2_basis takes at least one margin"))
    kk = Tuple(Int.(_per_axis(k, length(axes_), :k)))
    return _rk_apply_t2(_rk_fit_t2(axes_...; k=kk), axes_...)
end

# One value per axis: a scalar applies to every axis, a tuple or vector
# gives one entry per axis.
_per_axis(v::Number, d::Int, what) = fill(v, d)
function _per_axis(v::Union{Tuple,AbstractVector}, d::Int, what)
    length(v) == d || throw(ArgumentError(
        "`$what` takes one value or one per axis ($d), got " *
        repr(v)))
    return collect(v)
end

"""
    hsgp_basis(x...; k = 20, c = 1.5, domain = nothing, by = nothing) -> (PHI, lambda)

Hilbert-space approximate GP basis (exponentiated-quadratic kernel) over one
or more data vectors `x...` (the axes).

- `k`: basis functions per axis (an integer, or one per axis); the basis has
  `M = prod(k)` functions, the tensor products of the per-axis sines in
  `CartesianIndices(k)` order.
- `c`: the boundary factor (`> 1`, or one per axis). Each axis is centered at
  its mean and the domain half-width is `L = c * maximum(abs.(x .- mean(x)))`.
- `domain`: a fixed `(lo, hi)` (one axis) or one pair per axis instead of the
  data-derived domain (`c` is then unused); every value must lie inside.
- `by`: a grouping vector. The basis then repeats once per group level
  (`levels(by)` order), each copy zero outside its group: `PHI` has
  `G * M` columns, group fastest (column `(m - 1) * G + g` is basis
  function `m` on group `g`).

Returns `PHI` (`n × M`, or `n × G*M` with `by`) and `lambda` (`M × d`): the
per-axis eigenvalues `(k_j * pi / (2 L_j))^2` of each basis function.
[`hsgp_sqrt_spd`](@ref) turns `lambda` and the kernel's scale and length
scale into the coefficient weights, and [`hsgp_rho_floors`](@ref) gives the
smallest length scale the basis resolves. Use them with
[`hsgp_effect`](@ref) or [`hsgp_grouped_effect`](@ref). For one length scale
per axis, write the explicit statements documented under [`hsgp_effect`](@ref).

For thousands of evenly spaced points with about as many basis functions, use
[`hsgp_uniform_basis`](@ref), which multiplies without storing the matrix.

`hsgp_basis` infers a concrete `(Matrix{Float64}, Matrix{Float64})` for every
argument shape. A `ReactiveKernels` kernel that calls it with a fixed `domain`
(with [`hsgp_sqrt_spd`](@ref) and [`hsgp_rho_floors`](@ref)) translates through
`ReactiveKernels.js_source` (ReactiveKernels 0.1.289 or later), so a page can
recompute the basis when a slider moves the domain; its errors (axes of different
lengths, values outside the domain) are raised there too. One axis, without
`by`, also translates through `ReactiveKernels.cpp_source` and `jax_source`
(ReactiveKernels 0.1.605 or later), with a fixed `domain` or a data-derived
one; an argument error is a portable status there, its message fixed. Bind the
result before using it (`PHI = hsgp_basis(x; k, domain)[1]`): RK's portable C++
returns status 1 for an element of a returned tuple of arrays used in place.
"""
function hsgp_basis(axes_::AbstractVector{<:Real}...; k = 20, c = 1.5,
        domain = nothing, by = nothing)
    # Type-stable for every argument shape, and built only from operations
    # `ReactiveKernels.js_source` translates (RK 0.1.289+): concrete vectors and
    # one flat matrix of per-axis sines, no `CartesianIndices` of a runtime
    # tuple, error messages that interpolate only numbers.
    d = length(axes_)
    d >= 1 || throw(ArgumentError("hsgp_basis takes at least one axis"))
    n = length(first(axes_))
    for j in 2:d
        length(axes_[j]) == n || throw(ArgumentError(
            "hsgp_basis: axes have different lengths (axis 1 has $n values, " *
            "axis $j has $(length(axes_[j])))"))
    end
    K = _hsgp_per_axis_int(k, d)
    mu = Vector{Float64}(undef, d)
    L = Vector{Float64}(undef, d)
    if domain === nothing
        C = _hsgp_per_axis_c(c, d)
        for j in 1:d
            mu[j], L[j] = _hsgp_axis_fit(axes_[j], C[j], :hsgp_basis,
                "hsgp_basis axis $j")
        end
    else
        _hsgp_check_domain_count(domain, d)
        for j in 1:d
            lo, hi = _hsgp_domain_pair(domain, j)
            isfinite(lo) && isfinite(hi) && lo < hi || throw(ArgumentError(
                "hsgp_basis: domain $j must be finite with lo < hi, got " *
                "($lo, $hi)"))
            all(v -> lo <= v <= hi, axes_[j]) || throw(ArgumentError(
                "hsgp_basis: axis $j has values outside its domain " *
                "($lo, $hi)"))
            mu[j] = (lo + hi) / 2
            L[j] = (hi - lo) / 2
        end
    end
    # Per-axis sines (`_hsgp_axis_sines`). Axis `j`'s mode `kk` is column
    # `offsets[j] + kk` of `S`.
    offsets = Vector{Int}(undef, d)
    total = 0
    for j in 1:d
        offsets[j] = total
        total += K[j]
    end
    S = Matrix{Float64}(undef, n, total)
    for j in 1:d
        Sj = _hsgp_axis_sines(axes_[j], K[j], mu[j], L[j])
        for kk in 1:K[j]
            for i in 1:n
                S[i, offsets[j] + kk] = Sj[i, kk]
            end
        end
    end
    # Tensor products in `CartesianIndices(K)` order (the first axis fastest),
    # multiplied axis by axis as before, so every entry keeps its bits.
    M = 1
    for j in 1:d
        M *= K[j]
    end
    PHI = Matrix{Float64}(undef, n, M)
    lambda = Matrix{Float64}(undef, M, d)
    modes = Vector{Int}(undef, d)
    for b in 1:M
        r = b - 1
        for j in 1:d
            modes[j] = r % K[j] + 1
            r = r ÷ K[j]
            lambda[b, j] = _hsgp_lambda(modes[j], L[j])
        end
        for i in 1:n
            v = S[i, offsets[1] + modes[1]]
            for j in 2:d
                v *= S[i, offsets[j] + modes[j]]
            end
            PHI[i, b] = v
        end
    end
    by === nothing && return (PHI, lambda)
    return (_grouped_basis(PHI, by), lambda)
end

# One axis's sine basis functions at its values `x`, modes `1:K` as columns:
# `inv(sqrt(L)) * sin(sqrt(lambda_k) * (x - mu + L))`, the formula of SB's
# `_brm_apply_hsgp` preparation. `@_brm_source`, as is `_hsgp_lambda`: the
# one-axis translation below reads both.
BRM.@_brm_source function _hsgp_axis_sines(x, K, mu, L)
    S = zeros(length(x), K)
    inv_sqrt_L = 1.0 / sqrt(L)
    for kk in 1:K
        w = sqrt(_hsgp_lambda(kk, L))
        for i in 1:length(x)
            S[i, kk] = inv_sqrt_L * sin(w * (Float64(x[i]) - mu + L))
        end
    end
    S
end

# The one-axis call's source for ReactiveKernels' `jax_source` and `cpp_source`
# (ReactiveKernels 0.1.605 and later; `@_brm_translation`): the basis above from
# the same helpers, the data-derived interval from `_brm_fit_hsgp`'s. It checks
# the same arguments in the same order, with fixed messages, since `cpp_source`
# formats no strings. RK's C++ binds no `nothing` value (ReactiveKernels snag
# `cpp-source-binds-ca8492fc`), so `domain = false`
# stands for the method's `nothing`, a fitted interval (an explicit `false`,
# which the method refuses, fits one here), and there is no `by`: a grouped
# basis is not translated, its level codes sort and compare arbitrary labels.
BRM.@_brm_translation function hsgp_basis(x::AbstractVector{<:Real}; k = 20, c = 1.5,
        domain = false)
    K, mu, L = _hsgp_axis_interval(x, k, c, domain)
    (_hsgp_axis_sines(x, K, mu, L), _hsgp_axis_lambda(K, L))
end
# One axis's number of basis functions and its interval's center and half-width,
# `domain = false` fitting the interval to `x`.
BRM.@_brm_source function _hsgp_axis_interval(x, k, c, domain)
    k isa Integer || length(k) == 1 || throw(ArgumentError(
        "hsgp_basis: `k` takes one value or one per axis"))
    K = k isa Integer ? Int(k) : Int(k[1])
    K > 0 || throw(ArgumentError("hsgp_basis: `k` must be positive"))
    # Bound before the branch: `jax_source` reads no local that only an
    # `if` arm binds (ReactiveKernels snag `jax-source-local-b84f3811`).
    mu = 0.0
    L = 1.0
    if domain isa Bool
        domain && throw(ArgumentError("hsgp_basis: `domain` takes one (lo, hi) pair per axis"))
        c isa Real || length(c) == 1 || throw(ArgumentError(
            "hsgp_basis: `c` takes one value or one per axis"))
        C = c isa Real ? Float64(c) : Float64(c[1])
        C > 1 || throw(ArgumentError("hsgp_basis: `c` must exceed 1"))
        center = BRM._brm_hsgp_fitted_center(x, false)
        mu = center[1]
        L = C * center[2]
    else
        # A bare `(lo, hi)`, or one pair per axis; written as type tests that
        # `cpp_source` decides while translating (no `Tuple{Real,Real}`).
        (domain isa Tuple && domain[1] isa Real ? length(domain) == 2 :
            length(domain) == 1) || throw(ArgumentError(
            "hsgp_basis: `domain` takes one (lo, hi) pair per axis"))
        lo = domain isa Tuple && domain[1] isa Real ? Float64(domain[1]) :
            Float64(domain[1][1])
        hi = domain isa Tuple && domain[1] isa Real ? Float64(domain[2]) :
            Float64(domain[1][2])
        isfinite(lo) && isfinite(hi) && lo < hi || throw(ArgumentError(
            "hsgp_basis: a domain must be finite with lo < hi"))
        all((x .>= lo) .& (x .<= hi)) || throw(ArgumentError(
            "hsgp_basis: an axis has values outside its domain"))
        mu = (lo + hi) / 2
        L = (hi - lo) / 2
    end
    (K, mu, L)
end
BRM.@_brm_source function _hsgp_axis_lambda(K, L)
    lambda = zeros(K, 1)
    for kk in 1:K
        lambda[kk, 1] = _hsgp_lambda(kk, L)
    end
    lambda
end

# `hsgp_basis`'s per-axis arguments as concrete vectors: a scalar applies to
# every axis, a tuple or vector gives one entry per axis.
function _hsgp_per_axis_int(k, d::Int)
    K = Vector{Int}(undef, d)
    if k isa Integer
        fill!(K, Int(k))
    else
        length(k) == d || throw(ArgumentError(
            "`k` takes one value or one per axis ($d), got $(length(k)) values"))
        for j in 1:d
            K[j] = Int(k[j])
        end
    end
    for j in 1:d
        K[j] > 0 || throw(ArgumentError(
            "hsgp_basis: `k` must be positive, got $(K[j]) for axis $j"))
    end
    return K
end
function _hsgp_per_axis_c(c, d::Int)
    C = Vector{Float64}(undef, d)
    if c isa Real
        fill!(C, Float64(c))
    else
        length(c) == d || throw(ArgumentError(
            "`c` takes one value or one per axis ($d), got $(length(c)) values"))
        for j in 1:d
            C[j] = Float64(c[j])
        end
    end
    for j in 1:d
        C[j] > 1 || throw(ArgumentError(
            "hsgp_basis: `c` must exceed 1, got $(C[j]) for axis $j"))
    end
    return C
end
# One `(lo, hi)` for one axis, or one pair per axis.
_hsgp_check_domain_count(domain::Tuple{Real,Real}, d::Int) = d == 1 ||
    throw(ArgumentError("`domain` takes one (lo, hi) pair per axis ($d), got one pair"))
_hsgp_check_domain_count(domain, d::Int) = length(domain) == d ||
    throw(ArgumentError("`domain` takes one (lo, hi) pair per axis ($d), got " *
                        "$(length(domain))"))
_hsgp_domain_pair(domain::Tuple{Real,Real}, ::Int) =
    (Float64(domain[1]), Float64(domain[2]))
_hsgp_domain_pair(domain, j::Int) = (Float64(domain[j][1]), Float64(domain[j][2]))

# The basis repeated per group level, zero outside the group, group
# fastest: column `(m - 1) * G + g` is `PHI[:, m]` on the rows of level `g`.
function _grouped_basis(PHI::AbstractMatrix, by::AbstractVector)
    size(PHI, 1) == length(by) || throw(ArgumentError(
        "hsgp_basis: `by` has $(length(by)) values for $(size(PHI, 1)) rows"))
    levels = _grouping_levels(by)
    codes = _declared_codes(by, levels)
    G, M = length(levels), size(PHI, 2)
    out = zeros(Float64, size(PHI, 1), G * M)
    for m in 1:M, i in axes(PHI, 1)
        out[i, (m - 1) * G + codes[i]] = PHI[i, m]
    end
    return out
end

"""
    hsgp_periodic_basis(x; k = 20, period) -> (PHI, harmonics)

Hilbert-space approximate GP basis for the periodic kernel with the given
`period` (on the scale of `x`): `k` harmonics of the angular frequency
`2pi / period` as `2k` columns, the cosines then the sines. `harmonics`
(length `2k`) is the harmonic index of each column (`1..k, 1..k`).
[`hsgp_periodic_sqrt_spd`](@ref) turns it into the coefficient weights. Use
them with [`hsgp_periodic_effect`](@ref).

[`hsgp_uniform_periodic_basis`](@ref) is its counterpart for large, evenly
spaced axes.

`hsgp_periodic_basis` infers a concrete `(Matrix{Float64}, Vector{Int})`, with or
without `by`, so a `ReactiveKernels` kernel that calls it prepares under RK's
strictest type-stability check. The basis is the formula term's
(`hsgp(x; cov = :periodic)`): a repeated value of `x` is evaluated once.
Without `by` it translates through `ReactiveKernels.cpp_source` and
`jax_source` (ReactiveKernels 0.1.605 or later), as do
[`hsgp_periodic_sqrt_spd`](@ref), [`hsgp_sqrt_spd`](@ref) and
[`hsgp_matern_sqrt_spd`](@ref); bind its result before using it, as for
[`hsgp_basis`](@ref).
"""
function hsgp_periodic_basis(x::AbstractVector{<:Real}; k::Integer = 20,
        period::Real, by = nothing)
    PHI, harmonics = _hsgp_periodic_basis(x, k, period)
    basis = by === nothing ? PHI : _grouped_basis(PHI, by)
    return (basis, harmonics)
end
# Its source for ReactiveKernels' `jax_source` and `cpp_source` (ReactiveKernels
# 0.1.605 and later; `@_brm_translation`): the method without `by`, whose
# default `nothing` RK's C++ binds to no value (ReactiveKernels snag
# `cpp-source-binds-ca8492fc`). A grouped basis is not
# translated: its level codes sort and compare arbitrary labels.
BRM.@_brm_translation hsgp_periodic_basis(x::AbstractVector{<:Real};
    k::Integer = 20, period::Real) = _hsgp_periodic_basis(x, k, period)
# The one-axis basis and its harmonics, written in the operations RK
# translates: `all(isfinite.(x))`, a comprehension for `repeat(1:K, 2)`, and
# `6.283185307179586`, which is `2pi`.
BRM.@_brm_source function _hsgp_periodic_basis(x, k, period)
    k > 0 || throw(ArgumentError("hsgp_periodic_basis: `k` must be positive"))
    isfinite(period) && period > 0 || throw(ArgumentError(
        "hsgp_periodic_basis: `period` must be finite and positive"))
    all(isfinite.(x)) || throw(ArgumentError(
        "hsgp_periodic_basis: x must be finite"))
    K = Int(k)
    # The formula term's own periodic basis (`hsgp(x; cov = :periodic)`), filled
    # column by column into a `Matrix{Float64}`: no splat, so it infers.
    PHI = _hsgp_periodic_rows(Float64.(x), K, 6.283185307179586 / Float64(period))
    harmonics = [(j - 1) % K + 1 for j in 1:(2 * K)]
    (PHI, harmonics)
end
# The periodic basis's rows at `x`: natively evaluated once per distinct value
# and gathered (`BRM._brm_apply_hsgp_periodic`), translated evaluated at every
# value, which gives the same bits; RK's translations have no `unique!`/`Dict`.
function _hsgp_periodic_rows(x, K, w0)
    PHI, rows = BRM._brm_hsgp_periodic_rows_of_distinct(x, K, w0)
    BRM._brm_gather_rows(PHI, rows)
end
BRM.@_brm_translation _hsgp_periodic_rows(x, K, w0) =
    BRM._brm_hsgp_periodic_columns(x, K, w0)

"""
    hsgp_periodic_basis(x, z, axes...; k = 20, period, by = nothing)

Separable periodic Fourier basis over multiple axes. `k` and `period` are
scalar or per-axis. Includes constant, cosine and sine factors on each
axis and omits only the all-constant product, leaving `prod(2k .+ 1)-1`
columns. The returned harmonic matrix has one row per column and one
column per axis, including zero for a constant factor. `by` uses the
same group-fastest ordering as [`hsgp_basis`](@ref). It infers a concrete
`(Matrix{Float64}, Matrix{Int})`.
"""
function hsgp_periodic_basis(x::AbstractVector{<:Real},
        z::AbstractVector{<:Real}, rest::AbstractVector{<:Real}...;
        k = 20, period, by = nothing)
    # One concrete vector type for every axis, so `axes_[j]` infers.
    axes_ = map(a -> Float64.(a), (x, z, rest...))
    d, n = length(axes_), length(x)
    all(a -> length(a) == n, axes_) || throw(DimensionMismatch("periodic axes must have equal lengths"))
    # The constructors, not broadcasts: a mixed tuple such as `(7.0, 3)`
    # collects to a `Vector{Real}`, over which a broadcast need not infer.
    K = Vector{Int}(_per_axis(k, d, :k))
    periods = Vector{Float64}(_per_axis(period, d, :period))
    # Each axis's factors: a constant column, then its `2K[j]` cosines and
    # sines. Factor `f` of axis `j` is column `offsets[j] + f` of `F`, and
    # `H` holds its harmonic (0 for the constant).
    widths = 2 .* K .+ 1
    offsets = Vector{Int}(undef, d)
    total = 0
    for j in 1:d
        offsets[j] = total
        total += widths[j]
    end
    F = Matrix{Float64}(undef, n, total)
    H = Vector{Int}(undef, total)
    for j in 1:d
        P, h = hsgp_periodic_basis(axes_[j]; k = K[j], period = periods[j])
        H[offsets[j] + 1] = 0
        for i in 1:n
            F[i, offsets[j] + 1] = 1.0
        end
        for f in 1:(2 * K[j])
            H[offsets[j] + 1 + f] = h[f]
            for i in 1:n
                F[i, offsets[j] + 1 + f] = P[i, f]
            end
        end
    end
    # Products in `CartesianIndices(widths)` order (the first axis fastest),
    # without the first, all-constant one, multiplied axis by axis.
    M = prod(widths) - 1
    PHI = Matrix{Float64}(undef, n, M)
    harmonics = Matrix{Int}(undef, M, d)
    modes = Vector{Int}(undef, d)
    for m in 1:M
        r = m
        for j in 1:d
            modes[j] = r % widths[j] + 1
            r = r ÷ widths[j]
            harmonics[m, j] = H[offsets[j] + modes[j]]
        end
        for i in 1:n
            v = F[i, offsets[1] + modes[1]]
            for j in 2:d
                v *= F[i, offsets[j] + modes[j]]
            end
            PHI[i, m] = v
        end
    end
    return (by === nothing ? PHI : _grouped_basis(PHI, by), harmonics)
end

"""
    hsgp_matern_sqrt_spd(lambda, sigma, rho, nu)

Square root of the d-dimensional Matérn spectral density, evaluated at
the Laplacian eigenvalues from [`hsgp_basis`](@ref). `nu` is explicitly
positive (`1.5` for Matérn 3/2, `2.5` for Matérn 5/2); `rho` is a scalar
or one length scale per axis. Angular-frequency convention of Solin &
Särkkä (2020), https://doi.org/10.1007/s11222-019-09886-w.
"""
BRM.@_brm_source function hsgp_matern_sqrt_spd(lambda::AbstractMatrix, sigma::Number, rho, nu::Real)
    nu > 0 && isfinite(nu) || throw(ArgumentError("Matérn nu must be finite and positive"))
    d = size(lambda, 2)
    r = _matern_rho(rho, d)
    c = BRM._brm_hsgp_matern_log_constant(nu, d)
    return sigma .* exp.(0.5 .* (c + sum(log.(r)) .-
        (nu + d/2) .* log.(2nu .+ lambda * (r .* r))))
end
BRM.@_brm_source _matern_rho(rho::Number, d) = fill(rho, d)
BRM.@_brm_source function _matern_rho(rho::AbstractVector, d)
    length(rho) == d || throw(DimensionMismatch("one Matérn length scale per axis is required"))
    return rho
end

"""
    hsgp_sqrt_spd(lambda, sigma, rho) -> Vector

Coefficient weights of an [`hsgp_basis`](@ref): the square root of the
exponentiated-quadratic kernel's spectral density at each basis function's
eigenvalues `lambda` (`M × d`), for marginal scale `sigma` and length scale
`rho` (a scalar, isotropic, or one per axis):
`sigma * prod_j sqrt(rho_j * sqrt(2pi)) * exp(-rho_j^2 * lambda_j / 4)`.
"""
BRM.@_brm_source function hsgp_sqrt_spd(lambda::AbstractMatrix, sigma::Number, rho::Number)
    scale = sigma * sqrt(rho * 2.5066282746310002)^size(lambda, 2)
    c = -0.25 * (rho * rho)
    return [scale * exp(c * _hsgp_row_sum(lambda, b)) for b in 1:size(lambda, 1)]
end

function hsgp_sqrt_spd(lambda::AbstractMatrix, sigma::Number,
        rho::AbstractVector)
    length(rho) == size(lambda, 2) || throw(ArgumentError(
        "hsgp_sqrt_spd: one length scale per axis ($(size(lambda, 2))), " *
        "got $(length(rho))"))
    return _hsgp_axes_sqrt_spd(lambda, sigma, rho)
end
# Its ReactiveKernels translation (`@_brm_translation`): the same check with a
# fixed message, since `cpp_source` formats no strings. `2.5066282746310002` is
# `sqrt(2pi)`.
BRM.@_brm_translation function hsgp_sqrt_spd(lambda::AbstractMatrix, sigma::Number,
        rho::AbstractVector)
    length(rho) == size(lambda, 2) || throw(ArgumentError(
        "hsgp_sqrt_spd: one length scale per axis"))
    _hsgp_axes_sqrt_spd(lambda, sigma, rho)
end
BRM.@_brm_source function _hsgp_axes_sqrt_spd(lambda, sigma, rho)
    scale = sigma * prod(sqrt.(rho .* 2.5066282746310002))
    return scale .* exp.(-0.25 .* (lambda * (rho .* rho)))
end
# Row `b`'s sum, added from zero in column order as `sum(A; dims = 2)` adds it.
BRM.@_brm_source function _hsgp_row_sum(A, b)
    s = zero(eltype(A))
    for j in 1:size(A, 2)
        s += A[b, j]
    end
    s
end

"""
    hsgp_grouped_sqrt_spd(lambda, sigma, rho) -> Vector

Coefficient weights of a grouped [`hsgp_basis`](@ref) (`by = g`): one
isotropic exponentiated-quadratic spectral weight per basis function and
group, group fastest (the grouped basis's column order). `sigma` and `rho`
are each one value per group (`length(levels(g))`) or one shared scalar.
"""
function hsgp_grouped_sqrt_spd(lambda::AbstractMatrix, sigma, rho)
    d = size(lambda, 2)
    scale = sigma .* sqrt.(rho .* _HSGP_SQRT2PI) .^ d
    E = exp.(-0.25 .* (rho .* rho) .* permutedims(vec(sum(lambda; dims = 2))))
    return vec(scale .* E)
end

"""
    hsgp_periodic_sqrt_spd(harmonics, sigma, rho) -> Vector

Coefficient weights of an [`hsgp_periodic_basis`](@ref): for harmonic `j`,
`sigma * sqrt(2 * exp(-a) * besseli(j, a))` with `a = 1 / rho^2`, evaluated
in log space through the exponentially scaled `besselix`, so it never
overflows. A high harmonic at a long length scale, where `besselix` underflows
to zero, keeps its tiny weight (0 only once that is below the smallest double)
and a finite derivative in `sigma` and `rho` (BRM's `_brm_log_besselix`).
"""
BRM.@_brm_source function hsgp_periodic_sqrt_spd(harmonics::AbstractVector, sigma::Number,
        rho::Number)
    a = 1.0 / (rho * rho)
    return sigma .* exp.(0.5 .* (0.6931471805599453 .+
        BRM._brm_log_besselix.(harmonics, a)))
end

BRM.@_brm_source function hsgp_periodic_sqrt_spd(harmonics::AbstractMatrix, sigma::Number, rho)
    r = _matern_rho(rho, size(harmonics, 2))
    return [sigma * exp(0.5 * _hsgp_periodic_log_weight(harmonics, r, m))
            for m in 1:size(harmonics, 1)]
end
# Row `m`'s log weight: harmonic `h` on axis `j` adds `log(besselix(h, 1 /
# rho_j^2))`, plus `log(2)` unless `h` is that axis's constant factor (0), from
# zero in axis order.
BRM.@_brm_source function _hsgp_periodic_log_weight(harmonics, r, m)
    s = zero(1.0 / one(eltype(r)))
    for j in 1:size(harmonics, 2)
        h = harmonics[m, j]
        s += BRM._brm_log_besselix(h, 1.0 / (r[j] * r[j])) +
            (h != 0 ? 0.6931471805599453 : 0.0)
    end
    s
end

"""
    hsgp_periodic_grouped_sqrt_spd(harmonics, sigma, rho)

Periodic spectral weights with one scale and isotropic length scale per
group (or shared scalars), flattened in group-fastest basis order.
"""
function hsgp_periodic_grouped_sqrt_spd(harmonics::AbstractVector, sigma, rho)
    a = 1.0 ./ (rho .* rho)
    return vec(sigma .* exp.(0.5 .* (0.6931471805599453 .+
        BRM._brm_log_besselix.(permutedims(harmonics), a))))
end
function hsgp_periodic_grouped_sqrt_spd(harmonics::AbstractMatrix, sigma, rho)
    a = reshape(1.0 ./ (_group_vector(rho) .* _group_vector(rho)), :, 1, 1)
    h = reshape(harmonics, 1, size(harmonics)...)
    logweights = BRM._brm_log_besselix.(h, a) .+ log(2.0) .* (h .!= 0)
    return vec(_group_vector(sigma) .* exp.(0.5 .* dropdims(sum(logweights; dims=3); dims=3)))
end
_group_vector(x::Number) = [x]
_group_vector(x::AbstractVector) = x

"""
    hsgp_rho_floors(lambda) -> Vector{Float64}

Per-axis validity floors of an [`hsgp_basis`](@ref) from its eigenvalues
`lambda` (`M × d`): the length scale below which axis `j`'s `K_j`-term
approximation degrades, `(4 L_j / pi) * sqrt(log(100) / (K_j^2 - 1))`
(`0.0` when `K_j == 1`). The isotropic floor is their `maximum`.
"""
function hsgp_rho_floors(lambda::AbstractMatrix)
    return map(axes(lambda, 2)) do j
        lo, hi = extrema(view(lambda, :, j))
        lo > 0 || throw(ArgumentError(
            "hsgp_rho_floors: eigenvalues must be positive"))
        _hsgp_axis_floor(round(Int, sqrt(hi / lo)), pi / (2 * sqrt(lo)))
    end
end

"""
    hsgp_periodic_rho_floor(harmonics) -> Float64

Validity floor of an [`hsgp_periodic_basis`](@ref): the length scale at
which the highest harmonic's spectral weight falls to 1/100 of the first's
(`0.0` for a single harmonic).
"""
hsgp_periodic_rho_floor(harmonics::AbstractVector) =
    _hsgp_periodic_rho_lower(maximum(harmonics))
hsgp_periodic_rho_floor(harmonics::AbstractMatrix) =
    maximum(_hsgp_periodic_rho_lower(maximum(col)) for col in eachcol(harmonics))

"""
    car_graph(area, from, to; nodes = nothing) -> NamedTuple

The adjacency graph of an areal (`car`) field, as BRM's `car(area; edges=(from, to),
nodes)` term prepares it, for the `rkppl_model(:car_icar)` and `rkppl_model(:car_bym2)`
bodies or explicit `ICAR` statements. `area` holds each row's area label, `from` and
`to` one neighbour pair per entry (each undirected pair once), in the same labels
(integer codes or strings); `nodes` optionally lists every area of the graph. The
graph's areas are `nodes`, or else every label of `area`, `from` and `to`, sorted.

Fields:

- `nodes`: the areas' labels, sorted; `n_nodes` their number.
- `area`: each row's position in `nodes`.
- `n_struct`: the number of areas with a neighbour (the ICAR field's length), numbered
  component by component, each connected component one contiguous segment.
- `node1`, `node2`: each edge's two areas, as positions in that field.
- `comp_start`, `comp_size`: each component's first position and size in the field;
  `n_comp` their number.
- `struct_pos`: each area's position in the field, `n_struct + 1` for an island (an
  area without neighbours), so `vcat(phi, 0.0)[struct_pos]` reads 0 there.
- `is_struct`: `1.0` for an area with neighbours, `0.0` for an island.
- `inv_scale`: `1 / s_c` for an area of component `c` (`0.0` for an island), where the
  BYM2 scaling factor `s_c` is the geometric mean of the diagonal of the generalized
  inverse of the component's ICAR precision (Riebler et al. 2016); `scaling` holds the
  `s_c`.
- `n_island`: the number of islands; `island_pos`: each area's position among the
  islands in sorted label order, `n_island + 1` for an area with neighbours, so
  `vcat(theta, 0.0)[island_pos]` gives each island its own `theta` and every other
  area 0, as the `rkppl_model(:car_icar_scaled)` body reads them.

Self-loops, repeated pairs, unequal edge vectors, mixed label kinds and a graph with
no edges are refused, as by the `car` term.
"""
function car_graph(area::AbstractVector, from::AbstractVector, to::AbstractVector;
        nodes = nothing)
    labels(raw, what) = BRM._brm_car_labels(raw, what)
    area_labels = labels(area, "area")
    graph = BRM._brm_car_graph(area_labels, labels(from, "edge"), labels(to, "edge"),
        nodes === nothing ? nothing : labels(nodes, "node"))
    graph.n_edges > 0 || error("BRM statistical preparation: `car_graph` needs at " *
        "least one edge")
    positions = Int[searchsortedfirst(graph.nodes, label) for label in area_labels]
    struct_pos = Int[iszero(k) ? graph.n_struct + 1 : k for k in graph.struct_idx]
    is_struct = Float64[iszero(k) ? 0.0 : 1.0 for k in graph.struct_idx]
    island_pos = Int[iszero(k) ? graph.n_island + 1 : k for k in graph.island_idx]
    return (; graph.nodes, graph.n_nodes, area = positions, graph.n_struct, graph.node1,
        graph.node2, graph.n_comp, graph.comp_start, graph.comp_size, struct_pos,
        is_struct, graph.inv_scale, graph.scaling, graph.n_island, island_pos)
end

include("statistical_gp.jl")

include("statistical_hsgp_basis.jl")
end # StatisticalPreparation

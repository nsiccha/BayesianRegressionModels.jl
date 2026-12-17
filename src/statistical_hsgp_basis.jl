# One-axis HSGP bases for large, evenly spaced axes: `hsgp_uniform_basis` and
# `hsgp_uniform_periodic_basis`, and the matrix type they return. With many
# evenly spaced points and modes it stores no entries: `PHI * b` is a uniform
# Fourier sum that FourierTools' chirp-z transform evaluates in
# O((n + M) log(n + M)). Otherwise it holds every entry. A small product costs
# less than the transform (`brm_hsgp_transform_pays`), and on uneven points
# computing the sines again in each product would cost far more than it.
#
# The fields are flat numbers and arrays, so that ReactiveKernels' C++ and JAX
# exports can pass the basis on as a record of its fields (RK 0.2.51). One
# struct holds both families and both representations: data may choose among
# them at run time, and the value keeps one concrete type.
import FourierTools
using FourierTools: plan_czt
const _HSGPCZTPlan = typeof(plan_czt(zeros(ComplexF64, 0), (1.0,), (1,), (0,);
    a=cis(0.0), w=cis(0.0), src_center=(1,), dst_center=(1,)))

struct _HSGPBasis <: AbstractMatrix{Float64}
    periodic::Bool                 # cosines then sines, else sines
    uniform::Bool                  # on a uniform grid, with the transform for the entries
    coordinates::Vector{Float64}   # with `uniform`: the points, copied
    center::Float64
    width::Float64
    frequencies::Vector{Float64}   # with `uniform`: one per mode or harmonic
    scale::Float64
    phase::Float64                 # the first mode's angle at the first point
    step::Float64                  # and its increment from point to point
    plan::_HSGPCZTPlan
    shift::Vector{ComplexF64}
    entries::Matrix{Float64}       # without `uniform`: the whole matrix
end

# `theta = omega * (x - center + width)` is the angle of the first mode, and
# `m * theta` that of mode `m`, so a row of the basis is the imaginary part (and
# for a periodic one the real part) of `sum(b[m] * cis(m * theta))`: a Fourier
# sum over the modes at evenly spaced angles.
BRM.@_brm_source function _hsgp_axis_transform(periodic, x, K, center, width, omega, scale, entries,
        uniform, first_point, spacing)
    n = uniform ? length(x) : 0
    m = uniform ? K : 0
    phase = uniform ? omega * (first_point - center + width) : 0.0
    step = uniform ? omega * spacing : 0.0
    plan = plan_czt(zeros(ComplexF64, m), (1.0,), (1,), (n,);
        a=cis(-phase), w=cis(step), src_center=(1,), dst_center=(1,))
    shift = uniform ? scale .* cis.(phase .+ step .* Float64.(0:(n - 1))) : zeros(ComplexF64, 0)
    coordinates = uniform ? Float64.(x) : zeros(0)
    frequencies = periodic ? [omega * j for j in 1:m] : [sqrt(_hsgp_lambda(j, width)) for j in 1:m]
    _HSGPBasis(periodic, uniform, coordinates, center, width, frequencies, scale, phase, step,
        plan, shift, entries)
end
BRM.@_brm_source function _hsgp_sine_axis(x, K, center, width)
    grid = BRM.brm_hsgp_uniform_grid(x)
    uniform = grid[1] && BRM.brm_hsgp_transform_pays(length(x) * K, length(x), K, 0)
    _hsgp_sine_axis_on(uniform, grid, x, K, center, width)
end
BRM.@_brm_source function _hsgp_periodic_axis(x, K, omega)
    grid = BRM.brm_hsgp_uniform_grid(x)
    uniform = grid[1] && BRM.brm_hsgp_transform_pays(2 * length(x) * K, length(x), K, 0)
    _hsgp_periodic_axis_on(uniform, grid, x, K, omega)
end
# The same bases with the representation given: `uniform` needs a uniform grid.
BRM.@_brm_source function _hsgp_sine_axis_on(uniform, grid, x, K, center, width)
    entries = uniform ? zeros(0, 0) : _hsgp_axis_sines(x, K, center, width)
    _hsgp_axis_transform(false, x, K, center, width, pi / (2.0 * width), 1.0 / sqrt(width),
        entries, uniform, grid[2], grid[3])
end
BRM.@_brm_source function _hsgp_periodic_axis_on(uniform, grid, x, K, omega)
    entries = uniform ? zeros(0, 0) : _hsgp_periodic_rows(x, K, omega)
    _hsgp_axis_transform(true, x, K, 0.0, 0.0, omega, 1.0, entries, uniform, grid[2], grid[3])
end

# What the exports read of the matrix: RK asks for the source of a struct's own
# `size`, `getindex` and `*` (`@_brm_translation`).
BRM.@_brm_source _hsgp_size(A) = A.uniform ?
    (length(A.coordinates), A.periodic ? 2 * length(A.frequencies) : length(A.frequencies)) :
    (size(A.entries, 1), size(A.entries, 2))
BRM.@_brm_source function _hsgp_transform_entry(A, i, b)
    K = length(A.frequencies)
    angle = A.frequencies[(b - 1) % K + 1] * (A.coordinates[i] - A.center + A.width)
    A.scale * (A.periodic && b <= K ? cos(angle) : sin(angle))
end
BRM.@_brm_source _hsgp_entry(A, i, b) =
    A.uniform ? _hsgp_transform_entry(A, i, b) : A.entries[i, b]
BRM.@_brm_source _hsgp_sine_sum(A, b) = imag.(A.shift .* (A.plan * complex.(b, 0.0)))
BRM.@_brm_source function _hsgp_periodic_sum(A, b)
    K = length(A.frequencies)
    real.(A.shift .* (A.plan * complex.(b[1:K], .-b[(K + 1):(2 * K)])))
end
BRM.@_brm_source _hsgp_product(A, b) = A.uniform ?
    (A.periodic ? _hsgp_periodic_sum(A, b) : _hsgp_sine_sum(A, b)) : A.entries * b

# The element types FFTW transforms in double precision. A product with any
# other type (a dual number, a `BigFloat`) reads the entries.
const _HSGPReal = Union{Base.IEEEFloat,Integer}

Base.size(A::_HSGPBasis) = _hsgp_size(A)
BRM.@_brm_translation size(A::_HSGPBasis) = _hsgp_size(A)
Base.@propagate_inbounds function Base.getindex(A::_HSGPBasis, i::Int, b::Int)
    @boundscheck checkbounds(A, i, b)
    _hsgp_entry(A, i, b)
end
BRM.@_brm_translation getindex(A::_HSGPBasis, i::Int, b::Int) = _hsgp_entry(A, i, b)

function _hsgp_check_product(A, b)
    Base.require_one_based_indexing(b)
    size(b, 1) == size(A, 2) || throw(DimensionMismatch(
        "an HSGP basis with $(size(A, 2)) columns times $(size(b, 1)) coefficients"))
end
function Base.:*(A::_HSGPBasis, b::AbstractVector{<:_HSGPReal})
    _hsgp_check_product(A, b)
    _hsgp_product(A, b)
end
BRM.@_brm_translation function *(A::_HSGPBasis, b::AbstractVector{<:_HSGPReal})
    _hsgp_product(A, b)
end

# `transpose(A) * v`, the same sum over the points.
function _hsgp_transposed_product(A::_HSGPBasis, v::AbstractVector{<:_HSGPReal})
    A.uniform || return transpose(A.entries) * v
    K = length(A.frequencies)
    plan = plan_czt(zeros(ComplexF64, length(v)), (1.0,), (1,), (K,);
        a=cis(-A.step), w=cis(A.step), src_center=(1,), dst_center=(1,))
    sums = A.scale .* cis.(A.phase .* Float64.(1:K)) .* (plan * complex.(v, 0.0))
    A.periodic ? vcat(real.(sums), imag.(sums)) : imag.(sums)
end

# The other products: a transposed basis, a matrix on the right, and `mul!`.
# Right-hand matrices are dense here. LinearAlgebra owns the products with its
# structured matrices (`PHI * Diagonal(w)`), which read the entries.
const _TransposedHSGPBasis = Union{Transpose{Float64,_HSGPBasis},Adjoint{Float64,_HSGPBasis}}
const _HSGPFactor = Union{_HSGPBasis,_TransposedHSGPBasis}

function Base.:*(At::_TransposedHSGPBasis, v::AbstractVector{<:_HSGPReal})
    _hsgp_check_product(At, v)
    _hsgp_transposed_product(parent(At), v)
end
# The entries, where they are stored, to multiply at once.
_hsgp_stored(A::_HSGPBasis) = !A.uniform
_hsgp_stored(At::_TransposedHSGPBasis) = _hsgp_stored(parent(At))
_hsgp_entries(A::_HSGPBasis) = A.entries
_hsgp_entries(At::_TransposedHSGPBasis) = transpose(_hsgp_entries(parent(At)))
function Base.:*(A::_HSGPFactor, B::StridedMatrix{<:_HSGPReal})
    _hsgp_check_product(A, B)
    _hsgp_stored(A) && return _hsgp_entries(A) * B
    out = Matrix{Float64}(undef, size(A, 1), size(B, 2))
    for j in axes(B, 2)
        out[:, j] = A * B[:, j]
    end
    out
end
# `PHI' * PHI`: the right factor's entries, then one product per column.
Base.:*(At::_TransposedHSGPBasis, B::_HSGPBasis) = At * Matrix(B)
for (output, array) in ((:AbstractVector, :(AbstractVector{<:_HSGPReal})),
        (:StridedMatrix, :(StridedMatrix{<:_HSGPReal})))
    @eval function LinearAlgebra.mul!(out::$output, A::_HSGPFactor, b::$array,
            alpha::Number, beta::Number)
        size(out, 1) == size(A, 1) && size(out, 2) == size(b, 2) || throw(DimensionMismatch(
            "the output of an HSGP basis product has the wrong size"))
        product = A * b
        iszero(beta) ? (out .= alpha .* product) : (out .= alpha .* product .+ beta .* out)
    end
end
# A complex right-hand side, one real product per part.
Base.:*(A::_HSGPFactor, b::AbstractVector{<:Complex{<:_HSGPReal}}) =
    complex.(A * real.(b), A * imag.(b))

"""
    hsgp_uniform_basis(x; k = 20, c = 1.5, domain = nothing) -> (PHI, lambda)

[`hsgp_basis`](@ref) of one axis, for large, evenly spaced `x`. `PHI` has the
same entries and columns and `lambda` the same values, so the weights of
[`hsgp_sqrt_spd`](@ref) and [`hsgp_matern_sqrt_spd`](@ref) apply unchanged:

```julia
PHI, lambda = hsgp_uniform_basis(x; k = length(x), domain = (-1.5, 1.5))
f = PHI * (hsgp_sqrt_spd(lambda, sigma, rho) .* z)
```

`PHI` is a read-only matrix that chooses how to multiply. Where `x` is evenly
spaced, forwards or backwards, and the matrix would be large (from about 1400
points with as many basis functions, or about 950 for a periodic basis with as
many harmonics), it stores no entries: `PHI * b`,
`transpose(PHI) * v` and `mul!` take `O((n + M) log(n + M))` time and `O(n + M)`
memory, through `FourierTools.plan_czt`. Otherwise it holds its entries and
multiplies as a `Matrix` does, which costs less at smaller sizes. No point is
moved onto a grid. Both cases have one type. `Matrix(PHI)` gives an ordinary
matrix. The transform's products agree with the matrix's to about `1e-10`,
relative to their norm, at a few thousand points.

Use [`hsgp_basis`](@ref) below those sizes. In a linear model with a normal
response ReactiveKernels evaluates its `Matrix` from a small factor, however
many rows there are, which it does not do for this type: a gradient at 800
points with `k = 50` took 3 µs with `hsgp_basis` and 22 µs with this function.

Under Enzyme's reverse mode the coefficients, the `domain`, the endpoints of a
`range` and irregular points carry derivatives. The transform needs Enzyme's
`dogfood` repairs `:fftw_complex_transforms` and `:complex_power_derivatives`,
and has no derivative for one point of the axis by itself.

A kernel that calls it translates through `ReactiveKernels.cpp_source` and
`jax_source`, where a `PHI` that enters or leaves an exported function is the
record of its fields. `jax_source` needs `x`, `k` and the `domain` to be data.
C++ gives a local one type, so choose between bases in one expression
(`PHI = periodic ? a : b`) rather than by assigning over a `zeros(0, 0)`.
FFTW's planner is not type stable, so preparing a kernel that calls it warns
once, and is refused with `type_stability = :error`. Use [`hsgp_basis`](@ref)
for a parameter-dependent basis or a strictly checked kernel.
"""
function hsgp_uniform_basis(x::AbstractVector{<:Real}; k = 20, c = 1.5, domain = nothing)
    K, mu, L = _hsgp_axis_interval(x, k, c, domain === nothing ? false : domain)
    (_hsgp_sine_axis(x, K, mu, L), _hsgp_axis_lambda(K, L))
end
BRM.@_brm_translation function hsgp_uniform_basis(x::AbstractVector{<:Real}; k = 20, c = 1.5,
        domain = false)
    K, mu, L = _hsgp_axis_interval(x, k, c, domain)
    (_hsgp_sine_axis(x, K, mu, L), _hsgp_axis_lambda(K, L))
end

"""
    hsgp_uniform_periodic_basis(x; k = 20, period) -> (PHI, harmonics)

[`hsgp_periodic_basis`](@ref) of one axis, for large, evenly spaced `x`: `PHI` is
the matrix [`hsgp_uniform_basis`](@ref) describes, with the same type, so data
can choose between the two.
"""
BRM.@_brm_source function hsgp_uniform_periodic_basis(x::AbstractVector{<:Real};
        k::Integer = 20, period::Real)
    k > 0 || throw(ArgumentError("hsgp_uniform_periodic_basis: `k` must be positive"))
    isfinite(period) && period > 0 || throw(ArgumentError(
        "hsgp_uniform_periodic_basis: `period` must be finite and positive"))
    all(isfinite.(x)) || throw(ArgumentError(
        "hsgp_uniform_periodic_basis: x must be finite"))
    K = Int(k)
    harmonics = [(j - 1) % K + 1 for j in 1:(2 * K)]
    (_hsgp_periodic_axis(Float64.(x), K, 6.283185307179586 / Float64(period)), harmonics)
end

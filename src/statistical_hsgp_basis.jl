# Matrix interfaces for HSGP bases. The coordinates and per-axis parameters
# belong to the basis; none of the operations below mutates them. In particular,
# constructing a basis snapshots its caller's coordinates, as a dense basis did.
abstract type _AbstractHSGPBasis <: AbstractMatrix{Float64} end

# Keep one concrete representation when data chooses the basis family at run
# time. A union of family-specific matrices would make that graph value abstract.
struct _HSGPBasis <: _AbstractHSGPBasis
    periodic::Bool
    coordinates::Vector{Vector{Float64}}
    modes::Vector{Int}
    centers::Vector{Float64}
    widths::Vector{Float64}
    frequencies::Vector{Vector{Float64}}
    normalization::Vector{Float64}
    nrows::Int
    ncols::Int
end

function _hsgp_sine_basis(coordinates, modes, centers, widths)
    points = Vector{Vector{Float64}}(undef, length(coordinates))
    frequencies = Vector{Vector{Float64}}(undef, length(coordinates))
    for j in eachindex(points)
        points[j] = Vector{Float64}(coordinates[j])
        frequencies[j] = [sqrt(_hsgp_lambda(m, widths[j])) for m in 1:modes[j]]
    end
    _HSGPBasis(false, points, copy(modes), copy(centers), copy(widths),
        frequencies, 1.0 ./ sqrt.(widths), length(first(points)), prod(modes))
end

Base.size(A::_HSGPBasis) = (A.nrows, A.ncols)

@inline function Base.getindex(A::_HSGPBasis, i::Int, b::Int)
    @boundscheck checkbounds(A, i, b)
    A.periodic ? _hsgp_fourier_entry(A, i, b) : _hsgp_sine_entry(A, i, b)
end

@inline function _hsgp_sine_entry(A::_HSGPBasis, i::Int, b::Int)
    r = b - 1
    m = r % A.modes[1] + 1
    value = A.normalization[1] * sin(A.frequencies[1][m] *
        (A.coordinates[1][i] - A.centers[1] + A.widths[1]))
    for j in 2:length(A.modes)
        r = r ÷ A.modes[j - 1]
        m = r % A.modes[j] + 1
        value *= A.normalization[j] * sin(A.frequencies[j][m] *
            (A.coordinates[j][i] - A.centers[j] + A.widths[j]))
    end
    value
end

function _hsgp_fourier_basis(coordinates, modes, periods)
    d = length(coordinates)
    points = Vector{Vector{Float64}}(undef, d)
    frequencies = Vector{Vector{Float64}}(undef, d)
    for j in eachindex(points)
        points[j] = Vector{Float64}(coordinates[j])
        w0 = 6.283185307179586 / periods[j]
        frequencies[j] = [w0 * m for m in 1:modes[j]]
    end
    columns = length(modes) == 1 ? 2 * modes[1] : prod(2 .* modes .+ 1) - 1
    _HSGPBasis(true, points, copy(modes), zeros(d), zeros(d),
        frequencies, ones(d), length(first(points)), columns)
end

@inline function _hsgp_fourier_entry(x, k, frequencies, f)
    f == 0 && return 1.0
    harmonic = (f - 1) % k + 1
    angle = frequencies[harmonic] * x
    f <= k ? cos(angle) : sin(angle)
end

@inline function _hsgp_fourier_entry(A::_HSGPBasis, i::Int, b::Int)
    # One axis excludes its constant and orders all cosines before all sines.
    # A tensor basis includes per-axis constants, omitting only the product
    # of constants, and keeps the first axis varying fastest.
    length(A.modes) == 1 && return _hsgp_fourier_entry(
        A.coordinates[1][i], A.modes[1], A.frequencies[1], b)
    r = b
    f = r % (2 * A.modes[1] + 1)
    value = _hsgp_fourier_entry(A.coordinates[1][i], A.modes[1], A.frequencies[1], f)
    for j in 2:length(A.modes)
        r = r ÷ (2 * A.modes[j - 1] + 1)
        f = r % (2 * A.modes[j] + 1)
        value *= _hsgp_fourier_entry(A.coordinates[j][i], A.modes[j], A.frequencies[j], f)
    end
    value
end

struct _HSGPGroupedBasis{B<:_AbstractHSGPBasis} <: _AbstractHSGPBasis
    basis::B
    codes::Vector{Int}
    groups::Int
end

Base.size(A::_HSGPGroupedBasis) = (size(A.basis, 1), A.groups * size(A.basis, 2))

@inline function Base.getindex(A::_HSGPGroupedBasis, i::Int, b::Int)
    @boundscheck checkbounds(A, i, b)
    g = (b - 1) % A.groups + 1
    g == A.codes[i] ? A.basis[i, (b - 1) ÷ A.groups + 1] : 0.0
end

function _grouped_basis(PHI::_AbstractHSGPBasis, by::AbstractVector)
    size(PHI, 1) == length(by) || throw(ArgumentError(
        "hsgp_basis: `by` has $(length(by)) values for $(size(PHI, 1)) rows"))
    levels = _grouping_levels(by)
    _HSGPGroupedBasis(PHI, _declared_codes(by, levels), length(levels))
end

# The general action also serves irregular and tensor designs. It needs no
# dense intermediate, and preserves ordinary matrix multiplication's shape
# checks and promoted coefficient type.
function Base.:*(A::_AbstractHSGPBasis, coefficients::AbstractVector)
    result = Vector{promote_type(Float64, eltype(coefficients))}(undef, size(A, 1))
    mul!(result, A, coefficients)
end

function LinearAlgebra.mul!(result::AbstractVector, A::_AbstractHSGPBasis,
        coefficients::AbstractVector, alpha::Number, beta::Number)
    Base.require_one_based_indexing(result, coefficients)
    length(coefficients) == size(A, 2) || throw(DimensionMismatch(
        "HSGP basis and coefficient dimensions must agree"))
    length(result) == size(A, 1) || throw(DimensionMismatch(
        "HSGP basis and output dimensions must agree"))
    for i in axes(A, 1)
        value = zero(promote_type(Float64, eltype(coefficients)))
        for b in axes(A, 2)
            value += A[i, b] * coefficients[b]
        end
        result[i] = iszero(beta) ? alpha * value : alpha * value + beta * result[i]
    end
    result
end

LinearAlgebra.mul!(result::AbstractVector, A::_AbstractHSGPBasis,
    coefficients::AbstractVector) = mul!(result, A, coefficients, true, false)

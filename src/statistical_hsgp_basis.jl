# Matrix interfaces for HSGP bases. The coordinates and per-axis parameters
# belong to the basis; none of the operations below mutates them. In particular,
# constructing a basis snapshots its caller's coordinates, as a dense basis did.
# One-axis evenly spaced finite grids (n >= 2, checked strictly without snapping)
# retain a read-only, thread-safe `FourierTools.plan_czt` plan so `PHI * c` and
# `transpose(PHI) * v` run in O((n + M) log(n + M)) time and O(n + M) storage.
abstract type _AbstractHSGPBasis <: AbstractMatrix{Float64} end

const _HSGPCZTPlan = typeof(BRM.FourierTools.plan_czt(zeros(ComplexF64, 0), (1.0,), (1,), (0,);
    a=cis(0.0), w=cis(0.0), src_center=(1,), dst_center=(1,)))

@inline _hsgp_empty_czt_plan() =
    BRM.FourierTools.plan_czt(zeros(ComplexF64, 0), (1.0,), (1,), (0,);
        a=cis(0.0), w=cis(0.0), src_center=(1,), dst_center=(1,))

const _HSGPFastReal = Union{Base.IEEEFloat,Integer}
const _HSGPFastComplex = Complex{<:_HSGPFastReal}

# Keep one concrete representation when data chooses the basis family at run
# time. A union of family-specific matrices would make that graph value abstract.
struct _HSGPBasis <: _AbstractHSGPBasis
    periodic::Bool
    uniform::Bool
    coordinates::Vector{Vector{Float64}}
    modes::Vector{Int}
    centers::Vector{Float64}
    widths::Vector{Float64}
    frequencies::Vector{Vector{Float64}}
    normalization::Vector{Float64}
    nrows::Int
    ncols::Int
    grid_phase::Float64
    grid_step::Float64
    plan::_HSGPCZTPlan
    shift::Vector{ComplexF64}
end

function _hsgp_build_uniform_plan(x::Vector{Float64}, M::Int, w0::Float64,
        phase0::Float64, scale::Float64)
    n = length(x)
    grid = M >= 1 ? BRM.brm_hsgp_uniform_grid(x) : (false, 0.0, 0.0)
    is_uni = grid[1]
    if is_uni
        step = w0 * grid[3]
        plan = BRM.FourierTools.plan_czt(zeros(ComplexF64, M), (1.0,), (1,), (n,);
            a=cis(-phase0), w=cis(step), src_center=(1,), dst_center=(1,))
        shift = Vector{ComplexF64}(undef, n)
        @inbounds for j in 1:n
            shift[j] = scale * cis(phase0 + (j - 1) * step)
        end
        return (true, phase0, step, plan, shift)
    end
    return (false, 0.0, 0.0, _hsgp_empty_czt_plan(), ComplexF64[])
end

function _hsgp_sine_basis(coordinates, modes, centers, widths)
    d = length(coordinates)
    points = Vector{Vector{Float64}}(undef, d)
    frequencies = Vector{Vector{Float64}}(undef, d)
    for j in eachindex(points)
        points[j] = Vector{Float64}(coordinates[j])
        frequencies[j] = [sqrt(_hsgp_lambda(m, widths[j])) for m in 1:modes[j]]
    end
    nrows = length(first(points))
    ncols = prod(modes)
    norm = 1.0 ./ sqrt.(widths)
    if d == 1 && modes[1] >= 1 && nrows >= 2
        w0 = pi / (2.0 * widths[1])
        phase0 = w0 * (points[1][1] - centers[1] + widths[1])
        is_uni, phase, step, plan, shift =
            _hsgp_build_uniform_plan(points[1], modes[1], w0, phase0, norm[1])
    else
        is_uni, phase, step, plan, shift = (false, 0.0, 0.0, _hsgp_empty_czt_plan(), ComplexF64[])
    end
    _HSGPBasis(false, is_uni, points, copy(modes), copy(centers), copy(widths),
        frequencies, norm, nrows, ncols, phase, step, plan, shift)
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
    nrows = length(first(points))
    columns = d == 1 ? 2 * modes[1] : prod(2 .* modes .+ 1) - 1
    if d == 1 && modes[1] >= 1 && nrows >= 2
        w0 = 6.283185307179586 / periods[1]
        phase0 = w0 * points[1][1]
        is_uni, phase, step, plan, shift =
            _hsgp_build_uniform_plan(points[1], modes[1], w0, phase0, 1.0)
    else
        is_uni, phase, step, plan, shift = (false, 0.0, 0.0, _hsgp_empty_czt_plan(), ComplexF64[])
    end
    _HSGPBasis(true, is_uni, points, copy(modes), zeros(d), zeros(d),
        frequencies, ones(d), nrows, columns, phase, step, plan, shift)
end

function _hsgp_sub_basis(A::_HSGPBasis, rows::Vector{Int})
    d = length(A.coordinates)
    points = Vector{Vector{Float64}}(undef, d)
    for j in 1:d
        points[j] = A.coordinates[j][rows]
    end
    nrows = length(rows)
    if d == 1 && A.modes[1] >= 1 && nrows >= 2
        if A.periodic
            w0 = A.frequencies[1][1]
            phase0 = w0 * points[1][1]
            is_uni, phase, step, plan, shift =
                _hsgp_build_uniform_plan(points[1], A.modes[1], w0, phase0, 1.0)
        else
            w0 = pi / (2.0 * A.widths[1])
            phase0 = w0 * (points[1][1] - A.centers[1] + A.widths[1])
            is_uni, phase, step, plan, shift =
                _hsgp_build_uniform_plan(points[1], A.modes[1], w0, phase0, A.normalization[1])
        end
    else
        is_uni, phase, step, plan, shift = (false, 0.0, 0.0, _hsgp_empty_czt_plan(), ComplexF64[])
    end
    _HSGPBasis(A.periodic, is_uni, points, copy(A.modes), copy(A.centers), copy(A.widths),
        [copy(f) for f in A.frequencies], copy(A.normalization), nrows, A.ncols,
        phase, step, plan, shift)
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

function _hsgp_czt_real_action(A::_HSGPBasis, coefficients::AbstractVector{<:Real})
    if A.periodic
        K = A.modes[1]
        c = Vector{ComplexF64}(undef, K)
        @inbounds for k in 1:K
            c[k] = ComplexF64(Float64(coefficients[k]), -Float64(coefficients[K + k]))
        end
        y = A.plan * c
        out = Vector{Float64}(undef, A.nrows)
        @inbounds for i in 1:A.nrows
            out[i] = real(A.shift[i] * y[i])
        end
        return out
    else
        M = A.modes[1]
        c = Vector{ComplexF64}(undef, M)
        @inbounds for m in 1:M
            c[m] = ComplexF64(Float64(coefficients[m]), 0.0)
        end
        y = A.plan * c
        out = Vector{Float64}(undef, A.nrows)
        @inbounds for i in 1:A.nrows
            out[i] = imag(A.shift[i] * y[i])
        end
        return out
    end
end

function _hsgp_czt_transpose_real_action(A::_HSGPBasis, v::AbstractVector{<:Real})
    n = A.nrows
    M = A.modes[1]
    p_adj = BRM.FourierTools.plan_czt(zeros(ComplexF64, n), (1.0,), (1,), (M,);
        a=cis(0.0), w=cis(A.grid_step), src_center=(1,), dst_center=(1,))
    c = Vector{ComplexF64}(undef, n)
    @inbounds for j in 1:n
        c[j] = Float64(v[j]) * cis((j - 1) * A.grid_step)
    end
    y = p_adj * c
    if A.periodic
        out = Vector{Float64}(undef, 2 * M)
        @inbounds for m in 1:M
            z = cis(m * A.grid_phase) * y[m]
            out[m] = real(z)
            out[M + m] = imag(z)
        end
        return out
    else
        scale = A.normalization[1]
        out = Vector{Float64}(undef, M)
        @inbounds for m in 1:M
            out[m] = scale * imag(cis(m * A.grid_phase) * y[m])
        end
        return out
    end
end

struct _HSGPGroupedBasis{B<:_AbstractHSGPBasis} <: _AbstractHSGPBasis
    basis::B
    codes::Vector{Int}
    groups::Int
    group_rows::Vector{Vector{Int}}
    group_bases::Vector{B}
end

Base.size(A::_HSGPGroupedBasis) = (size(A.basis, 1), A.groups * size(A.basis, 2))

@inline function Base.getindex(A::_HSGPGroupedBasis, i::Int, b::Int)
    @boundscheck checkbounds(A, i, b)
    g = (b - 1) % A.groups + 1
    g == A.codes[i] ? A.basis[i, (b - 1) ÷ A.groups + 1] : 0.0
end

function _grouped_basis(PHI::_HSGPBasis, by::AbstractVector)
    size(PHI, 1) == length(by) || throw(ArgumentError(
        "hsgp_basis: `by` has $(length(by)) values for $(size(PHI, 1)) rows"))
    levels = _grouping_levels(by)
    codes = _declared_codes(by, levels)
    G = length(levels)
    group_rows = [Int[] for _ in 1:G]
    for i in eachindex(codes)
        push!(group_rows[codes[i]], i)
    end
    group_bases = Vector{_HSGPBasis}(undef, G)
    for g in 1:G
        group_bases[g] = _hsgp_sub_basis(PHI, group_rows[g])
    end
    _HSGPGroupedBasis(PHI, codes, G, group_rows, group_bases)
end

# Matrix-vector and matrix-matrix actions preserve ordinary matrix shape checks
# and promoted element types while avoiding dense n × M materialization.
function Base.:*(A::_AbstractHSGPBasis, coefficients::AbstractVector)
    result = Vector{promote_type(Float64, eltype(coefficients))}(undef, size(A, 1))
    mul!(result, A, coefficients)
end

function Base.:*(A::_HSGPBasis, coefficients::AbstractVector{<:_HSGPFastReal})
    Base.require_one_based_indexing(coefficients)
    length(coefficients) == size(A, 2) || throw(DimensionMismatch(
        "HSGP basis and coefficient dimensions must agree"))
    if A.uniform && A.nrows > 0 && A.ncols > 0
        return _hsgp_czt_real_action(A, coefficients)
    end
    result = Vector{Float64}(undef, A.nrows)
    mul!(result, A, coefficients, true, false)
end

function LinearAlgebra.mul!(C::AbstractMatrix, A::_AbstractHSGPBasis,
        B::AbstractMatrix, alpha::Number, beta::Number)
    Base.require_one_based_indexing(C, B)
    size(B, 1) == size(A, 2) || throw(DimensionMismatch(
        "HSGP basis and matrix dimensions must agree"))
    size(C, 1) == size(A, 1) && size(C, 2) == size(B, 2) || throw(DimensionMismatch(
        "HSGP basis and output matrix dimensions must agree"))
    for j in axes(B, 2)
        mul!(view(C, :, j), A, view(B, :, j), alpha, beta)
    end
    C
end

LinearAlgebra.mul!(C::AbstractMatrix, A::_AbstractHSGPBasis, B::AbstractMatrix) =
    mul!(C, A, B, true, false)

function Base.:*(A::_AbstractHSGPBasis, B::AbstractMatrix)
    Base.require_one_based_indexing(B)
    size(B, 1) == size(A, 2) || throw(DimensionMismatch(
        "HSGP basis and matrix dimensions must agree"))
    T = promote_type(Float64, eltype(B))
    out = Matrix{T}(undef, size(A, 1), size(B, 2))
    mul!(out, A, B, true, false)
end

function LinearAlgebra.mul!(result::AbstractVector, A::_HSGPBasis,
        coefficients::AbstractVector, alpha::Number, beta::Number)
    Base.require_one_based_indexing(result, coefficients)
    length(coefficients) == size(A, 2) || throw(DimensionMismatch(
        "HSGP basis and coefficient dimensions must agree"))
    length(result) == size(A, 1) || throw(DimensionMismatch(
        "HSGP basis and output dimensions must agree"))
    if A.uniform && A.nrows > 0 && A.ncols > 0
        T = eltype(coefficients)
        if T <: _HSGPFastReal
            raw = _hsgp_czt_real_action(A, coefficients)
            @inbounds for i in 1:A.nrows
                result[i] = iszero(beta) ? alpha * raw[i] : alpha * raw[i] + beta * result[i]
            end
            return result
        elseif T <: _HSGPFastComplex
            re_raw = _hsgp_czt_real_action(A, real.(coefficients))
            im_raw = _hsgp_czt_real_action(A, imag.(coefficients))
            @inbounds for i in 1:A.nrows
                val = complex(re_raw[i], im_raw[i])
                result[i] = iszero(beta) ? alpha * val : alpha * val + beta * result[i]
            end
            return result
        end
    end
    for i in axes(A, 1)
        value = zero(promote_type(Float64, eltype(coefficients)))
        for b in axes(A, 2)
            value += A[i, b] * coefficients[b]
        end
        result[i] = iszero(beta) ? alpha * value : alpha * value + beta * result[i]
    end
    result
end

function LinearAlgebra.mul!(result::AbstractVector, A::_HSGPGroupedBasis,
        coefficients::AbstractVector, alpha::Number, beta::Number)
    Base.require_one_based_indexing(result, coefficients)
    length(coefficients) == size(A, 2) || throw(DimensionMismatch(
        "HSGP basis and coefficient dimensions must agree"))
    length(result) == size(A, 1) || throw(DimensionMismatch(
        "HSGP basis and output dimensions must agree"))
    G = A.groups
    M = size(A.basis, 2)
    T = promote_type(Float64, eltype(coefficients))
    if iszero(beta)
        fill!(result, zero(eltype(result)))
    end
    c_g = Vector{eltype(coefficients)}(undef, M)
    for g in 1:G
        rows_g = A.group_rows[g]
        isempty(rows_g) && continue
        @inbounds for m in 1:M
            c_g[m] = coefficients[(m - 1) * G + g]
        end
        y_g = A.group_bases[g] * c_g
        @inbounds for (k, i) in enumerate(rows_g)
            val = T(y_g[k])
            result[i] = iszero(beta) ? alpha * val : alpha * val + beta * result[i]
        end
    end
    result
end

LinearAlgebra.mul!(result::AbstractVector, A::_AbstractHSGPBasis,
    coefficients::AbstractVector) = mul!(result, A, coefficients, true, false)

function LinearAlgebra.mul!(result::AbstractVector, At::Transpose{Float64,_HSGPBasis},
        v::AbstractVector, alpha::Number, beta::Number)
    A = parent(At)
    Base.require_one_based_indexing(result, v)
    length(v) == size(A, 1) || throw(DimensionMismatch(
        "transposed HSGP basis and vector dimensions must agree"))
    length(result) == size(A, 2) || throw(DimensionMismatch(
        "transposed HSGP basis and output dimensions must agree"))
    if A.uniform && A.nrows > 0 && A.ncols > 0
        T = eltype(v)
        if T <: _HSGPFastReal
            raw = _hsgp_czt_transpose_real_action(A, v)
            @inbounds for b in 1:A.ncols
                result[b] = iszero(beta) ? alpha * raw[b] : alpha * raw[b] + beta * result[b]
            end
            return result
        elseif T <: _HSGPFastComplex
            re_raw = _hsgp_czt_transpose_real_action(A, real.(v))
            im_raw = _hsgp_czt_transpose_real_action(A, imag.(v))
            @inbounds for b in 1:A.ncols
                val = complex(re_raw[b], im_raw[b])
                result[b] = iszero(beta) ? alpha * val : alpha * val + beta * result[b]
            end
            return result
        end
    end
    for b in axes(A, 2)
        value = zero(promote_type(Float64, eltype(v)))
        for i in axes(A, 1)
            value += A[i, b] * v[i]
        end
        result[b] = iszero(beta) ? alpha * value : alpha * value + beta * result[b]
    end
    result
end

LinearAlgebra.mul!(result::AbstractVector, At::Transpose{Float64,_HSGPBasis},
        v::AbstractVector) =
    mul!(result, At, v, true, false)

LinearAlgebra.mul!(result::AbstractVector, At::Adjoint{Float64,_HSGPBasis},
        v::AbstractVector, alpha::Number, beta::Number) =
    mul!(result, transpose(parent(At)), v, alpha, beta)

LinearAlgebra.mul!(result::AbstractVector, At::Adjoint{Float64,_HSGPBasis},
        v::AbstractVector) =
    mul!(result, transpose(parent(At)), v, true, false)

function LinearAlgebra.mul!(result::AbstractVector, At::Transpose{Float64,_HSGPGroupedBasis{B}},
        v::AbstractVector, alpha::Number, beta::Number) where {B<:_AbstractHSGPBasis}
    A = parent(At)
    Base.require_one_based_indexing(result, v)
    length(v) == size(A, 1) || throw(DimensionMismatch(
        "transposed HSGP basis and vector dimensions must agree"))
    length(result) == size(A, 2) || throw(DimensionMismatch(
        "transposed HSGP basis and output dimensions must agree"))
    G = A.groups
    M = size(A.basis, 2)
    T = promote_type(Float64, eltype(v))
    if iszero(beta)
        fill!(result, zero(eltype(result)))
    elseif !isone(beta)
        result .*= beta
    end
    for g in 1:G
        rows_g = A.group_rows[g]
        isempty(rows_g) && continue
        v_g = Vector{eltype(v)}(undef, length(rows_g))
        @inbounds for (k, i) in enumerate(rows_g)
            v_g[k] = v[i]
        end
        u_g = transpose(A.group_bases[g]) * v_g
        @inbounds for m in 1:M
            idx = (m - 1) * G + g
            val = T(u_g[m])
            result[idx] = iszero(beta) ? alpha * val : alpha * val + result[idx]
        end
    end
    result
end

LinearAlgebra.mul!(result::AbstractVector, At::Transpose{Float64,_HSGPGroupedBasis{B}},
        v::AbstractVector) where {B<:_AbstractHSGPBasis} =
    mul!(result, At, v, true, false)

LinearAlgebra.mul!(result::AbstractVector, At::Adjoint{Float64,_HSGPGroupedBasis{B}},
        v::AbstractVector, alpha::Number, beta::Number) where {B<:_AbstractHSGPBasis} =
    mul!(result, transpose(parent(At)), v, alpha, beta)

LinearAlgebra.mul!(result::AbstractVector, At::Adjoint{Float64,_HSGPGroupedBasis{B}},
        v::AbstractVector) where {B<:_AbstractHSGPBasis} =
    mul!(result, transpose(parent(At)), v, true, false)

function Base.:*(At::Union{Transpose{Float64,<:_AbstractHSGPBasis},Adjoint{Float64,<:_AbstractHSGPBasis}},
        v::AbstractVector)
    result = Vector{promote_type(Float64, eltype(v))}(undef, size(At, 1))
    mul!(result, At, v, true, false)
end

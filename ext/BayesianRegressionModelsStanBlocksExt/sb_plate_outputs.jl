# Moved from src/sb_plate_outputs.jl: the definitions that use StanBlocks.

# Julia counts the entries of a matrix `B[i]` by column, and Stan gives a plate its rows.
StanBlocks.expand_inline_or_trace(x::StanBlocks.CanonicalExpr{typeof(brm_plate_entries),
        <:Tuple{<:StanBlocks.StanExpr2{<:StanBlocks.types.matrix}}}; info) = throw(ArgumentError(
    "SBBRMI: a `@plate for i in …` reads a matrix with only its index, `B[i]`. That is one number " *
    "of the matrix, which Julia counts by column, and BRM does not read a cell's input that way. " *
    "Name the axis: `B[i, 1]` for a number or `B[i, :]` for a row"))

# A plate output read at model scope, as the Julia loop leaves it: after
# `@plate for s in … ; cnt[s] = v; end`, `cnt` holds one value per cell, so
# `cnt[g]` is cell `g`'s value, `cnt[idx]` the cells `idx`, and `sum(cnt)` /
# `sum(cnt[idx])` add the cells' values (elementwise for vector cells).
#
# StanBlocks stores the plate's cells in one of three shapes: a scalar per cell
# as `vector[N]`, a vector of a fixed width as `matrix[K, N]` (one column per
# cell), any other vector as a ragged value. Stan's `M[g]` of the matrix is a
# row and its `sum` of a matrix is the total of every entry, so a model-scope
# read of a plate output goes through these helpers, one method per stored
# shape; a ragged value already reads by group in StanBlocks. The scalar
# methods are inlined, so a scalar output keeps its Stan source (snag
# `sum-a-vector-pla-812e04d2`, decision `09e0gc5`).
StanBlocks.@deffun begin
    # A keyed member may return one scalar for every subject or a vector with
    # one value per subject. Give both shapes the same parent-cell read.
    @inline brm_subject_value(x::real, i::int)::real = x
    @inline brm_subject_value(x::vector[n], i::int)::real = x[n == 1 ? 1 : i]

    # A downstream plate iterates producer cells, not the storage's first
    # dimension. Fixed-width vector cells occupy matrix columns; all other
    # carriers already iterate one value per cell. EachCol is a compiler view.
    @inline brm_plate_cells(x) = x
    @inline brm_plate_cells(x::matrix[k, n]) = EachCol(x)
    # `x[i]` of an array that is no output of a plate.
    @inline brm_plate_entries(x) = x
    # axes(x, 1) iterates the actual first axis of a model or data array.
    @inline brm_plate_axis(x) = x
    @inline brm_plate_axis(x::matrix[k, n]) = EachRow(x)
    @inline brm_plate_axis_entry(x) = x
    @inline brm_plate_axis_entry(x::row_vector[n]) = x[1]
    # The cells that an index selects. A true/false vector selects its true
    # positions and has one entry per cell. StanBlocks reads it so as the only index
    # (0.2.168), and as positions 0 and 1 next to another one.
    @inline brm_cell_positions(x, idx) = idx
    @inline brm_cell_positions(x, idx::bool[m]) = findall(idx, brm_plate_count(x))
    @inline brm_plate_sum(x::vector[n]) = sum(x)
    @inline brm_plate_sum(x::int[n]) = sum(x)
    @inline brm_plate_sum(x::matrix[k, n]) = x * rep_vector(1.0, cols(x))
    # StanBlocks sums a ragged value's groups elementwise and selects several
    # groups with an index array (StanBlocks 0.2.2, snag selecting-severa-027a8191).
    @inline brm_plate_sum(x::RaggedVector) = sum(x)
    @inline brm_plate_sum(x::vector[n], idx::int[m]) = sum(x[idx])
    @inline brm_plate_sum(x::int[n], idx::int[m]) = sum(x[idx])
    @inline brm_plate_sum(x::matrix[k, n], idx::int[m]) =
        x[:, brm_cell_positions(x, idx)] * rep_vector(1.0, brm_plate_count(x, idx))
    @inline brm_plate_sum(x::RaggedVector, idx::int[m]) = sum(x[idx])
    # `sum(out[g])` adds the entries of one cell.
    @inline brm_plate_sum(x::vector[n], i::int) = x[i]
    @inline brm_plate_sum(x::int[n], i::int) = x[i]
    @inline brm_plate_sum(x::matrix[k, n], i::int) = sum(col(x, i))
    @inline brm_plate_sum(x::RaggedVector, i::int) = sum(x[i])
    # `length(out)` counts the cells, and `mean(out)` is their sum over that count.
    # `out[i]` is one cell, whose entries both take.
    @inline brm_plate_count(x) = length(x)
    @inline brm_plate_count(x::matrix[k, n]) = cols(x)
    # Cells of one size that hold matrices or integers are a Stan array of cells.
    @inline brm_plate_count(x::matrix[n, r, c]) = dims(x)[1]
    @inline brm_plate_count(x::int[n, k]) = dims(x)[1]
    @inline brm_plate_count(x, idx::int[m]) = size(idx)
    @inline brm_plate_count(x, idx::bool[m]) = size(brm_cell_positions(x, idx))
    @inline brm_plate_count(x, i::int) = num_elements(brm_plate_cell(x, i))
    @inline brm_plate_count(x::vector[n], i::int) = 1
    @inline brm_plate_count(x::int[n], i::int) = 1
    @inline brm_plate_mean(x) = brm_plate_sum(x) / brm_plate_count(x)
    @inline brm_plate_mean(x::vector[n]) = mean(x)
    @inline brm_plate_mean(x::int[n]) = mean(x)
    @inline brm_plate_mean(x, idx::int[m]) = brm_plate_sum(x, idx) / brm_plate_count(x, idx)
    @inline brm_plate_mean(x, i::int) = mean(brm_plate_cell(x, i))
    @inline brm_plate_mean(x::vector[n], i::int) = x[i]
    @inline brm_plate_mean(x::int[n], i::int) = x[i]
    # `reduce(vcat, out)`: the cells end to end. A fixed-width output holds one
    # cell per column, so its column-major entries are the cells in order; a
    # ragged value's memory is its cells in order.
    @inline brm_plate_flat(x::vector[n]) = x
    @inline brm_plate_flat(x::int[n]) = x
    @inline brm_plate_flat(x::matrix[k, n]) = to_vector(x)
    @inline brm_plate_flat(x::RaggedVector) = x.mem
    @inline brm_plate_flat(x::vector[n], idx::int[m]) = x[idx]
    @inline brm_plate_flat(x::int[n], idx::int[m]) = x[idx]
    @inline brm_plate_flat(x::matrix[k, n], idx::int[m]) =
        to_vector(x[:, brm_cell_positions(x, idx)])
    @inline brm_plate_flat(x::RaggedVector, idx::int[m]) = brm_plate_flat(x[idx])
    # Arithmetic that is Julia's only when each cell holds a number: vector
    # cells have no method, so their model does not compile.
    @inline brm_plate_scalars(x::vector[n]) = x
    @inline brm_plate_scalars(x::int[n]) = x
    @inline brm_plate_scalars(x::vector[n], idx::int[m]) = x[idx]
    @inline brm_plate_scalars(x::int[n], idx::int[m]) = x[idx]
    @inline brm_plate_scalars(x, i::int) = brm_plate_cell(x, i)
    @inline brm_plate_cell(x::vector[n], i) = x[i]
    @inline brm_plate_cell(x::int[n], i) = x[i]
    @inline brm_plate_cell(x::matrix[k, n], i::int) = col(x, i)
    # Several selected vector cells remain a collection at helper boundaries.
    @inline brm_plate_cell(x::matrix[k, n], idx::int[m]) = EachCol(x[:, brm_cell_positions(x, idx)])
    @inline brm_plate_cell(x::RaggedVector, i) = x[i]
    @inline brm_plate_cell(x::NestedRaggedVector, i) = x[i]
    # Such a collection as an argument of a component.
    @inline brm_plate_sum(x::EachCol) = brm_plate_sum(x.X)
    @inline brm_plate_flat(x::EachCol) = brm_plate_flat(x.X)
    @inline brm_plate_cell(x::EachCol, i) = brm_plate_cell(x.X, i)

    # `x[i]` with one index, and `x[:]`. Julia counts the entries of a matrix by
    # column, where Stan's `M[i]` is a row (StanBlocks 0.2.135).
    @inline brm_linear_read(x) = x
    @inline brm_linear_read(x::matrix[k, n]) = to_vector(x)
    @inline brm_linear_read(x::int[k, n]) = brm_integer_entries(x)
    @inline brm_linear_read(x, i) = x[i]
    @inline brm_linear_read(x::matrix[k, n], i) = to_vector(x)[i]
    @inline brm_linear_read(x::int[k, n], i) = brm_integer_entries(x)[i]
    @inline brm_linear_read(x::matrix[k, n], i::int) =
        x[i - ((i - 1) ÷ rows(x)) * rows(x), (i - 1) ÷ rows(x) + 1]
    @inline brm_linear_read(x::int[k, n], i::int) =
        x[i - ((i - 1) ÷ dims(x)[1]) * dims(x)[1], (i - 1) ÷ dims(x)[1] + 1]
    brm_integer_entries(x::int[k, n])::vector[k * n] = begin
        out::vector[k * n]
        for j in 1:n
            for i in 1:k
                out[(j - 1) * k + i] = x[i, j]
            end
        end
        out
    end
    # A true/false vector read out of true/false values, as such (`_sb_flags`).
    @inline brm_mask(x) = x
    @inline brm_mask(x::bool[n]) = x
    brm_mask(x::int[n])::bool[n] = x
    # The same values as the numbers 0 and 1, which a cell can store.
    @inline brm_mask_numbers(x) = x
    brm_mask_numbers(x::bool[n])::int[n] = x
    @inline brm_linear_read(x::bool[n], i::int[m]) = brm_mask(x[i])
    # An index that only StanBlocks knows the type of (`_SBStanResult`): one position.
    @inline brm_one_position(i::int) = i
    # A true/false vector on axis `d` of `x`, as in `D[mask, 1]`: its true positions.
    @inline brm_axis_index(x, idx, d) = idx
    @inline brm_axis_index(x, idx::bool[m], d) = findall(idx, dims(x)[d])
    # `x[end]`, and `end` inside a longer index.
    @inline brm_linear_last(x) = x[length(x)]
    @inline brm_linear_last(x::matrix[k, n]) = x[rows(x), cols(x)]
    @inline brm_linear_last(x::int[k, n]) = x[dims(x)[1], dims(x)[2]]
    @inline brm_linear_count(x) = length(x)
    @inline brm_linear_count(x::matrix[k, n]) = num_elements(x)
    @inline brm_linear_count(x::int[k, n]) = num_elements(x)

    # Preserve the member axis when concatenating declaration variants.
    # A fixed-width collection stores columns, a ragged one stores flat
    # memory and cumulative ends. Different variants may have either shape.
    brm_column_ends(k::int, n::int)::int[n] = begin
        ends = rep_array(0, n)
        for i in 1:n
            ends[i] = i*k
        end
        ends
    end
    brm_shifted_ends(x::int[n], shift::int)::int[n] = begin
        ends = rep_array(0, n)
        for i in 1:n
            ends[i] = x[i] + shift
        end
        ends
    end
    # The length of a ragged value's memory, read from its ends: a size that is
    # data when the ends are. `num_elements(mem)` of a model value is not, and
    # Stan refuses it in a top-level size declaration.
    brm_ends_total(ends::int[n])::int = begin
        total = 0
        if n > 0
            total = ends[n]
        end
        total
    end
    # A scalar plate has one entry per member, so every segment has width one.
    @inline brm_member_vectors(x::vector[n]) = RaggedVector(x, brm_column_ends(1, n))
    @inline brm_member_vectors(x::int[n]) = brm_member_vectors(to_vector(x))
    @inline brm_member_vectors(x::matrix[k, n]) =
        RaggedVector(to_vector(x), brm_column_ends(k, n))
    @inline brm_member_vectors(x::RaggedVector) = x
    @inline brm_concat_members(a::vector[n], b::vector[m]) = append_row(a, b)
    @inline brm_concat_members(a::int[n], b::int[m]) = append_array(a, b)
    @inline brm_concat_members(a::int[n], b::vector[m]) = append_row(to_vector(a), b)
    @inline brm_concat_members(a::vector[n], b::int[m]) = append_row(a, to_vector(b))
    @inline brm_concat_member_vectors(a::RaggedVector, b::RaggedVector) =
        RaggedVector(append_row(a.mem, b.mem),
            append_array(a.ends, brm_shifted_ends(b.ends, brm_ends_total(a.ends))))
    @inline brm_concat_members(a, b) =
        brm_concat_member_vectors(brm_member_vectors(a), brm_member_vectors(b))
    # A member returning a subject plate has two sets of cumulative ends.
    # Shift reading ends by the left reading count and group ends by its subject count.
    @inline brm_concat_members(a::NestedRaggedVector, b::NestedRaggedVector) =
        NestedRaggedVector(append_row(a.mem, b.mem),
            append_array(a.ends, brm_shifted_ends(b.ends, brm_ends_total(a.ends))),
            append_array(a.groups, brm_shifted_ends(b.groups, size(a.ends))))
end

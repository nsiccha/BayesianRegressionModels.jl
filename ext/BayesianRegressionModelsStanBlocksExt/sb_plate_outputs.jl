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
    # One cell that holds a number, at an index that only Stan knows to be one.
    @inline brm_plate_sum(x::real) = x
    @inline brm_plate_count(x::real) = 1
    @inline brm_plate_mean(x::real) = x
    @inline brm_plate_sum(x::vector[n]) = sum(x)
    @inline brm_plate_sum(x::int[n]) = sum(x)
    @inline brm_plate_sum(x::matrix[k, n]) = x * rep_vector(1.0, cols(x))
    # StanBlocks sums a ragged value's groups elementwise and selects several
    # groups with an index array (StanBlocks 0.2.2, snag selecting-severa-027a8191).
    @inline brm_plate_sum(x::RaggedVector) = sum(x)
    @inline brm_plate_sum(x::EachCol) = brm_plate_sum(x.X)
    @inline brm_plate_sum(x::EachCol, i) = brm_plate_sum(x.X, i)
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
    @inline brm_plate_sum(x::RaggedMatrix, i::int) = sum(x[i])
    # `length(out)` counts the cells, and `mean(out)` is their sum over that count.
    # `out[i]` is one cell, whose entries both take.
    @inline brm_plate_count(x) = length(x)
    @inline brm_plate_count(x::matrix[k, n]) = cols(x)
    @inline brm_plate_count(x::EachCol) = cols(x.X)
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
    @inline brm_plate_flat(x::EachCol) = to_vector(x.X)
    @inline brm_plate_flat(x::RaggedVector) = x.mem
    @inline brm_plate_flat(x::vector[n], idx::int[m]) = x[idx]
    @inline brm_plate_flat(x::int[n], idx::int[m]) = x[idx]
    @inline brm_plate_flat(x::matrix[k, n], idx::int[m]) =
        to_vector(x[:, brm_cell_positions(x, idx)])
    @inline brm_plate_flat(x::RaggedVector, idx::int[m]) = brm_plate_flat(x[idx])
    @inline brm_plate_flat(x::EachCol, idx::int[m]) = brm_plate_flat(x.X, idx)
    # Arithmetic that is Julia's only when each cell holds a number: vector
    # cells have no method, so their model does not compile.
    @inline brm_plate_scalars(x::vector[n]) = x
    @inline brm_plate_scalars(x::int[n]) = x
    @inline brm_plate_scalars(x::vector[n], idx::int[m]) = x[idx]
    @inline brm_plate_scalars(x::int[n], idx::int[m]) = x[idx]
    @inline brm_plate_scalars(x, i::int) = brm_plate_cell(x, i)
    # The stored value behind the view a component returns or receives.
    @inline brm_plate_stored(x) = x
    @inline brm_plate_stored(x::EachCol) = x.X
    # `s = out[idx]`. Several cells have a type of their own, so a matrix is one cell, whose
    # entries Julia counts, sums and reads by column.
    @inline brm_selected(x) = x
    @inline brm_selected(x::matrix[k, n]) = to_vector(x)
    # `r[idx]` of what a component returned. Several columns are cells again.
    @inline brm_returned_cells(x, i) = brm_linear_read(x, i)
    @inline brm_returned_cells(x::EachCol, idx::int[m]) = brm_plate_cell(x.X, idx)
    @inline brm_returned_cells(x::matrix[n, r, c], idx::int[m]) = brm_plate_cell(x, idx)
    # `sum(r)`, `length(r)` and `mean(r)` act on its cells. A returned matrix is no
    # list of cells: Julia takes all its entries.
    @inline brm_returned_sum(x) = sum(x)
    @inline brm_returned_sum(x::EachCol) = brm_plate_sum(x.X)
    @inline brm_returned_count(x) = length(x)
    @inline brm_returned_count(x::EachCol) = brm_plate_count(x)
    @inline brm_returned_mean(x) = mean(x)
    @inline brm_returned_mean(x::EachCol) = brm_plate_mean(x)
    @inline brm_returned_mean(x::RaggedVector) = brm_plate_mean(x)
    @inline brm_plate_cell(x::vector[n], i) = x[i]
    @inline brm_plate_cell(x::int[n], i) = x[i]
    @inline brm_plate_cell(x::matrix[k, n], i::int) = col(x, i)
    # Several selected vector cells remain a collection at helper boundaries.
    @inline brm_plate_cell(x::matrix[k, n], idx::int[m]) = EachCol(x[:, brm_cell_positions(x, idx)])
    @inline brm_plate_cell(x::EachCol, i) = brm_plate_cell(x.X, i)
    @inline brm_plate_cell(x::RaggedVector, i) = x[i]
    @inline brm_plate_cell(x::NestedRaggedVector, i) = x[i]
    @inline brm_plate_cell(x::RaggedMatrix, i) = x[i]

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
    # One number for each cell, repeated over the entries of its cell.
    brm_cell_repeat(w::vector[n], ends::int[n])::vector[brm_ends_total(ends)] = begin
        entries = rep_vector(0.0, brm_ends_total(ends))
        start = 1
        if num_elements(w) != size(ends)
            reject("There are ", num_elements(w), " numbers for ", size(ends), " cells.")
        end
        for i in 1:n
            for j in start:ends[i]
                entries[j] = w[i]
            end
            start = ends[i] + 1
        end
        entries
    end
    # Stan's C++ counts a length in a wider integer, and `rep_array(i, 1)` keeps its type.
    # Assigned to an entry, it is an `int`.
    brm_position_entry(i::int)::int[1] = begin
        entry = rep_array(0, 1)
        entry[1] = i
        entry
    end
    # Cells of one size that hold whole numbers are stored as rows, and matrix cells of one
    # size as an array of matrices: here as columns, and as entries with the sizes of each.
    # The caller gives the sizes: Stan's `dims` of an array without cells has no second one.
    @inline brm_row_cells(x::int[n, k]) = brm_row_cells_of(x, n, k)
    brm_row_cells_of(x::int[n, k], count::int, width::int)::matrix[width, count] = begin
        cells = rep_matrix(0.0, width, count)
        for i in 1:count
            for j in 1:width
                cells[j, i] = x[i, j]
            end
        end
        cells
    end
    @inline brm_array_entries(x::matrix[n, r, c]) = brm_array_entries_of(x, n, r * c)
    brm_array_entries_of(x::matrix[n, r, c], count::int, width::int)::vector[count * width] = begin
        entries = rep_vector(0.0, count * width)
        for i in 1:count
            entries[((i - 1) * width + 1):(i * width)] = to_vector(x[i])
        end
        entries
    end
    @inline brm_array_cells(x::matrix[n, r, c]) = RaggedMatrix(brm_array_entries(x),
        brm_column_ends(r * c, n), rep_array(r, n), rep_array(c, n))
    # Several matrix cells: Stan's functions of an array of matrices count every entry.
    @inline brm_plate_cell(x::matrix[n, r, c], i::int) = x[i]
    @inline brm_plate_cell(x::matrix[n, r, c], idx::int[m]) =
        brm_array_cells(x[brm_cell_positions(x, idx)])
    @inline brm_plate_cell(x::int[n, k], i::int) = x[i]
    @inline brm_plate_cell(x::int[n, k], idx::int[m]) = brm_plate_cell(brm_row_cells(x), idx)
    # Cells at an index that can be one number or a list, where BRM does not know what the
    # cells hold. One matrix would be read like a list of vectors, so it has no method.
    @inline brm_unsure_cells(x::vector[n], i) = brm_plate_cell(x, i)
    @inline brm_unsure_cells(x::int[n], i) = brm_plate_cell(x, i)
    @inline brm_unsure_cells(x::matrix[k, n], i) = brm_plate_cell(x, i)
    @inline brm_unsure_cells(x::int[n, k], i) = brm_plate_cell(x, i)
    @inline brm_unsure_cells(x::EachCol, i) = brm_plate_cell(x, i)
    @inline brm_unsure_cells(x::RaggedVector, i) = brm_plate_cell(x, i)
    @inline brm_unsure_cells(x::NestedRaggedVector, i) = brm_plate_cell(x, i)
    @inline brm_unsure_cells(x::RaggedMatrix, idx::int[m]) = brm_plate_cell(x, idx)
    @inline brm_unsure_cells(x::matrix[n, r, c], idx::int[m]) = brm_plate_cell(x, idx)
    # What a cell passes to a component, one cell or several. Every list of cells but an
    # array of matrices has a type of its own that counts the cells.
    @inline brm_passed_cells(x) = x
    @inline brm_passed_cells(x::matrix[n, r, c]) = brm_array_cells(x)
    # What a component returns. Only BRM knows that its value holds cells: an `int[n, k]`
    # can be a matrix of whole numbers too, whose entries Julia joins by column.
    @inline brm_collected_cells(x) = brm_plate_cells(x)
    @inline brm_collected_cells(x::int[n, k]) = EachCol(brm_row_cells(x))
    @inline brm_collected_cells(x::matrix[n, r, c]) = brm_array_cells(x)
    @inline brm_returned_flat(x) = brm_plate_flat(x)
    @inline brm_returned_flat(x::int[n, k]) = brm_integer_entries(x)
    @inline brm_plate_sum(x::matrix[n, r, c], i::int) = sum(x[i])
    @inline brm_plate_sum(x::int[n, k], i::int) = sum(x[i])
    @inline brm_plate_sum(x::int[n, k]) = brm_plate_sum(brm_row_cells(x))
    @inline brm_plate_sum(x::int[n, k], idx::int[m]) = brm_plate_sum(brm_row_cells(x), idx)
    @inline brm_plate_flat(x::int[n, k]) = to_vector(brm_row_cells(x))
    @inline brm_plate_flat(x::int[n, k], idx::int[m]) = brm_plate_flat(brm_row_cells(x), idx)
    # `pred .* x` and `pred ./ x`: cell `i` times or over `x[i]`.
    @inline brm_plate_times(x::int[n, k], w::vector[m]) = brm_plate_times(brm_row_cells(x), w)
    @inline brm_plate_times(x::matrix[n, r, c], w::vector[m]) = brm_plate_times(brm_array_cells(x), w)
    @inline brm_plate_over(x::int[n, k], w::vector[m]) = brm_plate_over(brm_row_cells(x), w)
    @inline brm_plate_over(x::matrix[n, r, c], w::vector[m]) = brm_plate_over(brm_array_cells(x), w)
    @inline brm_plate_times(x, w::int[n]) = brm_plate_times(x, to_vector(w))
    @inline brm_plate_times(x::matrix[k, n], w::vector[n]) = diag_post_multiply(x, w)
    @inline brm_plate_times(x::EachCol, w::vector[n]) = diag_post_multiply(x.X, w)
    @inline brm_plate_times(x::RaggedVector, w::vector[n]) =
        RaggedVector(x.mem .* brm_cell_repeat(w, x.ends), x.ends)
    @inline brm_plate_over(x, w::int[n]) = brm_plate_over(x, to_vector(w))
    @inline brm_plate_over(x::matrix[k, n], w::vector[n]) = x ./ rep_matrix(w', k)
    @inline brm_plate_over(x::EachCol, w::vector[n]) = brm_plate_over(x.X, w)
    @inline brm_plate_over(x::RaggedVector, w::vector[n]) =
        RaggedVector(x.mem ./ brm_cell_repeat(w, x.ends), x.ends)
    # Matrix cells are stored as entries with the sizes of each cell.
    @inline brm_cell_numbers(x) = x
    @inline brm_cell_numbers(x::RaggedMatrix) = x.mem
    @inline brm_cell_numbers(x::matrix[n, r, c]) = brm_array_entries(x)
    @inline brm_plate_shaped(mem::vector[m], x::matrix[n, r, c]) = brm_plate_shaped(mem, brm_array_cells(x))
    @inline brm_plate_shaped(mem::vector[m], x::matrix[n, r, c], y) =
        brm_plate_shaped(mem, brm_array_cells(x), y)
    @inline brm_plate_shaped(mem::vector[m], x::RaggedMatrix, y::matrix[n, r, c]) =
        brm_plate_shaped(mem, x, brm_array_cells(y))
    @inline brm_plate_shaped(mem::vector[m], x::RaggedMatrix) =
        RaggedMatrix(mem, x.ends, x.rows, x.cols)
    # Two values with matrix cells: equal numbers of entries are not equal cells.
    @inline brm_plate_shaped(mem::vector[m], x::RaggedMatrix, y) = brm_plate_shaped(mem, x)
    @inline brm_plate_shaped(mem::vector[m], x::RaggedMatrix, y::RaggedMatrix) =
        RaggedMatrix(mem, x.ends, brm_matching_sizes(x.rows, y.rows),
            brm_matching_sizes(x.cols, y.cols))
    brm_matching_sizes(a::int[n], b::int[m])::int[n] = begin
        if n != m
            reject("One value has ", n, " cells and the other has ", m, ".")
        end
        for i in 1:n
            if a[i] != b[i]
                reject("Cell ", i, " has different sizes in the two values.")
            end
        end
        a
    end
    @inline brm_plate_times(x::RaggedMatrix, w::vector[n]) =
        brm_plate_shaped(x.mem .* brm_cell_repeat(w, x.ends), x)
    @inline brm_plate_over(x::RaggedMatrix, w::vector[n]) =
        brm_plate_shaped(x.mem ./ brm_cell_repeat(w, x.ends), x)
    # `vec.(pred)`: the entries of each cell by column, as they are stored.
    @inline brm_plate_vectors(x::matrix[k, n]) = x
    @inline brm_plate_vectors(x::EachCol) = x.X
    @inline brm_plate_vectors(x::RaggedVector) = x
    @inline brm_plate_vectors(x::RaggedMatrix) = RaggedVector(x.mem, x.ends)
    @inline brm_plate_vectors(x::int[n, k]) = brm_row_cells(x)
    @inline brm_plate_vectors(x::matrix[n, r, c]) = brm_plate_vectors(brm_array_cells(x))
    # `maximum.(pred)`: the entries of each cell as the groups of a dotted call.
    # Of a cell with too few entries, Stan's value is not Julia's
    # (`_brm_stan_fewest_entries`). New data can bring one, so the program checks.
    @inline brm_plate_groups(x::matrix[k, n], fewest::int) =
        EachCol(brm_columns_of_at_least(x, fewest))
    @inline brm_plate_groups(x::EachCol, fewest::int) = brm_plate_groups(x.X, fewest)
    @inline brm_plate_groups(x::RaggedVector, fewest::int) =
        RaggedVector(x.mem, brm_ends_of_at_least(x.ends, fewest))
    @inline brm_plate_groups(x::RaggedMatrix, fewest::int) =
        RaggedVector(x.mem, brm_ends_of_at_least(x.ends, fewest))
    @inline brm_plate_groups(x::int[n, k], fewest::int) = brm_plate_groups(brm_row_cells(x), fewest)
    @inline brm_plate_groups(x::matrix[n, r, c], fewest::int) =
        brm_plate_groups(brm_array_cells(x), fewest)
    brm_columns_of_at_least(x::matrix[k, n], fewest::int)::matrix[k, n] = begin
        if n > 0 && k < fewest
            reject("Each cell has ", k, " entries. This function needs at least ", fewest, ".")
        end
        x
    end
    brm_ends_of_at_least(ends::int[n], fewest::int)::int[n] = begin
        start = 0
        for i in 1:n
            if ends[i] - start < fewest
                reject("Cell ", i, " has ", ends[i] - start,
                    " entries. This function needs at least ", fewest, ".")
            end
            start = ends[i]
        end
        ends
    end
    # `sum.(pred)` and `length.(pred)`: one number for each cell.
    brm_ragged_totals(mem::vector[m], ends::int[n])::vector[n] = begin
        totals = rep_vector(0.0, n)
        start = 1
        for i in 1:n
            totals[i] = sum(mem[start:ends[i]])
            start = ends[i] + 1
        end
        totals
    end
    brm_ragged_lengths(ends::int[n])::int[n] = begin
        lengths = rep_array(0, n)
        start = 0
        for i in 1:n
            lengths[i] = ends[i] - start
            start = ends[i]
        end
        lengths
    end
    @inline brm_plate_totals(x::matrix[k, n]) = (rep_row_vector(1.0, k) * x)'
    @inline brm_plate_totals(x::EachCol) = brm_plate_totals(x.X)
    @inline brm_plate_totals(x::RaggedVector) = brm_ragged_totals(x.mem, x.ends)
    @inline brm_plate_totals(x::RaggedMatrix) = brm_ragged_totals(x.mem, x.ends)
    @inline brm_plate_totals(x::int[n, k]) = brm_plate_totals(brm_row_cells(x))
    @inline brm_plate_totals(x::matrix[n, r, c]) = brm_plate_totals(brm_array_cells(x))
    @inline brm_plate_lengths(x::int[n, k]) = rep_array(k, n)
    @inline brm_plate_lengths(x::matrix[n, r, c]) = rep_array(r * c, n)
    @inline brm_plate_lengths(x::matrix[k, n]) = rep_array(k, n)
    @inline brm_plate_lengths(x::EachCol) = brm_plate_lengths(x.X)
    @inline brm_plate_lengths(x::RaggedVector) = brm_ragged_lengths(x.ends)
    @inline brm_plate_lengths(x::RaggedMatrix) = brm_ragged_lengths(x.ends)
    # `cumsum.(pred)`: the running sums of each cell.
    brm_running_columns(x::matrix[k, n])::matrix[k, n] = begin
        running = rep_matrix(0.0, k, n)
        for i in 1:n
            running[:, i] = cumulative_sum(col(x, i))
        end
        running
    end
    brm_running_ragged(mem::vector[m], ends::int[n])::vector[m] = begin
        running = rep_vector(0.0, m)
        start = 1
        for i in 1:n
            running[start:ends[i]] = cumulative_sum(mem[start:ends[i]])
            start = ends[i] + 1
        end
        running
    end
    @inline brm_plate_running(x::matrix[k, n]) = brm_running_columns(x)
    @inline brm_plate_running(x::EachCol) = brm_running_columns(x.X)
    @inline brm_plate_running(x::int[n, k]) = brm_running_columns(brm_row_cells(x))
    @inline brm_plate_running(x::RaggedVector) =
        RaggedVector(brm_running_ragged(x.mem, x.ends), x.ends)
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

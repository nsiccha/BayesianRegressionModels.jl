# A ragged join's row partition — each cell's rows of the joined axis, by
# label — is computed in the RK graph on every call of a reader whose design is
# a runtime input (snag `rk-reader-recomp-638f7e98`). It finds each row's cell
# once, through a dense table for machine-integer labels over a compact range
# or a hash table keyed by the labels' element type, and sizes every cell
# before filling it. Oracle: the original partition, a `Dict{Any,Int}` lookup
# and `push!` per row, on every label kind; the same refusals. A row whose
# label names no cell is read by no cell (decision `0z97g0b`); only a response
# (`observed=true`) refuses it.
#
# The RK design binder validates each design's joins without building their
# partitions (snag `rk-design-binder-9d6b7561`): `_brm_check_ragged_rows`
# refuses exactly what `brm_ragged_rows` refuses, with the same message.
#
# The graph partitions each join once however many columns its cells read
# through it, and a partition allocates its cells and no per-row lookup (snag
# `ragged-partition-4ef21f93`): `brm_ragged_rows_shared` returns an earlier
# statement's partition after checking its own column's axes, as
# `brm_ragged_rows` checks them.
#
# The partition, its checks and the ordered join's sort are written once
# (`src/ragged_rows.jl`, snag `jax-source-brm-r-f6503407`): each is a
# `@_brm_source` definition, one method whose recorded source BRM's RK
# extension hands to `jax_source` and `cpp_source` for a call that selects it
# (snag `translating-web-10c74a8e`), so both translate the RK graph's partition
# (`test/rk_jax.jl`). The graph helpers take the join's axis columns as one
# tuple. The ordered join's merge sort orders as Base's stable sort by `isless`
# does, NaN last, except that a -0.0 and a 0.0 tie.
#
# Run: julia --startup-file=no --project=test test/ragged_partition.jl
using Test
using BayesianRegressionModels
using CategoricalArrays
using Random: Xoshiro, shuffle
import ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels
const BRM = BayesianRegressionModels

function reference_partition(ev_vals, subject_vals)
    pos = Dict{Any,Int}()
    for (i, v) in enumerate(subject_vals); pos[v] = i; end
    rows = [Int[] for _ in eachindex(subject_vals)]
    for (r, v) in enumerate(ev_vals)
        i = get(pos, v, 0)
        i == 0 || push!(rows[i], r)
    end
    rows
end
partition(ev, labels) = BRM._brm_kernel_ragged_partition(:x, :g, ev, labels)

@testset "the partition of every label kind is the reference partition" begin
    rng = Xoshiro(20261022)
    labels = [
        collect(1:7),                              # dense integer table
        collect(101:108),                          # dense, offset
        shuffle(rng, collect(-3:3)),               # dense, negative, unordered
        Int32[5, 1, 9],                            # dense, narrow type
        [1, 10^9, 7],                              # sparse range: hash table
        [typemin(Int), 0, typemax(Int)],           # extreme range: hash table
        ["s1", "s2", "s10"],                       # strings
        [0.5, 1.5, -2.0],                          # floats
        Any[1, "a", :b],                           # mixed
    ]
    for cells in labels
        # Interleaved rows, and rows grouped in runs (each run reuses its lookup).
        for ev in (cells[rand(rng, eachindex(cells), 200)],
                cells[repeat(rand(rng, eachindex(cells), 20); inner=5)])
            @test partition(ev, cells) == reference_partition(ev, cells)
            @test partition(ev, cells) isa Vector{Vector{Int}}
        end
    end
    # Rows matched across numeric types by `isequal`, as the hash table does.
    @test partition([1.0, 3.0, 1.0], [1, 3]) == [[1, 3], [2]]
    @test partition(UInt8[3, 1, 3], [1, 2, 3]) == [[2], Int[], [1, 3]]
    @test partition([3, 1], UInt16[1, 3]) == [[2], [1]]
    # Categorical labels, unwrapped by the graph's own entry point.
    raw = categorical(["b", "a", "b", "c"])
    @test BRM.brm_ragged_rows([:x, :g, :c], raw, ["a", "b", "c"], ()) == [[2], [1, 3], [4]]
    # A zero-row axis, and cells with no rows.
    @test partition(Int[], [1, 2]) == [Int[], Int[]]
    @test partition([2, 2], [1, 2, 3]) == [Int[], [1, 2], Int[]]
    @test partition(Int[], Int[]) == Vector{Int}[]
    # A repeated label keeps its last cell, as before.
    @test partition([4, 4], [4, 9, 4]) == reference_partition([4, 4], [4, 9, 4])
end

observed_partition(ev, labels) =
    BRM._brm_kernel_ragged_partition(:x, :g, ev, labels; observed=true)

@testset "a row in no cell is read by no cell; a response refuses it" begin
    # A label no cell lists leaves its row in no cell (decision `0z97g0b`).
    @test partition([1, 42, 42], [1, 2]) == [[1], Int[]]
    @test partition(["a", "zz"], ["a"]) == [[1]]
    @test partition([1], Int[]) == Vector{Int}[]
    @test partition([7, 3, 9, 3], [3, 9]) == reference_partition([7, 3, 9, 3], [3, 9])
    # refused: a response entry in no cell would be an observation the fit
    # carries without conditioning on it (`0q8hcwq`, `1bwqnxs`).
    @test_throws "entries labelled Any[42] belong to no cell" observed_partition([1, 42, 42], [1, 2])
    @test_throws "entries labelled Any[\"zz\"] belong to no cell" observed_partition(["a", "zz"], ["a"])
    @test observed_partition([2, 1, 2], [1, 2]) == partition([2, 1, 2], [1, 2])
    # refused: a missing label is not a label (unchanged).
    @test_throws "must be a column with no missing labels" partition([1, missing], [1])
    @test_throws "must be a column with no missing labels" partition(Any[missing], [1])
end

outcome(f) = try f(); :ok catch e; sprint(showerror, e) end

@testset "a join is validated as its partition validates it, without building it" begin
    rng = Xoshiro(9)
    # Every row's label names a cell exactly when its position is nonzero.
    for cells in (collect(1:7), [1, 10^9, 7], ["s1", "s2"], Any[1, "a"], Int[]),
            ev in (isempty(cells) ? Int[] : cells[rand(rng, eachindex(cells), 30)],
                [cells; 42], Any["zz"], Int[])
        @test BRM._brm_labels_name_cells(ev, cells) ==
            all(!iszero, BRM._brm_label_positions(ev, cells))
    end
    # brm_ragged_rows(names, groups, cells, axes) against the binder's check,
    # on accepted joins and on each refusal.
    joins = [
        ([3, 1, 3, 2], [1, 2, 3], ([0.1, 0.2, 0.3, 0.4],)),          # accepted
        (["b", "a", "b"], ["a", "b"], ()),                            # accepted, no axis
        (Int[], [1, 2], (Float64[],)),                                # zero-row axis
        ([1, 42, 42], [1, 2], ([0.1, 0.2, 0.3],)),                    # a row in no cell
        (["a", "zz"], ["a"], ([0.1, 0.2],)),
        ([1, missing], [1, 2], ([0.1, 0.2],)),                        # missing label
        ([1, 2, 1], [1, 2], ([0.1, 0.2],)),                           # axis length
        ([1, 2], [1, 1], ([0.1, 0.2],)),                              # repeated cell label
        ([1, 2], [1, missing], ([0.1, 0.2],)),                        # missing cell label
    ]
    for (groups, cells, axes) in joins
        names = [:x, :g, :c, (:a for _ in axes)...]
        built = outcome(() -> BRM.brm_ragged_rows(names, groups, cells, axes))
        @test built == outcome(() -> BRM._brm_check_ragged_rows(:x, :g, groups, :c, cells,
            names[4:end], axes))
        # The ordered join, with an order column of the right length, too short,
        # and holding a missing value.
        length(groups) < 2 && continue
        for times in ([reverse(eachindex(groups))...], Int[9], [missing; ones(length(groups) - 1)])
            ordered = outcome(() -> BRM.brm_ragged_rows_ordered([:x, :g, :c, :t, names[4:end]...],
                groups, cells, times, axes))
            @test ordered == outcome(() -> BRM._brm_check_ragged_rows(:x, :g, groups, :c, cells,
                names[4:end], axes; order=:t, times))
        end
    end
    # A row in no cell is read by no cell; a response (`observed`) refuses it,
    # in the check exactly as in the partition.
    @test outcome(() -> BRM._brm_check_ragged_rows(:x, :g, [1, 42], :c, [1], [], ())) == :ok
    @test outcome(() -> BRM._brm_check_ragged_rows(:x, :g, [1, 42], :c, [1], [], ();
            observed=true)) ==
        outcome(() -> BRM._brm_kernel_ragged_partition(:x, :g, [1, 42], [1];
            prefix="RK backend", observed=true)) ==
        "RK backend: kernel(...) `ragged(x, g)`: the response `x` is observed through " *
        "`g`, but its entries labelled Any[42] belong to no cell, so no cell would " *
        "observe them. A fit receives only the observations it conditions on: pass `x` " *
        "with only the entries the cells observe, and predict the others by replaying " *
        "the fit (`reprocess`)."
    @test outcome(() -> BRM._brm_check_ragged_rows(:x, :g, [1, 1], :c, [1], [], ();
            observed=true)) == :ok
    # The check builds no partition: on a 24,000-row join it allocates less
    # than one integer per row (the cell labels and a lookup table).
    for (groups, cells) in ((fill(7, 24_000), [7]), (repeat(1:400; inner=60), collect(1:400)),
            (repeat(["n$(j)" for j in 1:400]; inner=60), ["n$(j)" for j in 1:400]))
        axis = (zeros(length(groups)),)
        check() = BRM._brm_check_ragged_rows(:x, :g, groups, :c, cells, [:a], axis;
            observed=true)
        build() = BRM.brm_ragged_rows([:x, :g, :c, :a], groups, cells, axis)
        check(); build()
        @test @allocated(check()) < 8 * length(groups) < @allocated(build())
    end
end

shared_bytes(rows, names, groups, axis) =
    @allocated BRM.brm_ragged_rows_shared(rows, names, groups, (axis,))

@testset "a partition allocates its cells, and a shared read only checks its axes" begin
    # One integer per row (the cells) plus per-cell and lookup overhead: no
    # per-row position buffer beside the cells.
    for (groups, cells) in ((fill(7, 24_000), [7]), (repeat(1:400; inner=60), collect(1:400)),
            (repeat(["n$(j)" for j in 1:400]; inner=60), ["n$(j)" for j in 1:400]))
        build() = BRM.brm_ragged_rows([:x, :g, :c], groups, cells, ())
        build()
        @test @allocated(build()) < 12 * length(groups)
    end
    # `brm_ragged_rows_shared` returns the partition it is given, unchanged,
    # and refuses a column off the join's axis with `brm_ragged_rows`'s message.
    groups, cells = [3, 1, 3, 2], [1, 2, 3]
    rows = BRM.brm_ragged_rows([:x, :g, :c, :x], groups, cells, ([0.1, 0.2, 0.3, 0.4],))
    shared(axes...) = BRM.brm_ragged_rows_shared(rows, [:z, :g, (:a for _ in axes)...],
        groups, axes)
    @test shared([1, 2, 3, 4]) === rows
    @test shared() === rows
    @test shared(zeros(4), ones(4)) === rows
    for axes in (([1, 2, 3],), (zeros(4), ones(5)))
        @test outcome(() -> shared(axes...)) == outcome(() -> BRM.brm_ragged_rows(
            [:z, :g, :c, (:a for _ in axes)...], groups, cells, axes))
    end
    @test occursin("`z` read through `g`: `z` has 3 entries (data vector `a`) but `g` has 4",
        outcome(() -> shared([1, 2, 3])))
    names, axis = [:z, :g, :a], zeros(4)
    shared_bytes(rows, names, groups, axis)
    @test shared_bytes(rows, names, groups, axis) == 0
end

@testset "the ordered join sorts as Base's stable sort by isless" begin
    rng = Xoshiro(20261110)
    for n in (0, 1, 2, 3, 7, 64, 257)
        for times in (rand(rng, 1:5, n), rand(rng, n), [rand(rng, (1.5, NaN, 0.5, 2.0)) for _ in 1:n],
                [rand(rng, ("b", "a", "c")) for _ in 1:n])
            @test BRM._brm_stable_order(times) == sortperm(times; alg=Base.Sort.DEFAULT_STABLE)
        end
    end
    # A -0.0 and a 0.0 tie (row order), where `isless` puts -0.0 first.
    @test BRM._brm_stable_order([0.0, -0.0, 0.0]) == [1, 2, 3]
    # Each cell's rows in ascending time, ties in row order, as before.
    for _ in 1:20
        cells = collect(1:6)
        groups = rand(rng, 1:7, 40)
        times = rand(rng, (0.5, 1.0, 2.0, NaN), 40)
        reference = map(reference_partition(groups, cells)) do cell
            sort(cell; by=r -> times[r], alg=Base.Sort.DEFAULT_STABLE)
        end
        @test BRM.brm_ragged_rows_ordered([:x, :g, :c, :t], groups, cells, times, ()) ==
            reference
        rows = BRM._brm_kernel_ragged_partition(:x, :g, groups, cells)
        @test BRM._brm_kernel_order_rows!(rows, times, :t, :g, 40) == reference
    end
end

# Every definition in `src/ragged_rows.jl` that the graph's partition calls.
const PARTITION_DEFINITIONS = [:_brm_group_values, :_brm_cell_labels,
    :_brm_check_ragged_axis, :_brm_check_ragged_axes, :_brm_check_missing_labels,
    :_brm_dense_labels, :_brm_dense_label_table, :_brm_hashed_label_table,
    :_brm_label_position, :_brm_partition_rows, :_brm_ragged_partition, :_brm_check_order,
    :_brm_stable_order, :_brm_order_cells, :brm_ragged_rows, :brm_ragged_rows_ordered,
    :brm_ragged_rows_shared]

# Under `@_brm_traceable`, `cpp_source` refused the partition ("the selected
# method of `brm_ragged_rows` differs from its recorded source", snag
# `translating-web-10c74a8e`): Julia's call selected the typed method, and the
# recorded source was an untyped copy's. As `@_brm_source` each definition is
# one method, and the extension's provider hands `jax_source` and `cpp_source`
# the source recorded for exactly the method a call selects.
@testset "each partition definition is one method, its source read for that method" begin
    ext = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
    @test ext !== nothing
    recorded = [BRM._brm_definition_name(def) for (def, _, _) in BRM._BRM_SOURCE_DEFINITIONS]
    @test issubset(PARTITION_DEFINITIONS, recorded)
    for name in PARTITION_DEFINITIONS
        # No untyped copy in the extension.
        @test all(m -> m.module === BRM, methods(getfield(BRM, name)))
        @test count(==(name), recorded) == 1
    end
    # No other method for one container of labels either: an export knows a
    # column's element type only, so it cannot tell which of two methods Julia
    # selects, and the module takes the rows as an input (snag
    # `export-a-grouped-be2d057a`). A method of another arity is no candidate.
    for (def, signature, _) in BRM._BRM_SOURCE_DEFINITIONS
        name = BRM._brm_definition_name(def)
        name in PARTITION_DEFINITIONS || continue
        @test length(methods(getfield(BRM, name), Tuple{signature.parameters[2:end]...})) == 1
    end
    # The graph's calls with the argument types a bound design gives them.
    names, groups, cells, times = [:x, :g, :c, :t], [2, 1, 2], [1, 2], [0.5, 0.2, 0.1]
    rows = BRM.brm_ragged_rows(names, groups, cells, ())
    for (f, args) in ((BRM.brm_ragged_rows, (names, groups, cells, (times,))),
            (BRM.brm_ragged_rows, (names, ["b", "a", "b"], ["a", "b"], ())),
            (BRM.brm_ragged_rows_ordered, (names, groups, cells, times, ())),
            (BRM.brm_ragged_rows_shared, (rows, names, groups, (times,))),
            (BRM._brm_label_position, (BRM._brm_dense_label_table(cells), 1, 2, 2)),
            (BRM._brm_label_position,
                (BRM._brm_hashed_label_table(["a"]), nothing, nothing, "a")))
        source = ext._brm_source_provider(f, typeof(args))
        @test source isa ReactiveKernels.TraceableSource
        @test length(source.argument_names) == length(args)
    end
end

@testset "a grouping column's labels by container and element type" begin
    values = BRM._brm_group_values
    for labels in (["b", "a"], [2, 1], 3:-1:1, view(["b", "a", "b"], 1:2), Int[], Any["b", 1],
            Union{Missing,String}["b", missing], [missing, missing])
        @test values(labels) === labels
    end
    for ordered in (false, true), labels in (["b", "a"], Union{Missing,String}["b", missing], [3, 1])
        g = categorical(labels; ordered)
        @test typeof(values(g)) === typeof(labels)
        @test isequal(values(g), labels)
        @test isequal(values(view(g, 2:2)), labels[2:2])
    end
    @test isequal(values(categorical([missing, missing])), [missing, missing])
    # Categorical values in a plain vector are their own labels.
    g = collect(CategoricalValue, categorical(["b", "a"]))
    @test values(g) === g
end

# The definitions that were `@_brm_traceable` besides the partition (cell-total
# coordinates, cell Dirichlet densities, a cell vector argument, centering
# cells, the `constant(...)` finiteness check, the RW2 walk): `@_brm_source`
# too, so the extension defines no second method of theirs either.
const FORMER_TRACEABLE_DEFINITIONS = [:_brm_sum_to_zero_values, :_brm_shares_log_values,
    :_brm_shares_values, :_brm_cell_dirichlet_logpdf, :_brm_cell_vector_arg,
    :brm_level_projection, :_brm_level_code_slots, :_brm_level_code_width,
    :brm_level_share_index, :brm_level_share_weights, :brm_level_joint_projection,
    :brm_level_joint_share_weights, :brm_centering_log_scale, :_brm_constant_finite,
    :brm_rw2_factors, :brm_rw2_transform, :brm_rw2_basis_path]

# `cpp_source` translates a recorded source only for the method the call
# selects, so every recorded signature must be what a call with its formal
# types selects, and the provider must answer for it.
@testset "every recorded source is the method its formal types select" begin
    ext = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
    @test ext !== nothing
    recorded = [BRM._brm_definition_name(def) for (def, _, _) in BRM._BRM_SOURCE_DEFINITIONS]
    @test issubset(FORMER_TRACEABLE_DEFINITIONS, recorded)
    for name in FORMER_TRACEABLE_DEFINITIONS
        @test all(m -> m.module === BRM, methods(getfield(BRM, name)))
    end
    for (def, signature, mod) in BRM._BRM_SOURCE_DEFINITIONS
        types = signature.parameters[2:end]
        # A vararg method's translations each take one arity (`@_brm_translation`).
        any(T -> T isa Core.TypeofVararg, types) && continue
        f = signature.parameters[1].instance
        @test which(f, Tuple{types...}).sig == signature
        source = ext._brm_source_provider(f, Tuple{types...})
        @test source isa ReactiveKernels.TraceableSource
        @test length(source.argument_names) == length(types)
    end
    # The macros build the recorded signature from the formals' written types,
    # outside the method: a destructuring formal has no name to bind, and a
    # `where` clause's type variables are not defined there.
    @test_throws "not a plain positional formal" BRM._brm_source_formals(:(f((a, b)) = a))
    @test_throws "`where` clause" BRM._brm_definition_call(:(f(x::T) where {T} = x))
end

@testset "both recorded cell Dirichlet densities agree with Julia" begin
    ext = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
    f = BRM._brm_cell_dirichlet_logpdf
    w = [0.2, 0.3, 0.5]
    for args in ((3, 1.5), ([0.8, 1.5, 2.0],))
        expected = logpdf(Dirichlet(args...), w)
        @test which(f, typeof((w, args...))).module === BRM
        @test f(w, args...) ≈ expected
        # RK's emitters get the source of the method this call selects.
        source = ext._brm_source_provider(f, typeof((w, args...)))
        @test source isa ReactiveKernels.TraceableSource
        @test length(source.argument_names) == 1 + length(args)
    end
end

# The data entry computes the fitted count, innovation rows, observation
# positions and sorted labels. A single fitted week has one empty row.
using Test, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels
using ReactiveKernelsCpp, ReactiveKernelsJAX

const BRM = BayesianRegressionModels
const weekly = @brm begin
    mu ~ 0 + rw(week)
    sd(mu, rw(week)) = 0.3
    y .~ Normal.(mu, 1.0)
end

@testset "weekly walk preparation from raw labels" begin
    cases = (
        ([1, 1, 2, 2], (; n=2, rows=[[1]], position=[1, 1, 2, 2], labels=[1, 2])),
        ([4, 4], (; n=1, rows=[Int[]], position=[1, 1], labels=[4])),
        ([12, 3, 7, 3, 12], (; n=3, rows=[[1, 2]], position=[3, 1, 2, 1, 3], labels=[3, 7, 12])),
    )
    prepare_data = sampler = data_source = nothing
    fields = roles = nothing
    for (week, expected) in cases
        y = Float64.(eachindex(week))
        rk = RKBRMI(weekly((; week, y)))
        plan = rk_bound_plan(rk)
        raw = entry_data(plan; derived=false)
        full = entry_data(plan)
        @test raw == (; week, week_fit=week, y)
        before = deepcopy(raw)
        data = cpp_entry(rk.model, plan; want=:data, name=:week_data)
        # Reuse one program across counts, sizes and label orders.
        if isnothing(prepare_data)
            # Innovation rows need not be second. The data entry follows the
            # plan's field order, which changed in ReactiveKernelsPPL 0.2.150.
            # Identify the four distinct values by name once, then keep those
            # names for the other data sets and the replay.
            fields = Tuple(k for k in keys(full) if !haskey(raw, k))
            @test length(fields) == length(expected)
            roles = map(value -> only(k for k in fields if full[k] == value), expected)
            prepare_data = prepare(entry_kernel(rk.model, plan; want=:data))
            sampler = prepare(entry_kernel(rk.model, plan; want=:sampler))
            data_source = data.source
            @test occursin("week_data", cpp_header(data))
            # Bind the complete record, including the nested innovation rows.
            target = cpp_entry(rk.model, plan; want=:sampler, name=:week_sampler,
                gradient=:unconstrained)
            entries = [data, target]
            r = cpp_r_bindings(entries)
            wasm = cpp_wasm_bindings(entries)
            for name in ("week_data", "week_sampler")
                @test occursin("rk_r_" * name, r)
                @test occursin(name, wasm.c)
                @test occursin(name, wasm.js)
            end
            @test occursin("week_sampler_gradient", cpp_header(target))
            # JAX also reads the registered methods. No derived input should
            # have to come from Julia, including the per-row lookup.
            src = ReactiveKernelsPPL.jax_source(rk.model, plan)
            @test occursin("UNTRANSLATED = {}", src.text)
            prep = only(f for f in src.functions if f.name == "prepare_data")
            @test Set(Symbol(first(i)) for i in prep.inputs) == Set(keys(raw))
        else
            @test data.source == data_source
        end
        derived = NamedTuple{fields}(prepare_data(raw))
        @test map(k -> derived[k], roles) == expected
        @test derived[roles.rows] isa Vector{Vector{Int}}
        inputs = merge(raw, derived)
        @test inputs == full
        (; n, position) = expected
        z = 0.1 .* collect(1:(n - 1))
        path = [0.0; cumsum(0.3 .* z)]
        @test sampler(z, inputs) ≈ sum(logpdf.(Normal(), z)) +
            sum(logpdf.(Normal(), y .- path[position]))
        @test raw == before
    end
    # Replay keeps all fitted weeks, even if a week has no observations.
    replay = (; week=[12, 3, 12], week_fit=[12, 3, 7, 3, 12], y=[1., 2., 3.])
    derived = NamedTuple{fields}(prepare_data(replay))
    @test map(k -> derived[k], roles) ==
        (; n=3, rows=[[1, 2]], position=[3, 1, 3], labels=[3, 7, 12])
end

@testset "the provider matches the methods selected for integer weeks" begin
    ext = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
    for (f, types) in ((BRM.brm_fit_levels, Tuple{Vector{Int}}),
                       (BRM._brm_sorted_labels, Tuple{Vector{Int}}),
                       (BRM._brm_walk_position, Tuple{Vector{Int}, Int}),
                       (BRM.brm_walk_rows, Tuple{Int, Int}))
        @test ext._brm_source_provider(f, types) isa ReactiveKernels.TraceableSource
    end
end

@testset "shared walk helpers" begin
    @test BRM.brm_walk_rows(2, 3) == [[1, 3, 5], [2, 4, 6]]
    @test BRM.brm_walk_rows(2, 0) == [Int[], Int[]]
    @test_throws ArgumentError BRM.brm_walk_rows(1, -1)
    # A replay can miss inside the fitted range or beyond its last label.
    for value in (5, 13)
        @test_throws "not a fitted group or step" BRM._brm_walk_position([3, 7, 12], value)
    end
end

# Exercise the same row construction with a runtime group count, as in cdar.
@kernel group_rows(groups::Int64, steps::Int64, group::Int64) = begin
    rows = BayesianRegressionModels.brm_walk_rows(groups, steps)
    row = rows[group]
end
@testset "C++ reads one group's innovation indices" begin
    entry = cpp_entry(group_rows; have=(:groups, :steps, :group), want=:row, name=:row_values)
    @test occursin("row_values", cpp_header(entry))
    @test occursin("row_values", cpp_r_bindings(entry))
    wasm = cpp_wasm_bindings(entry)
    @test occursin("row_values", wasm.c)
    @test occursin("row_values", wasm.js)
end

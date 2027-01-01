# test/rk_fitted_state_versions.jl — a fitted state exported by an earlier BRM
# replays on this one when an emission change only rewrote how the program reads
# (snag `simulator-bundle-fa889214`: a downstream simulator's saved fits stopped loading).
#
# A data-free replay (`RKBRMI(builder(design), state)`) compares the program the
# state stored with the program this BRM emits for the design, statement by
# statement: the fit's draws apply only where the program is the fit's. The
# stored text is the exporting BRM's, so an emission change that only rewrote a
# statement's spelling refused every state exported before it, with an error
# that blamed the design. 0.2.270 passes a ragged join's columns as one tuple
# (`brm_ragged_rows(names, group, cell, (a,))` for `…, cell, a)`), which refused
# every state of a model with a grouped read exported by 0.2.269 or earlier.
# `_rk_stored_statement` (src/rk_reprocess.jl) writes a stored statement in this
# BRM's form, one rewrite per such change. 0.2.416 made the observation of one
# response array per cell loop over the column that labels the plate's cells
# (`eachindex(subject)` for `eachindex(y)`), which refused every state of a
# model with such a plate exported by 0.2.415 or earlier (snag
# `data-free-replay-5d3abb2c`). No statement names that column, so
# `_rk_stored_program` reads it from the program this BRM emits. A ragged join
# whose predictor reads a column twice wrote that column twice; it is written
# once from 0.3.0.
#
# `test/fitted_state_programs/<version>.txt` holds the fitted-state program of
# each model of `fitted_state_version_models.jl` as that released version
# exported it: 0.2.264 (before the tuple), 0.2.272 and later ones. Oracle: each,
# rewritten, is this BRM's program, and a state carrying the 0.2.264 program
# replays as this BRM's own export does (bound inputs, coordinates, binder
# inputs, re-export).
#
# 0.2.441 rewrote how smooth terms are written (names, statements per term, one
# graph for any number of axes), which no rewrite of single statements bridges.
# BRM emits the spelling through 0.2.440 again to recognise a state exported in
# it and converts the state (src/rk_smooth_replay.jl), so a program stored
# before 0.2.441 reads as that older spelling: for a model with a smooth term it
# is not this BRM's own program. `test/rk_fitted_state_smooth_terms.jl` replays
# complete older exports of such models.
#
# 0.2.451 states Gaussian group blocks and plain non-centred completions as
# their law and stores BRM's standard overlay beside them (`overlay:`
# statements). The program it samples is the one earlier versions wrote, so a
# program stored before 0.2.451 reads as the non-centred spelling, which BRM
# emits again for it (`_rk_with_noncentred_bodies`). Each later law era
# (`src/rk_law_overlay.jl`) states more block kinds as their law, so a program
# stored in an earlier era reads as that era's spelling (`_RKLawEra`).
#
# 0.3.106 changed what `shrunk` computes: a whole-predictor R2D2 budget now sets
# the scale of the predictor's group block, which a fit sampled before. Its
# programs stored before 0.3.106 are of another model, so their states are
# refused (`REFIT`), and only the group block may differ. `allocated` is the
# same predictor without the group block, and 0.3.14, which first stored it, is
# the last version that stated an R2D2 term above its allocation.
#
# When an emission change fails this test: if it changes only how a statement
# reads, not what the program computes, add its rewrite to
# `_rk_stored_statement` (or, when the statement alone does not say how this BRM
# writes it, to `_rk_stored_program`) and keep the stored files, so states
# exported before it keep replaying. If it changes what the program computes, states exported
# before it must be exported again or the model refitted, and the replay refuses
# them by their first differing statement, naming this version: write the new
# version's file (`BRM_WRITE_FITTED_PROGRAMS=1`), add the changed models to
# `REFIT` with that version, keep the older files for the other models, and say
# so in CHANGELOG.md. A change of what a fitted value
# means that leaves the program text alone bumps `_BRM_FITTED_STATE_FORMAT`.
#
# Run: julia --startup-file=no --project=test test/rk_fitted_state_versions.jl

include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, Distributions, Serialization, Statistics
using ReactiveKernels, ReactiveKernelsPPL
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))
include(joinpath(@__DIR__, "fitted_state_version_models.jl"))
const VM = FittedStateVersionModels
const PROGRAMS = joinpath(@__DIR__, "fitted_state_programs")

get(ENV, "BRM_WRITE_FITTED_PROGRAMS", "") == "1" &&
    println("wrote ", write_fitted_programs(joinpath(PROGRAMS, "$(pkgversion(BRM)).txt")))

const STORED = Dict(VersionNumber(first(splitext(file))) => read_fitted_programs(joinpath(PROGRAMS, file))
    for file in readdir(PROGRAMS) if endswith(file, ".txt"))
const RAGGED = (:flat_pk, :flat_pk_two, :flat_pk_ordered)
# The version from which a model's stored programs are the model it is today.
const REFIT = (shrunk=v"0.3.106",)
refitted(name, version) = version < get(REFIT, name, v"0")
# The first version a model added later is stored for.
const STORED_SINCE = (allocated=v"0.3.14",)

backend(name) = let (build, data) = VM.MODELS[name]
    RKBRMI(build(data))
end
fitted(name) = brm_fitted_state(backend(name))
# `f()` in the spelling this BRM recognises a state of `version` by: from
# 0.2.451, the law era of the `program` that version stored (each era states
# more block kinds as their law, `src/rk_law_overlay.jl`, and BRM reads the
# era off the stored overlay, `_rk_program_law_era`, as its replay does), this
# BRM's own without one; the non-centred bodies through 0.2.450 (before group
# blocks and completions were stated as their law, with the standard overlay
# merged in); or the smooth-term spelling through 0.2.440, which it emits again
# for that.
const SMOOTH_SPELLING = v"0.2.441"
const LAW_SPELLING = v"0.2.451"
spelled(f, version, program=nothing) = version >= LAW_SPELLING ?
    (program === nothing ? f() : BRM._RKLawEra(BRM._rk_program_law_era(program))(f)) :
    version >= SMOOTH_SPELLING ? BRM._rk_with_noncentred_bodies(f) :
    BRM._rk_with_legacy_smooth(() -> BRM._rk_with_noncentred_bodies(f))
expected_program(version, name) = spelled(() -> fitted(name).program, version)
# A stored program as this BRM writes it for the model's own program.
stored_program(program, rk) = BRM._rk_stored_program(program, BRM._rk_retained_program(rk))
# The observation of one response array per cell, looping over its response as
# BRM wrote it before 0.2.416.
const CELL_LOOP = v"0.2.416"
response_looped(statement) = startswith(statement,
    "statement: #= line 0 =# @plate(for i = eachindex(y)\n        y[i] .~ ")
# A state as an earlier version exported it: this BRM's export with that
# version's program and optional recorded exporting version (`nothing` for
# states exported before version recording).
function with_program(state, program; version::Union{Nothing,VersionNumber}=nothing)
    fits = copy(state.fits)
    if version === nothing
        delete!(fits, BRM._BRM_FITTED_STATE_VERSION_KEY)
    else
        fits[BRM._BRM_FITTED_STATE_VERSION_KEY] = version
    end
    BRM.BRMFittedState(map(f -> f === :program ? program : f === :fits ? fits :
        getfield(state, f), fieldnames(BRM.BRMFittedState))...)
end
# The rows of the subjects `labels` (renamed to `as`) of a grouped-read design.
function subjects(data, labels; as=labels)
    rename = Dict(zip(labels, as))
    unit, dose, obs = (findall(in(labels), data[by]) for by in (:subject, :dose_subject, :obs_subject))
    picked = Dict{Symbol,Any}()
    for (name, value) in pairs(data)
        picked[name] = name === :subject ? [rename[s] for s in value[unit]] :
            name === :dose_subject ? [rename[s] for s in value[dose]] :
            name === :obs_subject ? [rename[s] for s in value[obs]] :
            length(value) == length(data.subject) ? value[unit] :
            length(value) == length(data.dose_subject) ? value[dose] : value[obs]
    end
    NamedTuple{keys(data)}(Tuple(picked[name] for name in keys(data)))
end
function refusal(f)
    try
        f(); nothing
    catch e
        e
    end
end

@stestset "a stored program reads as this BRM's" begin
    # Positive control: the released versions are stored, for every model, and
    # the model with a smooth term has two spellings.
    @test issubset((v"0.2.264", v"0.2.272", SMOOTH_SPELLING, LAW_SPELLING, v"0.3.14"),
        keys(STORED))
    # Every model is stored by a version whose program is still the model's.
    @test all(name -> any(version -> haskey(STORED[version], name) && !refitted(name, version),
        keys(STORED)), keys(VM.MODELS))
    @test expected_program(v"0.2.272", :smooth) != fitted(:smooth).program
    # A group block is stated as its law from 0.2.451, and its standard overlay
    # is part of the program a state stores; a model without one is unchanged.
    @test expected_program(v"0.2.441", :grouped) != fitted(:grouped).program
    @test expected_program(v"0.2.272", :grouped) == expected_program(v"0.2.441", :grouped)
    @test any(startswith("overlay: "), fitted(:grouped).program)
    @test !any(startswith("overlay: "), expected_program(v"0.2.441", :grouped))
    @test expected_program(v"0.2.441", :zscaled) == fitted(:zscaled).program
    # The smooth term's HSGP weights are stated as their law in a later era than
    # the 0.2.451 program's, so that program reads as its own era, not this
    # BRM's own spelling.
    law_smooth = STORED[LAW_SPELLING][:smooth]
    @test BRM._rk_program_law_era(law_smooth) < BRM._RK_LAW_ERA
    @test spelled(() -> fitted(:smooth).program, LAW_SPELLING, law_smooth) !=
        fitted(:smooth).program
    for (version, programs) in STORED
        @test Set(keys(programs)) ==
            Set(name for name in keys(VM.MODELS) if version >= get(STORED_SINCE, name, v"0"))
        for (name, program) in programs
            refitted(name, version) && continue  # refused, the next set
            rk, current = spelled(version, program) do
                rk = backend(name)
                rk, brm_fitted_state(rk).program
            end
            migrated = stored_program(program, rk)
            same = migrated == current
            same || @info "the program $version stored for $name differs" first_difference=something(
                findfirst(i -> get(migrated, i, nothing) != get(current, i, nothing),
                    1:max(length(migrated), length(current))), 0)
            @test same
            # This BRM's own statements are already in its form.
            @test stored_program(current, rk) == current
            # The statement's own rewrites leave only the observation's loop,
            # which the program supplies.
            left = setdiff(map(BRM._rk_stored_statement, program), current)
            @test all(response_looped, left)
            @test length(left) == (name in RAGGED && version < CELL_LOOP)
        end
    end
end

# The fit's draws are of the model it stored. Nothing but the changed block may
# differ, so another change of the emission is still found in these programs.
@stestset "a state stored before its model changed is refused" begin
    build, data = VM.MODELS[:shrunk]
    state = fitted(:shrunk)
    versions = filter(version -> refitted(:shrunk, version) && haskey(STORED[version], :shrunk),
        sort!(collect(keys(STORED))))
    @test issubset((v"0.2.264", v"0.2.272", SMOOTH_SPELLING, LAW_SPELLING), versions)
    starts(lines, prefixes...) = !isempty(lines) &&
        all(line -> any(prefix -> startswith(line, prefix), prefixes), lines)
    for version in versions
        program = STORED[version][:shrunk]
        migrated, current = spelled(version, program) do
            rk = backend(:shrunk)
            stored_program(program, rk), brm_fitted_state(rk).program
        end
        @test starts(setdiff(migrated, current), "definition: brm_group_effects(",
            "statement: b_subject ~ brm_group_effects(", "overlay: b_subject.")
        @test starts(setdiff(current, migrated), "definition: brm_scaled_group_effects(",
            "statement: b_subject_tau = ", "statement: b_subject ~ brm_scaled_group_effects(",
            "overlay: b_subject.")
        e = refusal(() -> RKBRMI(build(data), with_program(state, program)))
        @test e isa BRMReplayError
        @test e.reason === :program_mismatch
        @test e.state_version === nothing
        @test e.current_version == pkgversion(BRM)
        @test !occursin("definition:", e.summary)
        @test startswith(e.fitted, "definition: brm_group_effects(")
        @test startswith(e.replay, "definition: brm_scaled_group_effects(")
        @test occursin("fitted: definition: brm_group_effects(", e.detail)
        @test sprint(showerror, e) == e.message
        @test occursin("changes the fitted RK program, or the fitted state was exported by", e.message)
        @test occursin("fitted: definition: brm_group_effects(", e.message)
        @test occursin("asks to refit this model", e.message)
        # When the state records its exporting version, BRM classifies it as :version_mismatch.
        ev = refusal(() -> RKBRMI(build(data), with_program(state, program; version)))
        @test ev isa BRMReplayError
        @test ev.reason === :version_mismatch
        @test ev.state_version == version
        @test ev.current_version == pkgversion(BRM)
        @test occursin(string(version), ev.summary)
        @test !occursin("definition:", ev.summary)
    end
    # Positive control: this BRM's own state of the model replays.
    @test brm_fitted_state(RKBRMI(build(data), state)).program == state.program
end

@stestset "0.2.264 differs from this BRM only in its ragged joins and its observation's loop" begin
    old = STORED[v"0.2.264"]
    for (name, program) in old
        refitted(name, v"0.2.264") && continue
        current = expected_program(v"0.2.264", name)
        @test length(program) == length(current)
        differing = [stored for (stored, now) in zip(program, current) if stored != now]
        if name in RAGGED
            # Negative control: the stored text is not this BRM's, and every
            # difference is a join's partition, as the earlier helper read it,
            # or the one observation, looping over its response.
            joins = filter(!response_looped, differing)
            @test !isempty(joins)
            @test length(differing) == length(joins) + 1
            @test all(s -> occursin(r"^statement: \w+ = brm_ragged_rows(_ordered|_shared)?\(", s),
                joins)
            @test !any(s -> occursin(r", \([^()]*\)\)$", s), joins)
        else
            @test isempty(differing)
        end
    end
    @test any(s -> occursin("brm_ragged_rows_shared(", s), old[:flat_pk_two])
    @test any(s -> occursin("brm_ragged_rows_ordered(", s), old[:flat_pk_ordered])
end

# This BRM states each name above its first read (ReactiveKernelsPPL 0.2 reads a
# program as Julia does), and the coordinates follow the statements. BRM through
# 0.3.14 stated an R2D2 term above its allocation. A state stored in that order
# is the same model (`_rk_stored_statement_order`): its program is recognised,
# and its coordinates in the earlier order are refused with the row order that
# carries the stored draws over.
@stestset "a state stored in an earlier statement order" begin
    build, data = VM.MODELS[:allocated]
    state = fitted(:allocated)
    stored = STORED[v"0.3.14"][:allocated]
    current = spelled(() -> fitted(:allocated).program, v"0.3.14", stored)
    @test stored != current && sort(stored) == sort(current)
    restored = RKBRMI(build(data), with_program(state, stored))
    @test BRM._rk_layout_coordinate_names(restored) == state.coordinates
    @test brm_fitted_state(restored).program == state.program
    earlier = BRM.BRMFittedState(map(f -> f === :program ? stored :
        f === :coordinates ? reverse(state.coordinates) : getfield(state, f),
        fieldnames(BRM.BRMFittedState))...)
    err = refusal(() -> RKBRMI(build(data), earlier))
    @test err isa BRMReplayError
    @test err.reason === :version_mismatch
    @test occursin("older statement order", err.summary)
    @test err.fitted !== nothing && err.replay !== nothing
    @test !isempty(err.detail)
    message = sprint(showerror, err)
    @test message == err.message
    @test occursin("coordinates in another order", message)
    @test occursin("order = $(collect(reverse(eachindex(state.coordinates))))", message)
    @test !occursin("resample_groups", message)
end

@stestset "a state exported by 0.2.264 replays as this BRM's own export" begin
    for name in RAGGED
        build, data = VM.MODELS[name]
        state = fitted(name)
        old = with_program(state, STORED[v"0.2.264"][name])
        @test old.program != state.program
        for design in (data, subjects(data, ["s1", "s2"]))
            a, b = RKBRMI(build(design), old), RKBRMI(build(design), state)
            @test isequal(rk_bound_data(a), rk_bound_data(b))
            @test BRM._rk_layout_coordinate_names(a) == state.coordinates
            # Its re-export is this BRM's state.
            @test brm_fitted_state(a).program == state.program
        end
        # New subjects, through the binder of the replayed backend.
        newcomers = subjects(data, ["s1", "s3"]; as=["n1", "n2"])
        a = rk_design_binder(RKBRMI(build(data), old); resample_groups=[:subject])
        b = rk_design_binder(RKBRMI(build(data), state); resample_groups=[:subject])
        @test isequal(a(newcomers), b(newcomers))
        # Without the rewrite it is refused, and the refusal names this BRM.
        e = refusal(() -> BRM._rk_check_replay_program(map(BRM._rk_unlocated_statement, old.program),
            state.program; prefix="RK data-free replay", exported=true))
        @test e isa BRMReplayError
        @test e.reason === :program_mismatch
        @test e.state_version === nothing
        @test e.current_version == pkgversion(BRM)
        @test occursin("changes the fitted RK program, or the fitted state was exported by", e.message)
        @test occursin("($(pkgversion(BRM)))", e.message)
        @test occursin("export the state again from the fit", e.message)
    end
end

@stestset "a ragged join's columns become one tuple" begin
    rewrite = BRM._rk_stored_statement
    @test rewrite("statement: r_2 = brm_ragged_rows([:a, :g, :c, :a], g, c, a)") ==
        "statement: r_2 = brm_ragged_rows([:a, :g, :c, :a], g, c, (a,))"
    @test rewrite("statement: r_3 = brm_ragged_rows_ordered([:a, :g, :c, :o, :a, :b], g, c, o, a, b)") ==
        "statement: r_3 = brm_ragged_rows_ordered([:a, :g, :c, :o, :a, :b], g, c, o, (a, b))"
    @test rewrite("statement: r_4 = brm_ragged_rows_shared(r_2, [:b, :g, :b], g, b)") ==
        "statement: r_4 = brm_ragged_rows_shared(r_2, [:b, :g, :b], g, (b,))"
    @test rewrite("statement: r_5 = brm_ragged_rows([:a, :g, :c], g, c)") ==
        "statement: r_5 = brm_ragged_rows([:a, :g, :c], g, c, ())"
    # A column written once per read of it is written once; the names before
    # the columns' are kept, also where one is a column's.
    @test rewrite("statement: r_6 = brm_ragged_rows([:a, :g, :c, :a, :g, :a], g, c, (a, g, a))") ==
        "statement: r_6 = brm_ragged_rows([:a, :g, :c, :a, :g], g, c, (a, g))"
    @test rewrite("statement: r_7 = brm_ragged_rows_ordered([:m, :g, :c, :o, :a, :a], g, c, o, a, a)") ==
        "statement: r_7 = brm_ragged_rows_ordered([:m, :g, :c, :o, :a], g, c, o, (a,))"
    @test rewrite("statement: r_8 = brm_ragged_rows_shared(r_6, [:m, :g, :a, :b, :a], g, (a, b, a))") ==
        "statement: r_8 = brm_ragged_rows_shared(r_6, [:m, :g, :a, :b], g, (a, b))"
    # This BRM's form, other statements and text that does not parse are kept.
    for kept in ("statement: r_2 = brm_ragged_rows([:a, :g, :c, :a], g, c, (a,))",
            "statement: r_2 = brm_ragged_rows_shared(r_1, [:a, :g, :a], g, (a,))",
            "statement: y_mean = brm_covariate_mean(y_fit)",
            "definition: r = brm_ragged_rows([:a, :g, :c, :a], g, c, a)",
            "statement: r = brm_ragged_rows(")
        @test rewrite(kept) == kept
    end
    # The 0.2.228 rewrite still applies.
    @test rewrite("definition: #= /fleet/job-a/checkout/src/kernels.jl:12 =# ReactiveKernels.@kernel(f(x) = x)") ==
        "definition: #= line 0 =# ReactiveKernels.@kernel(f(x) = x)"
end

# A predictor that reads a column twice, gathered by the cells of a plate. BRM
# wrote the column in the join's partition once per read until it wrote each
# once (snag `builder-exponent-53370bcf`).
@stestset "a state whose join repeats a column replays as this BRM's own export" begin
    build(d) = @brm d begin
        sigma ~ Exponential(1)
        b ~ Normal(0, 1)
        log_rate ~ 1 + t + w + offset(b .* t)
        rows = groups(g => cell)
        @plate for k in eachindex(total)
            total[k] ~ Normal(sum(exp.(log_rate[rows[k]])), sigma)
        end
    end
    data = (; t=[0.1, 0.4, 0.2, 0.9, 0.5], w=[1.0, 0.3, 0.7, 0.2, 0.6], g=[1, 1, 2, 3, 3],
        cell=[1, 2, 3], total=[2.1, 1.3, 2.9])
    state = brm_fitted_state(RKBRMI(build(data)))
    once, twice = "brm_ragged_rows([:log_rate, :g, :cell, :t, :w], g, cell, (t, w))",
        "brm_ragged_rows([:log_rate, :g, :cell, :t, :w, :t], g, cell, (t, w, t))"
    @test count(contains(once), state.program) == 1
    old = with_program(state, map(text -> replace(text, once => twice), state.program))
    @test old.program != state.program
    a, b = RKBRMI(build(data), old), RKBRMI(build(data), state)
    @test isequal(rk_bound_data(a), rk_bound_data(b))
    @test brm_fitted_state(a).program == state.program
end

@stestset "a stored program that differs in what it computes is still refused" begin
    build, data = VM.MODELS[:zscaled]
    state = fitted(:zscaled)
    program = copy(state.program)
    k = findfirst(startswith("statement: "), program)
    program[k] *= " # another law"
    changed = with_program(state, program)
    e = refusal(() -> RKBRMI(build(data), changed))
    @test e isa BRMReplayError
    @test e.reason === :program_mismatch
    @test e.state_version === nothing
    @test e.current_version == pkgversion(BRM)
    @test !occursin("# another law", e.summary)
    @test occursin("# another law", e.fitted)
    @test occursin("# another law", e.detail)
    @test sprint(showerror, e) == e.message
    @test occursin("RK data-free replay: the new data changes the fitted RK program", e.message)
    @test occursin("# another law", e.message)
    @test occursin("BayesianRegressionModels version that emits this model differently from this one ($(pkgversion(BRM)))", e.message)
    # `reprocess` on the training fit keeps its own advice and classifies as :data_mismatch.
    e = refusal(() -> BRM._rk_check_replay_program(["statement: a"], ["statement: b"]; prefix="RK reprocess"))
    @test e isa BRMReplayError
    @test e.reason === :data_mismatch
    @test e.state_version === nothing
    @test e.fitted == "statement: a" && e.replay == "statement: b"
    @test sprint(showerror, e) == e.message
    @test occursin("rebuild with `freeze_constants=false`", e.message)
    @test !occursin("exported by", e.message)
end

@stestset "BRMReplayError separates reason, summary, diff and versions" begin
    build, data = VM.MODELS[:zscaled]
    rk = backend(:zscaled)
    state = brm_fitted_state(rk)
    # Newly exported format-2 states record the exporting BRM version without changing
    # the struct layout, and preserve it across Serialization.
    @test state.fits[BRM._BRM_FITTED_STATE_VERSION_KEY] == pkgversion(BRM)
    @test BRM._rk_fitted_state_version(state) == pkgversion(BRM)
    io = IOBuffer()
    serialize(io, state)
    roundtripped = deserialize(seekstart(io))
    @test BRM._rk_fitted_state_version(roundtripped) == pkgversion(BRM)
    @test !occursin("1 planner fit", sprint(show, state)) ||
        count(k -> first(k) !== :brm_version, keys(state.fits)) == 1

    # 1. Unsupported format -> :version_mismatch, no pairwise diff.
    old_fmt = BRM.BRMFittedState(map(f -> f === :format ? 1 : getfield(state, f),
        fieldnames(BRM.BRMFittedState))...)
    e_fmt = refusal(() -> RKBRMI(build(data), old_fmt))
    @test e_fmt isa BRMReplayError
    @test e_fmt.reason === :version_mismatch
    @test e_fmt.fitted === nothing && e_fmt.replay === nothing && isempty(e_fmt.detail)
    @test e_fmt.state_version == pkgversion(BRM)
    @test e_fmt.current_version == pkgversion(BRM)
    @test occursin("format 1", e_fmt.summary)
    @test occursin("format-1 fitted state", sprint(showerror, e_fmt))

    # 2. Different model declaration -> :model_mismatch, short summary without model text.
    other_build, _ = VM.MODELS[:grouped]
    e_mod = refusal(() -> RKBRMI(other_build(VM.MODELS[:grouped][2]), state))
    @test e_mod isa BRMReplayError
    @test e_mod.reason === :model_mismatch
    @test e_mod.fitted == state.declaration
    @test e_mod.replay !== nothing && e_mod.replay != e_mod.fitted
    @test !occursin("zscale", e_mod.summary)
    @test occursin("different model", e_mod.summary)
    @test occursin("exported from another model", sprint(showerror, e_mod))

    # 3. Missing component prior input -> :version_mismatch.
    e_prior_missing = refusal(() -> BRM._rk_check_replay_program(
        ["statement: a"], ["statement: a", "component prior input: m.x = 1.0"];
        prefix="RK data-free replay", exported=true, state_version=nothing))
    @test e_prior_missing isa BRMReplayError
    @test e_prior_missing.reason === :version_mismatch
    @test e_prior_missing.state_version === nothing
    @test e_prior_missing.current_version == pkgversion(BRM)
    @test occursin("component prior input", e_prior_missing.summary)
    @test !occursin("First difference", e_prior_missing.summary)
    @test occursin("saved program lacks a component prior input", sprint(showerror, e_prior_missing))

    # 4. Value-only change in component prior input -> :data_mismatch even without state_version.
    e_prior_val = refusal(() -> BRM._rk_check_replay_program(
        ["statement: a", "component prior input: m.x = 1.0"],
        ["statement: a", "component prior input: m.x = 2.0"];
        prefix="RK data-free replay", exported=true, state_version=nothing))
    @test e_prior_val isa BRMReplayError
    @test e_prior_val.reason === :data_mismatch
    @test e_prior_val.fitted == "component prior input: m.x = 1.0"
    @test e_prior_val.replay == "component prior input: m.x = 2.0"
    @test !occursin("m.x", e_prior_val.summary)

    # 5. Same-version state with changed prior array input AND same-version state
    #    whose emitted statement differs -> :data_mismatch; live reprocess throws
    #    BRMReplayError(:data_mismatch) with state_version === nothing too.
    extent_build = @brm begin
        a ~ Normal(sum(axis), 1)
        y .~ Normal.(x .+ a, 1)
    end
    train_ext = (; axis=[1.0, 2.0], x=[0.0, 1.0], y=[0.1, 0.3])
    changed_ext = (; axis=[1.0, 3.0], x=[0.0, 1.0], y=[0.1, 0.3])
    fit_ext = RKBRMI(extent_build(train_ext))
    st_ext = brm_fitted_state(fit_ext)
    e_same = refusal(() -> RKBRMI(extent_build(changed_ext), st_ext))
    @test e_same isa BRMReplayError
    @test e_same.reason === :data_mismatch
    @test e_same.state_version == pkgversion(BRM)
    @test e_same.current_version == pkgversion(BRM)
    @test !occursin("Normal(", e_same.summary)
    @test e_same.fitted !== nothing && e_same.replay !== nothing && e_same.fitted != e_same.replay
    e_live = refusal(() -> reprocess(fit_ext, changed_ext))
    @test e_live isa BRMReplayError
    @test e_live.reason === :data_mismatch
    @test e_live.state_version === nothing
    @test e_live.current_version == pkgversion(BRM)
    @test occursin("freeze_constants=false", sprint(showerror, e_live))
    # Same-version state whose emitted code line itself differs -> :data_mismatch.
    same_ver_prog = copy(state.program)
    ks = findfirst(startswith("statement: "), same_ver_prog)
    same_ver_prog[ks] *= " # same-version diff"
    e_same_code = refusal(() -> RKBRMI(build(data), with_program(state, same_ver_prog; version=pkgversion(BRM))))
    @test e_same_code isa BRMReplayError
    @test e_same_code.reason === :data_mismatch
    @test e_same_code.state_version == pkgversion(BRM)
    @test e_same_code.current_version == pkgversion(BRM)
    @test !occursin("# same-version diff", e_same_code.summary)
    @test occursin("# same-version diff", e_same_code.fitted)

    # 6. Named scalar prior input change -> :data_mismatch on both stored-state and live replay.
    prior_build = @brm begin
        sigma ~ Exponential(prior_scale)
        mu ~ 1 + x
        y .~ Normal.(mu, sigma)
    end
    pt = (; x=[-1.0, 0.0, 1.0], y=[0.1, 0.2, 0.3], prior_scale=1.5)
    pc = merge(pt, (; prior_scale=3.0))
    fit_p = RKBRMI(prior_build(pt))
    st_p = brm_fitted_state(fit_p)
    for (err, expected_sv) in ((refusal(() -> RKBRMI(prior_build(pc), st_p)), pkgversion(BRM)),
                               (refusal(() -> reprocess(fit_p, pc)), nothing))
        @test err isa BRMReplayError
        @test err.reason === :data_mismatch
        @test err.state_version == expected_sv
        @test err.fitted == "prior input: prior_scale = 1.5"
        @test err.replay == "prior input: prior_scale = 3.0"
        @test !occursin("prior_scale", err.summary)
    end

    # 7. New data changing coordinate count -> :data_mismatch on both stored-state and live replay.
    vec_build = @brm begin
        z[1:n] .~ Normal.(0, 1)
        y .~ Normal.(z[idx], 1)
    end
    vt = (; n=2, idx=[1, 2], y=[0.1, 0.2])
    vc = (; n=3, idx=[1, 2, 3], y=[0.1, 0.2, 0.3])
    fit_v = RKBRMI(vec_build(vt))
    st_v = brm_fitted_state(fit_v)
    for (err, expected_sv) in ((refusal(() -> RKBRMI(vec_build(vc), st_v)), pkgversion(BRM)),
                               (refusal(() -> reprocess(fit_v, vc)), nothing))
        @test err isa BRMReplayError
        @test err.reason === :data_mismatch
        @test err.state_version == expected_sv
        @test occursin("fitted coordinates", err.summary)
        @test occursin("2 fitted coordinates, 3 on the replay", err.detail)
    end
end

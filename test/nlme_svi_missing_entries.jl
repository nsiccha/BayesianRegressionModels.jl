include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
using LinearAlgebra, Random

# Missing entries of `mi(x)` belong to observations. A unit's entry is named by the
# unit and its place among the unit's rows, so slices and windows, which number
# their rows from 1, never pass one observation's estimate to another.
entry_model(d) = @brm d begin
    sigma ~ Exponential(1)
    mu_a ~ 1 + (1 | region)
    mi(a) .~ Normal.(mu_a, 1.0)
    eta ~ 1 + a + (1 | region)
    y .~ Normal.(eta, sigma)
end
function entry_data(rng, gaps; regions=4, rows=4)
    region = repeat(1:regions, inner=rows)
    a = Vector{Union{Missing,Float64}}(randn(rng, regions * rows))
    y = Float64.(a) .+ 0.3 .* randn(rng, regions * rows)
    a[gaps] .= missing
    (; region, a, y)
end
entry_rows(d, keep) = map(v -> v[keep], d)
const ENTRY_QUICK = (; max_iterations=0, ndraws=0, centering=nothing)
is_entry(key) = get(key, :coefficient, nothing) === :missing
unit_entries(state, r) = [k.level => state.units[r].M[j]
    for (j, k) in enumerate(state.units[r].keys) if is_entry(k)]
unit_effects(state, r) = [state.units[r].M[j]
    for (j, k) in enumerate(state.units[r].keys) if !is_entry(k)]

# A fit whose unit factors are set by hand: dense, with a mean of
# `100 unit + position` for every coordinate, correlated or not.
function marked_fit(x; correlation=1.0, kwargs...)
    fit = brm_svi_fit(x; rng=Xoshiro(2), ENTRY_QUICK..., kwargs...)
    q = fit.diagnostics.q
    for i in eachindex(q.M)
        d = length(q.M[i])
        q.M[i] .= (100 * fit.diagnostics.model.view.levels[i]) .+ (1:d)
        root = LowerTriangular([j == k ? 1.0 + 0.1j : 0.2correlation / (j + k) for j in 1:d, k in 1:d])
        q.Λ[i] .= root * root'
        q.U[i] .= root
    end
    fit
end

@stestset "a returning unit's missing entries start fresh on other data" begin
    first_data = entry_data(Xoshiro(1), [2, 7, 9, 12, 15])
    state = brm_svi_checkpoint(marked_fit(entry_model(first_data)))
    @test first.(unit_entries(state, 3)) == [(; unit=3, row=1), (; unit=3, row=4)]
    window(d; kwargs...) = brm_svi_checkpoint(brm_svi_fit(state, entry_model(d);
        rng=Xoshiro(4), max_iterations=0, ndraws=0, kwargs...))
    # The same rows, other rows, another number of them and none: each window runs.
    for gaps in ([2, 7, 9, 12, 15], [3, 6, 10, 11, 16], [1, 2, 3, 13], Int[])
        d = entry_data(Xoshiro(3), gaps)
        if isempty(gaps)
            d = (; d..., a=Vector{Union{Missing,Float64}}(d.a))
            d.a[4] = missing                    # the model needs one missing entry
        end
        next = window(d)
        for r in 1:4
            @test unit_effects(next, r) == unit_effects(state, r)
            @test all(iszero ∘ last, unit_entries(next, r))
            @test length(unit_entries(next, r)) == count(ismissing, d.a[d.region .== r])
            old, new = state.units[r], next.units[r]
            kept, was = findall(!is_entry, new.keys), findall(!is_entry, old.keys)
            fresh = findall(is_entry, new.keys)
            # The effects keep their marginal covariance; the entries have their prior's.
            covariance = inv(new.Λ)
            @test covariance[kept, kept] ≈ inv(old.Λ)[was, was]
            @test covariance[fresh, fresh] ≈ I
            @test all(iszero, covariance[kept, fresh])
        end
    end
    # The checkpoint's own data: the entries are the same observations.
    again = window(first_data)
    for r in 1:4
        @test again.units[r].M == state.units[r].M
        @test again.units[r].Λ == state.units[r].Λ
    end
end

@stestset "a checkpoint that names an entry by its row loads, with fresh entries" begin
    d = entry_data(Xoshiro(1), [2, 7, 9, 12, 15])
    state = brm_svi_checkpoint(marked_fit(entry_model(d)))
    old_key(k, r) = is_entry(k) ? merge(k, (; level=4 * (r - 1) + k.level.row)) : k
    old = deepcopy(state)
    for r in 1:4
        u = Base.structdiff(old.units[r], (; completion_data=nothing))
        old.units[r] = merge(u, (; keys=[old_key(k, r) for k in u.keys],
            semantic=[old_key(k, r) for k in u.semantic]))
    end
    next = @test_logs (:warn, r"earlier BRM version.*4 returning units") match_mode=:any brm_svi_fit(
        old, entry_model(d); rng=Xoshiro(4), max_iterations=0, ndraws=0)
    next = brm_svi_checkpoint(next)
    for r in 1:4
        @test unit_effects(next, r) == unit_effects(state, r)
        @test all(iszero ∘ last, unit_entries(next, r))
    end
    full = RKBRMI(entry_model(d); completions=[:a])
    start = @test_logs (:warn, r"brm_svi_combine.*4 units start from their prior") match_mode=:any brm_svi_combine(
        full, [old])
    @test start isa BRMSVIStart
end

@stestset "slices pass each missing entry its own estimate" begin
    d = entry_data(Xoshiro(5), [7, 15])
    full = RKBRMI(entry_model(d); completions=[:a])
    # Uncorrelated factors: the combination moves a unit's effects to the combined
    # hyperparameters, and an entry correlated with them would move too.
    slice(keep) = brm_svi_checkpoint(marked_fit(RKBRMI(entry_model(entry_rows(d, keep)),
        brm_fitted_state(full); resample_groups=(:region,)); correlation=0))
    region(rs) = in(rs).(d.region)
    entries(start) = Dict(label => [unit.M[p] for (p, k) in enumerate(unit.keys) if is_entry(k)]
        for (label, unit) in start.units)
    held(state, r) = last.(unit_entries(state, r))
    slices = [slice(region(1:1)), slice(region(2:2)), slice(region(3:4))]
    # Region 2's entry is row 3 of its slice, and region 4's row 7 of its own: row 7 of
    # the full data is region 2's.
    start = @test_logs min_level=Base.CoreLogging.Warn brm_svi_combine(full, slices)
    @test entries(start)[2] ≈ held(slices[2], 2) && entries(start)[4] ≈ held(slices[3], 4)
    @test isempty(entries(start)[1]) && isempty(entries(start)[3])
    @test isempty(start.receipt.units.cold) && isempty(start.receipt.units.partial)
    # Two slices that miss the same row number.
    pairs = [slice(region(1:2)), slice(region(3:4))]
    start = brm_svi_combine(full, pairs)
    @test entries(start)[2] ≈ held(pairs[1], 2) && entries(start)[4] ≈ held(pairs[2], 4)
    # A slice without region 2's first row: its entry is in another place, so it is
    # left out, and region 4's is not.
    part = slice(region(1:2) .& (eachindex(d.region) .!= 5))
    start = @test_logs (:warn, r"brm_svi_combine.*1 units start from their prior") match_mode=:any brm_svi_combine(
        full, [part, pairs[2]])
    @test isempty(entries(start)[2]) && entries(start)[4] ≈ held(pairs[2], 4)
    began = brm_svi_checkpoint(brm_svi_fit(full; start, rng=Xoshiro(3), ENTRY_QUICK...))
    @test held(began, 2) == [0.0] && held(began, 4) ≈ held(pairs[2], 4)
end

# Entries that are no unit draws. The law of `b` reads no unit effect, so its entries
# stay centered when the model is passed as it is.
centered_model(d) = @brm d begin
    sigma ~ Exponential(1)
    mi(a) .~ Normal.(0.5, 1.0)
    eta ~ 1 + a + (1 | region)
    y .~ Normal.(eta, sigma)
end
# `a` belongs to devices, which every region reads through an index.
table_model(d) = @brm d begin
    sigma ~ Exponential(1)
    mi(a) .~ Normal.(0.5, 1.0)
    read = a[device]
    eta ~ 1 + read + (1 | region)
    y .~ Normal.(eta, sigma)
end
function table_data(rng, a; regions=4)
    region, device = repeat(1:regions, inner=4), repeat(1:4, outer=regions)
    (; region, device, a, y=randn(rng, 4regions))
end
table_rows(d, regions) = (; map(v -> v[in(regions).(d.region)], (; d.region, d.device, d.y))..., d.a)
# A fit whose global factor is set by hand too: a mean of `base + position`.
function marked_state(x; base=0, kwargs...)
    fit = marked_fit(x; correlation=0, kwargs...)
    fit.diagnostics.q.μ .= base .+ eachindex(fit.diagnostics.q.μ)
    brm_svi_checkpoint(fit)
end
global_entries(state) = [v for (name, v) in zip(state.globals, state.q.μ) if startswith(string(name), "a.")]
replay(model, d, full) = RKBRMI(model(d), brm_fitted_state(full); resample_groups=(:region,))
# The checkpoint as an earlier BRM wrote it: no data recorded, entries named by position.
function earlier(state)
    old = deepcopy(state)
    by_name(key, name) = hasproperty(key, :entry) || hasproperty(key, :column) ? (; coordinate=name) : key
    units = Dict{Any,NamedTuple}(r => merge(u, (; semantic=[by_name(s, get(k, :coordinate, nothing))
        for (s, k) in zip(u.semantic, u.keys)])) for (r, u) in old.units)
    q = merge(old.q, (; keys=[by_name(k, name) for (k, name) in zip(old.q.keys, old.globals)]))
    layout = Base.structdiff(old.layout, (; entries=nothing))
    changed = (; q, units, layout)
    BRMSVIState((get(changed, f, getfield(old, f)) for f in fieldnames(BRMSVIState))...)
end

@stestset "centered entries continue on the same data only" begin
    d = entry_data(Xoshiro(1), [3, 7, 15])
    state = marked_state(centered_model(d))
    window(x) = brm_svi_checkpoint(brm_svi_fit(state, x; rng=Xoshiro(4), max_iterations=0, ndraws=0))
    again = window(centered_model(d))
    @test all(r -> again.units[r].M == state.units[r].M, 1:4)
    # The same gaps, and even the same column, on other observations.
    for other in (entry_data(Xoshiro(3), [3, 7, 15]), (; d..., y=reverse(d.y)))
        message = try window(centered_model(other)); "" catch e; sprint(showerror, e) end
        @test occursin("this window has other data", message)
        @test occursin("completions = (:a,)", message)
    end
    # A checkpoint that cannot tell is refused on any data, and informs no entry.
    @test_throws r"does not record which data" brm_svi_fit(earlier(state), centered_model(d);
        max_iterations=0, ndraws=0)
    start = @test_logs (:warn, r"entries of `a` do not start from slices 1") match_mode=:any brm_svi_combine(
        RKBRMI(centered_model(d)), [earlier(state)])
    @test all(u -> !any(k -> hasproperty(k, :entry), u.keys), values(start.units))
    # What the message says works: unit draws start fresh.
    rk = RKBRMI(centered_model(d); completions=(:a,))
    draws = brm_svi_checkpoint(marked_fit(rk))
    next = brm_svi_checkpoint(brm_svi_fit(draws, centered_model(entry_data(Xoshiro(3), [4, 13]));
        rng=Xoshiro(4), max_iterations=0, ndraws=0))
    @test unit_entries(next, 1) == [(; unit=1, row=4) => 0.0] && isempty(unit_entries(next, 2))
    @test all(r -> unit_effects(next, r) == unit_effects(draws, r), 1:4)
end

@stestset "slices match centered entries by unit and place" begin
    d = entry_data(Xoshiro(5), [3, 6, 8, 15])
    full = RKBRMI(centered_model(d))
    slice(keep) = brm_svi_checkpoint(marked_fit(replay(centered_model, entry_rows(d, keep), full);
        correlation=0))
    region(rs) = in(rs).(d.region)
    place(key) = hasproperty(key, :entry) ? key.level.row : 0
    entries(start, r) = [place(k) => m for (k, m) in zip(start.units[r].keys, start.units[r].M) if place(k) > 0]
    # Region 2's two entries are the first two of its slice, and the second and third of
    # the full data: by position its first would take the second's estimate.
    slices = [slice(region(1:1)), slice(region(2:2)), slice(region(3:4))]
    start = @test_logs min_level=Base.CoreLogging.Warn brm_svi_combine(full, slices)
    held(state, r) = [k.level.row => m for (k, m) in zip(state.units[r].semantic, state.units[r].M)
        if hasproperty(k, :entry)]
    for (r, state) in ((1, slices[1]), (2, slices[2]), (4, slices[3]))
        @test first.(entries(start, r)) == first.(held(state, r))
        @test last.(entries(start, r)) ≈ last.(held(state, r))
    end
    @test first.(entries(start, 2)) == [2, 4]
    # A slice with part of region 2's rows, whose gaps are then in other places.
    part = slice(region(1:2) .& (eachindex(d.region) .!= 5))
    start = @test_logs (:warn, r"1 units start from their prior") match_mode=:any brm_svi_combine(
        full, [part, slices[3]])
    @test isempty(entries(start, 2)) && first.(entries(start, 1)) == [3]
end

@stestset "the entries of a table carry over with the table" begin
    table = Union{Missing,Float64}[0.3, missing, missing, -0.8]
    d = table_data(Xoshiro(1), table)
    full = RKBRMI(table_model(d))
    state = marked_state(full)
    window(d) = brm_svi_checkpoint(brm_svi_fit(state, table_model(d); rng=Xoshiro(4),
        max_iterations=0, ndraws=0))
    @test length(global_entries(state)) == 2
    @test global_entries(window(table_data(Xoshiro(3), table))) == global_entries(state)
    for other in (Union{Missing,Float64}[missing, 0.3, -0.8, missing],
            Union{Missing,Float64}[0.4, missing, missing, -0.8])
        @test_throws r"another column `a`.*Pass the same `a` in every window" window(
            table_data(Xoshiro(3), other))
    end
    @test_throws r"does not record which data" brm_svi_fit(earlier(state), table_model(d);
        max_iterations=0, ndraws=0)
    # Slices with the table inform its entries, one with other devices does not.
    whole = [marked_state(replay(table_model, table_rows(d, rs), full); base) for (rs, base) in ((1:2, 10), (3:4, 10))]
    entry(start) = Dict(k => i for (k, i) in zip(start.receipt.globals.coordinates,
        start.receipt.globals.informed) if startswith(string(k), "a."))
    start = @test_logs min_level=Base.CoreLogging.Warn brm_svi_combine(full, whole)
    @test collect(values(entry(start))) == [2, 2]
    two = table_rows(d, 3:4)
    two = map(v -> v[two.device .> 1], (; two.region, two.device, two.y))
    part = marked_state(replay(table_model, (; two..., device=two.device .- 1, a=table[2:4]), full); base=10)
    start = @test_logs (:warn, r"entries of `a` do not start from slices 2") match_mode=:any brm_svi_combine(
        full, [whole[1], part])
    @test collect(values(entry(start))) == [1, 1]
end

@stestset "a unit draw kept among the shared coordinates continues on the same data only" begin
    d = entry_data(Xoshiro(1), [4, 10])
    state = marked_state(entry_model(d); global_coordinates=[Symbol("a.z_mis.1")])
    @test length(global_entries(state)) == 1 && length(unit_entries(state, 3)) == 1
    window(d) = brm_svi_checkpoint(brm_svi_fit(state, entry_model(d); rng=Xoshiro(4),
        max_iterations=0, ndraws=0))
    @test window(d).q.μ == state.q.μ
    message = try window(entry_data(Xoshiro(3), [4, 10])); "" catch e; sprint(showerror, e) end
    @test occursin("this window has other data", message)
    @test occursin("shared coordinates of this fit", message)
    @test !occursin("completions", message)
end

@stestset "a group with several missing shares names each free entry" begin
    d = (; region=repeat(1:2, inner=4), x=Union{Missing,Float64}[missing, missing, missing, 1.0,
            2.0, missing, missing, missing], part=repeat(1:2, inner=4), parts=[1, 2], total=[6.0, 9.0],
        y=[0.1, 0.4, 0.2, 0.0, 0.7, 0.5, 0.9, 0.6])
    rk = RKBRMI((@brm d begin
        mu ~ 1 + (1 | region)
        rows = groups(part => parts)
        mi(x)::shares(total, rows) .~ LogNormal.(mu, 0.5)
        lx = log.(x)
        y .~ Normal.(lx, 0.5)
    end); completions=:noncentered)
    view = brm_nlme_view(rk)
    keys = [k for margins in view.subject_margins for k in margins if k.coefficient === :shares]
    @test [k.level for k in keys] ==
        [(; unit, group=1, entry) for unit in 1:2 for entry in 1:2]
    @test brm_svi_fit(rk; ENTRY_QUICK...) isa NamedTuple
end

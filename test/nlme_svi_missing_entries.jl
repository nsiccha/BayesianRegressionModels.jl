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

# What a device runner reads from and writes to a minibatch SVI run by name
# (src/nlme_svi_device_state.jl): one unit's factor, the state out and in, the
# iterate histories, the controls and scale rule among the problem's fields, and
# the bound records. Most of it runs on an analytic toy target. The last sets
# build one small model.
#
# RUN: julia --project=test test/nlme_svi_device_state.jl [testset-filter...]
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, LinearAlgebra, Random
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, DifferentiationInterface
include(joinpath(@__DIR__, "testset_filter.jl"))
include(joinpath(@__DIR__, "nlme_svi_fixture.jl"))
const BRM = BayesianRegressionModels

# Seven units over four globals. Under `unit_dense_limit=2` units 1, 2 and 5 have
# structured factors, units 3, 4 and 6 dense ones, and unit 7 has no coordinates.
# Units 1 and 2 alone read global 3 and unit 5 alone reads global 4, so at batch
# size 2 both step on reader sites.
struct ToyUnits
    globals::Vector{Int}
    units::Vector{Vector{Int}}
    touched::Vector{Vector{Int}}
    plan::NamedTuple
    plans::Vector{NamedTuple}
    work::Vector{Nothing}
end
function ToyUnits()
    units = [[5, 6, 7], [8, 9, 10], [11, 12], [13, 14], [15, 16, 17], [18, 19], Int[]]
    touched = [[1, 2, 3], [1, 2, 3], [1, 2], [1, 2], [1, 2, 4], [1, 2], [1, 2]]
    plan = (; footprints=[vcat(t, u) for (t, u) in zip(touched, units)])
    ToyUnits(1:4, units, touched, plan, [plan], [nothing])
end
BRM._brm_svi_unit_touched(t::ToyUnits, i) = t.touched[i]
BRM._brm_svi_ladder_names(::ToyUnits) = identity
BRM._brm_svi_global_term(::ToyUnits, g) = (-sum(abs2, g) / 2, -g)
function BRM._brm_svi_unit_term!(gg, gz, t::ToyUnits, i, g, z, plan, work)
    fill!(gg, 0.0)
    r = z .- sum(g[t.touched[i]]) .- 0.1i
    gz .= -(i + 1) .* r
    gg[t.touched[i]] .= (i + 1) * sum(r)
    -(i + 1) * sum(abs2, r) / 2
end

const TOY_GROUPS = [[5, 1, 2], [3, 4, 6], [7]]
toy_controls(; kw...) = BRM._brm_svi_controls(7; batch_size=2, max_iterations=400, lr_global=0.02,
    unit_step=0.1, polish_lr=0.05, window=10, patience=2, min_windows=3, polish_windows=3,
    settle_windows=4, unit_curvature=:orthogonal, kw...)
function toy_run(; seed=1, coupling=true, sites=true, rank=2, c=toy_controls())
    t = ToyUnits()
    q = BRM._brm_svi_params(t, [0.1, -0.2, 0.3, 0.0], rank == 0 ? MeanFieldGlobal() : LowRankGlobal(rank);
        global_scale=0.3, unit_scale=0.5, unit_dense_limit=2, unit_rank=1)
    coupling && ((t, q) = BRM._brm_svi_with_coupling(t, q, LinearCoupling()))
    run = BRM._brm_svi_run(Xoshiro(seed), q, c, t)
    sites || (run.sites = nothing)
    t, run, c
end
function toy_steps!(run, t, c, phase, n)
    for _ in 1:n
        BRM._brm_svi_numerical_step!(run, t, c, phase)
    end
    run
end

# A run that has every part, each number of it distinct: the state functions take
# the run's own centering, which the toy target has no maps for.
function full_run()
    t, run, c = toy_run()
    toy_steps!(run, t, c, :exploring, 5)
    toy_steps!(run, t, c, :settling, 5)
    ncells = [2, 2, 1, 1, 2, 1, 0]
    centering = (; start=0.5, step=0.05, x=[zeros(n) for n in ncells],
        opt=[BRM._BRMSVIAdam(n, 0.05) for n in ncells], positions=[collect(1:n) for n in ncells],
        active=[0])
    q = merge(run.q, (; centering))
    fields = map(n -> n === :q ? q : getfield(run, n), fieldnames(BRM._BRMSVIRun))
    run = BRM._BRMSVIRun(fields...)
    BRM._brm_svi_start_polishing!(run, q, run.iteration)
    next = Ref(0.0)
    fresh!(x) = (for k in eachindex(x)
        x[k] = eltype(x) === Bool ? isodd(k) : (next[] += 1)
    end)
    for f in (run.q, run.average)
        foreach(fresh!, (f.μ, f.ρ, f.Β, f.M..., f.coupling.V...))
        for i in eachindex(f.Λ)
            f.Λ[i] isa Matrix ? foreach(fresh!, (f.Λ[i], f.U[i])) :
                foreach(fresh!, (f.Λ[i].factor.ρ, f.Λ[i].factor.Β))
        end
    end
    foreach(fresh!, (run.q.coupling.noise..., run.q.coupling.updates, run.q.centering.x...,
        run.adam.m, run.adam.v, run.unit_entropy, run.averaged_through,
        run.sites.precision..., run.sites.pull..., run.sites.seen, run.sites.precision_sum,
        run.sites.pull_sum))
    for opt in (run.adam, filter(!isnothing, run.q.unit_opt)..., run.q.centering.opt...)
        opt === run.adam || foreach(fresh!, (opt.m, opt.v))
        opt.t, opt.clipped, opt.lr = (next[] += 1), (next[] += 1), (next[] += 1)
    end
    run.entropy_sum = (next[] += 1)
    run
end

# Every number and label below `x` with its path, copied. Two runs are the same
# when these are.
native_leaves(x) = native_leaves!(Dict{String,Any}(), "", x)
function native_leaves!(out, path, x)
    if x isa Union{Number,Symbol,Nothing,AbstractString,AbstractRNG,Type}
        out[path] = deepcopy(x)
    elseif x isa Array && !(eltype(x) <: Number)
        foreach(i -> native_leaves!(out, "$path[$i]", x[i]), eachindex(x))
    elseif x isa Union{Array,BitArray,AbstractRange}
        out[path] = deepcopy(x)
    else
        foreach(n -> native_leaves!(out, isempty(path) ? "$n" : "$path.$n", getfield(x, n)),
            fieldnames(typeof(x)))
    end
    out
end
function changed(a, b)
    x, y = a isa Dict ? a : native_leaves(a), b isa Dict ? b : native_leaves(b)
    Set(k for k in union(keys(x), keys(y)) if !isequal(get(x, k, missing), get(y, k, missing)))
end

# Where each part of the state lives in a run, stated apart from the source.
global_places() = Dict("mean" => "q.μ", "log_scale" => "q.ρ", "loading" => "q.Β",
    "adam.moment" => "adam.m", "adam.variance" => "adam.v", "adam.count" => "adam.t",
    "adam.clipped" => "adam.clipped", "entropy_sum" => "entropy_sum",
    "average.mean" => "average.μ", "average.log_scale" => "average.ρ",
    "average.loading" => "average.Β")
unit_places(i) = Dict("mean" => ["q.M[$i]"],
    "factor.precision" => ["q.Λ[$i]"], "factor.root" => ["q.U[$i]"],
    # One factor behind the precision and the root.
    "factor.log_scale" => ["q.Λ[$i].factor.ρ", "q.U[$i].factor.ρ"],
    "factor.loading" => ["q.Λ[$i].factor.Β", "q.U[$i].factor.Β"],
    "adam.moment" => ["q.unit_opt[$i].m"], "adam.variance" => ["q.unit_opt[$i].v"],
    "adam.count" => ["q.unit_opt[$i].t"], "adam.clipped" => ["q.unit_opt[$i].clipped"],
    "centering.logits" => ["q.centering.x[$i]"],
    "centering.adam.moment" => ["q.centering.opt[$i].m"],
    "centering.adam.variance" => ["q.centering.opt[$i].v"],
    "centering.adam.count" => ["q.centering.opt[$i].t"],
    "centering.adam.rate" => ["q.centering.opt[$i].lr"],
    "coupling.loading" => ["q.coupling.V[$i]"], "coupling.noise" => ["q.coupling.noise[$i]"],
    "coupling.updates" => ["q.coupling.updates"], "entropy" => ["unit_entropy"],
    "averaged_through" => ["averaged_through"], "average.mean" => ["average.M[$i]"],
    "average.factor.covariance" => ["average.Λ[$i]"],
    "average.factor.log_scale" => ["average.Λ[$i].factor.ρ", "average.U[$i].factor.ρ"],
    "average.factor.loading" => ["average.Λ[$i].factor.Β", "average.U[$i].factor.Β"],
    "average.coupling" => ["average.coupling.V[$i]"])

# The state's own values by path, and the same state with one of them replaced.
state_paths(x, path="") = x isa NamedTuple ?
    reduce(vcat, (state_paths(x[k], isempty(path) ? "$k" : "$path.$k") for k in keys(x)); init=String[]) :
    x === nothing || x isa Bool ? String[] : [path]
function replaced(f, x::NamedTuple, path)
    name, rest = Symbol(first(split(path, "."))), join(split(path, ".")[2:end], ".")
    merge(x, NamedTuple{(name,)}((isempty(rest) ? f(x[name]) : replaced(f, x[name], rest),)))
end
moved(x::AbstractArray{Bool}) = .!x
moved(x) = x .+ 1

@stestset "a unit's factor is plain data for both kinds, in a run, a prior and a view" begin
    _, run, _ = toy_run()
    q = run.q
    rng = Xoshiro(3)
    for i in eachindex(q.Λ)
        if q.Λ[i] isa Matrix
            A = randn(rng, size(q.Λ[i])...)
            q.Λ[i] .= A * A' + I
            q.U[i] .= cholesky(Symmetric(q.Λ[i])).L
        else
            q.Λ[i].factor.ρ .= 0.3 .* randn(rng, 3)
            q.Λ[i].factor.Β .= randn(rng, 3, 1)
        end
    end
    prior = (; q.M, q.Λ, q.U)
    for i in eachindex(q.Λ)
        f = BRM.brm_svi_unit_factor(q, i)
        @test f.structured == (i in (1, 2, 5))
        precision, root = Matrix(q.Λ[i]), Matrix(q.U[i])
        if f.structured
            @test keys(f) == (:structured, :log_scale, :loading)
            @test inv(Diagonal(exp.(2 .* f.log_scale)) + f.loading * f.loading') ≈ precision ≈ root * root'
            @test f.log_scale === q.Λ[i].factor.ρ && f.loading === q.Λ[i].factor.Β
        else
            @test keys(f) == (:structured, :precision, :root)
            @test f.precision === q.Λ[i] && f.root === q.U[i]
            @test f.root * f.root' ≈ f.precision
        end
        @test BRM.brm_svi_unit_factor(prior, i) === f
        # A unit has a dense design exactly when it is not structured and not empty.
        @test (!f.structured && !isempty(f.root)) == BRM._brm_svi_dense_unit(q, i)
    end
    ids = [5, 3, 7]
    group = (; M=view(q.M, ids), Λ=view(q.Λ, ids), U=view(q.U, ids))
    @test all(k -> BRM.brm_svi_unit_factor(group, k) === BRM.brm_svi_unit_factor(q, ids[k]), 1:3)
end

@stestset "the state has the run's parts, and `nothing` where it has none" begin
    run = full_run()
    state = BRM.brm_svi_state(run; groups=TOY_GROUPS)
    @test keys(state) == (:globals, :units, :sites)
    structured, dense, empty = state.units
    # The unit axis is last and follows the order of the group.
    @test structured.mean == stack(run.q.M[[5, 1, 2]])
    @test size(structured.factor.loading) == (3, 1, 3)
    @test structured.factor.loading[:, :, 2] == run.q.Λ[1].factor.Β
    @test structured.adam.moment[:, 1] == run.q.unit_opt[5].m
    @test dense.factor.precision[:, :, 3] == run.q.Λ[6] && dense.factor.root[:, :, 1] == run.q.U[3]
    @test dense.average.factor.covariance[:, :, 2] == run.average.Λ[4]
    @test dense.adam === nothing
    @test structured.coupling.updates == run.q.coupling.updates[[5, 1, 2]]
    @test structured.centering.adam.rate == [run.q.centering.opt[i].lr for i in (5, 1, 2)]
    @test size(empty.mean) == (0, 1) && size(empty.factor.precision) == (0, 0, 1)
    @test empty.adam === empty.coupling === empty.centering === empty.average.coupling === nothing
    @test state.sites.precision == reduce(vcat, run.sites.precision)
    @test state.sites.seen isa Vector{Bool} && state.sites.seen == run.sites.seen
    @test state.globals.average.mean == run.average.μ

    # A plain run: no coupling, sites or average, and a mean-field global factor.
    _, plain, _ = toy_run(; coupling=false, sites=false, rank=0)
    state = BRM.brm_svi_state(plain; groups=TOY_GROUPS)
    @test state.sites === nothing && state.globals.average === nothing
    @test all(u -> u.coupling === u.centering === u.average === nothing, state.units)
    @test size(state.globals.loading) == (4, 0)
    # A coupling from a checkpoint older than its noise scale.
    _, old, _ = toy_run()
    fields = map(n -> n === :q ? merge(old.q, (; coupling=Base.structdiff(old.q.coupling,
        NamedTuple{(:noise, :updates)}))) : getfield(old, n), fieldnames(BRM._BRMSVIRun))
    coupling = BRM.brm_svi_state(BRM._BRMSVIRun(fields...); groups=TOY_GROUPS).units[1].coupling
    @test coupling.noise === coupling.updates === nothing && size(coupling.loading) == (3, 4, 3)
end

@stestset "joining reader sites makes a fresh vector with linear allocation" begin
    joined(rows) = BRM._brm_svi_part(BRM._BRMSVIJoinedPart(rows))
    empty_sites = joined(Vector{Float64}[])
    @test empty_sites isa Vector{Float64} && isempty(empty_sites)
    row = [3.0, 1.0]
    single = joined([row])
    @test single == row && single !== row
    @test joined([Float64[], row, Float64[], [2.0]]) == [3.0, 1.0, 2.0]

    # With one entry per unit, copying each growing prefix would quadruple
    # the allocated bytes when the number of units doubles.
    function join_bytes(n)
        rows = [[Float64(i)] for i in 1:n]
        joined(rows)
        @allocated joined(rows)
    end
    @test join_bytes(1024) < 3 * join_bytes(512)
end

@stestset "out and back in is the identity, and nothing returned is the run's memory" begin
    _, plain, _ = toy_run(; coupling=false, sites=false, rank=0)
    one_kind = let t = ToyUnits()
        q = BRM._brm_svi_params(t, zeros(4), LowRankGlobal(1); global_scale=0.3, unit_scale=0.5)
        # Units of one size, so that the default group fits them.
        same = ToyUnits(t.globals, t.units[3:4], t.touched[3:4], (; footprints=t.plan.footprints[3:4]),
            t.plans, t.work)
        q = merge(q, map(x -> x[3:4], (; q.M, q.Λ, q.U, q.unit_opt)))
        BRM._brm_svi_run(Xoshiro(1), q, toy_controls(), same)
    end
    for (run, options) in ((full_run(), (; groups=TOY_GROUPS)), (plain, (; groups=TOY_GROUPS)),
            (full_run(), (; groups=[[i] for i in 7:-1:1])), (one_kind, (;)))
        before = native_leaves(run)
        state = BRM.brm_svi_state(run; options...)
        # Into the same run, and into one whose every carried number differs.
        @test BRM.brm_svi_set_state!(run, state; options...) === run
        @test isempty(changed(before, run))
        other = deepcopy(run)
        shifted = map(eachindex(state.units)) do k
            foldl((u, path) -> replaced(moved, u, path), state_paths(state.units[k]); init=state.units[k])
        end
        globals = foldl((u, path) -> replaced(moved, u, path), state_paths(state.globals); init=state.globals)
        sites = state.sites === nothing ? nothing :
            foldl((u, path) -> replaced(moved, u, path), state_paths(state.sites); init=state.sites)
        arrays = (other.q.μ, other.adam.m, other.q.M[1])
        BRM.brm_svi_set_state!(other, (; globals, units=shifted, sites); options...)
        @test !isempty(changed(before, other))
        # Writing keeps the run's arrays.
        @test arrays === (other.q.μ, other.adam.m, other.q.M[1])
        BRM.brm_svi_set_state!(other, state; options...)
        @test isempty(changed(before, other))
        # Overwriting everything returned leaves the run alone.
        wipe(x) = x isa NamedTuple ? foreach(wipe, values(x)) :
            x isa AbstractArray ? fill!(x, zero(eltype(x))) : nothing
        foreach(wipe, (state.globals, state.units..., state.sites))
        @test isempty(changed(before, run))
    end
end

@stestset "each part writes its own place in the run and no other" begin
    run = full_run()
    state = BRM.brm_svi_state(run; groups=TOY_GROUPS)
    before = native_leaves(run)
    function places(changes)
        copy = deepcopy(run)
        BRM.brm_svi_set_state!(copy, changes; groups=TOY_GROUPS)
        changed(before, copy)
    end
    @test Set(state_paths(state.globals)) == Set(keys(global_places()))
    for (path, place) in global_places()
        @test places(merge(state, (; globals=replaced(moved, state.globals, path)))) == Set([place])
    end
    reached = Set{String}()
    for k in 1:2, path in state_paths(state.units[k])
        union!(reached, [path])
        units = copy(state.units)
        units[k] = replaced(moved, units[k], path)
        @test places(merge(state, (; units))) ==
            Set(reduce(vcat, unit_places(i)[path] for i in TOY_GROUPS[k]))
    end
    @test reached == Set(keys(unit_places(1)))
    for name in keys(state.sites)
        sites = replaced(moved, state.sites, "$name")
        expected = name in (:precision, :pull) ?
            Set("sites.$name[$i]" for i in 1:7 if !isempty(run.sites.entries[i])) : Set(["sites.$name"])
        @test places(merge(state, (; sites))) == expected
    end
    # One unit of a group, by its place in the group.
    units = copy(state.units)
    units[1] = deepcopy(units[1])
    units[1].mean[2, 3] += 1
    @test places(merge(state, (; units))) == Set(["q.M[2]"])
end

# What the runner keeps in `run` itself, as the docstring of
# `brm_svi_device_runner` lists it.
runner_owned(path) = path in ("iteration", "trace", "unit_gradient_calls", "sampling.visits",
    "sampling.draws") || startswith(path, "rng") || startswith(path, "sampling.stationarity.")

@stestset "a few iterations move nothing outside the state and the runner's own fields" begin
    t, run, c = toy_run()
    whiten(phase) = phase !== :exploring
    for (phase, n) in ((:exploring, 6), (:settling, 6), (:polishing, 12))
        phase === :settling && (run.adam = BRM._brm_svi_adam(run.q, c.polish_lr))
        phase === :polishing && BRM._brm_svi_start_polishing!(run, run.q, run.iteration)
        start = deepcopy(run)
        toy_steps!(run, t, c, phase, n)
        touched = changed(start, run)
        @test length(filter(!runner_owned, touched)) > 10
        state = BRM.brm_svi_state(run; groups=TOY_GROUPS, whiten=whiten(phase))
        BRM.brm_svi_set_state!(start, state; groups=TOY_GROUPS)
        @test all(runner_owned, changed(start, run))
        @test length(start.adam.m) == 16 + (whiten(phase) ? 2 : 0)
    end
end

@stestset "whitened moments gain one entry per rank column, and the run takes them" begin
    t, run, c = toy_run()
    toy_steps!(run, t, c, :exploring, 4)
    before = native_leaves(run)
    n = length(run.adam.m)
    m, v = run.adam.m, run.adam.v
    plain = BRM.brm_svi_state(run; groups=TOY_GROUPS).globals.adam
    state = BRM.brm_svi_state(run; groups=TOY_GROUPS, whiten=true)
    @test length(plain.moment) == length(plain.variance) == n
    @test state.globals.adam.moment == [m; 0; 0] && state.globals.adam.variance == [v; 0; 0]
    @test isempty(changed(before, run))
    BRM.brm_svi_set_state!(run, state; groups=TOY_GROUPS)
    @test changed(before, run) == Set(["adam.m", "adam.v"])
    @test run.adam.m === m && run.adam.v === v && length(m) == length(v) == n + 2
    # Extended moments are returned as they are, with and without `whiten`.
    @test all(w -> BRM.brm_svi_state(run; groups=TOY_GROUPS, whiten=w).globals.adam.moment == m,
        (false, true))
    # The native step on them is the step that extends them itself.
    _, other, _ = toy_run()
    toy_steps!(other, t, c, :exploring, 4)
    @test isempty(changed(toy_steps!(run, t, c, :settling, 1), toy_steps!(other, t, c, :settling, 1)))
    push!(run.adam.m, 0.0)
    @test_throws DimensionMismatch BRM.brm_svi_state(run; groups=TOY_GROUPS)
end

@stestset "groups and values that do not fit the run are refused before anything is written" begin
    run = full_run()
    before = native_leaves(run)
    @test_throws "units 1 and 3 are in one group but differ in shape" BRM.brm_svi_state(run)
    @test_throws "units 5 and 3" BRM.brm_svi_state(run; groups=[[5, 3]])
    @test_throws "unit 1 appears twice" BRM.brm_svi_state(run; groups=[[1, 2], [1]])
    @test_throws "there is no unit 8" BRM.brm_svi_state(run; groups=[[8]])
    @test_throws "is empty" BRM.brm_svi_state(run; groups=[Int[]])
    # Units in no group are left alone.
    part = BRM.brm_svi_state(run; groups=[[4]])
    # Unit 4 has no site entries, but the state still carries every reader.
    @test part.sites.precision == [x for row in run.sites.precision for x in row]
    @test part.sites.pull == [x for row in run.sites.pull for x in row]
    part.units[1].mean .= -1
    copy = deepcopy(run)
    BRM.brm_svi_set_state!(copy, part; groups=[[4]])
    @test changed(before, copy) == Set(["q.M[4]"])

    state = BRM.brm_svi_state(run; groups=TOY_GROUPS)
    # A valid change of the first part beside a bad later one: neither is written.
    state.globals.mean .= 0
    refuse(T, s; groups=TOY_GROUPS) = begin
        @test_throws T BRM.brm_svi_set_state!(run, s; groups)
        @test isempty(changed(before, run))
    end
    unit(k, u) = merge(state, (; units=[j == k ? u : state.units[j] for j in 1:3]))
    u = state.units[1]
    refuse("units[1].mean must be an array of size (3, 3)", unit(1, merge(u, (; mean=u.mean[:, 1:2]))))
    refuse("units[1] must have the fields", unit(1, Base.structdiff(u, NamedTuple{(:entropy,)})))
    refuse("units[1] must have the fields", unit(1, merge(u, (; extra=1))))
    refuse("the run has no units[2].adam", unit(2, merge(state.units[2], (; u.adam))))
    refuse("units[1].coupling must be a named tuple", unit(1, merge(u, (; coupling=nothing))))
    refuse("units[1].factor must have the fields", unit(1, merge(u, (; state.units[2].factor))))
    refuse(DimensionMismatch, merge(state, (; sites=merge(state.sites, (; pull=[1.0])))))
    refuse("2 groups", merge(state, (; units=state.units[1:2])))
    refuse("fields globals, units and sites", Base.structdiff(state, NamedTuple{(:sites,)}))
    short = replaced(x -> x[1:end-1], state.globals, "adam.moment")
    refuse(DimensionMismatch, merge(state, (; globals=short)))
end

# A device runner whose device is a run rebuilt from the state alone: its host
# copy stays behind until BRM synchronizes, as an accelerator's does. Whatever
# the state forgets is stale in the next iteration, and the fit ends elsewhere.
function state_only_steps(run, t, c, groups)
    device = Ref{Any}(nothing)
    function synchronize!(what)
        what === :state && device[] !== nothing || return
        BRM.brm_svi_set_state!(run, device[]; groups)
        device[] = nothing
    end
    record(f!, n, args...) = (h = BRM._BRMSVIIterates(n); f!(h, args...); h.values[:, 1])
    function step!(n, phase)
        whiten = phase !== :exploring
        for _ in 1:n
            device[] === nothing && (device[] = BRM.brm_svi_state(run; groups, whiten))
            work = deepcopy(run)
            BRM.brm_svi_set_state!(work, device[]; groups)
            BRM._brm_svi_numerical_step!(work, t, c, phase)
            device[] = BRM.brm_svi_state(work; groups, whiten)
            run.rng, run.iteration = work.rng, work.iteration
            push!(run.trace, last(work.trace))
            run.unit_gradient_calls = work.unit_gradient_calls
            visited = findall(work.sampling.visits .> run.sampling.visits)
            copyto!(run.sampling.visits, work.sampling.visits)
            copyto!(run.sampling.draws, work.sampling.draws)
            phase === :polishing && continue
            h = run.sampling.stationarity
            BRM.brm_svi_record_iterate!(h.globals,
                record(BRM._brm_svi_record_global!, size(h.globals.values, 1), work.q))
            for i in visited
                BRM.brm_svi_record_iterate!(h.units[i],
                    record(BRM._brm_svi_record_unit!, size(h.units[i].values, 1), work.q, i))
            end
        end
    end
    step!, synchronize!
end

@stestset "a fit advanced through the state alone is the native fit" begin
    for rank in (0, 2)
        t, native, c = toy_run(; rank)
        run = deepcopy(native)
        BRM._brm_svi_fit!(native, t, c; checkpoint_every=7, save=identity)
        step!, synchronize! = state_only_steps(run, t, c, TOY_GROUPS)
        BRM._brm_svi_fit!(run, t, c; checkpoint_every=7, save=identity, (device_step!)=step!, synchronize!)
        stages = BRM._brm_svi_stages(native, c)
        @test stages.exploring > 0 && stages.settling > 0 && stages.polishing > 0
        @test isempty(changed(native, run))
    end
end

@stestset "recording an iterate counts it and thins as BRM's own recording does" begin
    a, b = BRM._BRMSVIIterates(2), BRM._BRMSVIIterates(2)
    for k in 1:2500
        slot = BRM._brm_svi_iterate_slot!(a)
        slot === nothing || (slot .= (k, -k))
        @test BRM.brm_svi_record_iterate!(b, view([0.0 k; 0.0 -k], :, 2)) === b
        k in (1, 511, 512, 513, 1024, 1025, 2500) && @test isequal(a, b)
    end
    @test b.updates == 2500 && b.stride > 1
    before = deepcopy(b)
    @test_throws DimensionMismatch BRM.brm_svi_record_iterate!(b, [1.0])
    @test_throws DimensionMismatch BRM.brm_svi_record_iterate!(b, zeros(3))
    @test isequal(b, before)
end

@stestset "bound records are plain data in a pinned field order" begin
    support = BRM.brm_gmrf_footprint_support([0.0, 1.0, 0.0], [0.0, 0.5, 0.0], [1.0, 1.0, 2.0],
        ["a", "b", "a"], 2)
    @test support isa BRM.BRMBoundRecord && support.geometry isa BRM.BRMBoundRecord
    plain(x) = x isa Union{Number,AbstractString} || x isa AbstractArray && all(plain, x) ||
        x isa Dict && all(p -> all(plain, first(p)) && plain(last(p)), x) ||
        x isa BRM.BRMBoundRecord && all(k -> plain(getfield(x, k)), 1:nfields(x))
    @test plain(support)
    # Generated code reads these by position. A change here is a breaking one.
    @test fieldnames(typeof(support)) == (:geometry, :channels)
    @test fieldnames(typeof(support.geometry)) == (:east, :north, :position_index, :times, :time_ptr,
        :position, :neighbor_ptr, :neighbor, :pattern_ptr, :pattern_states, :geometry_ptr,
        :geometry_position, :lag_ptr, :lag, :item_ptr, :item_position, :item_lag, :neighbors,
        :nchannels, :ncoordinates, :max_items, :max_positions, :max_lags)
end

# One small model with learned centering, structured and dense.
const DEVICE_MODEL = brm_nlme_model(RKBRMI(svi_gauss_model(svi_gauss_data(Xoshiro(5), 6)));
    ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
function model_run(c; unit_dense_limit=64)
    t = BRM._brm_svi_target(DEVICE_MODEL)
    t, q = BRM._brm_svi_initialize(t, nothing, LowRankGlobal(1); start=nothing, inits=nothing,
        global_scale=0.1, unit_scale=1.0, unit_dense_limit)
    t, q = BRM._brm_svi_with_centering(t, q, LearnedCentering(; delay=false))
    t, q = BRM._brm_svi_with_coupling(t, q, LinearCoupling())
    t, BRM._brm_svi_run(Xoshiro(6), q, c, t)
end
model_controls(; kw...) = BRM._brm_svi_controls(6; batch_size=2, max_iterations=200, lr_global=0.02,
    unit_step=0.1, polish_lr=0.05, window=10, patience=2, min_windows=3, polish_windows=3,
    settle_windows=4, kw...)

@stestset "a centred model's fit through the runner's interface is the native fit" begin
    for unit_dense_limit in (64, 0)
        c = model_controls(; unit_curvature=:orthogonal, unit_reoptimize=1)
        t, native = model_run(c; unit_dense_limit)
        run = deepcopy(native)
        BRM._brm_svi_fit!(native, t, c)
        groups = [[1, 3], [2, 4, 5, 6]]
        function runner(advance, problem, run, controls)
            advance(state_only_steps(run, t, controls, groups)...)
            (; device=:gpu, backend=:test, device_name="state only")
        end
        BRM._brm_svi_execute!(runner, t, run, c) do step!, synchronize!
            BRM._brm_svi_fit!(run, t, c; (device_step!)=step!, synchronize!)
        end
        state = BRM.brm_svi_state(run)
        @test only(state.units).centering !== nothing && only(state.units).coupling === nothing
        @test only(state.units).factor.structured == (unit_dense_limit == 0)
        @test any(!iszero, only(state.units).centering.adam.count)
        @test native.polish_start > 0 && isempty(changed(native, run))
    end
end

@stestset "the problem's controls and scale rule are the iteration's and the program's" begin
    legacy = Base.structdiff(model_controls(), NamedTuple{(:unit_curvature, :unit_reoptimize)})
    for c in (model_controls(), model_controls(; unit_curvature=:orthogonal, unit_reoptimize=2), legacy)
        t, run = model_run(c)
        problem = BRM._brm_svi_device_problem(t, run, c)
        for phase in (:exploring, :settling, :polishing), it in (1, 50)
            controls = problem.iteration_controls(run, c, phase, it)
            @test problem.unit_curvature === controls.curvature
            @test problem.unit_reoptimize === controls.reoptimize
        end
        @test problem.adam == (; beta1=run.adam.β1, beta2=run.adam.β2)
        @test problem.coupling.step == 0.5
        @test problem.coupling.rows === run.q.coupling.rows && problem.coupling.columns === run.q.coupling.columns
        plan = t.centering
        @test all(n -> getfield(problem.centering, n) === getfield(plan, n), fieldnames(typeof(plan)))
        @test problem.centering.ncells == length.(run.q.centering.x)
        (; log_scale_floor, log_scale_exact) = problem.centering
        @test log_scale_floor == BRM._ADAPTIVE_HSGP_LOG_SCALE_FLOOR
        @test log_scale_exact == BRM._ADAPTIVE_HSGP_LOG_SCALE_EXACT
        for s in (-400.0, -151.0, -120.0, log_scale_exact, log_scale_exact + 1e-9, -3.0, 2.0)
            floored = s > log_scale_exact ? s : log_scale_floor + log1p(exp(s - log_scale_floor))
            @test floored ≈ BRM._adaptive_hsgp_floor(s) rtol = 1e-14
        end
    end
    t, run = model_run(model_controls())
    uncentred = Base.structdiff(t, NamedTuple{(:centering,)})
    @test BRM._brm_svi_device_problem(uncentred).centering === nothing
end

# test/owned_data.jl: a model holds its own copy of the columns it reads, so a
# column changed in place after building or replaying changes nothing (snag
# `purity-audit-brm-0f61d969`, design decision `0gpakls`).
#
# Before, a query prepared ahead of the change read the new `x` beside the old
# `y`: a likelihood of no data set the caller ever had. The oracle is the
# likelihood Distributions gives on the data as they were.
#
# Run: julia --project=test test/owned_data.jl ["testset name part"]
using Test, BayesianRegressionModels, Distributions, StanBlocks
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels
using SparseArrays: sparse, SparseMatrixCSC
using Statistics: mean, std
import CategoricalArrays as CA
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))

table() = (; x=[1.0, 2.0, 4.0, 7.0], y=[0.5, 1.0, 1.5, 0.2])
const BEFORE = table()
function change!(data)
    data.x .= [10.0, 0.0, -3.0, 2.0]
    data.y .= [5.0, 6.0, 7.0, 8.0]
    data
end

const LINE = @brm begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    mu = a .+ b .* x
    y .~ Normal.(mu, 1.0)
end
const STANDARDIZED = @brm begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    center = constant(mean(x))
    spread = constant(std(x))
    mu = a .+ b .* (x .- center) ./ spread
    y .~ Normal.(mu, 1.0)
end
# The fitted transform of a formula term, which `SBBRMI` replays from its fit.
const FORMULA = @brm begin
    mu ~ 1 + standardize(x)
    y .~ Normal.(mu, 1.0)
end
line_loglik(x, y; a=0.7, b=-0.4) = sum(logpdf.(Normal.(a .+ b .* x, 1.0), y))
anchored(x, train) = (x .- mean(train)) ./ std(train)

likelihood(rk) = Base.invokelatest(prepare_query, rk.model, rk_bound_plan(rk), :likelihood)
evaluate(query, rk; a=0.7, b=-0.4) = Base.invokelatest(query,
    Base.invokelatest(unconstrain, rk.model.layout, (; a, b)))

@stestset "RKBRMI: a change after building reaches no query" begin
    for build in (LINE, brm(LINE.source; mod=@__MODULE__))
        data = table()
        rk = RKBRMI(build(data))
        prepared = likelihood(rk)
        @test evaluate(prepared, rk) ≈ line_loglik(BEFORE.x, BEFORE.y)
        change!(data)
        @test evaluate(prepared, rk) ≈ line_loglik(BEFORE.x, BEFORE.y)
        @test evaluate(likelihood(rk), rk) ≈ line_loglik(BEFORE.x, BEFORE.y)
        # Nothing was bound yet when the data changed.
        data = table()
        late = RKBRMI(build(data))
        change!(data)
        @test evaluate(likelihood(late), late) ≈ line_loglik(BEFORE.x, BEFORE.y)
        # A model built after the change reads the changed data.
        fresh = RKBRMI(build(data))
        @test evaluate(likelihood(fresh), fresh) ≈ line_loglik(data.x, data.y)
    end
end

@stestset "@brm data begin … end copies too" begin
    data = table()
    baked = @brm data begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        mu = a .+ b .* x
        y .~ Normal.(mu, 1.0)
    end
    change!(data)
    @test rk_bound_data(RKBRMI(baked)).x == BEFORE.x
    @test rk_bound_data(RKBRMI(baked)).y == BEFORE.y
end

@stestset "the caller's data are read only" begin
    data = table()
    rk = RKBRMI(STANDARDIZED(data))
    evaluate(likelihood(rk), rk)
    likelihood(reprocess(rk, data))
    @test data == BEFORE
end

@stestset "RKBRMI: a frozen replay keeps the fit's preprocessing and its own rows" begin
    data = table()
    rk = RKBRMI(STANDARDIZED(data))
    design = (; x=[3.0, 5.0], y=[0.1, 0.9])
    saved = deepcopy(design)
    expected = line_loglik(anchored(saved.x, BEFORE.x), saved.y)
    replay = reprocess(rk, design)
    prepared = likelihood(replay)
    @test evaluate(prepared, replay) ≈ expected
    # The training data change: a later replay still centers on the fit's rows.
    change!(data)
    later = reprocess(rk, design)
    @test evaluate(likelihood(later), later) ≈ expected
    # The design changes: the replays made of it do not.
    unbound = reprocess(rk, design)
    design.x .= [-20.0, 30.0]
    design.y .= [9.0, -9.0]
    for (query, backend) in ((prepared, replay), (likelihood(replay), replay),
            (likelihood(unbound), unbound))
        @test evaluate(query, backend) ≈ expected
    end
    # A refit on new data anchors on them, also when they change afterwards.
    refit = reprocess(rk, saved; freeze_constants=false)
    kept = line_loglik(anchored([3.0, 5.0], [3.0, 5.0]), [0.1, 0.9])
    saved.x .= 0.0
    @test evaluate(likelihood(refit), refit) ≈ kept
end

# `brm_smc_update` makes its next target through this replay, not `reprocess`.
@stestset "RKBRMI: the next target of a sampler keeps its own rows" begin
    rk = RKBRMI(STANDARDIZED(table()))
    design = (; x=[3.0, 5.0], y=[0.1, 0.9])
    target = BRM._rk_bridge_replay(rk, design)
    design.x .= [-20.0, 30.0]
    design.y .= [9.0, -9.0]
    @test evaluate(likelihood(target), target) ≈
        line_loglik(anchored([3.0, 5.0], BEFORE.x), [0.1, 0.9])
end

@stestset "RKBRMI: generated draws on a design read the design as it was replayed" begin
    model = @brm begin
        a ~ Normal(0, 1)
        mu = a .+ x
        ynew .~ Normal.(mu, 1.0)
        y .~ Normal.(mu, 1.0)
    end
    rk = RKBRMI(model(table()))
    U = [0.3 -0.2 1.1]
    batch = rk_generated_draws(rk, U; seed=7)
    design = (; x=[3.0, 5.0])
    replay = reprocess(rk, design)
    # The replay binds the completed program on first use, after the change.
    design.x .= [100.0, -100.0]
    @test rk_draw_values(replay, batch, (:mu,)).mu ≈ [a .+ [3.0, 5.0] for a in vec(U)]
    completed = rk_generated_replay(replay, batch).backend
    @test rk_bound_data(completed).x == [3.0, 5.0]
end

@stestset "SBBRMI: stan_data keeps the data a model and a replay were given" begin
    build(data) = SBBRMI(FORMULA(data); mod=@__MODULE__)
    data = table()
    sb = build(data)
    # The oracle is a model of a table nothing changes.
    untouched = build(table())
    fitted = deepcopy(stan_data(untouched))
    @test stan_data(sb) == fitted
    change!(data)
    @test stan_data(sb) == fitted
    @test stan_data(build(data)) != fitted
    design = (; x=[3.0, 5.0], y=[0.1, 0.9])
    expected = deepcopy(stan_data(reprocess(untouched, deepcopy(design))))
    replay = reprocess(sb, design)
    @test stan_data(replay) == expected
    design.x .= 0.0
    design.y .= 0.0
    @test stan_data(replay) == expected
end

@stestset "neither backend hands out the caller's arrays" begin
    data = table()
    model = LINE(data)
    @test rk_bound_data(RKBRMI(model)).y !== data.y
    @test all(v -> v !== data.x && v !== data.y,
        values(stan_data(SBBRMI(model; mod=@__MODULE__))))
end

@brm function shifted(settings)
    shift ~ Normal(settings.center, 1)
    level = settings.offset + shift
    return level
end
const RECORDS = @brm begin
    for item in items
        levels[item.id] ~ shifted(item)
    end
    y .~ Normal.(levels, 1.0)
end
@stestset "records and their fields are copied" begin
    data = (; items=[(id=:a, center=0.0, offset=1.0), (id=:b, center=0.0, offset=-2.0)],
        y=[0.4, -0.3])
    rk = RKBRMI(RECORDS(data))
    U = reshape([0.25, -0.5], :, 1)
    expected = only(rk_draw_values(rk, U, (:levels,)).levels)
    late = RKBRMI(RECORDS(data))
    replay = reprocess(rk, data)
    data.items[1] = (id=:a, center=9.0, offset=50.0)
    for backend in (rk, late, replay)
        @test only(rk_draw_values(backend, U, (:levels,)).levels) == expected
    end
    # The replay reads its records again for the draws of its fit, after the
    # change. Any other read finds the columns the model made of the records.
    completed = rk_generated_replay(replay, rk_generated_draws(rk, U; seed=3)).backend
    @test only(rk_draw_values(completed, U, (:levels,)).levels) == expected
end

@stestset "a copy keeps a column's type and content" begin
    own(x) = getproperty(BRM._brm_owned_data((; x)), :x)
    function check(x)
        copied = own(x)
        @test typeof(copied) === typeof(x)
        @test isequal(copied, x)
        copied
    end
    check([1.0, 2.0])
    check(Union{Missing,Float64}[1.0, 2.0])
    check(Union{Missing,Float64}[1.0, missing])
    check(["a", "b"])
    check(sparse([1.0 0.0; 0.0 2.0]))
    @test own(1:3) === 1:3
    @test own(2.5) === 2.5
    @test own("a") === "a"
    # Declared levels, one that no row has included, in their order.
    g = CA.categorical(["b", "a", "b"]; levels=["c", "b", "a"], ordered=true)
    copied = check(g)
    @test CA.levels(copied) == ["c", "b", "a"] && CA.isordered(copied)
    g[1] = "c"
    @test copied == ["b", "a", "b"]
    # Per-subject arrays: the inner arrays are copied as well.
    for nested in ([[1.0, 2.0], [3.0]], Union{Missing,Vector{Float64}}[[1.0], [2.0, 3.0]],
            AbstractVector{Float64}[[1.0], 2.0:3.0], [[1.0 2.0; 3.0 4.0]], Vector{Float64}[],
            [(; t=[1.0, 2.0], id=:a), (; t=[3.0], id=:b)], [(1, 2), (3, 4)])
        check(nested)
    end
    series = [[1.0, 2.0], [3.0]]
    copied = own(series)
    series[1][1] = 99.0
    @test copied == [[1.0, 2.0], [3.0]]
    records = [(; t=[1.0, 2.0])]
    copied = own(records)
    records[1].t[1] = 99.0
    @test copied[1].t == [1.0, 2.0]
    # A view becomes an array of its own, inside a column too.
    parent_column = [1.0, 2.0, 3.0]
    @test own(view(parent_column, 2:3)) isa Vector{Float64}
    pieces = own([view(parent_column, 1:2), view(parent_column, 3:3)])
    parent_column .= 0.0
    @test pieces isa Vector{Vector{Float64}} && pieces == [[1.0, 2.0], [3.0]]
end

# A table that counts how often each column is read.
struct CountingTable
    columns::NamedTuple
    reads::Dict{Symbol,Int}
end
CountingTable(columns) = CountingTable(columns, Dict{Symbol,Int}())
Base.hasproperty(t::CountingTable, key::Symbol) = haskey(getfield(t, :columns), key)
function Base.getproperty(t::CountingTable, key::Symbol)
    reads = getfield(t, :reads)
    reads[key] = get(reads, key, 0) + 1
    getfield(t, :columns)[key]
end
@stestset "each column the model reads is copied once, and no other" begin
    data = CountingTable((; table()..., unread=[1.0, 2.0, 3.0, 4.0]))
    model = @brm begin
        center = constant(mean(x))
        a ~ Normal(0, 1)
        b ~ Normal(center, 1)
        mu = a .+ b .* x .+ log1p.(abs.(x))
        y .~ Normal.(mu, 1.0)
    end
    model(data)
    @test getfield(data, :reads) == Dict(:x => 1, :y => 1)
end

const WALK = @brm begin
    mu ~ 1 + rw(week)
    y .~ Normal.(mu, 1.0)
end
@stestset "a plan rebuilt on new rows reads one copy of them" begin
    fit = (; week=[1.0, 2.0, 3.0, 4.0], y=[0.5, 1.0, 1.5, 0.2])
    plan = generative_plan(WALK, fit; mod=@__MODULE__)
    design = (; week=[2.0, 3.0], y=[0.1, 0.9])
    # The builder reads the rows, then the walk's fitted grid is applied to them.
    counted = CountingTable(design)
    rebuilt = generative_plan(plan, counted)
    @test getfield(counted, :reads) == Dict(:week => 1, :y => 1)
    expected = deepcopy(rebuilt.data)
    design.week .= [4.0, 1.0]
    design.y .= [9.0, -9.0]
    @test isequal(rebuilt.data, expected)
end

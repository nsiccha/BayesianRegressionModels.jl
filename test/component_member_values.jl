# What a component call computes without returning it, by its `submodel=` address:
# hand calculations on RKBRMI, and the same address on the Stan descriptor.
module ComponentMemberValuesTest
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using ReactiveKernelsDistributionKernels

@brm function probe(entry, signal)
    bias ~ Normal(0, 1)
    if entry.timed
        gain ~ Normal(0, 2)
        trend = gain .* entry.time
        smooth ~ 0 + hsgp(entry.time; k=entry.k, c=1.5)
        curve = trend .+ smooth
    else
        curve = entry.zeros
    end
    @plate for s in eachindex(entry.y)
        picked[s] = signal[s][entry.picks[s]]
        loc[s] = picked[s] .+ bias .+ curve[entry.rows[s]]
        entry.y[s] .~ Normal.(loc[s], entry.scale)
    end
    return (; loc)
end
const builder = @brm begin
    slope ~ Normal(0, 1)
    @plate for s in eachindex(x)
        signal[s] = slope .* x[s]
    end
    for entry in settings
        blocks[entry.id] ~ probe(entry, signal)
    end
end
record(id, timed, k, n) = (; id, timed, k, time=collect(range(0.0, 1.0; length=n)), zeros=zeros(n),
    picks=[[1, 2], [1]], rows=[[1, 2], [n]], y=[[0.1, 0.2], [0.3]], scale=0.7)
# `right` and `left` share one program, `off` has another. Not in key order.
const data = (; x=[[0.5, 1.0], [-0.3, 0.7]],
    settings=[record(:right, true, 4, 5), record(:off, false, 3, 2), record(:left, true, 3, 3)])

points(n) = [0.3 * sin(1.3i + j) for i in 1:n, j in 1:2]
function values_at(rk, names, points)
    read = BRM._rk_value_reader(rk, Tuple(names))
    [read(collect(u)) for u in points]
end

@stestset "Unreturned values of a keyed member" begin
    brmi = builder(data)
    fit = RKBRMI(brmi)
    U = points(length(coordinate_names(fit.model.layout)))
    replay = reprocess(fit, (; data..., settings=reverse(data.settings)))
    fields(entry) = entry.timed ? (:bias, :gain, :trend, :smooth, :curve, :picked, :loc) :
        (:bias, :picked, :loc)
    for rk in (fit, replay)
        slopes = rk_draw_values(rk, U, (:slope,)).slope
        # The address gives the graph value a caller's own reader asks for.
        outputs = Dict((entry.id, name) => brm_output(rk, name; submodel=(:blocks, entry.id))
            for entry in data.settings for name in fields(entry))
        graph = values_at(rk, unique(o.name for o in values(outputs)), eachcol(U))
        for entry in data.settings
            read = rk_draw_values(rk, U, fields(entry); submodel=(:blocks, entry.id))
            for (j, slope) in enumerate(slopes)
                picked = [slope .* data.x[s][entry.picks[s]] for s in eachindex(entry.y)]
                @test read.picked[j] ≈ picked
                curve = entry.timed ? read.gain[j] .* entry.time .+ read.smooth[j] : entry.zeros
                if entry.timed
                    @test read.trend[j] ≈ read.gain[j] .* entry.time
                    @test read.curve[j] ≈ curve
                end
                @test read.loc[j] ≈ [picked[s] .+ read.bias[j] .+ curve[entry.rows[s]]
                    for s in eachindex(entry.y)]
                for name in fields(entry)
                    o = outputs[(entry.id, name)]
                    @test (o.logical, o.kind) == (name, :replayed)
                    @test graph[j][o.name][o.member] == read[name][j]
                end
            end
        end
    end
    # Members of one program share a graph value and own different entries of it.
    left, right = (brm_output(fit, :trend; submodel=(:blocks, key)) for key in (:left, :right))
    @test left.name === right.name && left.member != right.member
    # A declaration the member's settings leave out is refused, with what it has.
    for name in (:trend, :gain, :smooth, :unknown)
        message = "has no graph value `$name`; it has bias"
        @test_throws message brm_output(fit, name; submodel=(:blocks, :off))
        @test_throws message rk_draw_values(fit, U, (name,); submodel=(:blocks, :off))
    end
    @test_throws "the model has no component call" brm_output(fit, :trend; submodel=(:blocks, :other))
    @test_throws "has no `role`" brm_output(fit, :trend; submodel=(:blocks, :left), role=:membership)
end

@stestset "A reader with a member's parameter as its input" begin
    fit = RKBRMI(builder(data))
    u = points(length(coordinate_names(fit.model.layout)))[:, 1]
    gain, trend = (brm_output(fit, name; submodel=(:blocks, :left)) for name in (:gain, :trend))
    bound = BRM.rk_bound_data(fit)
    read = ReactiveKernels.prepare(fit.model.spec;
        have=(:unconstrained, gain.name, keys(bound)...), want=(trend.name,), bound)
    fitted = only(values_at(fit, (gain.name, trend.name), (u,)))
    gains = copy(fitted[gain.name])
    gains[gain.member] = 2.5
    trends = read(u, gains)
    other = brm_output(fit, :trend; submodel=(:blocks, :right))
    @test trends[trend.member] ≈ 2.5 .* data.settings[3].time
    @test trends[other.member] == fitted[other.name][other.member]
end

@stestset "The Stan descriptor takes the same address" begin
    brmi = builder(data)
    fit = RKBRMI(brmi)
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    stan = build_stan(sb, "component-member-values").model
    d = brm_descriptor(sb)
    names = BridgeStan.param_names(stan; include_tp=true)
    U = points(length(coordinate_names(fit.model.layout)))
    transport = brm_coordinate_transport(fit, sb, BridgeStan.param_unc_names(stan))
    constrained = [BridgeStan.param_constrain(stan, brm_rk_point_to_stan(transport, collect(u));
        include_tp=true) for u in eachcol(U)]
    for entry in data.settings
        key = (:blocks, entry.id)
        read = rk_draw_values(fit, U, entry.timed ? (:bias, :gain, :trend, :smooth) : (:bias,);
            submodel=key)
        for (name, draws) in pairs(read)
            at = brm_output_coordinates(d, name, names; submodel=key)
            for (value, point) in zip(draws, constrained)
                @test vcat(value) ≈ point[at]
            end
        end
    end
end

@brm function station(spec, slope)
    offset ~ Normal(slope, 0.3)
    baseline = spec.times .* slope
    shifted = baseline .+ offset
    total = sum(shifted)
    return (; total)
end
const monitoring = @brm begin
    slope ~ Normal(0, 1)
    y .~ Normal.(slope, 1)
    for spec in instruments
        stations[spec.id] ~ station(spec, slope)
    end
end

@stestset "Unreturned values of a member no response reads" begin
    design = (; y=[0.4, 0.6], instruments=[(; id=:west, times=[-1.0]), (; id=:east, times=[1.0, 2.0])])
    fit = RKBRMI(monitoring(design))
    U = [-1.2 0.4]
    batch = rk_generated_draws(fit, U; seed=29)
    for spec in design.instruments
        key = (:stations, spec.id)
        read = rk_draw_values(fit, batch, (:offset, :baseline, :shifted, :total); submodel=key)
        for j in axes(U, 2)
            @test read.baseline[j] ≈ spec.times .* U[1, j]
            @test read.shifted[j] ≈ read.baseline[j] .+ read.offset[j]
            @test read.total[j] ≈ sum(read.shifted[j])
        end
        # Alone, and on other times, from the same draw of `offset`.
        @test rk_draw_values(fit, batch, (:shifted,); submodel=key).shifted == read.shifted
        late = reprocess(fit, merge(design, (; instruments=map(design.instruments) do s
            (; s.id, times=s.times .+ 3)
        end)))
        later = rk_draw_values(late, batch, (:shifted,); submodel=key).shifted
        @test all(later[j] ≈ (spec.times .+ 3) .* U[1, j] .+ read.offset[j] for j in axes(U, 2))
        @test rk_draw_values(fit, U, (:baseline,); submodel=key).baseline == read.baseline
        @test brm_output(fit, :baseline; submodel=key).kind === :replayed
        @test brm_output(fit, :shifted; submodel=key).kind === :generated_quantity
        @test_throws "requires generated draws for shifted" rk_draw_values(fit, U, (:shifted,); submodel=key)
    end
end

# Neither samples anything. `located` returns a value the fit determines.
@brm function lifted(x, b)
    raised = x .+ b
    doubled = 2 .* raised
    return doubled
end
@brm function located(x, b)
    moved = x .+ b
    kept = 3 .* x
    return kept
end
@brm function nesting(x)
    c ~ Normal(0, 1)
    part ~ lifted(x, c)
    scaled = part .* c
    return sum(scaled)
end
const unread = @brm begin
    slope ~ Normal(0, 1)
    y .~ Normal.(slope, 1)
    b ~ Normal(slope, 1)
    up ~ lifted(x, b)
    at ~ located(x, b)
    nest ~ nesting(x)
end

@stestset "Values computed from a parameter no response reads" begin
    fit = RKBRMI(unread((; x=[1.0, 2.0], y=[0.1, 0.2])))
    U = [-1.2 0.4]
    batch = rk_generated_draws(fit, U; seed=3)
    b = rk_draw_values(fit, batch, (:b,)).b
    for (rk, x) in ((fit, [1.0, 2.0]), (reprocess(fit, (; x=[0.5, -1.0, 4.0], y=ones(3))), [0.5, -1.0, 4.0]))
        up = rk_draw_values(rk, batch, (:raised, :doubled); submodel=:up)
        at = rk_draw_values(rk, batch, (:moved, :kept); submodel=:at)
        nest = rk_draw_values(rk, batch, (:c, :part, :scaled); submodel=:nest)
        part = rk_draw_values(rk, batch, (:raised, :doubled); submodel=(:nest, :part))
        for j in axes(U, 2)
            @test up.raised[j] ≈ x .+ b[j]
            @test up.doubled[j] ≈ 2 .* (x .+ b[j])
            @test at.moved[j] ≈ x .+ b[j]
            @test at.kept[j] ≈ 3 .* x
            @test part.raised[j] ≈ x .+ nest.c[j]
            @test part.doubled[j] == nest.part[j]
            @test nest.part[j] ≈ 2 .* part.raised[j]
            @test nest.scaled[j] ≈ nest.part[j] .* nest.c[j]
        end
    end
end

@brm function shift_draw(v)
    offset ~ Normal(0, 1)
    moved = v .+ offset
    twice = 2 .* moved
    return twice
end
# Only a value it does not return reads the response `v`.
@brm function peek(v, x)
    offset ~ Normal(0, 1)
    seen = v .+ offset
    again = seen .* 2
    return offset .* x
end
const simulated = @brm begin
    mu ~ 1 + x
    ya .~ Normal.(mu, 0.5)
    yb .~ Normal.(mu, 0.5)
    yc .~ Normal.(mu, 0.5)
    s ~ shift_draw(yb)
    p ~ peek(yc, x)
    sim = yb .* 1.0
    adjusted = s .* 1.0
end

@stestset "A component that reads a simulated response keeps its recorded draw" begin
    fit = RKBRMI(simulated((; x=[-1.0, 0.0, 1.0, 2.0], ya=[0.1, 0.2, 0.3, 0.4])))
    U = [0.2 0.7; 0.3 -0.5]
    batch = rk_generated_draws(fit, U; seed=7)
    short = reprocess(fit, (; x=[0.1, 0.7, -0.2], ya=ones(3)))
    offset = rk_draw_values(fit, batch, (:offset,); submodel=:s).offset
    @test offset[1] != offset[2]
    for rk in (fit, short)
        read = rk_draw_values(rk, batch, (:sim, :adjusted))
        @test rk_draw_values(rk, batch, (:offset,); submodel=:s).offset == offset
        for j in axes(U, 2)
            @test read.adjusted[j] ≈ 2 .* (read.sim[j] .+ offset[j])
        end
        # What the component computes reads that draw too, also one it does not return.
        moved = rk_draw_values(rk, batch, (:moved,); submodel=:s).moved
        @test all(moved[j] ≈ read.sim[j] .+ offset[j] for j in axes(U, 2))
        # A response that nothing else reads is the same draw in separate reads.
        seen = rk_draw_values(rk, batch, (:seen,); submodel=:p).seen
        again = rk_draw_values(rk, batch, (:again,); submodel=:p).again
        @test again ≈ 2 .* seen
        @test seen[1] != seen[2]
    end
end

@brm function shifted_cell(xs)
    bias ~ Normal(0, 1)
    moved = xs .+ bias
    return (; values=2 .* moved, low=moved .- 1)
end
const celled = @brm begin
    @plate for i in eachindex(y)
        member ~ shifted_cell(x[i])
        y[i] .~ Normal.(member.values .+ member.low, 1)
    end
end
const called = @brm begin
    kin ~ shifted_cell(x)
    y .~ Normal.(kin.values .+ kin.low, 1)
end

# The graph holds the first returned field as the value of the call.
for (title, build, target, data) in (
        ("called once", called, :kin, (; x=[1.0, 2.0], y=[0.1, 0.2])),
        ("called in each cell", celled, :member, (; x=[[1.0, 2.0], [3.0]], y=[[0.1, 0.2], [0.3]])))
    @stestset "Returned and unreturned values of a component $title" begin
        fit = RKBRMI(build(data))
        U = points(length(coordinate_names(fit.model.layout)))
        names = (:bias, :moved, :values, :low)
        read = rk_draw_values(fit, U, names; submodel=target)
        outputs = map(name -> brm_output(fit, name; submodel=target), names)
        @test all(o -> o.member === nothing, outputs)
        graph = values_at(fit, unique(o.name for o in outputs), eachcol(U))
        for (j, u) in enumerate(eachcol(U))
            moved = target === :kin ? data.x .+ only(u) : [xs .+ b for (xs, b) in zip(data.x, u)]
            @test vcat(read.bias[j]) == u
            @test read.moved[j] ≈ moved
            @test read.values[j] ≈ 2 .* moved
            @test read.low[j] ≈ (target === :kin ? moved .- 1 : [m .- 1 for m in moved])
            @test all(graph[j][o.name] == read[name][j] for (name, o) in zip(names, outputs))
        end
    end
end

@brm function inner(x)
    a ~ Normal(0, 1)
    b = a .* x
    return b
end
@brm function outer(x)
    c ~ Normal(0, 1)
    part ~ inner(x)
    scaled = part .* c
    total = scaled .+ c
    return total
end
const once = @brm begin
    left ~ outer(x)
    right ~ inner(x)
    y .~ Normal.(left .+ right, 1)
end

@stestset "Values of components called once and inside one another" begin
    x = [1.0, 2.0]
    fit = RKBRMI(once((; x, y=[0.1, 0.2])))
    U = points(length(coordinate_names(fit.model.layout)))
    outside = rk_draw_values(fit, U, (:c, :scaled); submodel=:left)
    within = rk_draw_values(fit, U, (:a, :b); submodel=(:left, :part))
    @test rk_draw_values(fit, U, (:a, :b); submodel=:part) == within
    beside = rk_draw_values(fit, U, (:a,); submodel=:right)
    for j in axes(U, 2)
        @test within.b[j] ≈ within.a[j] .* x
        @test outside.scaled[j] ≈ within.b[j] .* outside.c[j]
        @test within.a[j] != beside.a[j]
    end
    @test brm_output(fit, :scaled; submodel=:left).member === nothing
    @test_throws "has no graph value `a`" brm_output(fit, :a; submodel=:left)
end
end

# test/rk_activity_roles.jl — RKBRMI emits the whole model and takes each
# site's role from ReactiveKernelsPPL's activity analysis (`authored_roles`):
# a site a likelihood term reads is a sampler coordinate, any other is a
# generated quantity that RKPPL draws after the fit (`prepare_generated`). BRM
# emits no `@generate` block and cuts nothing out of the program.
#
# The declarations BRM states by role (population coefficients on a shared
# design, a shared `|ID|` block) are covered here for the coefficients and in
# test/rk_marginal_ranef.jl for the block. Public synthetic models only.
#
# Run: julia --startup-file=no --project=test test/rk_activity_roles.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random: Xoshiro
using Serialization
using Statistics: mean

module RKActivityRoles
using BayesianRegressionModels, Distributions

const DF = (;
    subject = [1, 1, 2, 2, 3, 3, 4, 4],
    x = [-1.0, 0.5, -0.5, 1.0, 0.0, 1.5, -1.5, 0.25],
    ya = [0.3, 0.9, -0.2, 0.4, 0.1, 1.2, -0.8, 0.0],
    yb = [1.1, 0.7, 0.2, 0.5, -0.3, 0.6, 0.9, 1.4],
    yc = [-0.4, -0.1, 0.8, 0.3, 0.5, 0.2, -0.6, 0.1],
)
const OMIT_B = (; DF.subject, DF.x, DF.ya, DF.yc)

# Three predictors on one design matrix; `nu` is read only by `yb`.
pooled(data) = @brm data begin
    mu1 ~ 1 + x
    mu2 ~ 1 + x
    nu ~ 1 + x
    ya .~ Normal.(mu1, 0.5)
    yb .~ Normal.(nu, 0.5)
    yc .~ Normal.(mu2, 0.5)
end
# The same model without `nu` and its response.
kept(data) = @brm data begin
    mu1 ~ 1 + x
    mu2 ~ 1 + x
    ya .~ Normal.(mu1, 0.5)
    yc .~ Normal.(mu2, 0.5)
end
# Both responses use exactly the same coordinates.
shared(data) = @brm data begin
    mu ~ 1 + x
    ya .~ Normal.(mu, 0.5)
    yb .~ Normal.(mu, 0.5)
end
with_readout(data) = @brm data begin
    mu ~ 1 + x
    ya .~ Normal.(mu, 0.5)
    yb .~ Normal.(mu, 0.5)
    doubled = yb .* 2
end
@brm function shift_draw(v)
    offset ~ Normal(0, 1)
    return v .+ offset
end

with_shift(data) = @brm data begin
    mu ~ 1 + x
    ya .~ Normal.(mu, 0.5)
    yb .~ Normal.(mu, 0.5)
    s ~ shift_draw(yb)
    sim = yb .* 1.0
    adjusted = s .* 1.0
end

# A shared block; `b_loc` is read only by `yb`.
blocked(data) = @brm data begin
    a_loc ~ 1 + x + (1 + x | p | subject)
    b_loc ~ 1 + (1 | p | subject)
    ya .~ Normal.(a_loc, 0.5)
    yb .~ Normal.(b_loc, 0.5)
end
end
const RAR = RKActivityRoles

# What RKPPL's own query draws at each column, with the streams
# `rk_generated_draws` gives the columns.
function rkppl_generated(rk, U, seed)
    query = prepare_generated(rk_bound_plan(rk))
    rng = Xoshiro(seed)
    [query(collect(u), Xoshiro(rand(rng, UInt64))) for u in eachcol(U)]
end

@stestset "an assignment reads the same draw of an omitted response" begin
    fit = RKBRMI(RAR.with_readout(RAR.OMIT_B))
    roles = authored_roles(rk_bound_plan(fit))
    @test :ya in roles.observed
    @test :yb ∉ roles.observed
    @test issubset((:yb, :doubled), roles.generated)
    @test length(coordinate_names(fit.model.layout)) == 2
    law = Normal(0.0, 0.5)
    observed = sum(logpdf.(law, RAR.DF.ya))
    @test BRM._rk_likelihood_reader(fit)(zeros(2)) ≈ observed

    draws = rkppl_generated(fit, zeros(2, 2), 82)
    @test draws[1].yb != draws[2].yb
    for draw in draws
        @test length(draw.yb) == length(RAR.DF.ya)
        @test draw.doubled == draw.yb .* 2
    end

    U = zeros(2, 2)
    batch = rk_generated_draws(fit, U; seed=82)
    mixed = rk_draw_values(fit, batch, (:mu, :doubled))
    @test mixed.doubled == [draw.doubled for draw in draws]
    @test mixed.mu == rk_draw_values(fit, U, (:mu,)).mu
    @test rk_draw_values(fit, batch, (:doubled,)).doubled == mixed.doubled
    @test_throws "generated quantity" rk_draw_values(fit, U, (:doubled,))
    # Supplying the omitted response does not turn it into an observation.
    supplied = reprocess(fit, RAR.DF)
    omitted = reprocess(fit, RAR.OMIT_B)
    @test rk_draw_values(supplied, batch, (:doubled,)) ==
        rk_draw_values(omitted, batch, (:doubled,))
    short = reprocess(fit, (; x=[-0.7, 0.3, 0.5], ya=ones(3)))
    query = prepare_generated(rk_bound_plan(short))
    rng = Xoshiro(82)
    expected = [query(collect(u), Xoshiro(~rand(rng, UInt64))) for u in eachcol(U)]
    @test rk_draw_values(short, batch, (:doubled,)).doubled == [d.doubled for d in expected]
    @test rk_draw_values(fit, batch, (:doubled,)).doubled == mixed.doubled

    full = RKBRMI(RAR.with_readout(RAR.DF))
    @test :yb in authored_roles(rk_bound_plan(full)).observed
    @test BRM._rk_likelihood_reader(full)(zeros(2)) ≈ observed + sum(logpdf.(law, RAR.DF.yb))
    @test only(rk_draw_values(full, zeros(2, 1), (:doubled,)).doubled) == RAR.DF.yb .* 2
end

@stestset "an unmatched optional prior leaves an omitted response in the model" begin
    fit = RKBRMI(@brm RAR.OMIT_B begin
        mu ~ 1 + x
        ya .~ Normal.(mu, 0.5)
        yb .~ Normal.(mu, 0.5)
        optional(simplex(mu, mo1(unused))) ~ Dirichlet(2, 1)
    end)
    @test :yb in authored_roles(rk_bound_plan(fit)).generated
    @test length(coordinate_names(fit.model.layout)) == 2
end

# `w` is a term of `b` alone, and only the omitted `yb` reads `b`. The wildcard
# prior still has that coefficient to reach, and it is the law the coefficient
# is drawn from. Both planning routes, marked `optional` or not.
@stestset "a wildcard prior reaches a predictor only an omitted response reads" begin
    flat = (; x=[-0.5, 0.2, 0.7, 0.1], w=[0.4, -0.3, 0.1, 0.6], ya=[0.1, 0.3, 0.2, 0.5])
    cells = (; subject=[1, 2, 3], x=[-0.5, 0.2, 0.7], w=[0.4, -0.3, 0.1],
        obs_subject=[1, 1, 2, 2, 3, 3], time=[0.2, 0.9, 0.3, 0.8, 0.4, 1.1],
        ya=[[0.1, 0.3], [0.2, 0.5], [0.4, 0.9]])
    formula(prior) = quote
        a ~ 1 + x
        b ~ 0 + w
        $prior
        ya .~ Normal.(a, 0.5)
        yb .~ Normal.(b, 0.5)
    end
    plate(prior) = quote
        a ~ 1 + x
        b ~ 0 + w
        $prior
        rows = groups(obs_subject => subject)
        @plate for i in eachindex(subject)
            ya[i] .~ Normal.(a[i] .* time[rows[i]], 0.5)
            yb[i] .~ Normal.(b[i] .* time[rows[i]], 0.5)
        end
    end
    for (body, data) in ((formula, flat), (plate, cells)),
            prior in (:(optional(effect(:, w)) ~ Normal(2.0, 1.0e-9)),
                :(effect(:, w) ~ Normal(2.0, 1.0e-9)))
        fit = RKBRMI(brm(body(prior); mod=@__MODULE__)(data))
        @test length(coordinate_names(fit.model.layout)) == 2
        batch = rk_generated_draws(fit, zeros(2, 2); seed=82)
        @test all(b -> isapprox(b, 2 .* data.w; atol=1.0e-6),
            rk_draw_values(fit, batch, (:b,)).b)
    end
    # A name no predictor has is still refused unless it is marked `optional`.
    for (body, data) in ((formula, flat), (plate, cells))
        @test_throws "matches no population coefficient" RKBRMI(
            brm(body(:(effect(:, typo) ~ Normal(0, 1))); mod=@__MODULE__)(data))
    end
end

@stestset "one scalar assignment feeds a prior and a broadcast observation" begin
    data = (; x=[1., 2., 6.], ya=[-0.2, 0.5, 0.7])
    function generated(location)
        model = brm(:(begin
            center = mean(x)
            theta ~ Normal(center, 1)
            ya .~ Normal.(theta .* x, 0.5)
            yb .~ Normal.($location, 0.5)
            doubled = yb .* 2
        end); mod=@__MODULE__)
        fit = RKBRMI(model(data))
        @test coordinate_names(fit.model.layout) == [:theta]
        @test issubset((:yb, :doubled), authored_roles(rk_bound_plan(fit)).generated)
        U = reshape([0.2, 0.7], 1, :)
        batch = rk_generated_draws(fit, U; seed=82)
        replay = rk_generated_replay(fit, batch)
        @test :yb in authored_roles(rk_bound_plan(replay.backend)).observed
        @test replay.points == U
        draws = rkppl_generated(fit, U, 82)
        @test all(draw -> draw.doubled == draw.yb .* 2, draws)
        [draw.yb for draw in draws]
    end
    @test generated(:center) == generated(:(mean(x)))
end

# The assignment is evaluated on the response's stand-in while planning. It then
# holds that stand-in as its own column, but is no response the data leave out.
@stestset "an assignment over the groups of an omitted response is drawn with it" begin
    model = @brm begin
        mu ~ 1 + x
        ya .~ Normal.(mu, 0.5)
        @plate for p in groups(subject)
            z[p] .~ Normal.(mu[p], 0.5)
        end
        total = sum.(z)
    end
    fit = RKBRMI(model((; subject=[1, 1, 1, 2, 2], x=[-1.0, 0.5, -0.5, 1.0, 0.0], ya=zeros(5))))
    U = [0.2 0.7; -0.1 0.4]
    batch = rk_generated_draws(fit, U; seed=5)
    draws = rkppl_generated(fit, U, 5)
    @test length.(first(draws).z) == [3, 2]
    @test rk_draw_values(fit, batch, (:total,)).total == [sum.(d.z) for d in draws]
    new = reprocess(fit, (; subject=[1, 2, 2, 3], x=[0.1, 0.3, -0.4, 0.6], ya=zeros(4)))
    query = prepare_generated(rk_bound_plan(new))
    rng = Xoshiro(5)
    expected = [query(collect(u), Xoshiro(~rand(rng, UInt64))) for u in eachcol(U)]
    @test length.(first(expected).z) == [1, 2, 1]
    @test rk_draw_values(new, batch, (:total,)).total == [sum.(d.z) for d in expected]
end

@stestset "a reprocessed response uses its own stream with the same generated offset" begin
    model = @brm begin
        mu ~ 1 + x
        shift ~ Normal(0, 1)
        ya .~ Normal.(mu, 0.5)
        yb .~ Normal.(mu .+ shift, 1.0)
        sim = yb .* 1.0
        plus = yb .+ x
    end
    fit = RKBRMI(model(RAR.OMIT_B))
    U = [0.2 0.7; 0.3 -0.5]
    batch = rk_generated_draws(fit, U; seed=83)
    fields = (:shift, :sim, :plus, :mu)
    train = rk_draw_values(fit, batch, fields)
    direct = rkppl_generated(fit, U, 83)
    @test train.sim == [a.yb for a in direct]
    @test train.shift == [a.shift for a in direct]
    short = [-0.7, 0.3, 0.5]
    previous = nothing
    for x in (short, [0.1, 0.4, -0.5, 0.1], short)
        design = reprocess(fit, (; x, ya=ones(length(x)), yb=fill(4567.0, length(x))))
        replay = rk_draw_values(design, batch, fields)
        @test replay.shift == train.shift
        @test replay.sim == rk_draw_values(design, batch, (:sim,)).sim
        @test replay.mu == rk_draw_values(design, U, (:mu,)).mu
        for k in axes(U, 2)
            @test replay.plus[k] ≈ replay.sim[k] .+ x
            # Reusing the offset's stream makes the first residual the offset itself.
            residual = first(replay.sim[k]) - first(replay.mu[k]) - replay.shift[k]
            @test !(residual ≈ replay.shift[k])
        end
        if x === short
            if !isnothing(previous)
                @test replay == previous
            end
            previous = replay
        end
    end
    @test rk_draw_values(fit, batch, fields) == train
end

@stestset "a mixed read shares both omitted responses and retains the other generated values" begin
    model = @brm begin
        mu ~ 1 + x
        shift ~ Normal(0, 1)
        gain ~ Exponential(1)
        ya .~ Normal.(mu, 0.5)
        yb .~ Normal.(mu .+ shift, 0.5)
        yc .~ Normal.(mu, 1.0)
        offset = 2 * shift
        scaled = gain * shift
        first_sim = yb .* 1.0
        second_sim = yc .* 1.0
        total = first_sim .+ second_sim
        adjusted = gain .* total
    end
    fit = RKBRMI(model((; RAR.DF.x, RAR.DF.ya)))
    U = [0.2 0.7; 0.3 -0.5]
    batch = rk_generated_draws(fit, U; seed=83)
    target = rk_generated_replay(fit, batch).backend
    roles = authored_roles(rk_bound_plan(target))
    @test issubset((:offset, :first_sim, :second_sim, :total), roles.unreached)
    @test issubset((:scaled, :adjusted), roles.generated)
    @test issubset((:offset, :scaled, :first_sim, :second_sim, :total, :adjusted),
        authored_roles(rk_bound_plan(fit)).generated)
    @test generated_dependents(rk_bound_plan(fit), (:yb, :yc)) ==
        [:first_sim, :second_sim, :total, :adjusted]
    expected = rkppl_generated(fit, U, 83)
    fields = (:shift, :gain, :offset, :scaled, :first_sim, :second_sim, :total, :adjusted)
    train = rk_draw_values(fit, batch, fields)
    @test train.first_sim == [d.yb for d in expected]
    @test train.second_sim == [d.yc for d in expected]
    @test train.adjusted == [d.adjusted for d in expected]
    @test train.scaled == [d.gain * d.shift for d in expected]
    @test train.offset == [2 * d.shift for d in expected]
    short = [-0.5, 0.2, 0.9]
    previous = nothing
    for x in (short, [1., 0., -1., 0.], short)
        rows = (; x, ya=zeros(length(x)))
        replay = reprocess(fit, rows)
        provided = reprocess(fit, (; rows..., yb=ones(length(x)), yc=ones(length(x))))
        current = rk_draw_values(replay, batch, fields)
        @test current.shift == train.shift
        @test current.scaled == train.scaled
        @test current.offset == train.offset
        @test current.gain == train.gain
        @test current.adjusted == rk_draw_values(provided, batch, (:adjusted,)).adjusted
        @test current.total == rk_draw_values(replay, batch, (:total,)).total
        @test current.first_sim == rk_draw_values(replay, batch, (:first_sim,)).first_sim
        @test current.second_sim == rk_draw_values(replay, batch, (:second_sim,)).second_sim
        for k in axes(U, 2)
            @test length(current.adjusted[k]) == length(x)
            @test current.total[k] == current.first_sim[k] .+ current.second_sim[k]
            @test current.adjusted[k] == train.gain[k] .* current.total[k]
        end
        if x === short
            if !isnothing(previous)
                @test current == previous
            end
            previous = current
        end
    end
    @test rk_draw_values(fit, batch, fields) == train
    second = rk_generated_draws(fit, U; seed=981)
    design = reprocess(fit, (; x=short, ya=zeros(3)))
    one = rk_draw_values(design, batch, fields)
    two = rk_draw_values(design, second, fields)
    @test one.first_sim != two.first_sim
    @test one.shift != two.shift
    @test rk_draw_values(design, batch, fields) == one
    @test rk_draw_values(deepcopy(fit), batch, fields) == train
    # Mutating a returned vector must not change later reads from the batch.
    original = deepcopy(train)
    train.first_sim[1][1] = NaN
    @test rk_draw_values(fit, batch, fields) == original
    U .= -22.0
    @test rk_draw_values(design, batch, fields) == one
end

@stestset "a component keeps its offset when its return reads a simulated response" begin
    fit = RKBRMI(RAR.with_shift(RAR.OMIT_B))
    bound = rk_bound_plan(fit)
    @test ReactiveKernelsPPL.generated_sampled_sites(bound) == [:yb, Symbol("s.offset")]
    @test Symbol("s.offset") ∉ generated_dependents(bound, :yb)
    @test :adjusted in generated_dependents(bound, :yb)
    U = [0.2 0.7; 0.3 -0.5]
    batch = rk_generated_draws(fit, U; seed=7)
    fields = (:sim, :adjusted, :mu)
    train = rk_draw_values(fit, batch, fields)
    rk_generated_replay(fit, batch).points[1, 1] = NaN
    @test rk_draw_values(fit, batch, fields) == train
    short = reprocess(fit, (; x=[0.1, 0.7, -0.2], ya=ones(3)))
    replay = rk_draw_values(short, batch, fields)
    @test replay.adjusted == rk_draw_values(short, batch, (:adjusted,)).adjusted
    for k in axes(U, 2)
        offset = first(train.adjusted[k]) - first(train.sim[k])
        @test all(isapprox.(replay.adjusted[k] .- replay.sim[k], offset))
    end
end

@stestset "only a requested assignment needs its measured inputs on replay" begin
    fit = RKBRMI(@brm RAR.OMIT_B begin
        mu ~ 1 + x
        ya .~ Normal.(mu, 0.5)
        yb .~ Normal.(mu, 0.5)
        sim = yb .* 1.0
        err = yb .- ya
    end)
    U = [0.2 0.7; 0.3 -0.5]
    batch = rk_generated_draws(fit, U; seed=7)
    x = [0.1, 0.7, -0.2]
    provided = reprocess(fit, (; x, ya=ones(3)))
    both = rk_draw_values(provided, batch, (:sim, :err))
    @test both.err == [s .- 1.0 for s in both.sim]
    absent = reprocess(fit, (; x))
    @test rk_draw_values(absent, batch, (:sim,)).sim == both.sim
    @test_throws "absent input `ya`" rk_draw_values(absent, batch, (:err,))
    @test rk_draw_values(absent, batch, (:sim,)).sim == both.sim
end

@stestset "a later draw uses the new rows in both replay coordinates and assignments" begin
    fit = RKBRMI(@brm (; RAR.DF.x, RAR.DF.ya) begin
        mu ~ 1 + x
        ya .~ Normal.(mu, 0.5)
        yb .~ Normal.(mu, 0.5)
        n = length(yb)
        z ~ Normal(n, 0.1)
        yc .~ Normal.(mu .+ z, 0.5)
        sim = yc .* 1.0
    end)
    U = [0.2 0.7; 0.3 -0.5]
    @test :z in generated_dependents(rk_bound_plan(fit), :yb)
    batch = rk_generated_draws(fit, U; seed=7)
    short = reprocess(fit, (; x=[0.1, 0.7, -0.2], ya=ones(3)))
    for (backend, n) in ((fit, 8), (short, 3), (fit, 8))
        replay = rk_generated_replay(backend, batch)
        @test :z in authored_roles(rk_bound_plan(replay.backend)).fitted
        read = rk_draw_values(backend, batch, (:z, :sim))
        @test rk_draw_values(replay.backend, replay.points, (:z,)).z == read.z
        @test rk_draw_values(backend, batch, (:z,)).z == read.z
        @test all(v -> length(v) == n, read.sim)
        @test all(x -> abs(x - n) < 1, read.z)
    end
end

@stestset "a later prior can read a scalar from a simulated response" begin
    U = [0.2 0.7; 0.3 -0.5]
    function read_outputs(location, assign_first)
        statements = assign_first ? [:(m = $location)] : Expr[]
        center = assign_first ? :m : location
        model = brm(:(begin
            mu ~ 1 + x
            ya .~ Normal.(mu, 0.5)
            yb .~ Normal.(mu, 0.5)
            $(statements...)
            z ~ Normal($center, 1.0)
            out = z + 1
        end); mod=@__MODULE__)
        fit = RKBRMI(model(RAR.OMIT_B))
        plan = rk_bound_plan(fit)
        @test :yb in authored_roles(plan).generated
        @test :z in generated_dependents(plan, :yb)
        @test length(coordinate_names(fit.model.layout)) == 2
        batch = rk_generated_draws(fit, U; seed=7)
        expected = rkppl_generated(fit, U, 7)
        train = rk_draw_values(fit, batch, (:z, :out))
        @test train.z == [d.z for d in expected]
        @test train.out == train.z .+ 1
        short = reprocess(fit, (; x=[0.1, 0.7, -0.2], ya=ones(3)))
        replay = rk_draw_values(short, batch, (:z, :out))
        query = prepare_generated(rk_bound_plan(short))
        rng = Xoshiro(7)
        expected_short = [query(collect(u), Xoshiro(~rand(rng, UInt64))) for u in eachcol(U)]
        @test replay.z == [d.z for d in expected_short]
        @test replay.out == replay.z .+ 1
        @test replay.out == rk_draw_values(short, batch, (:out,)).out
        @test replay.z != train.z
        (; train, replay)
    end
    for location in (:(mean(yb)), :(yb[2]))
        @test read_outputs(location, false) == read_outputs(location, true)
    end
end

@stestset "readouts of an omitted response need no values during planning" begin
    model = @brm begin
        mu ~ 1 + x
        ya .~ Normal.(mu, 0.5)
        yb .~ Normal.(mu, 0.5)
        total = sum(yb)
        first_y = yb[1]
        weighted = sum(yb .* mu)
    end
    fit = RKBRMI(model(RAR.OMIT_B))
    U = [0.2 0.7; 0.3 -0.5]
    batch = rk_generated_draws(fit, U; seed=83)
    @test rk_generated_replay(fit, batch).points == U
    means = rk_draw_values(fit, U, (:mu,)).mu
    values = rk_draw_values(fit, batch, (:weighted, :mu, :total, :first_y))
    @test values.mu == means
    for (i, draw) in enumerate(rkppl_generated(fit, U, 83))
        @test values.total[i] ≈ draw.total
        @test values.first_y[i] == draw.first_y
        @test values.weighted[i] ≈ draw.weighted
        @test length(draw.yb) == length(RAR.DF.ya)
        @test draw.total ≈ sum(draw.yb)
        @test draw.first_y == first(draw.yb)
        @test draw.weighted ≈ sum(draw.yb .* means[i])
    end
    full = RKBRMI(model(RAR.DF))
    absent = reprocess(full, RAR.OMIT_B)
    @test :yb in authored_roles(rk_bound_plan(absent)).observed
    read = rk_draw_values(full, U, (:total, :first_y, :weighted))
    @test read.total ≈ fill(sum(RAR.DF.yb), 2)
    @test read.first_y == fill(first(RAR.DF.yb), 2)
    @test read.weighted ≈ [sum(RAR.DF.yb .* mu) for mu in means]
end

@stestset "generated priors read an assignment of a fitted scale" begin
    fit = RKBRMI(@brm RAR.DF begin
        sigma ~ Exponential(1)
        doubled = 2 * sigma
        mu ~ 1 + x
        z ~ Normal(0, doubled)
        shifted = z + 1
        ya .~ Normal.(mu, sigma)
    end)
    names = coordinate_names(fit.model.layout)
    @test length(names) == 3
    @test :z in authored_roles(rk_bound_plan(fit)).generated
    # Use the same stream twice. The draw scales with the fitted sigma.
    function draw_at(u)
        U = zeros(length(names), 1)
        U[only(findall(==(:sigma), names)), 1] = u
        batch = rk_generated_draws(fit, U; seed=83)
        values = rk_draw_values(fit, batch, (:z, :shifted, :sigma))
        @test only(values.shifted) ≈ only(values.z) + 1
        (; z=only(values.z), sigma=only(values.sigma))
    end
    a = draw_at(0.0)
    b = draw_at(log(2.0))
    @test b.sigma ≈ 2 * a.sigma
    @test b.z ≈ 2 * a.z
end

@stestset "a plate reads one scalar draw from a data-dependent prior" begin
    for (location, center) in ((:(mean(x)), mean), (:(x[2]), x -> x[2]))
        model = brm(:(begin
            theta ~ Normal(0, 1)
            delta ~ Normal($location, 1)
            y .~ Normal.(theta .* x, 0.5)
            @plate for i in eachindex(x)
                z[i] ~ Normal(theta * x[i] + delta, 0.5)
            end
        end); mod=@__MODULE__)
        function centered_draw(x)
            y, z = [-0.2, 0.5, 0.7], [1.0, 2.0, 3.0]
            fit = RKBRMI(model((; x, y)))
            @test coordinate_names(fit.model.layout) == [:theta]
            @test issubset((:z, :delta), authored_roles(rk_bound_plan(fit)).generated)
            U = reshape([0.2, 0.7], 1, :)
            batch = rk_generated_draws(fit, U; seed=75)
            values = rk_draw_values(fit, batch, (:theta, :delta))
            @test values.theta ≈ vec(U)
            replay = rk_generated_replay(fit, batch)
            @test coordinate_names(replay.backend.model.layout) == [:theta, :delta]
            @test replay.points[2, :] ≈ values.delta

            full = RKBRMI(model((; x, y, z)))
            @test coordinate_names(full.model.layout) == coordinate_names(replay.backend.model.layout)
            @test :delta in authored_roles(rk_bound_plan(full)).fitted
            @test BRM._rk_likelihood_reader(full)([0.2, 0.3]) ≈
                sum(logpdf.(Normal.(0.2 .* x, 0.5), y)) +
                sum(logpdf.(Normal.(0.2 .* x .+ 0.3, 0.5), z))
            values.delta .- center(x)
        end
        # With the same stream only the centre changes between fresh fits.
        @test centered_draw([1., 2., 6.]) ≈ centered_draw([2., -3., 4.])
    end
end

@stestset "the program is the whole model and RKPPL assigns the roles" begin
    rk = RKBRMI(RAR.pooled(RAR.OMIT_B))
    source = rkppl_source(rk)
    @test !occursin("@generate", source)
    # The omitted response and what only it reads are statements of the program.
    @test occursin("yb .~ Normal.(nu, 0.5)", source)
    @test occursin("pop_nu ~", source)
    roles = authored_roles(rk_bound_plan(rk))
    @test issubset((:ya, :yc), roles.observed)
    @test issubset((:yb, :nu, Symbol("pop_nu.beta_pop")), roles.generated)
    @test isdisjoint((:mu1, :mu2), roles.generated)
    # The sampler fits what the model without `nu` fits: same coordinates in
    # number, same density and gradient.
    reference = RKBRMI(RAR.kept(RAR.OMIT_B))
    @test length(coordinate_names(rk.model.layout)) ==
        length(coordinate_names(reference.model.layout)) == 4
    @test !any(n -> occursin("nu", string(n)), coordinate_names(rk.model.layout))
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    expected = rk_logdensity_problem(reference; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    for u in ([0.1, -0.3, 0.7, 0.2], zeros(4))
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        reference_value, reference_gradient =
            LogDensityProblems.logdensity_and_gradient(expected, u)
        @test value ≈ reference_value
        @test gradient ≈ reference_gradient
    end
    # A fully observed model has no generated quantity and fits `nu` too.
    full = RKBRMI(RAR.pooled(RAR.DF))
    @test isempty(authored_roles(rk_bound_plan(full)).generated)
    @test length(coordinate_names(full.model.layout)) == 6
end

@stestset "unused simplex and covariance factor are generated after fitting" begin
    fit = RKBRMI(@brm RAR.DF begin
        mu ~ 1 + x
        w ~ Dirichlet(3, 1.0)
        width = 2.0
        L_res ~ LKJCovarianceFactor(2; scale_prior=Exponential(width))
        sigma ~ Exponential(1)
        ya .~ Normal.(mu, sigma)
    end)
    reference = RKBRMI(@brm RAR.DF begin
        mu ~ 1 + x
        sigma ~ Exponential(1)
        ya .~ Normal.(mu, sigma)
    end)
    roles = authored_roles(rk_bound_plan(fit))
    @test issubset((:w, :L_res_scales, :L_res_L_corr, :L_res), roles.generated)
    @test coordinate_names(fit.model.layout) == coordinate_names(reference.model.layout)
    @test fit.model.layout.total == 3
    U = randn(Xoshiro(39), 3, 2)
    problem = rk_logdensity_problem(fit; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    expected = rk_logdensity_problem(reference; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    u = U[:, 1]
    value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
    ref_value, ref_gradient = LogDensityProblems.logdensity_and_gradient(expected, u)
    @test value ≈ ref_value
    @test gradient ≈ ref_gradient

    @test_throws "w is a generated quantity" rk_draw_values(fit, U, (:w,))
    batch = rk_generated_draws(fit, U; seed=7)
    (; backend, points) = rk_generated_replay(fit, batch)
    # The replay holds the unread parameters too: two free simplex entries, two
    # scales and one correlation.
    @test backend.model.layout.total == 3 + 2 + 2 + 1
    @test points[indexin(coordinate_names(fit.model.layout), coordinate_names(backend.model.layout)), :] == U
    values = rk_draw_values(fit, batch, (:w, :L_res, :sigma))
    held = rk_draw_values(backend, points, (:w, :L_res, :sigma))
    @test held.w ≈ values.w
    @test held.L_res ≈ values.L_res
    @test held.sigma == values.sigma
    @test values.sigma == rk_draw_values(fit, U, (:sigma,)).sigma
    drawn = rkppl_generated(fit, U, 7)
    for k in axes(U, 2)
        w, L = values.w[k], values.L_res[k]
        @test w == drawn[k].w
        @test length(w) == 3 && all(>(0), w)
        @test sum(w) ≈ 1
        @test L == drawn[k].L_res
        @test size(L) == (2, 2) && L[1, 2] == 0
        @test L[1, 1] > 0 && L[2, 2] > 0
    end
    @test values.w[1] != values.w[2]
    @test values.L_res[1] != values.L_res[2]
    # Editing a returned array must leave the batch usable on other designs.
    values.w[1][1] = NaN
    expected_w = [d.w for d in drawn]
    @test rk_draw_values(fit, batch, (:w,)).w == expected_w
    short = reprocess(fit, (; x=[1.0, 2.0]))
    @test rk_draw_values(short, batch, (:w,)).w == expected_w
end

@stestset "joint means keep an independent predictor available after fitting" begin
    fit = RKBRMI(@brm RAR.DF begin
        mu3 ~ 1 + x
        mu1 ~ 1 + x
        mu2 ~ 1 + x
        L_res ~ LKJCovarianceFactor(2; scale_prior=Exponential(1))
        [ya, yb] ~ MvNormalCholesky([mu1, mu2], L_res)
    end)
    roles = authored_roles(rk_bound_plan(fit))
    @test roles.observed == [:ya, :yb]
    @test Set(d.name for d in brm_descriptor(fit).inputs if d.observed) == Set(roles.observed)
    @test :mu3 in roles.generated
    @test isdisjoint((:mu1, :mu2), roles.generated)
    # Four regression coefficients, two scales and one correlation.
    @test fit.model.layout.total == 7
    U = randn(Xoshiro(41), 7, 2)
    batch = rk_generated_draws(fit, U; seed=7)
    values = rk_draw_values(fit, batch, (:mu3,))
    drawn = rkppl_generated(fit, U, 7)
    for k in axes(U, 2)
        @test values.mu3[k] ≈ drawn[k].mu3
        @test length(values.mu3[k]) == length(RAR.DF.x)
    end
    @test values.mu3[1] != values.mu3[2]

    data = merge(RAR.DF, (; other=[-0.5, 0.2, 0.9]))
    short = RKBRMI(@brm data begin
        mu3 ~ 1 + other
        mu1 ~ 1 + x
        mu2 ~ 1 + x
        L_res ~ LKJCovarianceFactor(2; scale_prior=Exponential(1))
        [ya, yb] ~ MvNormalCholesky([mu1, mu2], L_res)
    end)
    @test coordinate_names(short.model.layout) == coordinate_names(fit.model.layout)
    @test :mu3 in authored_roles(rk_bound_plan(short)).generated
    shorter = rk_draw_values(short, rk_generated_draws(short, U; seed=7), (:mu3,))
    reference = rkppl_generated(short, U, 7)
    for k in axes(U, 2)
        @test length(shorter.mu3[k]) == length(data.other)
        @test shorter.mu3[k] ≈ reference[k].mu3
    end
end

@stestset "a documented predictor keeps its fitted link when the name is taken" begin
    # The column owns log_rate. The Poisson likelihood reads a fresh name
    # for the linear predictor, leaving rate available for postprocessing.
    rows = (; log_rate=[-0.8, 0.1, 0.7], y=[1, 0, 3])
    builder = @brm begin
        "The measured rate."
        log(rate) ~ 1 + log_rate
        "The predicted rate."
        log(future) ~ 1 + log_rate
        y .~ Poisson.(rate)
        z .~ Poisson.(future)
    end
    fit = RKBRMI(builder(rows))
    state = brm_fitted_state(fit)
    for model in (fit, RKBRMI(builder(rows), state))
        roles = authored_roles(rk_bound_plan(model))
        @test model.model.layout.total == 2
        @test :rate in roles.unreached
        @test :future in roles.generated
        @test :z in roles.generated
        @test BRM._rk_regression(model.plan).inactive == Set([:future])
        responses = BRM._rk_regression(model.plan).responses
        measured = only(filter(r -> r.response === :y, responses))
        _, ports = BRM._brm_slap_ports(model, (measured,))
        @test only(ports) != :log_rate
        @test only(ports) in roles.fitted
        likelihood = BRM._rk_likelihood_reader(model)
        for u in (zeros(2), [0.35, -0.5])
            rates = exp.(u[1] .+ u[2] .* rows.log_rate)
            @test likelihood(u) ≈ sum(logpdf.(Poisson.(rates), rows.y))
            @test only(rk_draw_values(model, reshape(u, :, 1), (:rate,)).rate) ≈ rates
        end
    end
end

@stestset "population coefficients on a shared design are stated per role" begin
    fit = RKBRMI(RAR.pooled(RAR.OMIT_B))
    full = RKBRMI(RAR.pooled(RAR.DF))
    U = randn(Xoshiro(4), fit.model.layout.total, 3)
    @test_throws "nu is a generated quantity" rk_draw_values(fit, U, (:nu,))
    batch = rk_generated_draws(fit, U; seed=3)
    (; backend, points) = rk_generated_replay(fit, batch)
    # The replay target is the fully observed model: one block of all three.
    @test coordinate_names(backend.model.layout) == coordinate_names(full.model.layout)
    @test all(isfinite, points)
    values = rk_draw_values(fit, batch, (:nu, :mu1, :mu2))
    fitted = rk_draw_values(fit, U, (:mu1, :mu2))
    drawn = rkppl_generated(fit, U, 3)
    for k in axes(U, 2)
        @test values.nu[k] ≈ drawn[k].nu
        @test values.mu1[k] ≈ fitted.mu1[k]
        @test values.mu2[k] ≈ fitted.mu2[k]
    end
    # The packed draws read the same on the fully observed model's kernel.
    again = rk_draw_values(full, points, (:nu, :mu1, :mu2))
    @test again.nu ≈ values.nu
    @test again.mu1 ≈ values.mu1
    @test again.mu2 ≈ values.mu2
    # Seeded, and one draw per fitted column.
    @test rk_generated_replay(fit, rk_generated_draws(fit, U; seed=3)).points == points
    @test rk_generated_replay(fit, rk_generated_draws(fit, U; seed=5)).points != points
    @test allunique(first.(values.nu))
    # The matrix returned to a caller is independent of later batch reads.
    points[1, 1] = NaN
    @test all(isfinite, rk_generated_replay(fit, batch).points)
    @test rk_draw_values(fit, batch, (:nu, :mu1, :mu2)) == values
end

@stestset "A dense design keeps fit-time omissions on saved replay" begin
    function stored(rk)
        io = IOBuffer()
        serialize(io, brm_fitted_state(rk))
        deserialize(seekstart(io))
    end
    rows = RAR.DF
    full = RKBRMI(RAR.shared(rows))
    u = zeros(full.model.layout.total)
    likelihood(rk) = BRM._rk_likelihood_reader(rk)(u)
    # At zero coefficients the shared linear predictor is zero in every row.
    score(y) = sum(logpdf.(Normal(0.0, 0.5), y))
    @test likelihood(full) ≈ score(rows.ya) + score(rows.yb)
    for (absent, observed) in ((:yb, :ya), (:ya, :yb))
        sparse = Base.structdiff(rows, NamedTuple{(absent,)})
        fit = RKBRMI(RAR.shared(sparse))
        state = stored(fit)
        # Coordinate equality alone cannot detect an extra likelihood term.
        @test state.coordinates == coordinate_names(full.model.layout)
        live = reprocess(fit, rows)
        saved = RKBRMI(RAR.shared(rows), state)
        again = stored(saved)
        @test again.columns == state.columns
        @test again.fits == state.fits
        @test !haskey(rk_design_binder(saved)(rows), absent)
        for replay in (fit, live, saved, reprocess(RKBRMI(RAR.shared(sparse), again), rows))
            @test absent in authored_roles(rk_bound_plan(replay)).generated
            @test !haskey(rk_bound_data(replay), absent)
            @test likelihood(replay) ≈ score(getproperty(rows, observed))
        end
        # Earlier partial exports have no omission tag. Reopen with the
        # original columns and export again before supplying both outcomes.
        old = deepcopy(state)
        delete!(old.fits, (:omitted_response, absent))
        @test_throws "Reopen without" RKBRMI(RAR.shared(rows), old)
        opened = RKBRMI(RAR.shared(sparse), old)
        @test_throws "Reopen without" reprocess(opened, rows)
        upgraded = stored(opened)
        @test !haskey(old.fits, (:omitted_response, absent))
        @test upgraded.fits == state.fits
        @test upgraded.columns == state.columns
        @test likelihood(RKBRMI(RAR.shared(rows), upgraded)) ≈ score(getproperty(rows, observed))
        # A prediction design can omit a response the full fit observed.
        # Supplying its values again restores the full likelihood.
        prediction = RKBRMI(RAR.shared(sparse), stored(full))
        @test likelihood(RKBRMI(RAR.shared(rows), stored(prediction))) ≈ likelihood(full)
    end
    # In a correlated block, the omitted response also changes the program.
    fit = RKBRMI(RAR.blocked(RAR.OMIT_B))
    saved = RKBRMI(RAR.blocked(rows), stored(fit))
    @test :yb in authored_roles(rk_bound_plan(saved)).generated
    @test coordinate_names(saved.model.layout) == coordinate_names(fit.model.layout)
    @test rkppl_source(saved) == rkppl_source(reprocess(fit, rows))
end

@stestset "generated replay follows the omissions of the fit" begin
    rows = RAR.DF
    sparse = RAR.OMIT_B
    fit = RKBRMI(RAR.blocked(sparse))
    state = brm_fitted_state(fit)
    U = zeros(length(state.coordinates), 1)
    for design in (sparse, rows)
        saved = RKBRMI(RAR.blocked(design), state)
        @test :yb in authored_roles(rk_bound_plan(saved)).generated
        @test_throws "needs the data-bound fit" rk_generated_draws(saved, U; seed=13)
    end
    # The live fit can prepare the complete target. A design that merely
    # lacks values for a fitted response needs no extra parameters.
    full = RKBRMI(RAR.blocked(rows))
    trained = brm_fitted_state(full)
    batch = rk_generated_draws(fit, U; seed=13)
    replay = rk_generated_replay(reprocess(fit, rows), batch)
    @test size(replay.points) == (length(trained.coordinates), 1)
    @test coordinate_names(replay.backend.model.layout) == trained.coordinates
    frozen = RKBRMI(RAR.blocked(sparse), trained)
    Us = zeros(length(trained.coordinates), 1)
    carried = rk_generated_draws(frozen, Us; seed=13)
    @test rk_generated_replay(frozen, carried).points == Us
end

@stestset "a fitted state of a partial fit replays with the fit's roles" begin
    fit = RKBRMI(RAR.blocked((; RAR.DF.subject, RAR.DF.x, RAR.DF.ya)))
    @test !any(n -> occursin("_rest", string(n)), coordinate_names(fit.model.layout))
    @test occursin("b_p_subject_rest ~ brm_group_effects_completion", rkppl_source(fit))
    state = brm_fitted_state(fit)
    design = (; subject=[1, 2, 3, 4], x=[0.5, 0.5, 0.5, 0.5])
    replay = RKBRMI(RAR.blocked(design), state)
    @test coordinate_names(replay.model.layout) == coordinate_names(fit.model.layout)
    @test occursin("b_p_subject_rest ~ brm_group_effects_completion", rkppl_source(replay))
    U = randn(Xoshiro(9), fit.model.layout.total, 2)
    values = rk_draw_values(replay, U, (:a_loc,)).a_loc
    expected = rk_draw_values(reprocess(fit, design), U, (:a_loc,)).a_loc
    @test values ≈ expected

    # The completion uses the same labels but has no fitted coordinates.
    labels = (; subject=[9, 8, 9])
    binder = rk_design_binder(fit; resample_groups=:subject)
    @test keys(binder.level_inputs) == (:b_p_subject,)
    effects = rk_new_population_effects(binder, labels, U; seed=41)
    @test size(effects.b_p_subject) == (2, 2, 2)
    saved = rk_design_binder(replay; resample_groups=:subject)
    @test rk_new_population_effects(saved, labels, U; seed=41) == effects
end

@stestset "omitted nested responses share the design axis on replay" begin
    paired = @brm begin
        sigma ~ Exponential(1)
        ya .~ Normal.(0.0, sigma)
        @plate for i in eachindex(t)
            yc[i] .~ Normal.(t[i], sigma)
            yd[i] .~ Normal.(t[i], sigma)
        end
    end
    rows = (; t=[[0.0, 1.0], [2.0]], ya=[0.1, -0.2],
        yc=[[0.3, 1.4], [2.3]], yd=[[-0.2, 0.9], [1.8]])
    sparse = (; rows.t, rows.ya)
    full = RKBRMI(paired(rows))
    @test occursin("eachindex(yc)", rkppl_source(full))
    @test occursin("eachindex(yd)", rkppl_source(full))
    @test reprocess(full, sparse).model === full.model
    fit = RKBRMI(paired(sparse))
    roles = authored_roles(rk_bound_plan(fit))
    @test :ya in roles.observed
    @test all(in(roles.generated), (:yc, :yd))
    @test !haskey(rk_bound_data(fit), :yc)
    @test !haskey(rk_bound_data(fit), :yd)
    @test BRM._rk_likelihood_reader(fit)([0.0]) ≈ sum(logpdf.(Normal(), rows.ya))

    for t in (rows.t, [Float64[], [3.0, 4.0, 5.0]])
        replay = reprocess(fit, (; t, rows.ya))
        @test replay.model === fit.model
        for site in (:yc, :yd)
            draw = prepare_generated(rk_bound_plan(replay), (site,))
            values = draw((; sigma=0.5), Xoshiro(12))[site]
            @test length.(values) == length.(t)
            rng = Xoshiro(12)
            @test values == [[rand(rng, Normal(x, 0.5)) for x in cell] for cell in t]
        end
    end
end

@stestset "an omitted nested response follows matrix rows on replay" begin
    model = @brm begin
        sigma ~ Exponential(1)
        w .~ Normal.(0.0, sigma)
        @plate for i in axes(X, 1)
            y[i] .~ Normal.(X[i, :], sigma)
        end
    end
    rows = (; X=[0.0 1.0 2.0; 3.0 4.0 5.0], w=[0.1, -0.2])
    fit = RKBRMI(model(rows))
    @test :y in authored_roles(rk_bound_plan(fit)).generated
    @test occursin("axes(X, 1)", rkppl_source(fit))
    for X in (rows.X, rows.X[1:1, :])
        replay = reprocess(fit, (; X, rows.w))
        @test replay.model === fit.model
        draw = prepare_generated(rk_bound_plan(replay), (:y,))
        rng = Xoshiro(12)
        expected = [[rand(rng, Normal(x, 0.5)) for x in row] for row in eachrow(X)]
        @test draw((; sigma=0.5), Xoshiro(12)).y == expected
    end
end

@stestset "an omitted nested response keeps its calculation without a measured sibling" begin
    model = @brm begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            mu = t[i] .+ a
            y[i] .~ Normal.(mu, 1.0)
            z[i] .~ Normal.(mu, 1.0)
        end
    end
    rows = (; t=[[0.0, 1.0], [2.0]], y=[[0.1, -0.2], [2.1]])
    fit = RKBRMI(model(rows))
    @test coordinate_names(fit.model.layout) == [:a]
    @test !occursin("_input_y", rkppl_source(fit))
    design = (; t=[[1.0], [2.0, 3.0, 4.0]])
    for replay in (reprocess(fit, design), RKBRMI(model(design), brm_fitted_state(fit)))
        bound = rk_bound_plan(replay)
        @test :y in authored_roles(bound).observed
        @test :z in authored_roles(bound).generated
        # The fit observed y, so a design without y retains its shape
        # and cannot score it. The generated z needs no input column.
        inputs = rk_bound_data(replay)
        @test length(inputs.y) == length(design.t)
        @test !haskey(inputs, :z)
        @test_throws ReactiveKernelsPPL.ContractValidationError prepare_query(
            replay.model, bound, :likelihood)
        rng = Xoshiro(12)
        expected = [[rand(rng, Normal(x + 0.5, 1.0)) for x in cell] for cell in design.t]
        @test prepare_generated(bound, (:z,))((; a=0.5), Xoshiro(12)).z == expected
    end
end

# The roles, the plan and the pointwise query all say `z` for the response of an
# `AR1Normal` cell, which its submodel holds as `y`, as for one that the cell's
# own `@scan` observes. `zy` shares the predictor and the first letter, and is
# generated when its column is omitted.
@stestset "a measured series is an observation however its cell states it" begin
    ar1 = @brm begin
        mu ~ 1 + x
        phi ~ Uniform(-1, 1)
        ya .~ Normal.(mu, 0.5)
        zy .~ Normal.(mu, 0.5)
        @plate for p in groups(subject; order=t)
            z[p] ~ AR1Normal(mu[p], 0.5, phi; time=t[p])
        end
    end
    scan = @brm begin
        mu ~ 1 + x
        phi ~ Uniform(-1, 1)
        ya .~ Normal.(mu, 0.5)
        zy .~ Normal.(mu, 0.5)
        @plate for p in groups(subject; order=t)
            m = mu[p]
            @scan begin
                z[p][1] ~ Normal(m[1], 0.5 / sqrt(1 - phi^2))
                for k in 2:length(m)
                    z[p][k] ~ Normal(m[k] + phi * (z[p][k - 1] - m[k - 1]), 0.5)
                end
            end
        end
    end
    # Two rows one time step apart per subject, so both models are the same.
    rows = (; RAR.DF.subject, RAR.DF.x, t=repeat(1:2, 4), z=RAR.DF.yb)
    # Every selected name, each as often as the selection holds it.
    selected(rk) = (o = BRM._brm_slap_observations(rk);
        sort!([(r.response for r in o.responses)..., o.other...]))
    # At intercept 0.2, slope -0.1 and phi = 2 logistic(0.3) - 1.
    at(rk) = insert!([0.2, -0.1], findfirst(==(:phi), coordinate_names(rk.model.layout)), 0.3)
    pointwise(rk, u) = BRM._rk_pointwise_values(BRM._rk_pointwise_query(rk), u)
    phi = 2 / (1 + exp(-0.3)) - 1
    mean = 0.2 .- 0.1 .* RAR.DF.x
    exact = map(eachindex(rows.z)) do i
        isodd(i) ? logpdf(Normal(mean[i], 0.5 / sqrt(1 - phi^2)), rows.z[i]) :
            logpdf(Normal(mean[i] + phi * (rows.z[i - 1] - mean[i - 1]), 0.5), rows.z[i])
    end
    for (label, model) in (("AR1Normal", ar1), ("@scan", scan))
        @testset "$label" begin
            mixed = RKBRMI(model((; rows..., RAR.DF.ya)))
            roles = authored_roles(rk_bound_plan(mixed))
            @test Set(roles.observed) == Set((:ya, :z))
            @test :zy in roles.generated
            @test selected(mixed) == [:ya, :z]
            density = pointwise(mixed, at(mixed))
            @test Set(keys(density)) == Set((:ya, :z))
            @test reduce(vcat, density.z) ≈ exact
            # One series beside a Normal response is no Gaussian model.
            @test !BRM._brm_nlme_gaussian_plan(mixed.plan, keys(density))

            # The series alone, with every row response generated.
            alone = RKBRMI(model(rows))
            @test selected(alone) == [:z]
            # The row structure has no term for a series. The sparse Laplace has one.
            @test occursin("observation `z`", something(
                BRM._brm_slap_response_refusal(alone), "no refusal"))
            for rk in (mixed, alone)
                @test BRM._brm_slap_response_refusal(rk; sparse=true) === nothing
            end
        end
    end

    plain = RKBRMI(RAR.shared(Base.structdiff(RAR.DF, NamedTuple{(:yb,)})))
    @test selected(plain) == [:ya]
    @test BRM._brm_nlme_gaussian_plan(plain.plan, (:ya,))
end

# A closed form with no value where its two rates are equal, as they are at the
# zero unconstrained point and not at their prior medians.
activity_rate_gap(a, b) = a == b ? error("no value where the rates are equal") : inv(a - b)

@stestset "a series is selected where the model has no value at zero" begin
    model = @brm begin
        ka ~ Normal(0.5, 1)
        ke ~ Normal(-2, 1)
        mu ~ 1 + x + (1 | subject)
        phi ~ Uniform(-1, 1)
        ya .~ Normal.(mu .+ activity_rate_gap(ka, ke), 0.5)
        zy .~ Normal.(mu, 0.5)
        @plate for p in groups(subject; order=t)
            z[p] ~ AR1Normal(mu[p], 0.5, phi; time=t[p])
        end
    end
    rk = RKBRMI(model((; RAR.DF.subject, RAR.DF.x, t=repeat(1:2, 4), RAR.DF.ya, z=RAR.DF.yb)))
    n = length(coordinate_names(rk.model.layout))
    query = BRM._rk_pointwise_query(rk)
    @test_throws "no value where the rates are equal" BRM._rk_pointwise_values(query, zeros(n))
    point = BRM._brm_spl_preparation_point(rk, BRM._brm_spl_layout(rk, (:subject,)))
    @test all(isfinite, reduce(vcat, BRM._rk_pointwise_values(query, point).z))
    chosen = BRM._brm_slap_observations(rk)
    @test isempty(chosen.responses) && sort!(collect(chosen.other)) == [:ya, :z]
    @test BRM._brm_slap_response_refusal(rk) !== nothing
end

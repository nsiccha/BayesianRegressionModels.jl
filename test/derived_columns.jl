# test/derived_columns.jl — a data-only model-scope assignment is read where a
# raw column is accepted (user decision `1tb1jrg`): population terms,
# interactions, fitted transforms, factors, random-effect groupings, monotonic
# effects, offsets, weights, grouped HSGPs, `groups(key => cells)` keys and the
# index vector of an in-cell `indexin`, on SBBRMI and RKBRMI. Each derived model is the same model as one given that
# column as data: SBBRMI emits the same program and data, and RKBRMI has the
# same density, computing the column in its graph from its own inputs. A
# `constant(...)` such an assignment reads is computed in the RK graph too and
# keeps its fitted value on a replay.
#
# Run: julia --project=test test/derived_columns.jl [testset substrings...]
include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random, Statistics, Logging
using LogExpFunctions: logistic

derived_shift(x::AbstractVector) = x .+ 0.5
derived_codes(g::AbstractVector) = [findfirst(==(c), ["a", "b", "c", "d"]) for c in g]
derived_same(k::AbstractVector) = copy(k)
derived_mean(x) = mean(filter(isfinite, x))
derived_sd(x) = std(filter(isfinite, x))
# A covariate standardized over its finite values, with a missing value at
# the mean (0 after standardization).
derived_standardize(x::AbstractVector, location, scale) =
    (replace(x, NaN => location) .- location) ./ scale

rng = MersenneTwister(20261026)
const N = 24
const G = ["a", "b", "c", "d"]
flat = (; t=randn(rng, N), x=randn(rng, N), g=G[mod1.(1:N, 4)],
    y=randn(rng, N))
host_codes = derived_codes(flat.g)

# RKBRMI densities and gradients of two models agree at fixed points, over
# the same coordinate names.
function rk_same_density(derived, host)
    rd, pd = consumer_problem(derived)
    rh, ph = consumer_problem(host)
    names = coordinate_names(rd.model.layout)
    @test names == coordinate_names(rh.model.layout)
    n = length(names)
    for u in (zeros(n), fill(0.1, n), collect(range(-0.4, 0.4; length=n)))
        vd, gd = LogDensityProblems.logdensity_and_gradient(pd, u)
        vh, gh = LogDensityProblems.logdensity_and_gradient(ph, u)
        @test vd ≈ vh atol=1e-10 rtol=1e-10
        @test gd ≈ gh atol=1e-9 rtol=1e-9
    end
    rd, rh
end

# SBBRMI resolves the assignment into a data field: the same program and data.
function sb_same_program(derived, host)
    sd, sh = SBBRMI(derived; mod=@__MODULE__), SBBRMI(host; mod=@__MODULE__)
    @test sprint(show, stan_code(sd)) == sprint(show, stan_code(sh))
    @test stan_data(sd) == stan_data(sh)
    sd
end

# RKBRMI computes `name` in its graph: the program defines it, and binds its
# inputs rather than its value.
function rk_in_graph(rk, name, inputs)
    program = BRM._rk_retained_program(rk)
    @test any(s -> Meta.isexpr(s, :(=)) && first(s.args) === name, program.main.args)
    bound = BRM._rk_source_data_columns(rk.plan, program)
    @test !haskey(bound, name)
    for input in inputs
        @test haskey(bound, input)
    end
end

# A later design binds its raw columns into the retained program, as a full
# replan of it would.
function rk_binds_raw(rk, design1, design2)
    binder = rk_design_binder(rk)
    binder(design1)
    bound = binder(design2)
    @test all(c -> isempty(c.derived), values(binder.classes))
    replayed = rk_bound_data(reprocess(rk, design2))
    @test Set(keys(bound)) == Set(keys(replayed))
    for key in keys(bound)
        @test isequal(bound[key], replayed[key])
    end
end

@stestset "a population term reads a data-only assignment" begin
    derived = @brm flat begin
        sigma ~ Exponential(1)
        tt = derived_shift(t)
        mu ~ 1 + tt + tt & x
        effect(mu, tt) ~ Normal(0.0, 0.5)
        y .~ Normal.(mu, sigma)
    end
    host = @brm merge(flat, (; tt=flat.t .+ 0.5)) begin
        sigma ~ Exponential(1)
        mu ~ 1 + tt + tt & x
        effect(mu, tt) ~ Normal(0.0, 0.5)
        y .~ Normal.(mu, sigma)
    end
    sb_same_program(derived, host)
    rk, _ = rk_same_density(derived, host)
    rk_in_graph(rk, :tt, (:t,))
    rows(r) = (; t=flat.t[r], x=flat.x[r], g=flat.g[r], y=flat.y[r])
    rk_binds_raw(rk, rows(1:18), rows(7:24))
end

@stestset "a data-only assignment reads its own raw column" begin
    rows = (; y=[0.3, -0.2, 0.5, 0.1], yp=[1.2, 0.7, 2.1, 1.4], x=[0.1, 0.4, -0.2, 0.7])
    design = (; y=[-0.1, 0.4, 0.2], yp=[2.5, 0.5, 1.7], x=[0.6, -0.1, 0.2])
    function check_replay(model, supplied, new_rows, expected)
        rk, host = rk_same_density(model, supplied)
        u = fill(0.2, length(coordinate_names(rk.model.layout)))
        density(backend) = rk_density(backend, u)
        @test density(reprocess(rk, new_rows)) ≈ density(reprocess(host, expected)) atol=1e-10
        rk
    end
    reference(data) = @brm data begin
        mu ~ 1 + x
        y .~ Normal.(mu, 1.0)
    end
    predictor = @brm rows begin
        x = log.(yp) .+ x
        mu ~ 1 + x
        y .~ Normal.(mu, 1.0)
    end
    transformed(d) = (; x=log.(d.yp) .+ d.x, y=d.y)
    rk = check_replay(predictor, reference(transformed(rows)), design, transformed(design))
    rk_in_graph(rk, :x, (:yp, :x_raw))
    rk_binds_raw(rk, rows, merge(rows, (; x=reverse(rows.x), yp=reverse(rows.yp))))

    response = @brm rows begin
        mu ~ 1 + x
        yp = log.(yp)
        yp .~ Normal.(mu, 1.0)
    end
    logged(d) = (; d.x, yp=log.(d.yp))
    host = @brm logged(rows) begin
        mu ~ 1 + x
        yp .~ Normal.(mu, 1.0)
    end
    rk = check_replay(response, host, design, logged(design))
    rk_in_graph(rk, :yp, (:yp_raw,))

    # A preceding assignment also reads the original x. Its other input
    # already owns the preferred raw name. Keep both separate in the fit too.
    with_raw(d) = (; d.x, d.y, x_raw=d.yp)
    fitted = @brm with_raw(rows) begin
        before = x .+ x_raw
        x = before .+ x
        mu ~ 1 + standardize(x)
        y .~ Normal.(mu, 1.0)
    end
    combined(d) = (; x=(d.x .+ d.yp) .+ d.x, d.y)
    supplied = @brm combined(rows) begin
        mu ~ 1 + standardize(x)
        y .~ Normal.(mu, 1.0)
    end
    check_replay(fitted, supplied, with_raw(design), combined(design))
end

# Smooth Base math applies per element in a data-only assignment, as `log(x)`
# does: a cyclic covariate from a period held as data (`sinpi`, `cospi`) and
# the other trigonometric and power functions.
@stestset "a cyclic covariate from Base trigonometric functions is a data-only assignment" begin
    data = merge(flat, (; period=7.0))
    derived = @brm data begin
        sigma ~ Exponential(1)
        cs = sinpi.(2 * t / period)
        cc = cospi.(2 * t / period)
        ts = tanh.(x) + atan.(x) + cbrt.(x) + log2.(abs2.(x) .+ 1) + exp2.(-abs.(t))
        mu ~ 1 + cs + cc + ts
        y .~ Normal.(mu, sigma)
    end
    host = @brm merge(data, (; cs=sinpi.(2 .* flat.t ./ 7.0), cc=cospi.(2 .* flat.t ./ 7.0),
            ts=tanh.(flat.x) .+ atan.(flat.x) .+ cbrt.(flat.x) .+ log2.(abs2.(flat.x) .+ 1) .+
                exp2.(-abs.(flat.t)))) begin
        sigma ~ Exponential(1)
        mu ~ 1 + cs + cc + ts
        y .~ Normal.(mu, sigma)
    end
    sb_same_program(derived, host)
    rk, _ = rk_same_density(derived, host)
    rk_in_graph(rk, :cs, (:t, :period))
    rk_in_graph(rk, :ts, (:x, :t))
    rows(r) = (; t=flat.t[r], x=flat.x[r], g=flat.g[r], y=flat.y[r], period=7.0)
    rk_binds_raw(rk, rows(1:18), rows(7:24))
end

@stestset "a fitted transform of a data-only assignment fits in the graph" begin
    derived = @brm flat begin
        sigma ~ Exponential(1)
        tt = derived_shift(t)
        mu ~ 1 + standardize(tt)
        y .~ Normal.(mu, sigma)
    end
    host_data = merge(flat, (; tt=flat.t .+ 0.5))
    host = @brm host_data begin
        sigma ~ Exponential(1)
        mu ~ 1 + standardize(tt)
        y .~ Normal.(mu, sigma)
    end
    sb_same_program(derived, host)
    rk, rkh = rk_same_density(derived, host)
    # The fit-role twin is a definition over the input's fit-role copy.
    program = BRM._rk_retained_program(rk)
    twin = only(s for s in program.main.args if Meta.isexpr(s, :(=)) &&
        first(s.args) === :tt_fit)
    @test :t_fit in BRM._rk_source_symbols!(Set{Symbol}(), last(twin.args))
    # A replay keeps the training mean and SD of `tt`.
    design = (; t=flat.t[1:12] .+ 2.0, x=flat.x[1:12], g=flat.g[1:12], y=flat.y[1:12])
    replay = reprocess(rk, design)
    replay_host = reprocess(rkh, merge(design, (; tt=design.t .+ 0.5)))
    u = fill(0.1, length(coordinate_names(replay.model.layout)))
    value, gradient = rk_density_and_gradient(replay, u)
    host_value, host_gradient = rk_density_and_gradient(replay_host, u)
    @test value ≈ host_value atol=1e-10
    @test gradient ≈ host_gradient atol=1e-9 rtol=1e-9
end

@stestset "factors, groupings and monotonic effects read a data-only assignment" begin
    for (label, derived, host) in (
        ("factor", (@brm flat begin
            sigma ~ Exponential(1); lev = derived_codes(g)
            mu ~ 1 + factor(lev); y .~ Normal.(mu, sigma) end),
         (@brm merge(flat, (; lev=host_codes)) begin
            sigma ~ Exponential(1); mu ~ 1 + factor(lev); y .~ Normal.(mu, sigma) end)),
        ("random intercept", (@brm flat begin
            sigma ~ Exponential(1); lev = derived_codes(g)
            mu ~ 1 + x + (1 | lev); y .~ Normal.(mu, sigma) end),
         (@brm merge(flat, (; lev=host_codes)) begin
            sigma ~ Exponential(1); mu ~ 1 + x + (1 | lev); y .~ Normal.(mu, sigma) end)),
        ("monotonic", (@brm flat begin
            sigma ~ Exponential(1); lev = derived_codes(g)
            mu ~ 1 + mo(lev); y .~ Normal.(mu, sigma) end),
         (@brm merge(flat, (; lev=host_codes)) begin
            sigma ~ Exponential(1); mu ~ 1 + mo(lev); y .~ Normal.(mu, sigma) end)),
        ("grouped hsgp", (@brm flat begin
            sigma ~ Exponential(1); lev = derived_codes(g)
            mu ~ 1 + hsgp(x; k = 4, by = lev); y .~ Normal.(mu, sigma) end),
         (@brm merge(flat, (; lev=host_codes)) begin
            sigma ~ Exponential(1); mu ~ 1 + hsgp(x; k = 4, by = lev)
            y .~ Normal.(mu, sigma) end)))
        @testset "$label" begin
            sb_same_program(derived, host)
            rk, _ = rk_same_density(derived, host)
            rk_in_graph(rk, :lev, (:g,))
        end
    end
end

@stestset "offsets and weights read a data-only assignment" begin
    for (label, derived, host) in (
        ("offset", (@brm flat begin
            sigma ~ Exponential(1); tt = derived_shift(t)
            mu ~ 1 + x + offset(tt); y .~ Normal.(mu, sigma) end),
         (@brm merge(flat, (; tt=flat.t .+ 0.5)) begin
            sigma ~ Exponential(1); mu ~ 1 + x + offset(tt); y .~ Normal.(mu, sigma) end)),
        ("weights", (@brm flat begin
            sigma ~ Exponential(1); w = derived_shift(abs.(t))
            mu ~ 1 + x; y .~ weighted.(Normal.(mu, sigma), weights(w)) end),
         (@brm merge(flat, (; w=abs.(flat.t) .+ 0.5)) begin
            sigma ~ Exponential(1); mu ~ 1 + x
            y .~ weighted.(Normal.(mu, sigma), weights(w)) end)))
        @testset "$label" begin
            sb_same_program(derived, host)
            rk_same_density(derived, host)
        end
    end
end

# Flat rows of several subjects, read per subject through `groups` bindings.
const NS = 6
obs_subject = repeat(1:NS, inner=4)
pt_subject = repeat(1:NS, inner=3)
panel = (; subject=collect(1:NS), obs_subject, y=randn(rng, length(obs_subject)),
    pt_raw=0.3 .* randn(rng, length(pt_subject)), pt_subject)

@stestset "a groups(key => cells) key is a data-only assignment" begin
    derived = @brm panel begin
        sigma ~ Exponential(1)
        m ~ 1 + (1 | subject)
        key = derived_same(obs_subject)
        rows = groups(key => subject)
        @plate for i in eachindex(m)
            y[rows[i]] .~ Normal.(m[i], sigma)
        end
    end
    host = @brm merge(panel, (; key=copy(obs_subject))) begin
        sigma ~ Exponential(1)
        m ~ 1 + (1 | subject)
        rows = groups(key => subject)
        @plate for i in eachindex(m)
            y[rows[i]] .~ Normal.(m[i], sigma)
        end
    end
    sb_same_program(derived, host)
    # The grouped response is gathered in Julia, as for a raw key (todo
    # `0v3rk7u`), so neither program reads the key.
    rk_same_density(derived, host)
end

@stestset "a predictor on a derived axis, gathered through a derived key" begin
    derived = @brm panel begin
        sigma ~ Exponential(1)
        m ~ 1 + (1 | subject)
        pts = derived_shift(pt_raw)
        key = derived_same(pt_subject)
        h ~ 0 + hsgp(pts; k = 3, domain = (-1.5, 1.5))
        rows = groups(key => subject)
        obs = groups(obs_subject => subject)
        @plate for i in eachindex(m)
            y[obs[i]] .~ Normal.(m[i] + sum(h[rows[i]]), sigma)
        end
    end
    host = @brm merge(panel, (; pts=panel.pt_raw .+ 0.5, key=copy(pt_subject))) begin
        sigma ~ Exponential(1)
        m ~ 1 + (1 | subject)
        h ~ 0 + hsgp(pts; k = 3, domain = (-1.5, 1.5))
        rows = groups(key => subject)
        obs = groups(obs_subject => subject)
        @plate for i in eachindex(m)
            y[obs[i]] .~ Normal.(m[i] + sum(h[rows[i]]), sigma)
        end
    end
    sb_same_program(derived, host)
    rk, _ = rk_same_density(derived, host)
    rk_in_graph(rk, :pts, (:pt_raw,))
    rk_in_graph(rk, :key, (:pt_subject,))
end

@stestset "a plate's labels and a vector its cells read are data-only assignments" begin
    cells = merge(panel, (; xo=collect(range(-1.0, 1.0; length=length(obs_subject)))))
    derived = @brm cells begin
        sigma ~ Exponential(1)
        b ~ Normal(0, 1)
        cell = derived_same(subject)
        m ~ 1 + (1 | cell)
        key = derived_same(obs_subject)
        xs = derived_shift(xo)
        rows = groups(key => cell)
        @plate for i in eachindex(m)
            y[rows[i]] .~ Normal.(m[i] + b * sum(xs[rows[i]]), sigma)
        end
    end
    host = @brm merge(cells, (; cell=copy(cells.subject), key=copy(obs_subject),
            xs=cells.xo .+ 0.5)) begin
        sigma ~ Exponential(1)
        b ~ Normal(0, 1)
        m ~ 1 + (1 | cell)
        rows = groups(key => cell)
        @plate for i in eachindex(m)
            y[rows[i]] .~ Normal.(m[i] + b * sum(xs[rows[i]]), sigma)
        end
    end
    sb_same_program(derived, host)
    rk_same_density(derived, host)
end

# Reads of several subjects on one interleaved axis, and observations that name
# their read by subject and time; `op_time` is `0.0` where an operation reads
# nothing. The row of the read with that subject and time, or `0`.
derived_read_index(subject, time, read_subject, read_time) =
    [something(findfirst(r -> read_subject[r] == s && read_time[r] == t,
        eachindex(read_subject)), 0) for (s, t) in zip(subject, time)]
schedule = (; subject=["b", "a", "c"], weight=[60.0, 75.0, 90.0],
    read_subject=["a", "b", "a", "c", "b", "a", "c"],
    read_time=[0.5, 0.25, 1.0, 0.5, 2.0, 3.0, 1.5],
    obs_subject=["a", "c", "b", "a", "b", "c", "a"],
    obs_time=[1.0, 0.5, 2.0, 0.5, 0.25, 1.5, 3.0],
    y=[0.61, 0.52, 0.33, 0.81, 0.79, 0.41, 0.22],
    op_subject=["b", "a", "a", "c", "b"], op_time=[0.0, 0.5, 3.0, 1.5, 2.0])

@stestset "an indexin index vector is a data-only assignment" begin
    raw = merge(schedule, (;
        obs_read=derived_read_index(schedule.obs_subject, schedule.obs_time,
            schedule.read_subject, schedule.read_time),
        op_read=derived_read_index(schedule.op_subject, schedule.op_time,
            schedule.read_subject, schedule.read_time)))
    @test raw.obs_read == [3, 4, 5, 1, 2, 7, 6] && raw.op_read == [0, 1, 6, 7, 5]
    derived = @brm schedule begin
        sigma ~ Exponential(1)
        log_CL ~ 1 + weight + (1 | p | subject)
        obs_read = derived_read_index(obs_subject, obs_time, read_subject, read_time)
        op_read = derived_read_index(op_subject, op_time, read_subject, read_time)
        reads = groups(read_subject => subject)
        ops = groups(op_subject => subject)
        obs = groups(obs_subject => subject)
        @plate for i in eachindex(log_CL)
            conc = exp.(-exp(log_CL[i]) .* read_time[reads[i]]) .+
                1e-3 * sum(something.(indexin(op_read[ops[i]], reads[i]), 0))
            loc[i] = conc[indexin(obs_read[obs[i]], reads[i])]
            y[obs[i]] ~ normal(loc[i], sigma)
        end
    end
    host = @brm raw begin
        sigma ~ Exponential(1)
        log_CL ~ 1 + weight + (1 | p | subject)
        reads = groups(read_subject => subject)
        ops = groups(op_subject => subject)
        obs = groups(obs_subject => subject)
        @plate for i in eachindex(log_CL)
            conc = exp.(-exp(log_CL[i]) .* read_time[reads[i]]) .+
                1e-3 * sum(something.(indexin(op_read[ops[i]], reads[i]), 0))
            loc[i] = conc[indexin(obs_read[obs[i]], reads[i])]
            y[obs[i]] ~ normal(loc[i], sigma)
        end
    end
    sb = sb_same_program(derived, host)
    @test sb.data[:kernel_loc_obs_read_ragged] == [[2, 1], [2, 1, 3], [1, 2]]
    @test sb.data[:kernel_loc_op_read_ragged] == [[0, 2], [1, 3], [2]]
    rk, rkh = rk_same_density(derived, host)
    # A replay computes the index again from its own data and rebases it: c's
    # two observations swap times, so their positions swap too.
    swapped = merge(schedule, (; obs_time=[1.0, 1.5, 2.0, 0.5, 0.25, 0.5, 3.0]))
    host_swapped = merge(raw, (; obs_read=[3, 7, 5, 1, 2, 4, 6]))
    replayed = reprocess(sb, swapped; freeze_constants=true)
    @test replayed.data[:kernel_loc_obs_read_ragged] == [[2, 1], [2, 1, 3], [2, 1]]
    @test stan_data(replayed) ==
        stan_data(reprocess(SBBRMI(host; mod=@__MODULE__), host_swapped; freeze_constants=true))
    # At the origin every clearance is 1, so the swapped reads change `conc`.
    u = zeros(rk.model.layout.total)
    density(backend) = rk_density(backend, u)
    reread = density(reprocess(rk, swapped))
    @test reread ≈ density(reprocess(rkh, host_swapped)) atol=1e-10
    @test !isapprox(reread, density(rk); atol=1e-6)
    # refused: in plain `indexin(…)` a 0 has no position, whether the index
    # is a data column or an assignment that reads data alone.
    @test_throws "`op_read[1]` is 0, which is no index" @brm schedule begin
        log_CL ~ 1 + weight + (1 | p | subject)
        op_read = derived_read_index(op_subject, op_time, read_subject, read_time)
        reads = groups(read_subject => subject)
        ops = groups(op_subject => subject)
        @plate for i in eachindex(log_CL)
            loc[i] = exp(log_CL[i]) .+ sum(indexin(op_read[ops[i]], reads[i]))
        end
    end
    # refused: an index that reads a model value is no data, so it has no
    # positions to read before the model is fitted.
    @test_throws "reads `obs_read` as indices; it must be a data vector" @brm schedule begin
        sigma ~ Exponential(1)
        log_CL ~ 1 + weight + (1 | p | subject)
        obs_read = sigma * derived_read_index(obs_subject, obs_time, read_subject, read_time)
        reads = groups(read_subject => subject)
        obs = groups(obs_subject => subject)
        @plate for i in eachindex(log_CL)
            loc[i] = exp(log_CL[i]) .+ sum(indexin(obs_read[obs[i]], reads[i]))
        end
    end
end

# A bare `:` and a range index a matrix-valued assignment as in Julia, so a
# column taken out of it is data, as a named accessor of it is (snag
# `a-data-only-colu-ede00967`).
derived_design(t::AbstractVector) = hcat(t, 2 .* t)

@stestset "a column indexed out of a matrix-valued data-only assignment" begin
    host_data = merge(flat, (; z=2 .* flat.t, u=copy(flat.t)))
    derived = @brm flat begin
        sigma ~ Exponential(1)
        d = derived_design(t)
        z = d[:, 2]
        u = d[1:length(t), 1]
        mu ~ 1 + z + u
        y .~ Normal.(mu, sigma)
    end
    host = @brm host_data begin
        sigma ~ Exponential(1)
        mu ~ 1 + z + u
        y .~ Normal.(mu, sigma)
    end
    sb_same_program(derived, host)
    rk, _ = rk_same_density(derived, host)
    rk_in_graph(rk, :z, (:t,))
    rk_in_graph(rk, :u, (:t,))
    rows(r) = (; t=flat.t[r], x=flat.x[r], g=flat.g[r], y=flat.y[r])
    rk_binds_raw(rk, rows(1:18), rows(7:24))

    derived_plate = @brm flat begin
        sigma ~ Exponential(1)
        d = derived_design(t)
        z = d[:, 2]
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(b * z[i], sigma)
        end
    end
    host_plate = @brm host_data begin
        sigma ~ Exponential(1)
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(b * z[i], sigma)
        end
    end
    sb_same_program(derived_plate, host_plate)
    rk_same_density(derived_plate, host_plate)
end

@stestset "constants a data-only assignment reads are computed in the graph" begin
    covariate = [randn(rng, N - 2); NaN; NaN]
    data = merge(flat, (; z=covariate))
    derived = @brm data begin
        sigma ~ Exponential(1)
        z_loc = constant(derived_mean(z))
        z_scale = constant(derived_sd(z))
        z_std = derived_standardize(z, z_loc, z_scale)
        mu ~ 1 + z_std
        y .~ Normal.(mu, sigma)
    end
    loc, scale = derived_mean(covariate), derived_sd(covariate)
    host = @brm merge(data, (; z_std=derived_standardize(covariate, loc, scale))) begin
        sigma ~ Exponential(1)
        mu ~ 1 + z_std
        y .~ Normal.(mu, sigma)
    end
    sb_same_program(derived, host)
    rk, rkh = rk_same_density(derived, host)
    rk_in_graph(rk, :z_std, (:z,))
    rk_in_graph(rk, :z_loc, ())
    program = BRM._rk_retained_program(rk)
    defined = only(s for s in program.main.args if Meta.isexpr(s, :(=)) &&
        first(s.args) === :z_loc)
    # It reads the fit-role copy of `z`, never the design's `z`.
    reads = BRM._rk_source_symbols!(Set{Symbol}(), last(defined.args))
    @test :z_fit in reads && !(:z in reads)
    # A replay design with another mean keeps the fitted location and scale,
    # by reprocess and from a data-free fitted state alike.
    design = (; z=covariate[1:12] .+ 3.0, t=flat.t[1:12], x=flat.x[1:12],
        g=flat.g[1:12], y=flat.y[1:12])
    expected = merge(design, (; z_std=derived_standardize(design.z, loc, scale)))
    u = fill(0.1, length(coordinate_names(rk.model.layout)))
    density(backend) = rk_density(backend, u)
    reference = density(reprocess(rkh, expected))
    @test density(reprocess(rk, design)) ≈ reference atol=1e-10
    state = brm_fitted_state(rk)
    builder = @brm begin
        sigma ~ Exponential(1)
        z_loc = constant(derived_mean(z))
        z_scale = constant(derived_sd(z))
        z_std = derived_standardize(z, z_loc, z_scale)
        mu ~ 1 + z_std
        y .~ Normal.(mu, sigma)
    end
    @test density(RKBRMI(builder(design), state)) ≈ reference atol=1e-10
end

@stestset "an array constant a data-only assignment reads is computed in the graph" begin
    # A vector constant, read element by element (snag `brm-constant-exp-86604df5`).
    covariate = [randn(rng, N - 2); NaN; NaN]
    data = merge(flat, (; z=covariate))
    builder = @brm begin
        sigma ~ Exponential(1)
        z_moments = constant([derived_mean(z), derived_sd(z)])
        z_std = derived_standardize(z, z_moments[1], z_moments[2])
        mu ~ 1 + z_std
        y .~ Normal.(mu, sigma)
    end
    derived = builder(data)
    loc, scale = derived_mean(covariate), derived_sd(covariate)
    host = @brm merge(data, (; z_std=derived_standardize(covariate, loc, scale))) begin
        sigma ~ Exponential(1)
        mu ~ 1 + z_std
        y .~ Normal.(mu, sigma)
    end
    sb_same_program(derived, host)
    rk, rkh = rk_same_density(derived, host)
    rk_in_graph(rk, :z_std, (:z,))
    rk_in_graph(rk, :z_moments, ())
    # A replay design with another mean keeps the fitted moments, by reprocess
    # and from a data-free fitted state alike.
    design = (; z=covariate[1:12] .+ 3.0, t=flat.t[1:12], x=flat.x[1:12],
        g=flat.g[1:12], y=flat.y[1:12])
    expected = merge(design, (; z_std=derived_standardize(design.z, loc, scale)))
    u = fill(0.1, length(coordinate_names(rk.model.layout)))
    density(backend) = rk_density(backend, u)
    reference = density(reprocess(rkh, expected))
    @test density(reprocess(rk, design)) ≈ reference atol=1e-10
    @test density(RKBRMI(builder(design), brm_fitted_state(rk))) ≈ reference atol=1e-10
end

# The values of `rk`'s graph whose type RK preparation cannot infer, by name,
# from the warnings it logs, when `want` is cut with every data input a HAVE
# port and none bound. Bound data would be evaluated at preparation instead,
# and every value computed from it alone would take its runtime type.
function uninferred_values(rk, want)
    inputs = rk_bound_data(rk)
    logs, _ = Test.collect_test_logs(min_level=Logging.Warn) do
        ReactiveKernels.prepare(rk.model.spec; have=(:unconstrained, keys(inputs)...), want)
    end
    names = Symbol[]
    for log in logs
        m = match(r"^ReactiveKernels: `([^`]+)` is not concretely typed", string(log.message))
        m === nothing || push!(names, Symbol(m.captures[1]))
    end
    names
end

# The type Julia infers for the value of the program statement `name = f(args...)`,
# including a scalar read from a one-element fit input.
function inferred_statement_type(rk, name)
    program = BRM._rk_retained_program(rk)
    statement = only(s for s in program.main.args if Meta.isexpr(s, :(=)) &&
        first(s.args) === name)
    call = last(statement.args)
    ext = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
    callee = getfield(ext._rk_program(rk).definitions, first(call.args))
    inputs = rk_bound_data(rk)
    argument_types = map(call.args[2:end]) do arg
        arg isa Symbol && return typeof(inputs[arg])
        BRM._rk_fit_scalar_read(arg) &&
            return Base.promote_op(getindex, typeof(inputs[first(arg.args)]), Int)
        typeof(arg)
    end
    Base.promote_op(callee, argument_types...)
end

@stestset "constants of a brm(source) model are concretely typed in the graph" begin
    # `brm(source; mod)` evaluates a constant through an interpreted closure,
    # whose result Julia cannot infer; the graph value is a Float64 or a
    # Vector{Float64} all the same, so nothing reading it dispatches at run
    # time, also in a cut that computes it on every call (snag
    # `constant-of-a-sc-942369d4`). Scalar constants read scalar data fields,
    # as in a model standardized by given moments.
    data = merge(flat, (; z=randn(rng, N), z_center=0.25, z_spread=2.0))
    source = quote
        sigma ~ Exponential(1)
        z_loc = constant(z_center)
        z_scale = constant(z_spread)
        x_moments = constant([derived_mean(x), derived_sd(x)])
        z_std = (z .- z_loc) / z_scale
        x_std = (x .- x_moments[1]) / x_moments[2]
        mu ~ 1 + z_std + x_std
        y .~ Normal.(mu, sigma)
    end
    derived = brm(data, source; mod=@__MODULE__)
    host = @brm merge(data, (; z_std=(data.z .- 0.25) ./ 2.0,
            x_std=(data.x .- derived_mean(data.x)) ./ derived_sd(data.x))) begin
        sigma ~ Exponential(1)
        mu ~ 1 + z_std + x_std
        y .~ Normal.(mu, sigma)
    end
    rk, _ = rk_same_density(derived, host)
    for name in (:z_loc, :z_scale, :x_moments)
        rk_in_graph(rk, name, ())
    end
    @test inferred_statement_type(rk, :z_loc) === Float64
    @test inferred_statement_type(rk, :z_scale) === Float64
    @test inferred_statement_type(rk, :x_moments) === Vector{Float64}
    # Also check the warnings for an unbound cut through a plate. RK may skip
    # recipes with untyped inputs, so the direct inference checks above matter.
    subjects = (; subject=collect(1:6), age=[31.0, 45.0, 52.0, 38.0, 60.0, 27.0],
        obs_subject=repeat(1:6, inner=3), t=repeat([0.5, 1.0, 2.0], 6),
        y=randn(rng, 18), age_center=42.0, age_spread=11.0)
    plate = brm(subjects, quote
        sigma ~ Exponential(1)
        age_loc = constant(age_center)
        age_scale = constant(age_spread)
        age_std = (age .- age_loc) / age_scale
        log_k ~ 1 + age_std + (1 | subject)
        rows = groups(obs_subject => subject)
        @plate for i in eachindex(log_k)
            mu = exp.(-exp(log_k[i]) .* t[rows[i]])
            y[rows[i]] .~ Normal.(mu, sigma)
            loc[i] = mu
        end
    end; mod=@__MODULE__)
    @test isempty(uninferred_values(RKBRMI(plate), (:loc,)))
end

@stestset "a column assignment recomputes a scalar assignment it reads" begin
    # `m` is a model value a prior could read by name; `tc` is a column.
    # (`sum` has a Stan translation, `Statistics.mean` none.)
    derived = @brm flat begin
        sigma ~ Exponential(1)
        m = sum(t)
        tc = t .- 0.1 * m
        mu ~ 1 + tc
        y .~ Normal.(mu, sigma)
    end
    host = @brm merge(flat, (; tc=flat.t .- 0.1 * sum(flat.t))) begin
        sigma ~ Exponential(1)
        m = sum(t)
        mu ~ 1 + tc
        y .~ Normal.(mu, sigma)
    end
    sb = sb_same_program(derived, host)
    rk, rkh = rk_same_density(derived, host)
    rk_in_graph(rk, :tc, (:t,))
    # A replay design's sum, as `t .- 0.1 * sum(t)` written inline would read it.
    design = (; t=flat.t[1:12] .+ 3.0, x=flat.x[1:12], g=flat.g[1:12], y=flat.y[1:12])
    expected = merge(design, (; tc=design.t .- 0.1 * sum(design.t)))
    @test stan_data(reprocess(sb, design))[:tc] ≈ expected.tc
    u = fill(0.1, length(coordinate_names(rk.model.layout)))
    density(backend) = rk_density(backend, u)
    @test density(reprocess(rk, design)) ≈ density(reprocess(rkh, expected)) atol=1e-10
end

# Every other site that reads a raw column, each against the same model given
# the column as data.
derived_side(h::AbstractVector) = [c == "u" ? 1 : 2 for c in h]
derived_label(v::AbstractVector) = string.(v) .* "_x"
sites = let n = N
    (; t=flat.t, x=flat.x, g=flat.g, y=flat.y, h=["u", "v"][mod1.(1:n, 2)],
        lo_raw=fill(-3.0, n), ny=rand(rng, 3:8, n), yp=exp.(randn(rng, n)),
        time=collect(1.0:n), age=randn(rng, 4), sid=mod1.(1:n, 4),
        rm=Float64.(flat.x .> 0), pid=repeat(1:6, inner=4),
        day=repeat(4.0:-1.0:1.0, outer=6), from=[1, 2, 3], to=[2, 3, 4])
end
sites = merge(sites, (; ky=[rand(rng, 0:v) for v in sites.ny]))
site_lev = derived_codes(sites.g)
with(extra) = merge(sites, extra)

@stestset "every other raw-column site reads a data-only assignment" begin
    cases = [
        ("uncorrelated ||",
         (@brm sites begin sigma ~ Exponential(1); lev = derived_codes(g)
            mu ~ 1 + (1 + x || lev); y .~ Normal.(mu, sigma) end),
         (@brm with((; lev=site_lev)) begin sigma ~ Exponential(1)
            mu ~ 1 + (1 + x || lev); y .~ Normal.(mu, sigma) end)),
        ("shared |ID|",
         (@brm sites begin lev = derived_codes(g); mu ~ 1 + (1 | p | lev)
            log(sigma) ~ 1 + (1 | p | lev); y .~ Normal.(mu, sigma) end),
         (@brm with((; lev=site_lev)) begin mu ~ 1 + (1 | p | lev)
            log(sigma) ~ 1 + (1 | p | lev); y .~ Normal.(mu, sigma) end)),
        ("stratum of gr(g, by = ...)",
         (@brm sites begin sigma ~ Exponential(1); side = derived_side(h)
            mu ~ 1 + (1 | gr(g, by = side)); y .~ Normal.(mu, sigma) end),
         (@brm with((; side=derived_side(sites.h))) begin sigma ~ Exponential(1)
            mu ~ 1 + (1 | gr(g, by = side)); y .~ Normal.(mu, sigma) end)),
        ("group of gr(g, by = ...)",
         (@brm sites begin sigma ~ Exponential(1); lev = derived_codes(g)
            mu ~ 1 + (1 | gr(lev, by = h)); y .~ Normal.(mu, sigma) end),
         (@brm with((; lev=site_lev)) begin sigma ~ Exponential(1)
            mu ~ 1 + (1 | gr(lev, by = h)); y .~ Normal.(mu, sigma) end)),
        ("multi-membership",
         (@brm sites begin sigma ~ Exponential(1); lev = derived_codes(g)
            lev2 = derived_same(reverse(lev)); mu ~ 1 + (1 | mm(lev, lev2))
            y .~ Normal.(mu, sigma) end),
         (@brm with((; lev=site_lev, lev2=reverse(site_lev))) begin sigma ~ Exponential(1)
            mu ~ 1 + (1 | mm(lev, lev2)); y .~ Normal.(mu, sigma) end)),
        ("spline",
         (@brm sites begin sigma ~ Exponential(1); tt = derived_shift(t)
            mu ~ 1 + s(tt); y .~ Normal.(mu, sigma) end),
         (@brm with((; tt=sites.t .+ 0.5)) begin sigma ~ Exponential(1)
            mu ~ 1 + s(tt); y .~ Normal.(mu, sigma) end)),
        ("interaction",
         (@brm sites begin sigma ~ Exponential(1); tt = derived_shift(t)
            mu ~ 1 + x * tt; y .~ Normal.(mu, sigma) end),
         (@brm with((; tt=sites.t .+ 0.5)) begin sigma ~ Exponential(1)
            mu ~ 1 + x * tt; y .~ Normal.(mu, sigma) end)),
        ("center and zscale",
         (@brm sites begin sigma ~ Exponential(1); tt = derived_shift(t)
            mu ~ 1 + center(tt) + zscale(tt) & x; y .~ Normal.(mu, sigma) end),
         (@brm with((; tt=sites.t .+ 0.5)) begin sigma ~ Exponential(1)
            mu ~ 1 + center(tt) + zscale(tt) & x; y .~ Normal.(mu, sigma) end)),
        ("tensor spline",
         (@brm sites begin sigma ~ Exponential(1); tt = derived_shift(t)
            mu ~ 1 + t2(tt, x); y .~ Normal.(mu, sigma) end),
         (@brm with((; tt=sites.t .+ 0.5)) begin sigma ~ Exponential(1)
            mu ~ 1 + t2(tt, x); y .~ Normal.(mu, sigma) end)),
        ("exact gp",
         (@brm sites begin sigma ~ Exponential(1); tt = derived_shift(t)
            mu ~ 1 + gp(tt); y .~ Normal.(mu, sigma) end),
         (@brm with((; tt=sites.t .+ 0.5)) begin sigma ~ Exponential(1)
            mu ~ 1 + gp(tt); y .~ Normal.(mu, sigma) end)),
        ("hsgp data axis",
         (@brm sites begin sigma ~ Exponential(1); tt = derived_shift(t)
            mu ~ 1 + hsgp(tt; k = 5); y .~ Normal.(mu, sigma) end),
         (@brm with((; tt=sites.t .+ 0.5)) begin sigma ~ Exponential(1)
            mu ~ 1 + hsgp(tt; k = 5); y .~ Normal.(mu, sigma) end)),
        ("hsgp rows mask",
         (@brm sites begin sigma ~ Exponential(1); keep = derived_same(rm)
            mu ~ 1 + hsgp(x; k = 4, rows = keep); y .~ Normal.(mu, sigma) end),
         (@brm with((; keep=copy(sites.rm))) begin sigma ~ Exponential(1)
            mu ~ 1 + hsgp(x; k = 4, rows = keep); y .~ Normal.(mu, sigma) end)),
        ("measurement error",
         (@brm sites begin sigma ~ Exponential(1); tt = derived_shift(t)
            mu ~ 1 + me(tt, 0.2); y .~ Normal.(mu, sigma) end),
         (@brm with((; tt=sites.t .+ 0.5)) begin sigma ~ Exponential(1)
            mu ~ 1 + me(tt, 0.2); y .~ Normal.(mu, sigma) end)),
        ("ar time",
         (@brm sites begin sigma ~ Exponential(1); tm = derived_same(time)
            mu ~ 1 + ar(tm; p = 1); y .~ Normal.(mu, sigma) end),
         (@brm with((; tm=copy(sites.time))) begin sigma ~ Exponential(1)
            mu ~ 1 + ar(tm; p = 1); y .~ Normal.(mu, sigma) end)),
        ("dar time",
         (@brm sites begin sigma ~ Exponential(1); tm = derived_same(time)
            mu ~ 1 + dar(tm; p = 1); y .~ Normal.(mu, sigma) end),
         (@brm with((; tm=copy(sites.time))) begin sigma ~ Exponential(1)
            mu ~ 1 + dar(tm; p = 1); y .~ Normal.(mu, sigma) end)),
        ("areal field",
         (@brm sites begin sigma ~ Exponential(1); area = derived_codes(g)
            mu ~ 1 + car(area; edges = (from, to), type = :icar); y .~ Normal.(mu, sigma) end),
         (@brm with((; area=site_lev)) begin sigma ~ Exponential(1)
            mu ~ 1 + car(area; edges = (from, to), type = :icar); y .~ Normal.(mu, sigma) end)),
        ("indexed standardize",
         (@brm sites begin sigma ~ Exponential(1); gi = derived_same(sid)
            mu ~ 1 + x + standardize(age)[gi]; y .~ Normal.(mu, sigma) end),
         (@brm with((; gi=copy(sites.sid))) begin sigma ~ Exponential(1)
            mu ~ 1 + x + standardize(age)[gi]; y .~ Normal.(mu, sigma) end)),
        ("factor reference",
         (@brm sites begin sigma ~ Exponential(1); lev = derived_codes(g)
            mu ~ 1 + factor(lev; ref = 2); y .~ Normal.(mu, sigma) end),
         (@brm with((; lev=site_lev)) begin sigma ~ Exponential(1)
            mu ~ 1 + factor(lev; ref = 2); y .~ Normal.(mu, sigma) end)),
        ("bare categorical",
         (@brm sites begin sigma ~ Exponential(1); cat = derived_label(g)
            mu ~ 0 + cat; y .~ Normal.(mu, sigma) end),
         (@brm with((; cat=derived_label(sites.g))) begin sigma ~ Exponential(1)
            mu ~ 0 + cat; y .~ Normal.(mu, sigma) end)),
        ("censoring bound",
         (@brm sites begin sigma ~ Exponential(1); lo = derived_shift(lo_raw)
            mu ~ 1 + x; y .~ censored.(Normal.(mu, sigma), lo, nothing) end),
         (@brm with((; lo=sites.lo_raw .+ 0.5)) begin sigma ~ Exponential(1)
            mu ~ 1 + x; y .~ censored.(Normal.(mu, sigma), lo, nothing) end)),
        ("truncation bound",
         (@brm sites begin sigma ~ Exponential(1); lo = derived_shift(lo_raw)
            mu ~ 1 + x; y .~ truncated.(Normal.(mu, sigma), lo, 10.0) end),
         (@brm with((; lo=sites.lo_raw .+ 0.5)) begin sigma ~ Exponential(1)
            mu ~ 1 + x; y .~ truncated.(Normal.(mu, sigma), lo, 10.0) end)),
        ("interval bound",
         (@brm sites begin sigma ~ Exponential(1); up = derived_shift(y)
            mu ~ 1 + x; y .~ interval_censored.(Normal.(mu, sigma), up) end),
         (@brm with((; up=sites.y .+ 0.5)) begin sigma ~ Exponential(1)
            mu ~ 1 + x; y .~ interval_censored.(Normal.(mu, sigma), up) end)),
        ("trials",
         (@brm sites begin nt = derived_same(ny); eta ~ 1 + x
            ky .~ Binomial.(nt, logistic.(eta)) end),
         (@brm with((; nt=copy(sites.ny))) begin eta ~ 1 + x
            ky .~ Binomial.(nt, logistic.(eta)) end)),
        ("observed response",
         (@brm sites begin sigma ~ Exponential(1); ly = log.(yp)
            mu ~ 1 + x; ly .~ Normal.(mu, sigma) end),
         (@brm with((; ly=log.(sites.yp))) begin sigma ~ Exponential(1)
            mu ~ 1 + x; ly .~ Normal.(mu, sigma) end)),
        ("plate over groups(g)",
         (@brm sites begin sigma ~ Exponential(1); q = derived_same(pid); mu ~ 1 + x
            @plate for p in groups(q); y[p] ~ Normal(mu[p], sigma); end end),
         (@brm with((; q=copy(sites.pid))) begin sigma ~ Exponential(1); mu ~ 1 + x
            @plate for p in groups(q); y[p] .~ Normal.(mu[p], sigma); end end)),
        ("plate order",
         (@brm sites begin sigma ~ Exponential(1); dd = derived_same(day); mu ~ 1 + x
            @plate for p in groups(pid; order = dd); y[p] ~ Normal(mu[p], sigma); end end),
         (@brm with((; dd=copy(sites.day))) begin sigma ~ Exponential(1); mu ~ 1 + x
            @plate for p in groups(pid; order = dd); y[p] .~ Normal.(mu[p], sigma); end end)),
    ]
    for (label, derived, host) in cases
        @testset "$label" begin
            sb_same_program(derived, host)
            rk_same_density(derived, host)
        end
    end
end

const selection_calls = Ref(0)
function selected_positions(n)
    selection_calls[] += 1
    findall(n .> 0)
end

@stestset "a grouping on selected rows sizes the predictor on binding and replay" begin
    data = (; group=[1, 2, 1, 2, 1, 2], n=[2, 0, 3, 1, 0, 4], k=[1, 0, 2, 1, 0, 2])
    selected = @brm begin
        rows = findall(n .>= cutoff)
        g = group[rows]
        trials = n[rows]
        successes = k[rows]
        logit(p) ~ 1 + (1 | g)
        sd(p, g) ~ Exponential(1)
        effect(p, Intercept) ~ Normal(0, 1)
        successes .~ Binomial.(trials, p)
    end
    supplied = @brm begin
        logit(p) ~ 1 + (1 | g)
        sd(p, g) ~ Exponential(1)
        effect(p, Intercept) ~ Normal(0, 1)
        successes .~ Binomial.(trials, p)
    end
    full = (; data..., cutoff=0)
    fit = selected(full)
    rk, sb = RKBRMI(fit), SBBRMI(fit; mod=@__MODULE__)
    u = collect(range(-0.4, 0.4; length=rk.model.layout.total))
    probabilities(model) = only(rk_draw_values(model, reshape(u, :, 1), (:p,)).p)
    all_p = probabilities(rk)
    @test length(all_p) == length(data.n)
    for cutoff in (1, 2)
        design = (; data..., cutoff)
        rows = findall(data.n .>= cutoff)
        expected = supplied((; g=data.group[rows], trials=data.n[rows], successes=data.k[rows]))
        bound = selected(design)
        @test BRM.column_data(bound, :g) == data.group[rows]
        @test BRM._brm_operand_shape(BRM._brm_operation(bound, :p)) == (length(rows),)
        @test stan_data(reprocess(sb, design)) == stan_data(sb_same_program(bound, expected))
        replay = reprocess(rk, design)
        @test probabilities(replay) ≈ all_p[rows]
        @test rk_density(replay, u) ≈ rk_density(RKBRMI(expected), u) atol=1e-10
    end

    # Julia broadcast still rejects a full trial vector beside a shorter predictor.
    @test_throws "have 6 entries and 4 entries" @brm data begin
        rows = findall(n .> 0)
        g = group[rows]
        logit(p) ~ 1 + (1 | g)
        k .~ Binomial.(n, p)
    end

    # Inspecting a declaration must not run a caller's helper to count rows.
    deferred = @brm data begin
        rows = selected_positions(n)
        g = group[rows]
        logit(p) ~ 1 + (1 | g)
        k .~ Binomial.(n, p)
    end
    @test selection_calls[] == 0
    @test_throws "have 6 entries and 4 entries" RKBRMI(deferred)
    @test selection_calls[] > 0
end

@stestset "grouping options and replays over a data-only grouping" begin
    derived = @brm sites begin
        sigma ~ Exponential(1)
        lev = derived_codes(g)
        mu ~ 1 + x + (1 | lev)
        y .~ Normal.(mu, sigma)
    end
    host = @brm with((; lev=site_lev)) begin
        sigma ~ Exponential(1)
        mu ~ 1 + x + (1 | lev)
        y .~ Normal.(mu, sigma)
    end
    for options in ((; cv_groups=(:lev,)), (; centered_groups=(:lev,)),
            (; total_groups=()), (; s2z_groups=(:lev,), s2z_rho=0.5))
        a, b = SBBRMI(derived; mod=@__MODULE__, options...), SBBRMI(host; mod=@__MODULE__, options...)
        @test sprint(show, stan_code(a)) == sprint(show, stan_code(b))
        @test stan_data(a) == stan_data(b)
    end
    design = (; t=flat.t[1:8], x=flat.x[1:8], g=["d", "c", "b", "a", "a", "b", "c", "d"],
        y=flat.y[1:8], h=sites.h[1:8])
    host_design = merge(design, (; lev=derived_codes(design.g)))
    replayed = reprocess(SBBRMI(derived; mod=@__MODULE__), design)
    expected = reprocess(SBBRMI(host; mod=@__MODULE__), host_design)
    @test sprint(show, stan_code(replayed)) == sprint(show, stan_code(expected))
    @test stan_data(replayed) == stan_data(expected)
    rk, rkh = RKBRMI(derived), RKBRMI(host)
    u = fill(0.1, rk.model.layout.total)
    density(backend) = rk_density(backend, u)
    @test density(reprocess(rk, design; resample_groups=(:lev,))) ≈
        density(reprocess(rkh, host_design; resample_groups=(:lev,))) atol=1e-10
end

@stestset "a replay that cannot evaluate a data-only assignment" begin
    derived = @brm sites begin
        sigma ~ Exponential(1)
        tt = derived_shift(t)
        mu ~ 1 + x + tt
        y .~ Normal.(mu, sigma)
    end
    replay = (; x=sites.x[1:5], y=sites.y[1:5])
    message = try
        reprocess(SBBRMI(derived; mod=@__MODULE__), replay)
        ""
    catch err
        sprint(showerror, err)
    end
    @test occursin("cannot evaluate data-only assignment `tt`", message)
end

# A function with only a Stan definition has no Julia method for the data, so
# its assignment stays a model value that Stan computes.
StanBlocks.@deffun derived_stan_shift(x::vector[n])::vector[n] = x + rep_vector(0.5, n)

@stestset "a Stan-only function keeps its assignment a model value" begin
    model = @brm sites begin
        sigma ~ Exponential(1)
        tt = derived_stan_shift(t)
        mu ~ 1 + x
        y .~ Normal.(mu + tt, sigma)
    end
    sb = SBBRMI(model; mod=@__MODULE__)
    @test occursin("derived_stan_shift(t)", sprint(show, stan_code(sb)))
    @test !haskey(stan_data(sb), :tt)
end

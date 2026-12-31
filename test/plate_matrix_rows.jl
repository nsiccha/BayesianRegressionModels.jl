# test/plate_matrix_rows.jl — whole rows of a matrix read in a `@plate` cell:
# `G[p, :]` in a `groups(g)` plate, `G[rows[i], :]` through a binding (snag
# `mixed-membership-1a1930a6`, design decision `0b9jgl5`).
#
# The cell reads its rows of a model-scope matrix (an assignment such as
# `reshape(g, N, n)`, the n curves of a grouped HSGP side by side) or of a data
# matrix, as the Julia loop does. Checked: the density and gradient equal the
# same model read column by column (`g1[p]`, `g2[p]`) on RKBRMI and SBBRMI,
# RKBRMI against Stan through the coordinate transport, a data matrix, the
# binding form, and the refusals. In an `eachindex` plate, `M[i, :]`,
# `M[:, i]` and `M[i, j]` read the matrix at the cell's position (snag
# `rkbrmi-plate-rea-fe7444ae`); a lone `M[i, 2]` on RKBRMI is checked against
# plain Julia (ReactiveKernelsPPL 0.1.402, snag `plate-cell-entry-0ee25c6b`).
#
# Run: julia --startup-file=no --project=test test/plate_matrix_rows.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random

function rows_data(; S=3, T=4, n=2, seed=4)
    rng = Xoshiro(seed)
    t = repeat(collect(range(0.0, 1.0; length=T)), S)
    series = repeat(1:S, inner=T)
    N = length(t)
    (; y=round.(randn(rng, N); digits=3), t, series, n, N, labels=collect(1:S),
        tg=repeat(t, n), cg=repeat(1:n, inner=N), p1=collect(1:N), p2=collect(N+1:2N),
        X=round.(randn(rng, N, n); digits=3))
end
const D = rows_data()

# The n curves of a grouped HSGP side by side, read as whole rows per series.
by_rows(data) = @brm data begin
    sigma ~ Exponential(1.0)
    mu ~ 0 + (1 | series)
    g ~ 0 + hsgp(tg; by = cg, k = 3)
    G = reshape(g, N, n)
    @plate for p in groups(series)
        theta ~ Dirichlet(n, 1.0)
        y[p] .~ Normal.(mu[p] .+ G[p, :] * theta, sigma)
    end
end
# The same model, one column at a time.
by_columns(data) = @brm data begin
    sigma ~ Exponential(1.0)
    mu ~ 0 + (1 | series)
    g ~ 0 + hsgp(tg; by = cg, k = 3)
    g1 = g[p1]
    g2 = g[p2]
    @plate for p in groups(series)
        theta ~ Dirichlet(n, 1.0)
        y[p] .~ Normal.(mu[p] .+ theta[1] .* g1[p] .+ theta[2] .* g2[p], sigma)
    end
end
# Through a binding, in a plate over the series labels.
by_binding(data) = @brm data begin
    sigma ~ Exponential(1.0)
    mu ~ 0 + (1 | series)
    g ~ 0 + hsgp(tg; by = cg, k = 3)
    G = reshape(g, N, n)
    rows = groups(series => labels)
    @plate for i in eachindex(labels)
        theta ~ Dirichlet(n, 1.0)
        y[rows[i]] .~ Normal.(mu[rows[i]] .+ G[rows[i], :] * theta, sigma)
    end
end
# Rows of a data matrix, against its columns read one at a time.
data_rows(data) = @brm data begin
    sigma ~ Exponential(1.0)
    b ~ Normal(0.0, 1.0)
    @plate for p in groups(series)
        w ~ Normal(0.0, 1.0)
        y[p] .~ Normal.(b .+ X[p, :] * [w, 1.0], sigma)
    end
end
data_columns(data) = @brm merge(data, (; x1=data.X[:, 1], x2=data.X[:, 2])) begin
    sigma ~ Exponential(1.0)
    b ~ Normal(0.0, 1.0)
    @plate for p in groups(series)
        w ~ Normal(0.0, 1.0)
        y[p] .~ Normal.(b .+ w .* x1[p] .+ x2[p], sigma)
    end
end

const AD = AutoEnzyme(; mode=Enzyme.Reverse)
const FOLDER = mkpath(joinpath(tempdir(), "brm-plate-matrix-rows"))

# The two spellings give the same coordinates, density and gradient on both
# backends, and RKBRMI agrees with Stan through the transport.
function check_same(a, b, label; points=3)
    ra, rb = RKBRMI(a), RKBRMI(b)
    names = coordinate_names(ra.model.layout)
    @test names == coordinate_names(rb.model.layout)
    pa = rk_logdensity_problem(check_rk_source_roundtrip(ra); ad_backend=AD)
    pb = rk_logdensity_problem(rb; ad_backend=AD)
    sa = SBBRMI(a; mod=@__MODULE__, total_groups=())
    sta = StanBlocks.stan_instantiate(sa; path=joinpath(FOLDER, label * "_a.stan"))
    stb = StanBlocks.stan_instantiate(SBBRMI(b; mod=@__MODULE__, total_groups=());
        path=joinpath(FOLDER, label * "_b.stan"))
    stan_names = BridgeStan.param_unc_names(sta.model)
    @test stan_names == BridgeStan.param_unc_names(stb.model)
    t = brm_coordinate_transport(ra, sa, String.(stan_names))
    rng = Xoshiro(17)
    for _ in 1:points
        u = 0.3 .* randn(rng, length(names))
        va, ga = LogDensityProblems.logdensity_and_gradient(pa, u)
        vb, gb = LogDensityProblems.logdensity_and_gradient(pb, u)
        @test va ≈ vb atol=1e-12 rtol=1e-13
        @test ga ≈ gb atol=1e-11 rtol=1e-12
        v = brm_rk_to_stan(t, u)
        sva, sga = BridgeStan.log_density_gradient(sta.model, v; propto=false, jacobian=true)
        svb, sgb = BridgeStan.log_density_gradient(stb.model, v; propto=false, jacobian=true)
        @test sva ≈ svb atol=1e-12 rtol=1e-13
        @test sga ≈ sgb atol=1e-11 rtol=1e-12
        @test va ≈ sva atol=1e-10 rtol=1e-11
        @test ga ≈ brm_stan_to_rk(t, sga) atol=1e-9 rtol=1e-10
    end
end

@stestset "G[p, :] reads a series' rows of the curves, as their columns do" begin
    check_same(by_rows(D), by_columns(D), "groups")
end

@stestset "G[rows[i], :] through a binding" begin
    check_same(by_binding(D), by_columns(D), "binding")
end

@stestset "rows of a data matrix" begin
    check_same(data_rows(D), data_columns(D), "data")
    # A replay gathers the rows of the new matrix.
    sb = SBBRMI(data_rows(D); mod=@__MODULE__, total_groups=())
    @test reprocess(sb, D).data == sb.data
    first_series = findall(==(1), D.series)
    part = merge(D, (; y=D.y[first_series], series=D.series[first_series], X=D.X[first_series, :]))
    replayed = reprocess(sb, part)
    @test any(==([part.X]), values(replayed.data))
    @test_throws "rows" reprocess(sb, merge(part, (; X=D.X)))
end

@stestset "the description reads the rows and the reshape as written" begin
    r = brm_description(SBBRMI(by_rows(D); total_groups=()))
    @test r.complete
    @test "\\mathrm{G}=\\operatorname{reshape}_{\\mathrm{N}\\times \\mathrm{n},\\mathrm{col}}\\left(\\mathrm{g}\\right)" in r.equations
    @test any(e -> occursin("{\\mathrm{G}}_{J_{p},\\cdot} \\cdot \\mathrm{theta}", e), r.equations)
end

# In an `eachindex` plate the cell index is a position: `M[i, :]` is row `i`
# of a model-scope or data matrix, as the Julia loop reads it, with no
# grouping column (snag `rkbrmi-plate-rea-fe7444ae`). The reporter's model is
# checked against plain Julia on RKBRMI; its outer product does not transpile
# on SBBRMI yet (StanBlocks snag `slic-outer-produ-79489225`), so the other
# reads use a reshaped matrix. Compare the cell index with an identity data
# index on both backends, then use repeated, reordered indices to distinguish
# a lookup by value from a lookup by position.
const P = (; n4=4, n3=3, n12=12, y=[0.5, 1.0, 2.0, 3.0], c=[1.0, 2.0, 0.5, 1.5],
    idx=[1, 2, 3, 4], X=[0.3 -1.2 0.8; 1.1 0.4 -0.5; -0.7 0.9 0.2; 0.5 -0.3 1.4],
    wts=[0.5, -1.0, 2.0])

reporter_rows(data) = @brm data begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = exp.(v) * transpose(exp.(w))
    @plate for i in eachindex(y)
        share = M[i, :] ./ sum(M[i, :])
        y[i] ~ Normal(c[i] * share[1], 1.0)
    end
end
function reporter_rows_density(names, u, data)
    v = u[findall(n -> startswith(string(n), "v"), names)]
    w = u[findall(n -> startswith(string(n), "w"), names)]
    M = exp.(v) * transpose(exp.(w))
    lp = sum(logpdf.(Normal(0.0, 1.0), v)) + sum(logpdf.(Normal(0.0, 1.0), w))
    for i in eachindex(data.y)
        share = M[i, :] ./ sum(M[i, :])
        lp += logpdf(Normal(data.c[i] * share[1], 1.0), data.y[i])
    end
    lp
end

row_at_cell(data) = @brm data begin
    z[1:n12] .~ Normal.(0.0, 1.0)
    M = reshape(exp.(z), n4, n3)
    @plate for i in eachindex(y)
        share = M[i, :] ./ sum(M[i, :])
        y[i] ~ Normal(c[i] * share[1], 1.0)
    end
end
row_axis(data) = @brm data begin
    z[1:n12] .~ Normal.(0.0, 1.0)
    M = reshape(exp.(z), n4, n3)
    @plate for i in axes(M, 1)
        share = M[i, :] ./ sum(M[i, :])
        y[i] ~ Normal(c[i] * share[1], 1.0)
    end
end
row_at_index(data) = @brm data begin
    z[1:n12] .~ Normal.(0.0, 1.0)
    M = reshape(exp.(z), n4, n3)
    @plate for i in eachindex(y)
        share = M[idx[i], :] ./ sum(M[idx[i], :])
        y[i] ~ Normal(c[i] * share[1], 1.0)
    end
end
column_at_cell(data) = @brm data begin
    z[1:n12] .~ Normal.(0.0, 1.0)
    Mt = reshape(exp.(z), n3, n4)
    @plate for i in axes(y, 1)
        y[i] ~ Normal(c[i] * log(sum(Mt[:, i])), 1.0)
    end
end
column_at_index(data) = @brm data begin
    z[1:n12] .~ Normal.(0.0, 1.0)
    Mt = reshape(exp.(z), n3, n4)
    @plate for i in axes(y, 1)
        y[i] ~ Normal(c[i] * log(sum(Mt[:, idx[i]])), 1.0)
    end
end
entry_at_cell(data) = @brm data begin
    z[1:n12] .~ Normal.(0.0, 1.0)
    M = reshape(exp.(z), n4, n3)
    @plate for i in eachindex(y)
        y[i] ~ Normal(c[i] * log(M[i, 2]), 1.0)
    end
end
data_row_at_cell(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for i in eachindex(y)
        y[i] ~ Normal(b * sum(X[i, :] .* wts), 1.0)
    end
end
data_row_axis(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for i in axes(X, 1)
        y[i] ~ Normal(b * sum(X[i, :] .* wts), 1.0)
    end
end
data_row_at_index(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for i in eachindex(y)
        y[i] ~ Normal(b * sum(X[idx[i], :] .* wts), 1.0)
    end
end
# An entry beside the row of the same cell. `M[i]` names no axis and is refused.
# `M[idx[i]]` counts by column, so with `idx = 1:4` it is `M[i, 1]`.
entry_and_row_at_cell(data) = @brm data begin
    z[1:n12] .~ Normal.(0.0, 1.0)
    M = reshape(exp.(z), n4, n3)
    @plate for i in eachindex(y)
        y[i] ~ Normal(c[i] * (M[i, 1] + sum(M[i, :])), 1.0)
    end
end
slice_and_row_at_cell(data) = @brm data begin
    z[1:n12] .~ Normal.(0.0, 1.0)
    M = reshape(exp.(z), n4, n3)
    @plate for i in eachindex(y)
        y[i] ~ Normal(c[i] * (M[i] + sum(M[i, :])), 1.0)
    end
end
entry_and_row_at_index(data) = @brm data begin
    z[1:n12] .~ Normal.(0.0, 1.0)
    M = reshape(exp.(z), n4, n3)
    @plate for i in eachindex(y)
        y[i] ~ Normal(c[i] * (M[idx[i]] + sum(M[idx[i], :])), 1.0)
    end
end

function check_same_rk(a, b; points=3)
    ra, rb = RKBRMI(a), RKBRMI(b)
    names = coordinate_names(ra.model.layout)
    @test names == coordinate_names(rb.model.layout)
    pa = rk_logdensity_problem(check_rk_source_roundtrip(ra); ad_backend=AD)
    pb = rk_logdensity_problem(rb; ad_backend=AD)
    rng = Xoshiro(5)
    for _ in 1:points
        u = 0.3 .* randn(rng, length(names))
        va, ga = LogDensityProblems.logdensity_and_gradient(pa, u)
        vb, gb = LogDensityProblems.logdensity_and_gradient(pb, u)
        @test va ≈ vb atol=1e-12 rtol=1e-13
        @test ga ≈ gb atol=1e-11 rtol=1e-12
    end
end

@stestset "the reporter's M[i, :] is row i on RKBRMI, as in plain Julia" begin
    rk = RKBRMI(reporter_rows(P))
    names = coordinate_names(rk.model.layout)
    problem = rk_logdensity_problem(check_rk_source_roundtrip(rk); ad_backend=AD)
    rng = Xoshiro(3)
    for _ in 1:3
        u = 0.4 .* randn(rng, length(names))
        @test LogDensityProblems.logdensity(problem, u) ≈
            reporter_rows_density(names, u, P) atol=1e-12 rtol=1e-13
    end
end

# The density of `entry_at_cell` as plain Julia computes it; `u` is `z`.
function entry_density(u, data)
    M = reshape(exp.(u), data.n4, data.n3)
    sum(logpdf.(Normal(0.0, 1.0), u)) + sum(logpdf(Normal(data.c[i] * log(M[i, 2]), 1.0),
        data.y[i]) for i in eachindex(data.y))
end

@stestset "M[i, :], M[:, i] and M[i, 2] read the cell's row, column and entry" begin
    check_same(row_at_cell(P), row_at_index(P), "row_at_cell")
    check_same(column_at_cell(P), column_at_index(P), "column_at_cell")
    sa = SBBRMI(entry_at_cell(P); mod=@__MODULE__, total_groups=())
    sta = StanBlocks.stan_instantiate(sa; path=joinpath(FOLDER, "entry_at_cell.stan"))
    @test BridgeStan.param_unc_names(sta.model) == ["z.$k" for k in 1:P.n12]
    rng = Xoshiro(29)
    for _ in 1:3
        u = 0.3 .* randn(rng, P.n12)
        @test BridgeStan.log_density(sta.model, u; propto=false, jacobian=true) ≈
            entry_density(u, P) atol=1e-10 rtol=1e-11
    end
    # RKBRMI emits the lone entry as written; from ReactiveKernelsPPL 0.1.402
    # the plate keeps its cells for it (snag `plate-cell-entry-0ee25c6b`).
    rk = RKBRMI(entry_at_cell(P))
    @test coordinate_names(rk.model.layout) == [Symbol("z.$k") for k in 1:P.n12]
    problem = rk_logdensity_problem(check_rk_source_roundtrip(rk); ad_backend=AD)
    rng = Xoshiro(31)
    for _ in 1:3
        u = 0.3 .* randn(rng, P.n12)
        @test LogDensityProblems.logdensity(problem, u) ≈ entry_density(u, P) atol=1e-12
    end
end

@stestset "X[i, :] reads row i of a data matrix" begin
    check_same(data_row_at_cell(P), data_row_at_index(P), "data_row_at_cell")
end

@stestset "M[idx[i], :] reorders rows and can use a row twice" begin
    data = merge(P, (; idx=[3, 1, 3, 2]))
    model = row_at_index(data)
    rk, problem = consumer_problem(model)
    sb = SBBRMI(model; mod=@__MODULE__, total_groups=())
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(FOLDER, "row_at_index.stan"))
    transport = brm_coordinate_transport(rk, sb, String.(BridgeStan.param_unc_names(stan.model)))
    # Row j is [j, 1, 1], so the first share is j / (j + 2).
    z = log.([1., 2., 3., 4., ones(8)...])
    means = [0.6, 2/3, 0.3, 0.75]
    expected = sum(logpdf.(Normal(), z)) + sum(logpdf.(Normal.(means, 1.0), data.y))
    value, gradient = LogDensityProblems.logdensity_and_gradient(problem, z)
    sv, sg = BridgeStan.log_density_gradient(stan.model, brm_rk_to_stan(transport, z);
        propto=false, jacobian=true)
    @test value ≈ expected atol=1e-12
    @test sv ≈ expected atol=1e-12
    @test brm_stan_to_rk(transport, sg) ≈ gradient atol=1e-10
end

@stestset "only scalar row indices give vectors in a Stan cell" begin
    data = Dict(:idx => [2, 1], :rows => [[2], [1, 2]])
    scope = BRM._SBCellScope(@__MODULE__, data, [:idx, :rows], [:j, :ks], :cells, :(M[idx, :]))
    spell(x) = BRM._sb_cell_value(x, scope)
    @test spell(:(M[2, :])) == :(transpose(M[2, :]))
    @test spell(:(M[j, :])) == :(transpose(M[j, :]))
    # StanBlocks learns there whether a named index is true/false.
    rows(index) = :(M[$(BRM.brm_axis_index)(M, $index, 1), :])
    @test spell(:(M[idx, :])) == rows(:idx)
    @test spell(:(M[ks, :])) == rows(:ks)
    @test spell(:(M[1:2, :])) == :(M[1:2, :])
end

@stestset "axes(M, 1) gives one cell per row of a model or data matrix" begin
    check_same(row_axis(P), row_at_cell(P), "row_axis")
    check_same(data_row_axis(P), data_row_at_cell(P), "data_row_axis")
    # A model matrix remains the range even beside a bound response vector.
    main = BRM._rk_emit_ast(BRM._brm_rk_plan(row_axis(P))).main
    @test occursin("axes(M, 1)", sprint(Base.show_unquoted, main))
    shorter = merge(P, (; X=P.X[1:2, :], y=P.y[1:2]))
    sb(data) = SBBRMI(data_row_axis(data); mod=@__MODULE__, total_groups=())
    @test stan_data(reprocess(sb(P), shorter)) == stan_data(sb(shorter))
    @test any(p -> occursin("first axis of `X`", p), brm_description(sb(P)).prose)
end

@stestset "axes(M, 1) alone sizes a collected output and keeps linear reads" begin
    cells = @brm P begin
        b ~ Normal(0.0, 1.0)
        @plate for i in axes(X, 1)
            mu[i] = b * (X[i] + sum(X[i, :]))
        end
        y .~ Normal.(mu, 1.0)
    end
    x = [P.X[i] + sum(P.X[i, :]) for i in axes(P.X, 1)]
    reference = @brm (; x, P.y) begin
        b ~ Normal(0.0, 1.0)
        @plate for i in eachindex(y)
            y[i] ~ Normal(b * x[i], 1.0)
        end
    end
    check_same(cells, reference, "row_only")
end

@stestset "an entry beside M[i, :], and M[i] is refused" begin
    @test P.idx == eachindex(P.y)
    check_same_rk(entry_and_row_at_cell(P), entry_and_row_at_index(P))
    refused = "`M[i, 1]` for a number or `M[i, :]` for a row"
    @test_throws refused RKBRMI(slice_and_row_at_cell(P))
    @test_throws refused SBBRMI(slice_and_row_at_cell(P); mod=@__MODULE__)
end

@stestset "refusals name the spelling" begin
    message(f) = try f(); "" catch e; sprint(showerror, e) end
    # A plate output holds one value per cell, a binding a cell's indices,
    # and a `groups(g)` cell is a group rather than a position.
    @test occursin("reads the plate output `out` along an axis", message(() -> @eval @brm begin
        @plate for i in eachindex(y)
            out[i] = 1.0
            y[i] ~ Normal(sum(out[:, i]), 1.0)
        end
    end))
    @test occursin("is cell `i`'s indices", message(() -> @eval @brm begin
        rows = groups(series => labels)
        @plate for i in eachindex(labels)
            y[rows[i]] ~ Normal(sum(rows[i, :]), 1.0)
        end
    end))
    @test occursin("one cell slice", message(() -> @eval @brm begin
        @plate for p in groups(series)
            y[p] ~ Normal(sum(G[:, p]), 1.0)
        end
    end))
    @test occursin("reads rows of the plate output", message(() -> @eval @brm begin
        rows = groups(series => labels)
        @plate for i in eachindex(labels)
            out[i] = 1.0
            y[rows[i]] ~ Normal(sum(out[rows[i], :]), 1.0)
        end
    end))
end

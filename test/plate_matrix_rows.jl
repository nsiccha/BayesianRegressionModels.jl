# test/plate_matrix_rows.jl — whole rows of a matrix read in a `@plate` cell:
# `G[p, :]` in a `groups(g)` plate, `G[rows[i], :]` through a binding (snag
# `mixed-membership-1a1930a6`, design decision `0b9jgl5`).
#
# The cell reads its rows of a model-scope matrix (an assignment such as
# `reshape(g, N, n)`, the n curves of a grouped HSGP side by side) or of a data
# matrix, as the Julia loop does. Checked: the density and gradient equal the
# same model read column by column (`g1[p]`, `g2[p]`) on RKBRMI and SBBRMI,
# RKBRMI against Stan through the coordinate transport, a data matrix, the
# binding form, and the refusals.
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
        y[p] ~ Normal(mu[p] .+ G[p, :] * theta, sigma)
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
        y[p] ~ Normal(mu[p] .+ theta[1] .* g1[p] .+ theta[2] .* g2[p], sigma)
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
        y[rows[i]] ~ Normal(mu[rows[i]] .+ G[rows[i], :] * theta, sigma)
    end
end
# Rows of a data matrix, against its columns read one at a time.
data_rows(data) = @brm data begin
    sigma ~ Exponential(1.0)
    b ~ Normal(0.0, 1.0)
    @plate for p in groups(series)
        w ~ Normal(0.0, 1.0)
        y[p] ~ Normal(b .+ X[p, :] * [w, 1.0], sigma)
    end
end
data_columns(data) = @brm merge(data, (; x1=data.X[:, 1], x2=data.X[:, 2])) begin
    sigma ~ Exponential(1.0)
    b ~ Normal(0.0, 1.0)
    @plate for p in groups(series)
        w ~ Normal(0.0, 1.0)
        y[p] ~ Normal(b .+ w .* x1[p] .+ x2[p], sigma)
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
end

@stestset "the description reads the rows and the reshape as written" begin
    r = brm_description(SBBRMI(by_rows(D); total_groups=()))
    @test r.complete
    @test "\\mathrm{G}=\\operatorname{reshape}_{\\mathrm{N}\\times \\mathrm{n},\\mathrm{col}}\\left(\\mathrm{g}\\right)" in r.equations
    @test any(e -> occursin("{\\mathrm{G}}_{J_{p},\\cdot} \\cdot \\mathrm{theta}", e), r.equations)
end

# In an `eachindex` plate the cell index is a position: `M[i, :]` is row `i`
# of a model-scope or data matrix, as the Julia loop reads it, with no
# grouping column (snag `rkbrmi-plate-rea-fe7444ae`). Each read below is
# checked against the same read through a data index, `M[idx[i], :]` with
# `idx = 1:n`, which already constructed, and the first against plain Julia.
const P = (; n4=4, n3=3, y=[0.5, 1.0, 2.0, 3.0], c=[1.0, 2.0, 0.5, 1.5],
    idx=[1, 2, 3, 4], X=[0.3 -1.2 0.8; 1.1 0.4 -0.5; -0.7 0.9 0.2; 0.5 -0.3 1.4])

row_at_cell(data) = @brm data begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = exp.(v) * transpose(exp.(w))
    @plate for i in eachindex(y)
        share = M[i, :] ./ sum(M[i, :])
        y[i] ~ Normal(c[i] * share[1], 1.0)
    end
end
row_at_index(data) = @brm data begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = exp.(v) * transpose(exp.(w))
    @plate for i in eachindex(y)
        share = M[idx[i], :] ./ sum(M[idx[i], :])
        y[i] ~ Normal(c[i] * share[1], 1.0)
    end
end
# The plain Julia model: v, w and then the cells, in declaration order.
function row_at_cell_density(names, u, data)
    v = u[findall(n -> startswith(n, "v"), names)]
    w = u[findall(n -> startswith(n, "w"), names)]
    M = exp.(v) * transpose(exp.(w))
    lp = sum(logpdf.(Normal(0.0, 1.0), v)) + sum(logpdf.(Normal(0.0, 1.0), w))
    for i in eachindex(data.y)
        share = M[i, :] ./ sum(M[i, :])
        lp += logpdf(Normal(data.c[i] * share[1], 1.0), data.y[i])
    end
    lp
end

column_at_cell(data) = @brm data begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    Mt = exp.(w) * transpose(exp.(v))
    @plate for i in axes(y, 1)
        y[i] ~ Normal(c[i] * Mt[:, i][2] / sum(Mt[:, i]), 1.0)
    end
end
column_at_index(data) = @brm data begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    Mt = exp.(w) * transpose(exp.(v))
    @plate for i in axes(y, 1)
        y[i] ~ Normal(c[i] * Mt[:, idx[i]][2] / sum(Mt[:, idx[i]]), 1.0)
    end
end

entry_at_cell(data) = @brm data begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = exp.(v) * transpose(exp.(w))
    @plate for i in eachindex(y)
        y[i] ~ Normal(c[i] * log(M[i, 2]), 1.0)
    end
end
entry_at_index(data) = @brm data begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = exp.(v) * transpose(exp.(w))
    @plate for i in eachindex(y)
        y[i] ~ Normal(c[i] * log(M[idx[i], 2]), 1.0)
    end
end

data_row_at_cell(data) = @brm data begin
    w[1:n3] .~ Normal.(0.0, 1.0)
    @plate for i in eachindex(y)
        y[i] ~ Normal(sum(X[i, :] .* w), 1.0)
    end
end
data_row_at_index(data) = @brm data begin
    w[1:n3] .~ Normal.(0.0, 1.0)
    @plate for i in eachindex(y)
        y[i] ~ Normal(sum(X[idx[i], :] .* w), 1.0)
    end
end

@stestset "M[i, :] in an eachindex plate is row i, as in plain Julia" begin
    rk = RKBRMI(row_at_cell(P))
    names = coordinate_names(rk.model.layout)
    problem = rk_logdensity_problem(check_rk_source_roundtrip(rk); ad_backend=AD)
    rng = Xoshiro(3)
    for _ in 1:3
        u = 0.4 .* randn(rng, length(names))
        @test LogDensityProblems.logdensity(problem, u) ≈
            row_at_cell_density(names, u, P) atol=1e-12 rtol=1e-13
    end
    check_same(row_at_cell(P), row_at_index(P), "row_at_cell")
end

@stestset "M[:, i] and M[i, 2] in a plate read the cell's column and entry" begin
    check_same(column_at_cell(P), column_at_index(P), "column_at_cell")
    check_same(entry_at_cell(P), entry_at_index(P), "entry_at_cell")
end

@stestset "X[i, :] reads row i of a data matrix" begin
    check_same(data_row_at_cell(P), data_row_at_index(P), "data_row_at_cell")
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

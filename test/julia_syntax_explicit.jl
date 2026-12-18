# test/julia_syntax_explicit.jl — the explicit Julia spellings of model code.
#
# Run: julia --project=test test/julia_syntax_explicit.jl   (no sampling)
#
# Model code follows Julia (user decisions
# `BayesianRegressionModels:snag.rkbrmi-data-matr-1e10eb6b/decisions/2026-12-11T14-15-43-216-0qvzfus`
# and `BayesianRegressionModels:julia-syntax/decisions/2026-12-11T14-34-28-218-020nslb`):
# a dotted operator, call or law is Julia's broadcast, one value or one law per
# entry. An explicit spelling has the density plain Julia computes from the
# same line and prints as written; the 0.2.x implicit spelling it replaces is
# refused when the model is built.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using LinearAlgebra

const explicit_rows = (;
    y=[0.3, -0.4, 1.1, 0.8, -0.2, 0.5], x=[0.1, 0.4, -0.2, 0.7, 0.3, -0.5],
    w=[2.0, 0.5, 1.5, 1.0, 0.8, 1.2], cnt=[0, 2, 1, 3, 0, 1], b01=[0, 1, 0, 1, 1, 0],
    pos=[0.4, 1.3, 0.7, 2.1, 0.9, 1.6], k=[1, 2, 3, 1, 2, 3],
    ym=[1.0, missing, 0.5, 2.0, missing, 1.5],
    lo=[-1.0, -1.0, -0.5, -0.5, -1.0, -0.5], hi=[0.5, 0.0, 1.5, 1.0, 0.0, 1.0],
    X=[0.1 0.7; 0.2 0.8; 0.3 0.9; 0.4 1.0; 0.5 1.1; 0.6 1.2])

explicit_stan(model) = StanBlocks.stan_code(SBBRMI(model; mod=@__MODULE__).model)
explicit_rk(model) = rkppl_source(RKBRMI(model))

@stestset "dotted values and laws have the density Julia computes from the same line" begin
    d = explicit_rows
    model = @brm d begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        mu = a .+ x .* w .- exp.(b .* x) ./ 2
        y .~ Normal.(mu, 0.7)
        cnt .~ Poisson.(exp.(a .* x .+ b))
        b01 .~ Bernoulli.(logistic.(mu .^ 2 .- 1))
        pos .~ truncated.(Normal.(mu, 1.5); lower=0.0)
    end
    printed = sprint(show, model)
    @test occursin("mu = a .+ x .* w .- exp.(b .* x) ./ 2", printed)
    @test occursin("y .~ Normal.(mu, 0.7)", printed)
    @test occursin("cnt .~ Poisson.(exp.(a .* x .+ b))", printed)
    @test occursin("pos .~ truncated.(Normal.(mu, 1.5); lower=0.0)", printed)
    backend, problem = consumer_problem(model)
    names = coordinate_names(backend.model.layout)
    ia, ib = coordinate(names, :a), coordinate(names, :b)
    oracle(u) = begin
        a, b = u[ia], u[ib]
        x, w = d.x, d.w
        mu = a .+ x .* w .- exp.(b .* x) ./ 2
        logpdf(Normal(0, 1), a) + logpdf(Normal(0, 1), b) +
            sum(logpdf.(Normal.(mu, 0.7), d.y)) +
            sum(logpdf.(Poisson.(exp.(a .* x .+ b)), d.cnt)) +
            sum(logpdf.(Bernoulli.(LogExpFunctions.logistic.(mu .^ 2 .- 1)), d.b01)) +
            sum(logpdf.(truncated.(Normal.(mu, 1.5); lower=0.0), d.pos))
    end
    for u in ([0.3, -0.2], [-0.6, 0.4])
        check_consumer_point(problem, u, oracle)
    end
    stan = consumer_stan(model, "julia_syntax_explicit_values")
    check_consumer_stan(problem, stan, [:a => "a", :b => "b"], backend, [0.3, -0.2])
end

@stestset "a declared vector's law and a matrix product follow Julia" begin
    d = explicit_rows
    model = @brm d begin
        beta[1:2] .~ Normal.(0, [1.0, 2.0])
        z[1:6] .~ Normal.(x .* 2, 1)
        y .~ Normal.(X * beta .+ z, 0.5)
    end
    printed = sprint(show, model)
    @test occursin("y .~ Normal.(X * beta .+ z, 0.5)", printed)
    backend, problem = consumer_problem(model)
    names = coordinate_names(backend.model.layout)
    beta = [coordinate(names, Symbol("beta.", i)) for i in 1:2]
    z = [coordinate(names, Symbol("z.", i)) for i in 1:6]
    oracle(u) = sum(logpdf.(Normal.(0, [1.0, 2.0]), u[beta])) +
        sum(logpdf.(Normal.(d.x .* 2, 1), u[z])) +
        sum(logpdf.(Normal.(d.X * u[beta] .+ u[z], 0.5), d.y))
    check_consumer_point(problem, collect(range(-0.4, 0.5; length=8)), oracle)
end

# A declared vector's element law may read a data column beside a parameter:
# `z[1:n] .~ Normal.(m .* x, 1.0)` draws `z[i]` from `Normal(m * x[i], 1.0)`, as
# Julia's broadcast reads it. RKBRMI refused it as a column "outside a
# reduction" (todo
# `BayesianRegressionModels:bound-refusals/todos/2026-12-18T03-48-43-362-0yywtb8`):
# the restriction was its own lowering's, which `no_unexplained_restrictions`
# does not keep. The `restricted` form is the one the refusal of
# `z .~ restricted.(D.(…), lo, hi)` suggests (`julia_syntax_refusals.jl`).
@stestset "a declared vector's law reads a data column beside a parameter" begin
    d = (; explicit_rows..., n=6)
    plain = @brm d begin
        m ~ Normal(0.0, 1.0)
        z[1:n] .~ Normal.(m .* x, 1.0)
        y .~ Normal.(m .+ z, 0.5)
    end
    bounded = @brm d begin
        m ~ Normal(0.0, 1.0)
        z[1:n] .~ restricted.(Normal.(m .* x, 1.0), lo, nothing)
        y .~ Normal.(m .+ z, 0.5)
    end
    @test occursin("z[1:n] .~ restricted.(Normal.(m .* x, 1.0), lo, nothing)",
        sprint(show, bounded))
    # `restricted` bounds the support without renormalizing the law: each
    # coordinate is `lo[i] + exp(u)`, with log Jacobian `u`.
    for (label, model, element) in (
            ("plain", plain, (u, i) -> (u, 0.0)),
            ("restricted", bounded, (u, i) -> (d.lo[i] + exp(u), u)))
        @testset "$label" begin
            backend, problem = consumer_problem(model)
            names = coordinate_names(backend.model.layout)
            im = coordinate(names, :m)
            iz = [coordinate(names, Symbol("z.", i)) for i in 1:d.n]
            oracle(u) = begin
                m = u[im]
                parts = [element(u[iz[i]], i) for i in 1:d.n]
                z, logjac = first.(parts), last.(parts)
                logpdf(Normal(0.0, 1.0), m) + sum(logjac) +
                    sum(logpdf.(Normal.(m .* d.x, 1.0), z)) +
                    sum(logpdf.(Normal.(m .+ z, 0.5), d.y))
            end
            stan = consumer_stan(model, "julia_syntax_explicit_element_column_$label")
            mapping = [names[im] => "m"; [names[iz[i]] => "z.$i" for i in 1:d.n]]
            for u in (collect(range(-0.4, 0.5; length=7)), [0.8; fill(-0.3, 6)])
                check_consumer_point(problem, u, oracle)
                check_consumer_stan(problem, stan, mapping, backend, u)
            end
        end
    end
    # One entry per element: `@brm` refuses a column of another length before
    # either backend reads it, with the statement as written and both sizes.
    @test_throws r"`z\[1:n\] \.~ Normal\.\(m \.\* x, 1\.0\)` \(julia_syntax_explicit\.jl:\d+\): the declared size is 5 and the laws have 6 entries" @brm (; d..., n=5) begin
        m ~ Normal(0.0, 1.0)
        z[1:n] .~ Normal.(m .* x, 1.0)
        y .~ Normal.(m, 0.5)
    end
end

# A declared matrix's element law reads a data array as Julia broadcasts it
# against the declaration: `W[1:n, 1:2] .~ Normal.(m .* X, 1.0)` draws `W[i, j]`
# from `Normal(m * X[i, j], 1.0)`, a column `x` repeats along the columns and a
# 1×2 row `r` along the rows. RKBRMI refused a data matrix there, as a column
# "outside a reduction" or an unknown name (todo
# `BayesianRegressionModels:bound-refusals/todos/2026-12-18T03-48-43-362-0yywtb8`).
# SBBRMI refused the column and the row (todo
# `BayesianRegressionModels:bound-refusals/todos/2026-12-18T12-30-27-511-0w6nxbd`):
# a Stan matrix variate takes each argument whole, so it now repeats them to
# the declared shape. Both restrictions were their lowering's own, which
# `no_unexplained_restrictions` does not keep.
@stestset "a declared matrix's law reads a data matrix beside a parameter" begin
    d = (; explicit_rows..., n=6, r=[0.5 1.5])
    entry(u, names, label) = [u[coordinate(names, Symbol(label, ".", i, ".", j))]
        for i in 1:d.n, j in 1:2]
    total(location, scale, value) = sum(logpdf.(Normal.(location, scale), value))
    whole = @brm d begin
        m ~ Normal(0.0, 1.0)
        W[1:n, 1:2] .~ Normal.(m .* X, exp.(m .* X))
        V[1:n, 1:2] .~ Normal.(X, 2 .* X)
        y .~ Normal.(m .+ W[:, 1] .+ V[:, 2], 0.5)
    end
    along = @brm d begin
        m ~ Normal(0.0, 1.0)
        C[1:n, 1:2] .~ Normal.(m .* x, 1.0)
        R[1:n, 1:2] .~ Normal.(m .* r, 1.0)
        D[1:n, 1:2] .~ Normal.(x, r)
        y .~ Normal.(m .+ C[:, 1] .+ R[:, 2] .+ D[:, 1], 0.5)
    end
    points(n) = (collect(range(-0.4, 0.5; length=n)), [0.3 * sin(1.7k) + 0.05k for k in 1:n])
    @testset "a data matrix entry by entry" begin
        backend, problem = consumer_problem(whole)
        names = coordinate_names(backend.model.layout)
        oracle(u) = let m = u[coordinate(names, :m)], W = entry(u, names, "W"),
                V = entry(u, names, "V")
            logpdf(Normal(0.0, 1.0), m) + total(m .* d.X, exp.(m .* d.X), W) +
                total(d.X, 2 .* d.X, V) + total(m .+ W[:, 1] .+ V[:, 2], 0.5, d.y)
        end
        stan = consumer_stan(whole, "julia_syntax_explicit_element_matrix")
        mapping = [name => string(name) for name in names]
        for u in points(length(names))
            check_consumer_point(problem, u, oracle)
            check_consumer_stan(problem, stan, mapping, backend, u)
        end
    end
    @testset "a column along the rows and a row along the columns" begin
        backend, problem = consumer_problem(along)
        names = coordinate_names(backend.model.layout)
        oracle(u) = let m = u[coordinate(names, :m)], C = entry(u, names, "C"),
                R = entry(u, names, "R"), D = entry(u, names, "D")
            logpdf(Normal(0.0, 1.0), m) + total(m .* d.x, 1.0, C) +
                total(m .* d.r, 1.0, R) + total(d.x, d.r, D) +
                total(m .+ C[:, 1] .+ R[:, 2] .+ D[:, 1], 0.5, d.y)
        end
        # SBBRMI repeats a model value's column or row to the declared shape
        # in Stan and ships a data argument repeated.
        stan_code = explicit_stan(along)
        @test occursin("rep_matrix(to_vector((m .* x)), C_n)", stan_code)
        @test occursin("rep_matrix(to_row_vector((m .* r)), R_m)", stan_code)
        stan = consumer_stan(along, "julia_syntax_explicit_element_along")
        mapping = [name => string(name) for name in names]
        for u in points(length(names))
            check_consumer_point(problem, u, oracle)
            check_consumer_stan(problem, stan, mapping, backend, u)
        end
    end
end

# `restricted.(D, lo, hi)` on a declared matrix bounds each entry as it does a
# declared vector's, `D(...; lower=lo, upper=hi)` with bounds broadcast against
# the declaration: a number, a column `lo` for every column, a 1×2 row `cap`
# for every row, a matrix entry by entry. Both backends refused it, even with a
# literal bound (todo
# `BayesianRegressionModels:bound-refusals/todos/2026-12-18T12-30-27-509-0mwboxq`):
# the declared vector's rewrite to declaration bounds had no matrix twin, a
# restriction `no_unexplained_restrictions` does not keep.
@stestset "a declared matrix's restricted law bounds each entry" begin
    d = (; explicit_rows..., n=6, r=[0.5 1.5], cap=[2.0 3.0], L=explicit_rows.X .- 1.0)
    model = @brm d begin
        m ~ Normal(0.0, 1.0)
        P[1:n, 1:2] .~ restricted.(Normal.(0.0, 1.0), 0.0, nothing)
        B[1:n, 1:2] .~ restricted.(Normal.(m .* X, 1.0), lo, nothing)
        T[1:n, 1:2] .~ restricted.(Normal.(m .* r, 1.0), nothing, cap)
        Q[1:n, 1:2] .~ restricted.(Normal.(m, 1.0), L, L .+ 2.0)
        y .~ Normal.(m .+ P[:, 1] .+ B[:, 2] .+ T[:, 1] .+ Q[:, 2], 0.5)
    end
    @test occursin("P[1:n, 1:2] .~ restricted.(Normal.(0.0, 1.0), 0.0, nothing)",
        sprint(show, model))
    entry(u, names, label) = [u[coordinate(names, Symbol(label, ".", i, ".", j))]
        for i in 1:d.n, j in 1:2]
    total(location, scale, value) = sum(logpdf.(Normal.(location, scale), value))
    backend, problem = consumer_problem(model)
    names = coordinate_names(backend.model.layout)
    # `restricted` bounds the support without renormalizing the law: a lower
    # bound is `lo + exp(u)`, an upper one `hi - exp(u)`, each with log
    # Jacobian `u`, and both is `lo + (hi - lo) * logistic(u)`.
    oracle(u) = let m = u[coordinate(names, :m)], uP = entry(u, names, "P"),
            uB = entry(u, names, "B"), uT = entry(u, names, "T"), uQ = entry(u, names, "Q")
        P, B, T = exp.(uP), d.lo .+ exp.(uB), d.cap .- exp.(uT)
        Q = uniform_value.(uQ, d.L, d.L .+ 2.0)
        logpdf(Normal(0.0, 1.0), m) + sum(uP) + sum(uB) + sum(uT) +
            sum(uniform_logjac.(uQ, d.L, d.L .+ 2.0)) +
            total(0.0, 1.0, P) + total(m .* d.X, 1.0, B) + total(m .* d.r, 1.0, T) +
            total(m, 1.0, Q) + total(m .+ P[:, 1] .+ B[:, 2] .+ T[:, 1] .+ Q[:, 2], 0.5, d.y)
    end
    stan = consumer_stan(model, "julia_syntax_explicit_element_restricted")
    mapping = [name => string(name) for name in names]
    for u in (collect(range(-0.4, 0.5; length=length(names))),
            [0.3 * sin(1.7k) + 0.05k for k in eachindex(names)])
        check_consumer_point(problem, u, oracle)
        check_consumer_stan(problem, stan, mapping, backend, u)
    end
end

# A dotted operator between a matrix and a vector repeats the vector along the
# matrix's other axis, as Julia's broadcast does: a row (`v'`) for each row, a
# column for each column. SBBRMI hands SLIC the dot as it was written, and
# StanBlocks >= 0.2.101 repeats the vector (`rep_matrix`).
@stestset "a matrix and a vector broadcast against one another as in Julia" begin
    d = explicit_rows
    model = @brm d begin
        b ~ Normal(0, 1)
        c ~ Normal(0, 1)
        v = [b, c]
        M = X .* v' .+ b .* x
        mu = M * [1.0, -1.0]
        y .~ Normal.(mu, 0.7)
    end
    printed = sprint(show, model)
    @test occursin("M = X .* v' .+ b .* x", printed)
    # SLIC is handed the dot as written, not an undotted `+` it broadcasts.
    slic = sprint(show, SBBRMI(model; mod=@__MODULE__).model.model)
    @test occursin("M = X .* transpose(v) .+ b .* x", slic)
    @test occursin("rep_matrix(transpose(v)", explicit_stan(model))
    backend, problem = consumer_problem(model)
    names = coordinate_names(backend.model.layout)
    ib, ic = coordinate(names, :b), coordinate(names, :c)
    oracle(u) = begin
        b, c = u[ib], u[ic]
        M = d.X .* [b, c]' .+ b .* d.x
        logpdf(Normal(0, 1), b) + logpdf(Normal(0, 1), c) +
            sum(logpdf.(Normal.(M * [1.0, -1.0], 0.7), d.y))
    end
    for u in ([0.3, -0.2], [-0.6, 0.4])
        check_consumer_point(problem, u, oracle)
    end
    stan = consumer_stan(model, "julia_syntax_explicit_mixed_broadcast")
    check_consumer_stan(problem, stan, [:b => "b", :c => "c"], backend, [0.3, -0.2])
end

# Mixture weights that differ by entry are each entry's list, `vcat.(...)`, and
# every entry shares the components, `Ref([...])`: Julia's own broadcast.
@stestset "each entry's mixture weights have the density Julia computes" begin
    d = (; x=[-1.0, 0.2, 0.7, 1.3], y=[-0.5, 0.1, 0.8, 1.4])
    components = [Normal(-1, 0.5), Normal(0, 1), Normal(2, 0.8)]
    oracle(v) = sum(logpdf.(Normal(), v)) + sum(eachindex(d.y)) do j
        w = LogExpFunctions.logistic(v[1] + v[2] * d.x[j])
        logpdf(MixtureModel(components, [(1 - w) / 2, (1 - w) / 2, w]), d.y[j])
    end
    models = (
        inline=@brm(d, begin
            logit(w) ~ 1 + x
            effect(w, :) ~ Normal(0, 1)
            y .~ MixtureModel.(Ref([Normal(-1, 0.5), Normal(0, 1), Normal(2, 0.8)]),
                vcat.((1 .- w) ./ 2, (1 .- w) ./ 2, w))
        end),
        named=@brm(d, begin
            logit(w) ~ 1 + x
            effect(w, :) ~ Normal(0, 1)
            probabilities = vcat.((1 .- w) ./ 2, (1 .- w) ./ 2, w)
            y .~ MixtureModel.(Ref([Normal(-1, 0.5), Normal(0, 1), Normal(2, 0.8)]), probabilities)
        end),
    )
    for (label, model) in pairs(models)
        @test occursin("MixtureModel.(Ref([Normal(-1, 0.5), Normal(0, 1), Normal(2, 0.8)])",
            sprint(show, model))
        backend, problem = consumer_problem(model)
        for u in ([0.2, -0.1], [-0.3, 0.4])
            check_consumer_point(problem, u, oracle)
        end
        # StanBlocks has no per-entry list as a value of its own: SBBRMI reads
        # the weights where the law is written.
        label === :inline || continue
        stan = consumer_stan(model, "julia_syntax_explicit_entry_weights")
        @test BridgeStan.param_unc_names(stan.model) ==
            ["pop_logit_w_beta_pop.1", "pop_logit_w_beta_pop.2"]
        for u in ([0.2, -0.1], [-0.3, 0.4])
            @test BridgeStan.log_density(stan.model, u; propto=false, jacobian=true) ≈
                oracle(u) atol=1e-10
        end
    end
end

# A product inside a dotted law is described as the product it is.
@stestset "a dotted latent's description is complete" begin
    d = (; y=[0.2, 0.4, 0.6], x=[1.0, 2.0, 3.0])
    model = @brm d begin
        b ~ Normal(0, 1)
        m .~ Normal.(b * x, 1)
        y .~ Normal.(m, 1)
    end
    description = brm_description(SBBRMI(model; mod=@__MODULE__, total_groups=()))
    @test description.complete
    @test isempty(description.diagnostics)
end

# A `@plate for` cell runs once per cell, on that cell's slices: its dotted
# calls and its `.~` law are Julia's broadcasts over the cell's entries.
@stestset "a `@plate` cell's dotted statements have the density Julia computes" begin
    d = (; axis=[0.2, -0.4, 1.1], paths=[[0.1, 0.2], [0.3], [0.5, 0.6, 0.7]],
        obs=[[0.3, 0.1], [-0.4], [1.1, 0.2, 0.9]], y=[0.3, -0.4, 1.1])
    model = @brm d begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(axis)
            cells[i] = exp.(a .+ paths[i]) .^ 2
            location[i] = sum(cells[i]) - axis[i]
            y[i] ~ Normal(location[i], 0.7)
            obs[i] .~ Normal.(a .* paths[i], 0.5)
        end
    end
    printed = sprint(show, model)
    @test occursin("cells[i] = exp.(a .+ paths[i]) .^ 2", printed)
    @test occursin("obs[i] .~ Normal.(a .* paths[i], 0.5)", printed)
    backend, problem = consumer_problem(model)
    oracle(u) = begin
        a = only(u)
        logpdf(Normal(0, 1), a) + sum(eachindex(d.axis)) do i
            cells = exp.(a .+ d.paths[i]) .^ 2
            location = sum(cells) - d.axis[i]
            logpdf(Normal(location, 0.7), d.y[i]) +
                sum(logpdf.(Normal.(a .* d.paths[i], 0.5), d.obs[i]))
        end
    end
    for u in ([0.3], [-0.6])
        check_consumer_point(problem, u, oracle)
    end
    stan = consumer_stan(model, "julia_syntax_explicit_cells")
    check_consumer_stan(problem, stan, [:a => "a"], backend, [0.3])
end

# Ordinal ranges `y_min..y_max` of one ordered level set.
const coarsened_rows = (; x=collect(range(-1.1, 1.3; length=6)),
    y_min=categorical([0, 1, 2, 2, 3, 1]; levels=0:4, ordered=true),
    y_max=categorical([0, 1, 3, 2, 3, 3]; levels=0:4, ordered=true))

# The 0.2.x implicit spelling of each statement, which builds no model, and its
# explicit one. In 0.2.557 both gave both backends the same programs.
const explicit_pairs = (
    "a normal response" => (
        () -> @brm(explicit_rows, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y ~ Normal(mu, s)
        end),
        @brm(explicit_rows, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y .~ Normal.(mu, s)
        end)),
    "a count with a transformed rate" => (
        () -> @brm(explicit_rows, begin
            mu ~ 1 + x
            cnt ~ Poisson(exp(mu))
        end),
        @brm(explicit_rows, begin
            mu ~ 1 + x
            cnt .~ Poisson.(exp.(mu))
        end)),
    "a truncated law" => (
        () -> @brm(explicit_rows, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            pos ~ truncated(Normal(mu, s); lower=0.0)
        end),
        @brm(explicit_rows, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            pos .~ truncated.(Normal.(mu, s); lower=0.0)
        end)),
    # Julia's broadcast passes a keyword whole, so a bound that differs by row
    # is an argument.
    "a bound that differs by row" => (
        () -> @brm(explicit_rows, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y ~ censored(Normal(mu, s); lower=lo)
        end),
        @brm(explicit_rows, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y .~ censored.(Normal.(mu, s), lo, nothing)
        end)),
    "an interval's upper end by row" => (
        () -> @brm(explicit_rows, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y ~ interval_censored(Normal(mu, s); upper=hi)
        end),
        @brm(explicit_rows, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            y .~ interval_censored.(Normal.(mu, s), hi)
        end)),
    # `vcat.(A, B)` is each row's list of laws; the weights go whole to every row.
    "a mixture whose components differ by row" => (
        () -> @brm(explicit_rows, begin
            mu1 ~ 1 + x
            mu2 ~ 1
            y ~ MixtureModel([Normal(mu1, 0.5), Normal(mu2, 0.5)], [0.4, 0.6])
        end),
        @brm(explicit_rows, begin
            mu1 ~ 1 + x
            mu2 ~ 1
            y .~ MixtureModel.(vcat.(Normal.(mu1, 0.5), Normal.(mu2, 0.5)), Ref([0.4, 0.6]))
        end)),
    "one mixture every row is drawn from" => (
        () -> @brm(explicit_rows, begin
            wts ~ Dirichlet([1.0, 1.0])
            y ~ MixtureModel([Normal(0, 1), Normal(3, 1)], wts)
        end),
        @brm(explicit_rows, begin
            wts ~ Dirichlet([1.0, 1.0])
            y .~ MixtureModel([Normal(0, 1), Normal(3, 1)], wts)
        end)),
    "arithmetic inside a law" => (
        () -> @brm(explicit_rows, begin
            mu ~ 1 + x
            sh ~ Exponential(1)
            pos ~ Gamma(sh, exp(mu) / sh)
        end),
        @brm(explicit_rows, begin
            mu ~ 1 + x
            sh ~ Exponential(1)
            pos .~ Gamma.(sh, exp.(mu) ./ sh)
        end)),
    "an assignment" => (
        () -> @brm(explicit_rows, begin
            a ~ Normal(0, 1)
            s ~ Exponential(1)
            mu = a + x * w - exp(x) / 2
            y ~ Normal(mu, s)
        end),
        @brm(explicit_rows, begin
            a ~ Normal(0, 1)
            s ~ Exponential(1)
            mu = a .+ x .* w .- exp.(x) ./ 2
            y .~ Normal.(mu, s)
        end)),
    "a response with missing entries" => (
        () -> @brm(explicit_rows, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            mi(ym) ~ Normal(mu, s)
        end),
        @brm(explicit_rows, begin
            mu ~ 1 + x
            s ~ Exponential(1)
            mi(ym) .~ Normal.(mu, s)
        end)),
    "two responses in one statement" => (
        () -> @brm(explicit_rows, begin
            mu ~ 1 + x
            (y, pos) ~ Normal(mu, 1)
        end),
        @brm(explicit_rows, begin
            mu ~ 1 + x
            (y, pos) .~ Normal.(mu, 1)
        end)),
    "a coarsened range by row" => (
        () -> @brm(coarsened_rows, begin
            eta ~ 0 + x
            y_min ~ coarsened(Ordinal(BayesianRegressionModels.Cumulative(),
                BayesianRegressionModels.ProbitLink(), eta); upper=y_max)
        end),
        @brm(coarsened_rows, begin
            eta ~ 0 + x
            y_min .~ coarsened.(Ordinal.(BayesianRegressionModels.Cumulative(),
                BayesianRegressionModels.ProbitLink(), eta), y_max)
        end)),
    "an argument every entry's law takes whole" => (
        () -> @brm(explicit_rows, begin
            s ~ Dirichlet([2.0, 5.0])
            b01 ~ Categorical(s)
        end),
        @brm(explicit_rows, begin
            s ~ Dirichlet([2.0, 5.0])
            b01 .~ Categorical.(Ref(s))
        end)),
    "one law every entry is drawn from" => (
        () -> @brm(explicit_rows, begin
            s ~ Dirichlet([2.0, 5.0])
            b01 ~ Categorical(s)
        end),
        @brm(explicit_rows, begin
            s ~ Dirichlet([2.0, 5.0])
            b01 .~ Categorical(s)
        end)),
)

@stestset "an implicit spelling is refused and its explicit one builds on both backends" begin
    for (label, (implicit, explicit)) in explicit_pairs
        @testset "$label" begin
            refused = try
                implicit()
                nothing
            catch err
                err isa ArgumentError || rethrow()
                sprint(showerror, err)
            end
            @test refused !== nothing && occursin("model code follows Julia", refused)
            @test !isempty(explicit_stan(explicit))
            @test !isempty(explicit_rk(explicit))
        end
    end
    @test occursin("b01 .~ Categorical.(Ref(s))",
        sprint(show, last(last(explicit_pairs[end - 1]))))
    @test occursin("b01 .~ Categorical(s)", sprint(show, last(last(explicit_pairs[end]))))
    # Bounds written as arguments print as arguments.
    shown(label) = sprint(show, last(last(only(p for p in explicit_pairs if first(p) == label))))
    @test occursin("y .~ censored.(Normal.(mu, s), lo, nothing)", shown("a bound that differs by row"))
    @test occursin("y .~ interval_censored.(Normal.(mu, s), hi)",
        shown("an interval's upper end by row"))
    @test occursin("y .~ MixtureModel.(vcat.(Normal.(mu1, 0.5), Normal.(mu2, 0.5)), Ref([0.4, 0.6]))",
        shown("a mixture whose components differ by row"))
    @test occursin("y .~ MixtureModel([Normal(0, 1), Normal(3, 1)], wts)",
        shown("one mixture every row is drawn from"))
end

@stestset "the syntax report names each implicit spelling's replacement" begin
    d = explicit_rows
    build() = @brm d begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        p ~ Dirichlet([2.0, 5.0])
        mu = a + x * w - exp(x) / 2
        y ~ Normal(mu, s)
        cnt ~ Poisson(exp(a * x))
        b01 ~ Categorical(p)
    end
    explicit() = @brm d begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        mu = a .+ x .* w .- exp.(x) ./ 2
        y .~ Normal.(mu, s)
        cnt .~ Poisson.(exp.(a .* x))
    end
    path = tempname()
    # The model is refused as it is without a report.
    @test_throws ArgumentError withenv(build, "BRM_SYNTAX_REPORT" => path)
    rows = [split(line, '\t') for line in readlines(path)]
    @test all(row -> length(row) == 7 && row[2] == @__FILE__, rows)
    replacements = Dict(row[5] => row[6] for row in rows)
    @test replacements["x * w"] == "x .* w"
    @test replacements["exp(x)"] == "exp.(x)"
    # A replacement holds the fixes of the calls inside it.
    @test replacements["a + x * w"] == "a .+ x .* w"
    @test replacements["y ~ Normal(mu, s)"] == "y .~ Normal.(mu, s)"
    @test replacements["cnt ~ Poisson(exp(a * x))"] == "cnt .~ Poisson.(exp.(a * x))"
    @test replacements["exp(a * x)"] == "exp.(a * x)"
    # What Julia defines for the operands is not listed: a vector over a
    # number, a number times a vector, a vector minus a vector.
    @test !haskey(replacements, "exp(x) / 2")
    @test !haskey(replacements, "a * x")
    @test count(row -> row[1] == "refused", rows) == 4
    # A law whose array argument it takes whole is one law for every entry.
    @test replacements["b01 ~ Categorical(p)"] == "b01 .~ Categorical(p)"
    @test count(row -> row[1] == "law", rows) == 3
    # A statement no block locates is listed at its caller's line, also when
    # the report placed the same statement of another model before.
    twice = tempname()
    @test_throws ArgumentError withenv(() -> @brm(d, begin
        y ~ Normal(x, 1)
    end), "BRM_SYNTAX_REPORT" => twice)
    @test_throws ArgumentError withenv(() -> @brm(d, y ~ Normal(x, 1)),
        "BRM_SYNTAX_REPORT" => twice)
    rows = [split(line, '\t') for line in readlines(twice)]
    @test count(row -> row[5] == "y ~ Normal(x, 1)", rows) == 2
    @test length(unique(row[3] for row in rows)) == 2
    # The explicit spellings are Julia's already: nothing is listed.
    clean = tempname()
    withenv(explicit, "BRM_SYNTAX_REPORT" => clean)
    @test !isfile(clean) || isempty(readlines(clean))
end

include(joinpath(@__DIR__, "..", "tools", "explicit_syntax.jl"))

@stestset "a syntax report leaves incompatible response lengths for manual repair" begin
    # Decision 0qvzfus. The statement is already explicit.
    mktempdir() do directory
        path = joinpath(directory, "lengths.jl")
        report = joinpath(directory, "issues.tsv")
        source = """
        let rows = (; y=[1., 2., 3.], x=[0., 1.])
            @brm rows begin
                y .~ Normal.(x, 1)
            end
        end
        """
        write(path, source)
        withenv("BRM_SYNTAX_REPORT" => report) do
            @test_throws "has 3 entries and the laws have 2" Base.include(@__MODULE__, path)
        end
        @test isempty(only(ExplicitSyntax.read_report(report)).replacement)
        output = IOBuffer()
        @test ExplicitSyntax.migrate(report; io=output) == (; changed=0, unplaced=1, issues=1)
        message = String(take!(output))
        @test occursin("has 3 entries and the laws have 2", message)
        @test !occursin(" -> ", message)
        @test read(path, String) == source
    end
end

@stestset "a live syntax report rewrites a product and its observation" begin
    mktempdir() do directory
        path = joinpath(directory, "product.jl")
        report = joinpath(directory, "issues.tsv")
        source = """
        let rows = (; x=[-1., 0.5, 2.], z=[0.25, -0.5, 1.], y=[-1., 0., 1.])
            @brm rows begin
                beta ~ Normal(0, 1)
                mu = beta .* (x * z)
                y ~ Normal(mu, 1)
            end
        end
        """
        write(path, source)
        withenv("BRM_SYNTAX_REPORT" => report) do
            @test_throws "x .* z" Base.include(@__MODULE__, path)
        end
        trial = ExplicitSyntax.migrate(report; dry_run=true, io=devnull)
        @test read(path, String) == source
        @test trial.changed == 1 && trial.unplaced == 0
        @test ExplicitSyntax.migrate(report; io=devnull) == trial
        @test read(path, String) == replace(source,
            "x * z" => "x .* z", "y ~ Normal(" => "y .~ Normal.(")
        model = Base.include(@__MODULE__, path)
        rk = RKBRMI(model)
        predict_mu = prepare_query(rk.model, rk_bound_plan(rk), (:mu,))
        @test Base.invokelatest(predict_mu, [2.0]) ≈ [-0.5, -0.5, 4.0]
        code = explicit_stan(model)
        @test occursin("x .* z", code)
        @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
    end
end

@stestset "a live syntax report rewrites reporting-delay laws" begin
    mktempdir() do directory
        path = joinpath(directory, "delays.jl")
        report = joinpath(directory, "issues.tsv")
        source = """
        let rows = (; delay=[3.0, 4.0, 5.0], pwindow=[1.0, 2.0, 1.0],
                      obs_time=[9.0, 12.0, 10.0], swindow=[1.0, 2.0, 1.0],
                      n=[2, 1, 3], x=[0.1, 0.4, -0.2])
            m1 = @brm rows begin
                mu ~ 1 + x
                log(sigma) ~ 1
                delay ~ primary_censored(LogNormal(mu, sigma), Uniform(0, pwindow))
            end
            m2 = @brm rows begin
                mu ~ 1 + x
                log(sigma) ~ 1
                delay ~ weighted(double_interval_censored(LogNormal(mu, sigma);
                    primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0), fweights(n))
            end
            m3 = @brm rows begin
                mu ~ 1
                log(sigma) ~ 1
                delay ~ weighted(double_interval_censored(LogNormal(mu, sigma);
                    primary_event=Uniform(0, pwindow), upper=obs_time, interval=swindow), fweights(n))
            end
            (m1, m2, m3)
        end
        """
        write(path, source)
        # Harvest each model's report (stopping at each refused `@brm` block would only
        # report the first, so rewrite iteratively just as `docs/src/model-syntax.md` does).
        for _ in 1:3
            rm(report; force=true)
            withenv("BRM_SYNTAX_REPORT" => report) do
                try
                    Base.include(@__MODULE__, path)
                catch err
                    cause = err isa LoadError ? err.error : err
                    cause isa ArgumentError || rethrow()
                end
            end
            isfile(report) || break
            res = ExplicitSyntax.migrate(report; io=devnull)
            @test res.unplaced == 0
            res.changed == 0 && break
        end
        rewritten = read(path, String)
        @test occursin("delay .~ primary_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow))", rewritten)
        @test occursin("delay .~ weighted.(double_interval_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow), nothing, obs_time; interval=1.0), fweights(n))", rewritten)
        @test occursin("delay .~ weighted.(double_interval_censored.(LogNormal(mu, sigma), Uniform.(0, pwindow), nothing, obs_time, swindow), fweights(n))", rewritten)
        clean = joinpath(directory, "clean.tsv")
        models = withenv(() -> Base.include(@__MODULE__, path), "BRM_SYNTAX_REPORT" => clean)
        @test !isfile(clean) || isempty(readlines(clean))
        for m in models
            rk = RKBRMI(m)
            @test isfinite(Base.invokelatest(
                prepare_query(rk.model, rk_bound_plan(rk), :likelihood),
                zeros(length(coordinate_names(build_kernel(rk_bound_plan(rk)).layout)))))
            code = explicit_stan(m)
            @test occursin("brm_censored_delay", code)
            @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
        end
    end
end

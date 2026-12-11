# test/matrix_operand_products.jl — bare `*` with a model-valued matrix operand.
#
# In a model-scope value, bare `*` with a matrix operand is Julia's `*` (BRM
# 0.2.556, decision `0qvzfus`). Before snag `rkbrmi-data-matr-1e10eb6b` only a
# data matrix times a vector of its width contracted, and only for a
# non-square matrix: a data matrix times a model-valued MATRIX (`sel * outer`,
# 2 × 3 times 3 × 3), or a model matrix times a data matrix
# (`transpose(outer) * transpose(sel)`), kept the elementwise spelling,
# constructed without a warning, and failed at the first RKBRMI evaluation
# with `DimensionMismatch`. BRM 0.2.550 contracted those; 0.2.556 also gives
# square and same-size shapes Julia's matrix product, where 0.2.x broadcast
# them, and warns once where the value changed. A product Julia's `*` does
# not define is refused at construction, naming `.*` where the shapes
# broadcast. The reporter's co-reports add a model matrix times a model
# vector, two function results, and a later contraction whose
# construction-time probe read such a product.
# Each model matches an independent Julia oracle on RKBRMI (density and
# gradient) and builds with exactly the warnings named.
#
# Run: julia --startup-file=no --project=test test/matrix_operand_products.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Logging, LinearAlgebra

const DATA = (;
    half_df=[1.5, 1.0, 0.5], n3=3,
    S=[1.0 0 0; 0 1.0 0; 0 0 1.0; 1.0 1.0 1.0],
    y=[0.5, 1.0, 2.0, 3.0],
    sel=[0.0 1.0 0.0; 0.0 0.0 1.0],                  # 2 × 3
    K=[0.0 0.3 0.1; 0.2 0.0 0.4; 0.5 0.1 0.0],      # 3 × 3, square
    interp=[1.0 0 0; 0.5 0.5 0; 0 1.0 0; 0 0.5 0.5; 0 0 1.0],  # 5 × 3
    y10=[0.2, -0.1, 0.4, 0.3, 0.9, -0.5, 0.0, 0.7, 1.1, 0.6],
)
const POINTS = ([0.1, -0.2, 0.3, 0.05, -0.4], zeros(5), [-0.3, 0.4, 0.1, -0.6, 0.2])

# The positive parameters on the unconstrained scale, with their log Jacobian.
function positives(u)
    bsq, sf = exp.(u[1:3]), exp.(u[4:5])
    lp = sum(logpdf.(Gamma.(DATA.half_df, 2.0), bsq)) +
        sum(logpdf.(LogNormal(log(0.05), 1.0), sf)) + sum(u[1:5])
    bsq, sf, lp
end
shares_of(sf) = vcat(1.0, sf) ./ (1 + sum(sf))
outer_of(bsq, sf) = sqrt.(bsq) * transpose(shares_of(sf))
observe(bsq, s) = sum(logpdf.(Normal.(DATA.S * sqrt.(bsq) .+ s, 1.0), DATA.y))
function outer_oracle(level)
    function (u)
        bsq, sf, lp = positives(u)
        lp + observe(bsq, level(outer_of(bsq, sf), bsq, sf))
    end
end

# (2 × 3 data) * (3 × 3 model), the reporter's first form.
data_times_model(data) = @brm data begin
    bsq[1:n3] .~ Gamma.(half_df, 2.0)
    sf[1:2] .~ LogNormal.(log(0.05), 1.0)
    shares = vcat(1.0, sf) ./ (1 + sum(sf))
    outer = sqrt.(bsq) * transpose(shares)
    s = sum((sel * outer) .^ 2)
    y ~ Normal(S * sqrt.(bsq) .+ s, 1.0)
end
data_times_model_oracle = outer_oracle((outer, _, _) -> sum((DATA.sel * outer) .^ 2))

# (3 × 3 model) * (3 × 2 data), the reporter's second form.
model_times_data(data) = @brm data begin
    bsq[1:n3] .~ Gamma.(half_df, 2.0)
    sf[1:2] .~ LogNormal.(log(0.05), 1.0)
    shares = vcat(1.0, sf) ./ (1 + sum(sf))
    outer = sqrt.(bsq) * transpose(shares)
    s = sum((transpose(outer) * transpose(sel)) .^ 2)
    y ~ Normal(S * sqrt.(bsq) .+ s, 1.0)
end
model_times_data_oracle =
    outer_oracle((outer, _, _) -> sum((transpose(outer) * transpose(DATA.sel)) .^ 2))

# The matrix operand declared below the product.
declared_below(data) = @brm data begin
    bsq[1:n3] .~ Gamma.(half_df, 2.0)
    sf[1:2] .~ LogNormal.(log(0.05), 1.0)
    s = sum((sel * outer) .^ 2) + sum(transpose(outer) * transpose(sel))
    shares = vcat(1.0, sf) ./ (1 + sum(sf))
    outer = sqrt.(bsq) * transpose(shares)
    y ~ Normal(S * sqrt.(bsq) .+ s, 1.0)
end
declared_below_oracle = outer_oracle((outer, _, _) ->
    sum((DATA.sel * outer) .^ 2) + sum(transpose(outer) * transpose(DATA.sel)))

# A square data matrix times a 3 × 2 model matrix: the shapes cannot
# broadcast, so the product contracts (a P × P flow matrix times P series).
square_times_model(data) = @brm data begin
    bsq[1:n3] .~ Gamma.(half_df, 2.0)
    sf[1:2] .~ LogNormal.(log(0.05), 1.0)
    series = sqrt.(bsq) * transpose(sf)
    s = sum(K * series)
    y ~ Normal(S * sqrt.(bsq) .+ s, 1.0)
end
square_times_model_oracle = outer_oracle((_, bsq, sf) ->
    sum(DATA.K * (sqrt.(bsq) * transpose(sf))))

# Two 3 × 3 matrices: Julia's matrix product, as in Julia, although the shapes
# also broadcast. Up to 0.2.550 this was `K .* outer`, so the build says so.
square_product(data) = @brm data begin
    bsq[1:n3] .~ Gamma.(half_df, 2.0)
    sf[1:2] .~ LogNormal.(log(0.05), 1.0)
    shares = vcat(1.0, sf) ./ (1 + sum(sf))
    outer = sqrt.(bsq) * transpose(shares)
    s = sum(K * outer)
    y ~ Normal(S * sqrt.(bsq) .+ s, 1.0)
end
square_product_oracle = outer_oracle((outer, _, _) -> sum(DATA.K * outer))

# A square data matrix times a vector of its width: Julia's matrix-vector
# product. Up to 0.2.550 this scaled rows (`K .* sqrt.(bsq)`).
square_times_vector(data) = @brm data begin
    bsq[1:n3] .~ Gamma.(half_df, 2.0)
    sf[1:2] .~ LogNormal.(log(0.05), 1.0)
    v = sqrt.(bsq) .* vcat(1.0, sf) ./ (1 + sum(sf))
    s = sum(K * v)
    y ~ Normal(S * sqrt.(bsq) .+ s, 1.0)
end
square_times_vector_oracle = outer_oracle((_, bsq, sf) ->
    sum(DATA.K * (sqrt.(bsq) .* vcat(1.0, sf) ./ (1 + sum(sf)))))

# The report's square model product, `transpose(A) * A` for a 2 × 2 `A`.
gram(data) = @brm data begin
    bsq[1:n3] .~ Gamma.(half_df, 2.0)
    sf[1:2] .~ LogNormal.(log(0.05), 1.0)
    A = reshape(S * sqrt.(bsq), 2, 2) .* (1 + sum(sf))
    s = sum(transpose(A) * A)
    y ~ Normal(S * sqrt.(bsq) .+ s, 1.0)
end
function gram_oracle(u)
    bsq, sf, lp = positives(u)
    A = reshape(DATA.S * sqrt.(bsq), 2, 2) .* (1 + sum(sf))
    lp + observe(bsq, sum(transpose(A) * A))
end

# The warning a product gives where 0.2.x broadcast the same shapes.
reread(product, left, right) = (:warn, Regex("`" * replace(product, r"([()*.])" => s"\\\1") *
    "` is Julia's matrix product of a $left and a $right\\. Earlier BRM releases broadcast"))
const OUTER_CASES = (
    ("(2 × 3 data) * (3 × 3 model)", data_times_model, data_times_model_oracle, ()),
    ("(3 × 3 model) * (3 × 2 data)", model_times_data, model_times_data_oracle, ()),
    ("the matrix operand declared below the product", declared_below, declared_below_oracle, ()),
    ("(3 × 3 data) * (3 × 2 model) contracts", square_times_model, square_times_model_oracle, ()),
    ("(3 × 3 data) * (3 × 3 model) is Julia's matrix product", square_product,
        square_product_oracle, (reread("K * outer", "3 × 3 matrix", "3 × 3 matrix"),)),
    ("(3 × 3 data) * (vector of 3) is Julia's matrix-vector product", square_times_vector,
        square_times_vector_oracle,
        (reread("K * v", "3 × 3 matrix", "vector of 3 entries"),)),
    ("transpose(A) * A of a 2 × 2 model matrix", gram, gram_oracle,
        (reread("transpose(A) * A", "2 × 2 matrix", "2 × 2 matrix"),)),
)

# Construction decides the product without a warning.
quiet_build(build) = @test_logs min_level=Logging.Warn build(DATA)
# Or with exactly the warnings named.
logged_build(build, logs) =
    isempty(logs) ? quiet_build(build) : @test_logs(logs..., min_level=Logging.Warn, build(DATA))

for (label, build, oracle, logs) in OUTER_CASES
    @stestset "RKBRMI $label" begin
        backend, problem = consumer_problem(logged_build(build, logs))
        @test coordinate_names(backend.model.layout) ==
            Symbol.(["bsq.1", "bsq.2", "bsq.3", "sf.1", "sf.2"])
        for u in POINTS
            check_consumer_point(problem, u, oracle)
        end
    end
end

# A declared matrix parameter on either side: per-patch knot values
# interpolated onto days, `interp * transpose(knots)` (5 × 3 data times
# 3 × 2 model), and the knots read through `knots * transpose(interp)`.
interpolated(data) = @brm data begin
    knots[1:2, 1:3] .~ Normal.(0.0, 1.0)
    curve = interp * transpose(knots)
    y10 ~ Normal(vec(curve), 1.0)
end
interpolated_back(data) = @brm data begin
    knots[1:2, 1:3] .~ Normal.(0.0, 1.0)
    curve = knots * transpose(interp)
    y10 ~ Normal(vec(transpose(curve)), 1.0)
end
function knots_oracle(knots)
    sum(logpdf.(Normal(0.0, 1.0), knots)) +
        sum(logpdf.(Normal.(vec(DATA.interp * transpose(knots)), 1.0), DATA.y10))
end
const KNOT_POINTS = (zeros(6), collect(range(-0.6, 0.6; length=6)), [0.3, -1.0, 0.2, 0.8, -0.1, 0.5])
for (label, build) in (("interp * transpose(knots)", interpolated),
                       ("knots * transpose(interp)", interpolated_back))
    @stestset "RKBRMI declared matrix: $label" begin
        backend, problem = consumer_problem(quiet_build(build))
        names = coordinate_names(backend.model.layout)
        @test length(names) == 6 && all(n -> startswith(string(n), "knots."), names)
        for u in KNOT_POINTS
            # The coordinates are the matrix in column-major order, as the
            # restored draw shows; the oracle reads them so.
            @test only(getproperty(rk_restore_draws(backend, reshape(u, :, 1)), :knots)) ==
                reshape(u, 2, 3)
            check_consumer_point(problem, u, v -> knots_oracle(reshape(v, 2, 3)))
        end
    end
end

# Every product above with declared matrix parameters, which both backends
# express: (2 × 3 data) * (3 × 3 model), its transpose the other way round,
# (3 × 3 data) * (3 × 2 model) and (5 × 3 data) * (3 × 2 model), each
# contracting on RKBRMI and on SBBRMI (BridgeStan) alike.
declared_products(data) = @brm data begin
    b[1:n3] .~ Normal.(0.0, 1.0)
    W[1:3, 1:3] .~ Normal.(0.0, 0.5)
    V[1:3, 1:2] .~ Normal.(0.0, 0.5)
    s = sum((sel * W) .^ 2) + sum(transpose(W) * transpose(sel)) +
        sum(K * V) + sum((interp * V) .^ 2) + sum(transpose(V) * transpose(interp))
    y ~ Normal(S * b .+ s, 1.0)
end
function declared_products_oracle(b, W, V)
    s = sum((DATA.sel * W) .^ 2) + sum(transpose(W) * transpose(DATA.sel)) +
        sum(DATA.K * V) + sum((DATA.interp * V) .^ 2) +
        sum(transpose(V) * transpose(DATA.interp))
    sum(logpdf.(Normal(0.0, 1.0), b)) + sum(logpdf.(Normal(0.0, 0.5), W)) +
        sum(logpdf.(Normal(0.0, 0.5), V)) +
        sum(logpdf.(Normal.(DATA.S * b .+ s, 1.0), DATA.y))
end
# The oracle on a backend's unconstrained coordinates, read by name
# (`b.2`, `W.1.3`, …): every coordinate is unconstrained.
function by_name(names)
    function (u)
        b, W, V = zeros(eltype(u), 3), zeros(eltype(u), 3, 3), zeros(eltype(u), 3, 2)
        for (name, value) in zip(string.(names), u)
            parts = split(name, '.')
            index = parse.(Int, parts[2:end])
            (parts[1] == "b" ? b : parts[1] == "W" ? W : V)[index...] = value
        end
        declared_products_oracle(b, W, V)
    end
end
const DECLARED_POINTS = (zeros(18), collect(range(-0.5, 0.6; length=18)),
    [0.3, -0.2, 0.1, 0.4, -0.6, 0.2, 0.0, 0.5, -0.3, 0.1, 0.2, -0.4, 0.3, 0.6, -0.1, 0.2, -0.5, 0.4])
@stestset "RKBRMI declared matrix parameters on either side" begin
    backend, problem = consumer_problem(quiet_build(declared_products))
    oracle = by_name(coordinate_names(backend.model.layout))
    for u in DECLARED_POINTS
        check_consumer_point(problem, u, oracle)
    end
end
@stestset "SBBRMI declared matrix parameters on either side" begin
    stan = consumer_stan(quiet_build(declared_products), "matrix_operand_products_declared")
    oracle = by_name(BridgeStan.param_unc_names(stan.model))
    for u in DECLARED_POINTS
        value, gradient = BridgeStan.log_density_gradient(stan.model, u; propto=false, jacobian=true)
        @test value ≈ oracle(u) atol=2e-11 rtol=2e-11
        reference = map(eachindex(u)) do j
            step = zeros(length(u)); step[j] = 1e-5
            (oracle(u .+ step) - oracle(u .- step)) / 2e-5
        end
        @test gradient ≈ reference atol=2e-6 rtol=2e-6
    end
end

# The reporter's further shapes (co-reports on the snag). Every coordinate is
# an unconstrained Normal draw; the oracles read them by name.
const COREPORT = (;
    n3=3, n4=4, y=DATA.y, y3=[0.5, 1.0, 2.0],
    basis=[1.0 0.0 0.5; 0.0 1.0 0.0; 0.3 0.3 0.3; 0.0 0.2 1.0],   # 4 × 3
    reads=[1.0 0.0 1.0 0.0; 0.0 0.5 0.0 1.0],                     # 2 × 4
    z2=[0.4, -0.3],
)
normal_prior(u) = sum(logpdf.(Normal(0.0, 1.0), u))
function named(names, u, name, n)
    [u[coordinate(names, Symbol(name, ".", i))] for i in 1:n]
end

# A data matrix times a model matrix of unknown shape (`reshape`), read by a
# later contraction: constructing the model probes `reads * series`, which
# evaluates `basis * bart` on the way. While that product was a broadcast the
# probe failed and the later, correct contraction kept row scaling with a
# warning (co-report 466a5d6f).
probed_chain(data) = @brm data begin
    g[1:9] .~ Normal.(0.0, 1.0)
    bart = reshape(g, 3, 3)
    dev = 0.5 .* (basis * bart)
    series = vec(sum(dev; dims=2))
    z2 ~ Normal(reads * series, 1.0)
end
function probed_chain_oracle(names)
    function (u)
        g = named(names, u, "g", 9)
        series = vec(sum(0.5 .* (COREPORT.basis * reshape(g, 3, 3)); dims=2))
        normal_prior(u) + sum(logpdf.(Normal.(COREPORT.reads * series, 1.0), COREPORT.z2))
    end
end

# A model matrix times a model vector, 4 × 3 times 3 (co-report 1d22e921).
model_times_vector(data) = @brm data begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = v * transpose(w)
    t = M * w
    y ~ Normal(t, 1.0)
end
function model_times_vector_oracle(names)
    function (u)
        v, w = named(names, u, "v", 4), named(names, u, "w", 3)
        normal_prior(u) + sum(logpdf.(Normal.((v * transpose(w)) * w, 1.0), COREPORT.y))
    end
end

# Two model matrices returned by caller-defined functions, 3 × 3 times 3 × 4
# (co-report cb0bf11e).
function tri_factor(d::AbstractVector, o::AbstractVector)
    k = length(d)
    A = zeros(promote_type(eltype(d), eltype(o)), k, k)
    m = 0
    for i in 1:k
        A[i, i] = d[i]
        for j in 1:(i - 1)
            m += 1
            A[i, j] = o[m]
        end
    end
    A
end
function ar1_columns(first::AbstractVector, steps::AbstractMatrix, phi)
    E = zeros(promote_type(eltype(first), eltype(steps), typeof(phi)),
        length(first), size(steps, 2) + 1)
    E[:, 1] .= first
    for k in 2:size(E, 2)
        E[:, k] .= phi .* E[:, k - 1] .+ steps[:, k - 1]
    end
    E
end
function_results(data) = @brm data begin
    ph ~ Normal(0.0, 1.0)
    dg[1:n3] .~ Normal.(0.0, 1.0)
    lo[1:n3] .~ Normal.(0.0, 1.0)
    u[1:n3] .~ Normal.(0.0, 1.0)
    z[1:9] .~ Normal.(0.0, 1.0)
    A = tri_factor(exp.(dg), lo)
    E = ar1_columns(u, 0.3 .* reshape(z, n3, 3), logistic(ph))
    K = A * E
    y3 ~ Normal(vec(sum(K; dims=2)), 1.0)
end
function function_results_oracle(names)
    function (x)
        A = tri_factor(exp.(named(names, x, "dg", 3)), named(names, x, "lo", 3))
        E = ar1_columns(named(names, x, "u", 3), 0.3 .* reshape(named(names, x, "z", 9), 3, 3),
            LogExpFunctions.logistic(x[coordinate(names, :ph)]))
        normal_prior(x) + sum(logpdf.(Normal.(vec(sum(A * E; dims=2)), 1.0), COREPORT.y3))
    end
end

# The same functions with 3 × 3 results: Julia's matrix product, as in Julia,
# where 0.2.550 multiplied the entries (co-report cb0bf11e).
function_results_square(data) = @brm data begin
    ph ~ Normal(0.0, 1.0)
    dg[1:n3] .~ Normal.(0.0, 1.0)
    lo[1:n3] .~ Normal.(0.0, 1.0)
    u[1:n3] .~ Normal.(0.0, 1.0)
    z[1:6] .~ Normal.(0.0, 1.0)
    A = tri_factor(exp.(dg), lo)
    E = ar1_columns(u, 0.3 .* reshape(z, n3, 2), logistic(ph))
    K = A * E
    y3 ~ Normal(vec(sum(K; dims=2)), 1.0)
end
function function_results_square_oracle(names)
    function (x)
        A = tri_factor(exp.(named(names, x, "dg", 3)), named(names, x, "lo", 3))
        E = ar1_columns(named(names, x, "u", 3), 0.3 .* reshape(named(names, x, "z", 6), 3, 2),
            LogExpFunctions.logistic(x[coordinate(names, :ph)]))
        normal_prior(x) + sum(logpdf.(Normal.(vec(sum(A * E; dims=2)), 1.0), COREPORT.y3))
    end
end

# Row scaling a 4 × 3 matrix by a vector of 4 is written `.*`, as in Julia.
# Bare `basis * w` is refused below: Julia has no such product.
row_scaling(data) = @brm data begin
    w[1:n4] .~ Normal.(0.0, 1.0)
    R = basis .* w
    z2 ~ Normal(reads * vec(sum(R; dims=2)), 1.0)
end
function row_scaling_oracle(names)
    function (u)
        R = COREPORT.basis .* named(names, u, "w", 4)
        normal_prior(u) + sum(logpdf.(Normal.(COREPORT.reads * vec(sum(R; dims=2)), 1.0),
            COREPORT.z2))
    end
end

coreport_build(build, logs) = isempty(logs) ?
    @test_logs(min_level=Logging.Warn, build(COREPORT)) :
    @test_logs(logs..., min_level=Logging.Warn, build(COREPORT))
for (label, build, oracle, logs) in (
        ("a probe through (4 × 3 data) * (3 × 3 reshaped model)", probed_chain,
            probed_chain_oracle, ()),
        ("(4 × 3 model) * (vector of 3)", model_times_vector, model_times_vector_oracle, ()),
        ("(3 × 3 function result) * (3 × 4 function result)", function_results,
            function_results_oracle, ()),
        ("(3 × 3 function result) * (3 × 3 function result) is Julia's matrix product",
            function_results_square, function_results_square_oracle,
            (reread("A * E", "3 × 3 matrix", "3 × 3 matrix"),)),
        ("(4 × 3 data) .* (vector of 4) scales rows", row_scaling, row_scaling_oracle, ()))
    @stestset "RKBRMI $label" begin
        backend, problem = consumer_problem(coreport_build(build, logs))
        density = oracle(coordinate_names(backend.model.layout))
        n = LogDensityProblems.dimension(problem)
        for x in (zeros(n), 0.3 .* sin.(1.7 .* (1:n)), collect(range(-0.5, 0.4; length=n)))
            check_consumer_point(problem, x, density)
        end
    end
end

# A product Julia's `*` does not define is refused at construction, naming
# the product and both shapes, instead of failing at the first evaluation.
neither(data) = @brm data begin
    sf[1:2] .~ LogNormal.(log(0.05), 1.0)
    M = sf * transpose(sf)
    s = sum(sel * M)
    y ~ Normal(S * [1.0, 1.0, 1.0] .+ s, 1.0)
end
neither_left(data) = @brm data begin
    sf[1:2] .~ LogNormal.(log(0.05), 1.0)
    M = sf * transpose(sf)
    s = sum(M * K)
    y ~ Normal(S * [1.0, 1.0, 1.0] .+ s, 1.0)
end
function construction_error(build, data=DATA)
    try
        build(data)
        nothing
    catch err
        err
    end
end
# Bare `*` of a 4 × 3 matrix and a vector of 4: the shapes broadcast, but
# Julia's `*` has no such product, so the build refuses it and names `.*`
# (up to BRM 0.2.550 this scaled rows; decision `0qvzfus`).
bare_row_scaling(data) = @brm data begin
    w[1:n4] .~ Normal.(0.0, 1.0)
    R = basis * w
    z2 ~ Normal(reads * vec(sum(R; dims=2)), 1.0)
end
# A vector that is neither the matrix's width nor its height nor one entry.
neither_vector(data) = @brm data begin
    u[1:2] .~ Normal.(0.0, 1.0)
    z2 ~ Normal(reads * (basis * u), 1.0)
end
@stestset "products Julia's `*` does not define are refused" begin
    error = construction_error(neither)
    @test error isa ArgumentError
    @test occursin("2 × 3 matrix", error.msg)
    @test occursin("2 × 2 matrix", error.msg)
    @test occursin("a right operand with 3 rows", error.msg)

    error = construction_error(neither_left)
    @test error isa ArgumentError
    @test occursin("2 × 2 matrix by a 3 × 3 matrix", error.msg)

    error = construction_error(neither_vector, COREPORT)
    @test error isa ArgumentError
    @test occursin("4 × 3 matrix by a vector of 2 entries", error.msg)
    @test occursin("a right operand with 3 rows", error.msg)
    @test occursin("do not broadcast", error.msg)

    error = construction_error(bare_row_scaling, COREPORT)
    @test error isa ArgumentError
    @test occursin("4 × 3 matrix by a vector of 4 entries, which Julia's `*` does not define", error.msg)
    @test occursin("Write `basis .* w` for the elementwise product.", error.msg)
end

# A scalar declared below its product with a data vector, `b * x`, at model
# scope and inside a component: its shape is unknown (`missing`) while the
# assignment is built. BRM 0.2.550 raised `TypeError: non-boolean (Missing)
# used in boolean context` here, which broke the documentation build
# (`docs/src/model-syntax.md`, "Independent calls with a shared prior scale").
@brm function forward_calibration(x, scale)
    value = a + b * x
    a ~ Normal(0, scale)
    b ~ Normal(1, 0.2)
    return value
end
forward_scalar(data) = @brm data begin
    value = a + b * x
    a ~ Normal(0, 1)
    b ~ Normal(1, 0.2)
    y ~ Normal(value, 1)
end
forward_component(data) = @brm data begin
    curve ~ forward_calibration(x, 1.0)
    y ~ Normal(curve, 1)
end
@stestset "a scalar declared below its product with a data vector" begin
    data = (; x=[-0.4, 0.2, 0.7], y=[0.1, 0.4, 0.8])
    for build in (forward_scalar, forward_component)
        model = @test_logs min_level=Logging.Warn build(data)
        @test occursin("b * x", stan_code(SBBRMI(model; mod=@__MODULE__))) ||
            occursin("b .* x", stan_code(SBBRMI(model; mod=@__MODULE__)))
        backend, problem = consumer_problem(model)
        names = coordinate_names(backend.model.layout)
        ia = only(findall(n -> endswith(string(n), "a"), names))
        ib = only(findall(n -> endswith(string(n), "b"), names))
        oracle(u) = logpdf(Normal(0, 1), u[ia]) + logpdf(Normal(1, 0.2), u[ib]) +
            sum(logpdf.(Normal.(u[ia] .+ u[ib] .* data.x, 1), data.y))
        for u in ([0.0, 0.0], [0.3, -0.2])
            check_consumer_point(problem, u, oracle)
        end
    end
end

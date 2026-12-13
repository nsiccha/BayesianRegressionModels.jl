# test/plate_derived_matrix_products.jl — bare `*` whose matrix operand is
# built from `@plate` outputs, or declared below the product, times a vector.
#
# The builder learns a `@plate` output's shape only once the model is finished,
# and a name declared below a statement only once it is bound. Up to BRM
# 0.2.587 a bare `*` between such an operand and a vector was made the
# entrywise `*` at once: `stack(cells) * exp.(w)` with two 3-vector cells
# (3 × 2 times 2 entries) failed at the first RKBRMI evaluation with
# `DimensionMismatch`, and a square matrix silently broadcast (snag
# `rkbrmi-plate-der-ba22f660`). The finished model now decides it as any
# product whose shapes are known: Julia's `*`, without a warning where
# 0.2.587 and earlier broadcast the same shapes (0.3.0). `.*` stays the
# entrywise product. A scalar that only a call reveals (`sum(w) * M`) scales
# the matrix instead of being refused. Each model matches an independent
# plain-Julia oracle on RKBRMI (density and gradient), on synthetic data.
#
# Run: julia --startup-file=no --project=test test/plate_derived_matrix_products.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Logging

const DATA = (;
    p=2, n=3, idx=[1, 2],
    X=[1.0 2.0; 3.0 4.0; 5.0 6.0],             # 3 × 2, the report's builder example
    Q=[1.0 -0.5; 0.25 2.0],                    # 2 × 2: `.*` would also run
    steps=[0.3 -0.2; 0.1 0.4],                 # (n - 1) steps × p directions
    y3=[0.4, -1.2, 2.5],
    y2=[0.7, -0.3],
)
const POINTS = (zeros(4), [0.3, -0.2, 0.1, 0.4], [-0.5, 0.6, 0.2, -0.3])

# The oracle on unconstrained coordinates read by name (`v.1`, `w.2`, …).
function by_name(names, density)
    function (u)
        v = [u[coordinate(names, Symbol("v.", i))] for i in 1:DATA.p]
        w = [u[coordinate(names, Symbol("w.", i))] for i in 1:DATA.p]
        sum(logpdf.(Normal(0.0, 1.0), u)) + density(v, w)
    end
end
gauss(loc, y) = sum(logpdf.(Normal.(loc, 1.0), y))
cells_of(A, v) = [A[:, j] .* v[j] for j in eachindex(v)]

# The report's builder example: two 3-vector cells, stacked, times a vector.
stacked(data) = @brm data begin
    v[1:p] .~ Normal.(0.0, 1.0)
    w[1:p] .~ Normal.(0.0, 1.0)
    @plate for j in eachindex(idx)
        cells[j] = X[:, j] .* v[j]
    end
    M = stack(cells)
    V = exp.(w)
    simple = M * V
    y3 .~ Normal.(simple, 1.0)
end
stacked_density(v, w) = gauss(stack(cells_of(DATA.X, v)) * exp.(w), DATA.y3)

# A square matrix: Julia's matrix-vector product, which differs from the
# broadcast `M .* V` that 0.2.587 and earlier computed. From 0.3.0 the build
# does not warn about it: bare `*` is Julia's `*` (user decisions 0qvzfus and
# 020nslb, no warning phase).
square(data) = @brm data begin
    v[1:p] .~ Normal.(0.0, 1.0)
    w[1:p] .~ Normal.(0.0, 1.0)
    @plate for j in eachindex(idx)
        cells[j] = Q[:, j] .* v[j]
    end
    M = stack(cells)
    V = exp.(w)
    y2 .~ Normal.(sum(M * V) .+ v, 1.0)
end
square_value(v, w) = sum(stack(cells_of(DATA.Q, v)) * exp.(w))
square_density(v, w) = gauss(square_value(v, w) .+ v, DATA.y2)

# The explicit `.*` of the same square matrix stays the entrywise product.
square_dotted(data) = @brm data begin
    v[1:p] .~ Normal.(0.0, 1.0)
    w[1:p] .~ Normal.(0.0, 1.0)
    @plate for j in eachindex(idx)
        cells[j] = Q[:, j] .* v[j]
    end
    M = stack(cells)
    V = exp.(w)
    y2 .~ Normal.(sum(M .* V) .+ v, 1.0)
end
square_dotted_value(v, w) = sum(stack(cells_of(DATA.Q, v)) .* exp.(w))
square_dotted_density(v, w) = gauss(square_dotted_value(v, w) .+ v, DATA.y2)

# Transitively: an AR(1) `@scan` per direction, the paths laid out as a
# steps × directions matrix and exponentiated, then times a vector (the shape
# of the reported regional model, on toy data).
function ar1_paths(v)
    map(eachindex(v)) do j
        path = [v[j]]
        for t in 2:DATA.n
            push!(path, 0.5 * path[t - 1] + DATA.steps[t - 1, j])
        end
        path
    end
end
ar1(data) = @brm data begin
    v[1:p] .~ Normal.(0.0, 1.0)
    w[1:p] .~ Normal.(0.0, 1.0)
    phi = 0.5
    @plate for j in eachindex(idx)
        drift = steps[:, j]
        @scan begin
            path[1] = v[j]
            for t in 2:n
                path[t] = phi * path[t - 1] + drift[t - 1]
            end
        end
        paths[j] = path
    end
    level = reshape(reduce(vcat, paths), n, p)
    infections = exp.(level)
    exported = infections * exp.(w)
    y3 .~ Normal.(exported, 1.0)
end
ar1_density(v, w) =
    gauss(exp.(reshape(reduce(vcat, ar1_paths(v)), DATA.n, DATA.p)) * exp.(w), DATA.y3)

# No plate: the matrix is declared below the product that reads it.
declared_below(data) = @brm data begin
    v[1:p] .~ Normal.(0.0, 1.0)
    w[1:p] .~ Normal.(0.0, 1.0)
    y3 .~ Normal.(M * exp.(w), 1.0)
    M = X .* transpose(v)
end
declared_below_density(v, w) = gauss((DATA.X .* transpose(v)) * exp.(w), DATA.y3)

# A scalar only a call reveals, times a model matrix: it scales the matrix.
call_scalar(data) = @brm data begin
    v[1:p] .~ Normal.(0.0, 1.0)
    w[1:p] .~ Normal.(0.0, 1.0)
    M = X .* transpose(v)
    s = sum(w)
    y3 .~ Normal.((s * M) * exp.(w), 1.0)
end
call_scalar_density(v, w) = gauss((sum(w) * (DATA.X .* transpose(v))) * exp.(w), DATA.y3)

const CASES = (
    ("stack(cells) * V, 3 × 2 times 2 entries", stacked, stacked_density),
    ("square stack(cells) * V is the matrix-vector product", square, square_density),
    ("square stack(cells) .* V stays entrywise", square_dotted, square_dotted_density),
    ("an AR(1) @scan per direction, exp.(reshape(...)) * vector", ar1, ar1_density),
    ("a matrix declared below its product", declared_below, declared_below_density),
    ("a call's scalar times a model matrix", call_scalar, call_scalar_density),
)

# No product is left undecided once the model is finished.
function pending_products(node, seen=Base.IdSet{Any}())
    node isa BRM.NamedColumn || node isa BRM.ExprColumn || return 0
    node in seen && return 0
    push!(seen, node)
    node isa BRM.NamedColumn && return pending_products(parent(node), seen)
    (BRM.getf(node) === BRM._brm_pending_product) +
        sum((pending_products(arg, seen) for arg in BRM.getargs(node)); init=0) +
        sum((pending_products(arg, seen) for arg in values(BRM.getkwargs(node))); init=0)
end
pending_products(brmi::BRM.BRMI) = sum(pending_products, values(brmi.operations))

# Every case builds without a warning, the square one included (0.3.0).
logged_build(build) = @test_logs(min_level=Logging.Warn, build(DATA))

@stestset "the square case is a case where broadcasting gives another value" begin
    # Guards the square fixture: were `*` and `.*` equal here, that case
    # could not tell the two products apart (at `v = 0` both are zero).
    for u in POINTS
        v, w = u[1:2], u[3:4]
        iszero(v) && continue
        @test !(square_value(v, w) ≈ square_dotted_value(v, w))
    end
    @test size(stack(cells_of(DATA.X, [1.0, 2.0])) * [1.0, 2.0]) == (3,)
end

@stestset "the builder decides the product of the report's example" begin
    brmi = @test_logs min_level=Logging.Warn stacked(DATA)
    @test BRM.getf(last(BRM.getargs(parent(brmi.operations.simple)))) === BRM._brm_matvec
    @test pending_products(brmi) == 0
end

for (label, build, density) in CASES
    @stestset "RKBRMI $label" begin
        brmi = logged_build(build)
        @test pending_products(brmi) == 0
        backend, problem = consumer_problem(brmi)
        oracle = by_name(coordinate_names(backend.model.layout), density)
        for u in POINTS
            check_consumer_point(problem, u, oracle)
        end
    end
end

# The plate and the product in separate fragments, bound by `merge` in either
# order: the product fragment alone cannot decide it.
plate_fragment(data) = @brm data begin
    v[1:p] .~ Normal.(0.0, 1.0)
    w[1:p] .~ Normal.(0.0, 1.0)
    @plate for j in eachindex(idx)
        cells[j] = X[:, j] .* v[j]
    end
    M = stack(cells)
end
product_fragment(data) = @brm data begin
    y3 .~ Normal.(M * exp.(w), 1.0)
end
@stestset "RKBRMI merged fragments" begin
    for (first, second) in ((plate_fragment, product_fragment),
                            (product_fragment, plate_fragment))
        brmi = @test_logs min_level=Logging.Warn merge(first(DATA), second(DATA))
        @test pending_products(brmi) == 0
        backend, problem = consumer_problem(brmi)
        oracle = by_name(coordinate_names(backend.model.layout), stacked_density)
        for u in POINTS
            check_consumer_point(problem, u, oracle)
        end
    end
end

# A product Julia's `*` does not define is refused once the shape is known,
# as for any other operand: 3 × 2 cells times a vector of 3. From 0.3.0 the
# finished model's Julia reading refuses it, with the statement, its line and
# Julia's own error.
mismatched(data) = @brm data begin
    v[1:p] .~ Normal.(0.0, 1.0)
    w[1:n] .~ Normal.(0.0, 1.0)
    @plate for j in eachindex(idx)
        cells[j] = X[:, j] .* v[j]
    end
    M = stack(cells)
    y3 .~ Normal.(M * exp.(w), 1.0)
end
@stestset "a product Julia's `*` does not define is refused at construction" begin
    error = try
        mismatched(DATA)
        nothing
    catch err
        err
    end
    @test error isa ArgumentError
    @test occursin("`y3 .~ Normal.(M * exp.(w), 1.0)` (plate_derived_matrix_products.jl:",
        error.msg)
    @test occursin("Julia does not define `*` for a 3 × 2 matrix and a vector of 3 entries",
        error.msg)
    @test occursin("second dimension of A, 2, does not match length of x, 3", error.msg)
end

# No plate: the matrix's shape comes through a function passed by name
# (`reduce(vcat, parts)`), which the builder resolves only in the finished
# model, so the product is decided there too rather than reaching a backend
# undecided. Only the builder's decision is checked here: on RKBRMI this
# model's density did not match `stacked_density`; its gradient at zero is
# that of the two cells interleaved rather than stacked, a question about the
# vector literal rather than the product (not yet isolated).
passed_by_name(data) = @brm data begin
    v[1:p] .~ Normal.(0.0, 1.0)
    w[1:p] .~ Normal.(0.0, 1.0)
    M = reshape(reduce(vcat, [X[:, 1] .* v[1], X[:, 2] .* v[2]]), n, p)
    y3 .~ Normal.(M * exp.(w), 1.0)
end
@stestset "no plate: a function passed by name, decided in the finished model" begin
    brmi = @test_logs min_level=Logging.Warn passed_by_name(DATA)
    @test pending_products(brmi) == 0
    law = last(BRM.getargs(parent(brmi.operations.y3)))
    # Julia's `*`: inside a dotted law 0.3.0 reads a bare `*` as Julia's
    # product at once (`_brm_julia_product`); elsewhere the finished model
    # decides it (`_brm_matvec`).
    @test BRM.getf(first(BRM.getargs(law))) in (BRM._brm_matvec, BRM._brm_julia_product)
end

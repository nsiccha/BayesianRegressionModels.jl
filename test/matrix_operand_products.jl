# test/matrix_operand_products.jl — bare `*` with a model-valued matrix operand.
#
# In a model-scope value, `X * b` contracts a data matrix with a vector when
# Julia's product is defined and the shapes cannot broadcast; shapes that
# broadcast keep the 0.2.x elementwise meaning (brm-use formulas-09). Before
# snag `rkbrmi-data-matr-1e10eb6b` that rule read only vector operands: a data
# matrix times a model-valued MATRIX (`sel * outer`, 2 × 3 times 3 × 3), or a
# model matrix times a data matrix (`transpose(outer) * transpose(sel)`), kept
# the elementwise spelling, constructed without a warning, and failed at the
# first RKBRMI evaluation with `DimensionMismatch`. Now a matrix on either side
# follows the same rule: such products contract, broadcastable shapes keep
# their meaning, and shapes that do neither are refused at construction.
# Each model matches an independent Julia oracle on RKBRMI (density and
# gradient) and builds without a warning.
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

# Square operands broadcast: bare `*` keeps its 0.2.x elementwise meaning,
# as for a square matrix and an equal-length vector (formulas-09).
square_elementwise(data) = @brm data begin
    bsq[1:n3] .~ Gamma.(half_df, 2.0)
    sf[1:2] .~ LogNormal.(log(0.05), 1.0)
    shares = vcat(1.0, sf) ./ (1 + sum(sf))
    outer = sqrt.(bsq) * transpose(shares)
    s = sum(K * outer)
    y ~ Normal(S * sqrt.(bsq) .+ s, 1.0)
end
square_elementwise_oracle = outer_oracle((outer, _, _) -> sum(DATA.K .* outer))

const OUTER_CASES = (
    ("(2 × 3 data) * (3 × 3 model)", data_times_model, data_times_model_oracle),
    ("(3 × 3 model) * (3 × 2 data)", model_times_data, model_times_data_oracle),
    ("the matrix operand declared below the product", declared_below, declared_below_oracle),
    ("(3 × 3 data) * (3 × 2 model) contracts", square_times_model, square_times_model_oracle),
    ("(3 × 3 data) * (3 × 3 model) keeps the elementwise meaning",
        square_elementwise, square_elementwise_oracle),
)

# Construction decides the product without a warning.
quiet_build(build) = @test_logs min_level=Logging.Warn build(DATA)

for (label, build, oracle) in OUTER_CASES
    @stestset "RKBRMI $label" begin
        backend, problem = consumer_problem(quiet_build(build))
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

# Shapes that neither contract nor broadcast are refused at construction,
# naming the product and both shapes, instead of failing at the first
# evaluation.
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
function construction_error(build)
    try
        build(DATA)
        nothing
    catch err
        err
    end
end
@stestset "shapes that neither contract nor broadcast are refused" begin
    error = construction_error(neither)
    @test error isa ArgumentError
    @test occursin("2 × 3 matrix", error.msg)
    @test occursin("2 × 2 matrix", error.msg)
    @test occursin("a right operand with 3 rows", error.msg)

    error = construction_error(neither_left)
    @test error isa ArgumentError
    @test occursin("2 × 2 matrix by a 3 × 3 matrix", error.msg)
end

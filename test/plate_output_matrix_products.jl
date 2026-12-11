# test/plate_output_matrix_products.jl — a data matrix times a value that reads a
# `@plate` output contracts as Julia does.
#
# At model scope a plate output is one value per cell (decision `09e0gc5`), so
# `X * reduce(vcat, cnt)` contracts with the cells laid end to end, `X * cnt[g]`
# with one cell and `X * cnt` with scalar cells. The bare-`*` rule needs the
# operand's length at construction; a cell body reads model values by name, so
# BRM evaluates the cells once the whole model is bound. Before snag
# `matrix-times-a-p-874d60b8` every such product warned that the length was
# unknown and kept row scaling, which failed at the first density evaluation
# (`DimensionMismatch`) on RKBRMI. A vector-valued output used directly as the
# vector has no Julia contraction: construction refuses it and names the reads
# that contract. Each model matches an independent oracle on RKBRMI and on
# SBBRMI (BridgeStan), density and gradient, and builds without a warning.
#
# Run: julia --startup-file=no --project=test test/plate_output_matrix_products.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Logging

const DATA = (;
    A=[[1.0, 2.0], [3.0, -1.0, 0.5], [0.5]],        # ragged cells: 2 + 3 + 1 entries
    a1=[1.0, 3.0, 0.5],
    a2=[2.0, -1.0, 0.25],
    inflow=[[1.0, 0.5, 2.0], [0.0, 1.5, 1.0]],      # two recurrences of 3 steps
    g=[1, 1, 2, 2, 2, 3], labels=[1, 2, 3], v=[1.0, 2.0, 3.0, -1.0, 0.5, 0.5],
    X=[1.0 0 2 0 1 0; 0 1 0 3 0 1; 1 1 1 1 1 1; 0 2 0 0 1 0],   # 4 × 6
    X3=[1.0 0 2; 0 1 0; 1 1 1; 0 2 1],                           # 4 × 3
    W=[1.0 2 0; 0 1 1; 3 0 1; 1 1 1; 0 0 2],                     # 5 × 3
    W4=[1.0 2 0 1; 0 1 1 0; 3 0 1 2; 1 1 1 1; 0 0 2 -1],         # 5 × 4
    k=[1, 3],
    y4=[0.3, -1.0, 2.0, 0.7],
    y5=[0.1, 0.2, -0.3, 1.0, 0.5],
)
const POINTS = ([0.0], [0.4], [-1.3])

prior(u) = logpdf(Normal(0, 1), u[1])
gauss(loc, y) = sum(logpdf.(Normal.(loc, 1.0), y))
ragged_cells(b) = [b .* a for a in DATA.A]
fixed_cells(b) = [[b * DATA.a1[s], b * DATA.a2[s]] for s in eachindex(DATA.a1)]
function recurrences(b)
    r = LogExpFunctions.logistic(b)
    map(DATA.inflow) do inflow
        stock = [inflow[1]]
        for t in 2:length(inflow)
            push!(stock, stock[t - 1] * r + inflow[t])
        end
        stock
    end
end

# The cells laid end to end, inline and through an assignment.
ragged_inline(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for s in eachindex(A)
        cnt[s] = b .* A[s]
    end
    y4 ~ Normal(X * reduce(vcat, cnt), 1.0)
end
ragged_assigned(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for s in eachindex(A)
        cnt[s] = b .* A[s]
    end
    flat = reduce(vcat, cnt)
    y4 ~ Normal(X * flat, 1.0)
end
ragged_oracle(u) = prior(u) + gauss(DATA.X * reduce(vcat, ragged_cells(u[1])), DATA.y4)
# A vector of fixed width per cell.
fixed_inline(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for s in eachindex(a1)
        cnt[s] = [b * a1[s], b * a2[s]]
    end
    y4 ~ Normal(X * reduce(vcat, cnt), 1.0)
end
fixed_oracle(u) = prior(u) + gauss(DATA.X * reduce(vcat, fixed_cells(u[1])), DATA.y4)
# The cells `k` laid end to end.
ragged_selected(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for s in eachindex(A)
        cnt[s] = b .* A[s]
    end
    y4 ~ Normal(X3 * reduce(vcat, cnt[k]), 1.0)
end
ragged_selected_oracle(u) =
    prior(u) + gauss(DATA.X3 * reduce(vcat, ragged_cells(u[1])[DATA.k]), DATA.y4)
fixed_selected(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for s in eachindex(a1)
        cnt[s] = [b * a1[s], b * a2[s]]
    end
    y5 ~ Normal(W4 * reduce(vcat, cnt[k]), 1.0)
end
fixed_selected_oracle(u) =
    prior(u) + gauss(DATA.W4 * reduce(vcat, fixed_cells(u[1])[DATA.k]), DATA.y5)
# One cell.
one_cell(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for s in eachindex(A)
        cnt[s] = b .* A[s]
    end
    y4 ~ Normal(X3 * cnt[2], 1.0)
end
one_cell_oracle(u) = prior(u) + gauss(DATA.X3 * ragged_cells(u[1])[2], DATA.y4)
# A number per cell: the output is the vector.
scalar_cells(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for s in eachindex(a1)
        cnt[s] = b * a1[s]
    end
    y5 ~ Normal(W * cnt, 1.0)
end
scalar_oracle(u) = prior(u) + gauss(DATA.W * (u[1] .* DATA.a1), DATA.y5)
# The cell reads a value declared below the plate.
declared_below(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for s in eachindex(A)
        cnt[s] = scale .* A[s]
    end
    scale = exp(b)
    y4 ~ Normal(X * reduce(vcat, cnt), 1.0)
end
declared_below_oracle(u) =
    prior(u) + gauss(DATA.X * reduce(vcat, ragged_cells(exp(u[1]))), DATA.y4)
# A `@scan` recurrence per cell.
recurrence(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    r = logistic(b)
    @plate for i in eachindex(inflow)
        @scan begin
            stock[1] = inflow[i][1]
            for t in 2:3
                stock[t] = stock[t - 1] * r + inflow[i][t]
            end
        end
        series[i] = stock
    end
    y4 ~ Normal(X * reduce(vcat, series), 1.0)
end
recurrence_oracle(u) = prior(u) + gauss(DATA.X * reduce(vcat, recurrences(u[1])), DATA.y4)
# Cells over the rows of a grouping, `v[rows[i]]`.
grouped(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    rows = groups(g => labels)
    @plate for i in eachindex(labels)
        cnt[i] = b .* v[rows[i]]
    end
    y4 ~ Normal(X * reduce(vcat, cnt), 1.0)
end
grouped_oracle(u) = prior(u) + gauss(DATA.X * (u[1] .* DATA.v), DATA.y4)

const CASES = (
    ("ragged cells X * reduce(vcat, cnt)", ragged_inline, ragged_oracle),
    ("ragged cells through flat = reduce(vcat, cnt)", ragged_assigned, ragged_oracle),
    ("fixed-width cells X * reduce(vcat, cnt)", fixed_inline, fixed_oracle),
    ("ragged cells X3 * reduce(vcat, cnt[k])", ragged_selected, ragged_selected_oracle),
    ("fixed-width cells W4 * reduce(vcat, cnt[k])", fixed_selected, fixed_selected_oracle),
    ("one cell X3 * cnt[2]", one_cell, one_cell_oracle),
    ("scalar cells W * cnt", scalar_cells, scalar_oracle),
    ("a cell reading a value declared below the plate", declared_below, declared_below_oracle),
    ("a @scan recurrence per cell", recurrence, recurrence_oracle),
    ("cells over a grouping's rows", grouped, grouped_oracle),
)

# On SBBRMI a cell's `@scan` whose seed reads only data and whose step reads a
# parameter lands in Stan's transformed data and fails stanc ("Identifier `r`
# not in scope"), with or without a matrix product: StanBlocks snag
# `deterministic-sc-bcbb5d7f`. Its check passes once that fix lands.
const SB_BLOCKED = ("a @scan recurrence per cell",)

# Construction learns the length without the warning that it could not.
function quiet_build(build)
    brmi = @test_logs min_level=Logging.Warn build(DATA)
    brmi
end

for (label, build, oracle) in CASES
    @stestset "RKBRMI $label" begin
        backend, problem = consumer_problem(quiet_build(build))
        @test coordinate_names(backend.model.layout) == [:b]
        for u in POINTS
            check_consumer_point(problem, u, oracle)
        end
    end
    @stestset "SBBRMI $label" begin
        stan_name = "plate_output_matrix_products_" * replace(label, r"[^A-Za-z0-9]+" => "_")
        brmi = quiet_build(build)
        if label in SB_BLOCKED
            @test_broken (consumer_stan(brmi, stan_name); true)
        else
            stan = consumer_stan(brmi, stan_name)
            @test BridgeStan.param_unc_names(stan.model) == ["b"]
            for u in POINTS
                value, gradient = BridgeStan.log_density_gradient(
                    stan.model, u; propto=false, jacobian=true)
                @test value ≈ oracle(u) atol=2e-11 rtol=2e-11
                reference = (oracle(u .+ 1e-5) - oracle(u .- 1e-5)) / 2e-5
                @test only(gradient) ≈ reference atol=2e-7 rtol=2e-7
            end
        end
    end
end

# The plate fragment and the product fragment bound by `merge`, in either order.
plate_fragment(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for s in eachindex(A)
        cnt[s] = b .* A[s]
    end
end
product_fragment(data) = @brm data begin
    y4 ~ Normal(X * reduce(vcat, cnt), 1.0)
end
@stestset "RKBRMI merged fragments" begin
    for (first, second) in ((plate_fragment, product_fragment),
                            (product_fragment, plate_fragment))
        brmi = @test_logs min_level=Logging.Warn merge(first(DATA), second(DATA))
        backend, problem = consumer_problem(brmi)
        for u in POINTS
            check_consumer_point(problem, u, ragged_oracle)
        end
    end
end

# An earlier output of the cell is read the same way (RKBRMI; on SBBRMI only
# the last output is read at model scope, snag `model-scope-read-3649ae8a`).
earlier_output(data) = @brm data begin
    b ~ Normal(0.0, 1.0)
    @plate for s in eachindex(a1)
        tot[s] = b * a1[s]
        cnt[s] = b * a2[s]
    end
    y5 ~ Normal(W * tot .+ sum(cnt), 1.0)
end
@stestset "RKBRMI an earlier output W * tot" begin
    backend, problem = consumer_problem(quiet_build(earlier_output))
    oracle(u) = prior(u) + gauss(DATA.W * (u[1] .* DATA.a1) .+ sum(u[1] .* DATA.a2), DATA.y5)
    for u in POINTS
        check_consumer_point(problem, u, oracle)
    end
end

# `X * cnt` for vector cells is Julia's DimensionMismatch: refused at
# construction, naming the read whose length matches the matrix.
@stestset "a vector-valued output as the vector is refused, naming the route" begin
    end_to_end = @brm DATA begin
        b ~ Normal(0.0, 1.0)
        @plate for s in eachindex(A)
            cnt[s] = b .* A[s]
        end
        y4 ~ Normal(X * cnt, 1.0)
    end
    error = try
        end_to_end(DATA)
        nothing
    catch err
        err
    end
    @test error isa ArgumentError
    @test occursin("3 cells", error.msg)
    @test occursin("`X * reduce(vcat, cnt)` lays the cells end to end", error.msg)

    by_cell = @brm DATA begin
        b ~ Normal(0.0, 1.0)
        @plate for s in eachindex(A)
            cnt[s] = b .* A[s]
        end
        y4 ~ Normal(X3 * cnt, 1.0)
    end
    error = try
        by_cell(DATA)
        nothing
    catch err
        err
    end
    @test error isa ArgumentError
    @test occursin("`X3 * cnt[c]` reads cell `c`", error.msg)
    @test !occursin("lays the cells end to end", error.msg)
end

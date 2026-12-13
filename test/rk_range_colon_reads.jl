# A range `a:b` in a block that also indexes with a bare `:` (`M[a:b, :]`)
# reads rows a..b, as in Julia, on RKBRMI. The macro binds that `:` as a
# column, so the range is a call of it; preparation reads the call as Julia's
# `Colon()` (snag rkbrmi-range-col-f6b3ecd6). Before, construction failed with
# "objects of type NamedColumn{Symbol} are not callable".
# Run: julia --project=test test/rk_range_colon_reads.jl [testset substring ...]
using Test, BayesianRegressionModels, Distributions, Enzyme, LogDensityProblems
using ReactiveKernels, ReactiveKernelsPPL
using DifferentiationInterface: AutoEnzyme
include(joinpath(@__DIR__, "testset_filter.jl"))
const BRM = BayesianRegressionModels

const DATA = (; n4=4, n3=3, a=2, b=3, rows=[2, 3], y=[0.5, 1.0, 2.0, 3.0])
const POINT = 0.3 .* sin.(1.7 .* (1:7))

# The density at `u` (v = u[1:4], w = u[5:7]) of a model whose likelihood
# location is `v .+ s(v, w, data)`.
function range_oracle(s, data, u)
    v, w = u[1:4], u[5:7]
    sum(logpdf.(Normal(), u)) + sum(logpdf.(Normal.(v .+ s(v, w, data), 1.0), data.y))
end

function check_against_oracle(builder, s; data=DATA, u=POINT)
    rk = RKBRMI(builder(data))
    @test ReactiveKernelsPPL.coordinate_names(rk.model.layout) ==
        Symbol.(vcat(["v.$i" for i in 1:4], ["w.$i" for i in 1:3]))
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
    @test value ≈ range_oracle(s, data, u) atol=1e-12
    h = 1e-6
    fd = map(eachindex(u)) do j
        plus, minus = copy(u), copy(u)
        plus[j] += h
        minus[j] -= h
        (range_oracle(s, data, plus) - range_oracle(s, data, minus)) / (2h)
    end
    @test gradient ≈ fd atol=1e-6
    rk
end

const likelihood_rows = @brm begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = v * transpose(w)
    y .~ Normal.(v .+ sum(M[a:b, :]), 1.0)
end
const likelihood_literal_rows = @brm begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = v * transpose(w)
    y .~ Normal.(v .+ sum(M[2:3, :]), 1.0)
end
const likelihood_columns = @brm begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = v * transpose(w)
    y .~ Normal.(v .+ sum(M[:, a:b]), 1.0)
end
const assigned_rows = @brm begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = v * transpose(w)
    s = sum(M[a:b, :])
    y .~ Normal.(v .+ s, 1.0)
end
const assigned_block = @brm begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = v * transpose(w)
    R = M[a:b, :]
    y .~ Normal.(v .+ sum(R), 1.0)
end
const assigned_columns = @brm begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = v * transpose(w)
    s = sum(M[:, a:b])
    y .~ Normal.(v .+ s, 1.0)
end
# A declared vector read by a range, in a block whose other statement indexes
# with a bare `:`.
const declared_range = @brm begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = v * transpose(w)
    s = sum(v[a:b])
    y .~ Normal.(v .+ s .+ sum(M[rows, :]), 1.0)
end

rows_of(v, w, d) = sum((v * transpose(w))[d.a:d.b, :])
cols_of(v, w, d) = sum((v * transpose(w))[:, d.a:d.b])

@stestset "a range beside a bare `:` prints as the range" begin
    @test occursin("M[a:b, :]", string(likelihood_rows(DATA)))
    @test occursin("M[:, a:b]", string(assigned_columns(DATA)))
    @test occursin("M[2:3, :]", string(likelihood_literal_rows(DATA)))
end

@stestset "rows a:b of a model matrix in a likelihood" begin
    rk = check_against_oracle(likelihood_rows, rows_of)
    # `a` and `b` are data: new values select other rows on replay.
    moved = merge(DATA, (; a=1, b=2))
    problem = rk_logdensity_problem(reprocess(rk, moved);
        ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    @test LogDensityProblems.logdensity(problem, POINT) ≈
        range_oracle(rows_of, moved, POINT) atol=1e-12
end

@stestset "literal rows 2:3 of a model matrix in a likelihood" begin
    check_against_oracle(likelihood_literal_rows, (v, w, d) -> sum((v * transpose(w))[2:3, :]))
end

@stestset "columns a:b of a model matrix in a likelihood" begin
    check_against_oracle(likelihood_columns, cols_of)
end

@stestset "rows and columns a:b in model-scope assignments" begin
    check_against_oracle(assigned_rows, rows_of)
    check_against_oracle(assigned_block, rows_of)
    check_against_oracle(assigned_columns, cols_of)
end

@stestset "a declared vector read by a range beside a bare `:`" begin
    check_against_oracle(declared_range,
        (v, w, d) -> sum(v[d.a:d.b]) .+ sum((v * transpose(w))[d.rows, :]))
end

# A literal range slice in a model-scope assignment: of a model matrix's rows
# or columns, and of a declared vector. ReactiveKernelsPPL 0.1.400 reads a
# literal range as a slice of the array it indexes; before it, its array-read
# check refused these (snag rkppl-literal-ra-386ee72e).
const assigned_literal_rows = @brm begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = v * transpose(w)
    s = sum(M[2:3, :])
    y .~ Normal.(v .+ s, 1.0)
end
const assigned_literal_columns = @brm begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    M = v * transpose(w)
    s = sum(M[:, 2:3])
    y .~ Normal.(v .+ s, 1.0)
end
const assigned_literal_declared = @brm begin
    v[1:n4] .~ Normal.(0.0, 1.0)
    w[1:n3] .~ Normal.(0.0, 1.0)
    s = sum(v[2:3]) + sum(w)
    y .~ Normal.(v .+ s, 1.0)
end

@stestset "literal range slices in model-scope assignments" begin
    check_against_oracle(assigned_literal_rows, (v, w, d) -> sum((v * transpose(w))[2:3, :]))
    check_against_oracle(assigned_literal_columns, (v, w, d) -> sum((v * transpose(w))[:, 2:3]))
    check_against_oracle(assigned_literal_declared, (v, w, d) -> sum(v[2:3]) + sum(w))
end

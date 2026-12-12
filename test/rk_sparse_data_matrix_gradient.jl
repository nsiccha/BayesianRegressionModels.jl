# test/rk_sparse_data_matrix_gradient.jl — a bound `SparseMatrixCSC` data
# matrix times a model vector on RKBRMI, under plain Enzyme Reverse (BRM snag
# sparse-data-matr-1677cc48).
#
# `y .~ Poisson.(M * daily .+ 0.1)` sums a daily series over reporting windows:
# each row of the 0/1 matrix `M` covers seven days. BRM emits the plain
# product, and ReactiveKernels hands a sparse `M` to `LinearAlgebra.mul!`.
# Before Enzyme's dogfood repair `constant_rule_arguments` (Enzyme snag
# const-data-in-an-50d406de), the sparse `mul!` rule received the bound matrix
# as `Duplicated`. On every gradient it got a zero-filled copy of the matrix as
# its shadow and accumulated a matrix derivative nobody reads. The sparse
# gradient took 12.5 times the value's time, against 2.5 times for the dense
# spelling. The repair passes the matrix as `Const`.
#
# Checked, for each spelling of the windows (dense `Matrix`, `SparseMatrixCSC`):
# - the log density and gradient equal the analytic ones;
# - the sparse spelling's log density and gradient equal the dense spelling's;
# - a sparse gradient allocates less than the dense gradient's bytes plus one
#   and a half copies of each bound matrix. The repaired gradient allocates one
#   copy per product, the rule's own forward-pass `copy(A)` (Enzyme todo
#   1p2jsjs), measured at 1.03 `summarysize`s here. The `Duplicated` path also
#   allocated the shadow and the matrix derivative: 3.07 copies here at Enzyme
#   dogfood 8d569e33, and about 2.9 per product in the reporter's 170 x 295
#   windows.
# Public synthetic data only.
#
# Run: julia --startup-file=no --project=test test/rk_sparse_data_matrix_gradient.jl

using Test, Distributions, BayesianRegressionModels, SparseArrays, Random
import ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme

Enzyme.require_dogfood_repairs(:constant_rule_arguments;
    requester="test/rk_sparse_data_matrix_gradient.jl (RKBRMI sparse data-matrix gradients)")

const sparse_window_builder = @brm begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    daily = exp.(a .+ b .* t)
    y1 .~ Poisson.(M1 * daily .+ 0.1)
    y2 .~ Poisson.(M2 * daily .+ 0.1)
end

# Row `k` of a window matrix covers days `k + shift` to `k + shift + 6`.
window_matrix(rows, days, shift) =
    [k + shift <= d < k + shift + 7 ? 1.0 : 0.0 for k in 1:rows, d in 1:days]

function window_oracle(data, u)
    a, b = u
    daily = exp.(a .+ b .* data.t)
    lp = logpdf(Normal(), a) + logpdf(Normal(), b)
    ddaily = zero(daily)
    for (M, y) in ((data.M1, data.y1), (data.M2, data.y2))
        rate = M * daily .+ 0.1
        lp += sum(logpdf.(Poisson.(rate), y))
        ddaily .+= transpose(M) * (y ./ rate .- 1)
    end
    lp, [sum(daily .* ddaily) - a, sum(daily .* data.t .* ddaily) - b]
end

# Fewest bytes one gradient allocates once the prepared gradient is warm.
function gradient_bytes(problem, u)
    LogDensityProblems.logdensity_and_gradient(problem, u)
    minimum(@allocated(LogDensityProblems.logdensity_and_gradient(problem, u)) for _ in 1:10)
end

@testset "a sparse data matrix times a model vector" begin
    days, rows = 60, 40
    rng = Xoshiro(11)
    dense = (; t=collect(range(0.0, 1.0; length=days)),
        M1=window_matrix(rows, days, 0), M2=window_matrix(rows, days, 10),
        y1=rand(rng, 0:30, rows), y2=rand(rng, 0:30, rows))
    sparse_data = merge(dense, (; M1=sparse(dense.M1), M2=sparse(dense.M2)))
    points = ([0.3, 0.2], [-0.4, 1.1])
    problems = map((dense, sparse_data)) do data
        rk_logdensity_problem(RKBRMI(sparse_window_builder(data));
            ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    end
    for u in points
        lp, gradient = window_oracle(dense, u)
        results = map(problem -> LogDensityProblems.logdensity_and_gradient(problem, u), problems)
        for (value, grad) in results
            @test value ≈ lp rtol=1e-12
            @test grad ≈ gradient rtol=1e-10
        end
        (dense_value, dense_grad), (sparse_value, sparse_grad) = results
        @test sparse_value ≈ dense_value rtol=1e-14
        @test sparse_grad ≈ dense_grad rtol=1e-12
    end
    dense_bytes, sparse_bytes = map(problem -> gradient_bytes(problem, points[1]), problems)
    copies = Base.summarysize(sparse_data.M1) + Base.summarysize(sparse_data.M2)
    @info "bytes per gradient" dense_bytes sparse_bytes copies
    @test sparse_bytes < dense_bytes + 1.5 * copies
end

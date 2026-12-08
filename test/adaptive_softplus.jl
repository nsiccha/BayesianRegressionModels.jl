# Coordinate-only checks: no fitted model or sampler is needed.
using Test, BayesianRegressionModels
import DifferentiationInterface as DI
import Enzyme

const BRM = BayesianRegressionModels
simplex_value(x, entry) = BRM._adaptive_log_simplex(x, eachindex(x), 0, length(x), entry)
unit_scale(x, table) = BRM._adaptive_log_scale(x, table, 1)
bounded_scale(x) = BRM._adaptive_log_constrain(x, 0.0, 3.0)
car_lower(x) = first(BRM._adaptive_car_log_shares(x, 0.0, 1.0))
car_upper(x) = last(BRM._adaptive_car_log_shares(x, 0.0, 1.0))

@testset "adaptive softplus consumers: values and first derivatives" begin
    for x in (-1000.0, -40.0, -12.0, -1.0, 0.0, 1.0, 12.0, 40.0, 1000.0)
        # High-precision mathematical values, independent of the Float64 branches.
        log_share = -Float64(log1p(exp(-BigFloat(x))))
        log_complement = -Float64(log1p(exp(BigFloat(x))))
        @test bounded_scale(x) ≈ log(3.0) + log_share rtol=2e-15
        @test car_lower(x) ≈ log_share rtol=2e-15
        @test car_upper(x) ≈ log_complement rtol=2e-15
        @test DI.derivative(bounded_scale, DI.AutoEnzyme(), x) ≈ logistic(-x) atol=1e-15
        @test DI.derivative(car_lower, DI.AutoEnzyme(), x) ≈ logistic(-x) atol=1e-15
        @test DI.derivative(car_upper, DI.AutoEnzyme(), x) ≈ -logistic(x) atol=1e-15
    end
    table = BRM._AdaptiveLogScaleTable([
        BRM._AdaptiveLogScale(0.25, [(0.7, 1)], [(0.3, 0.8, 2)], BRM._AdaptiveSimplexLog[])])
    for x in ([-2.0, -1000.0], [1.0, -1.0], [0.2, 0.0], [3.0, 1000.0])
        expected = 0.25 + 0.7x[1] - Float64(
            0.3log1p(exp(-BigFloat(x[2]))) + 0.8log1p(exp(BigFloat(x[2]))))
        @test unit_scale(x, table) ≈ expected rtol=2e-15
        gradient = DI.gradient(unit_scale, DI.AutoEnzyme(), x, DI.Constant(table))
        @test gradient ≈ [0.7, 0.3logistic(-x[2]) - 0.8logistic(x[2])] atol=1e-15
    end
    # A simplex share, Stan's transform on both backends (an RKBRMI's R2D2
    # shares too, since ReactiveKernelsPPL 0.1.377): `log(softmax(z)[entry])` of
    # the isometric sum-to-zero vector `z = B * x`, against BigFloat, and its
    # gradient `B[entry, :] - softmax(z)' * B`.
    B = [(i >= j ? 1 / sqrt(BigFloat(i * (i + 1))) : big"0") -
         (i == j - 1 ? i / sqrt(BigFloat(i * (i + 1))) : big"0") for j in 1:5, i in 1:4]
    for x in ([-12.0, -1.0, 1.0, 12.0], [-1000.0, -40.0, 40.0, 1000.0]), entry in 1:5
        z = B * BigFloat.(x)
        m = maximum(z)
        p = exp.(z .- m) ./ sum(exp.(z .- m))
        expected = z[entry] - (m + log(sum(exp.(z .- m))))
        @test simplex_value(x, entry) ≈ Float64(expected) rtol=1e-14 atol=1e-12
        gradient = DI.gradient(simplex_value, DI.AutoEnzyme(), x, DI.Constant(entry))
        @test gradient ≈ Float64.(B[entry, :] .- vec(transpose(p) * B)) atol=1e-14
    end
end

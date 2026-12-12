using Test, BayesianRegressionModels, LinearAlgebra, Random
import DifferentiationInterface as DI
import Enzyme
const BRM = BayesianRegressionModels

fd_jacobian(f, x; h=1e-5) = reduce(hcat, map(eachindex(x)) do j
    a, b = copy(x), copy(x)
    a[j] += h
    b[j] -= h
    (f(a) - f(b)) / (2h)
end)

@testset "combined fixed frame preserves the compiled density" begin
    rng = Xoshiro(322)
    # Two correlated spatial paths, a shared population term and a Gaussian
    # group block. Its scale deliberately reads the walk's original scale
    # coordinate, distinguishing the order of the fixed transformations.
    P, W, G = 2, 4, 3
    ids = collect(3:10)
    groupids = reshape(collect(11:13), 1, G)
    C = [1.0 0.3; 0.3 1.4]
    L = Matrix(cholesky(Symmetric(C)).L)
    path = BRM._CDARAdaptiveCenteringBlock(:mu, :path, P, W, ids,
        1, 0.0, Inf, 2, 0.0, 1.0, diag(C), L)
    for centered in (0.0, 1.0)
        rb = BRM.RanefBlock(:groups, :rk_ranef_scalar, :g, nothing, nothing,
            collect(1:G), 1, G, :z, centered == 0, false)
        group = BRM.AdaptiveCenteringBlock(rb, centered, groupids, Int[], [1])
        weight = L \ ones(P, 1)
        location = BRM._CDARFixedLocation([14], [0], weight, [1], [1], weight)
        frame = BRM._CDARFixedFrame([path], (group,), [location])
        x = 0.2 .* randn(rng, 14)
        y = copy(x)
        forward = BRM._adaptive_cdar_fixed_from_model!(y, x, frame)
        z = copy(y)
        backward = BRM._adaptive_cdar_fixed_to_model!(z, y, frame)
        @test z ≈ x atol=3e-14
        @test forward ≈ -backward atol=3e-14
        tomodel(a) = begin
            out = copy(a)
            BRM._adaptive_cdar_fixed_to_model!(out, a, frame)
            out
        end
        @test first(logabsdet(fd_jacobian(tomodel, y))) ≈ backward atol=2e-8
        density(a) = begin
            out = copy(a)
            jac = BRM._adaptive_cdar_fixed_to_model!(out, a, frame)
            -sum(abs2, out)/2 + jac
        end
        @test density(y) ≈ -sum(abs2, x)/2 + backward
        @test DI.gradient(density, DI.AutoEnzyme(), y) ≈
            vec(fd_jacobian(a -> [density(a)], y)) atol=1e-7 rtol=1e-7
        aliased = copy(x)
        BRM._adaptive_cdar_fixed_from_model!(aliased, aliased, frame)
        @test aliased ≈ y atol=3e-14
        BRM._adaptive_cdar_fixed_to_model!(aliased, aliased, frame)
        @test aliased ≈ x atol=3e-14
    end
end

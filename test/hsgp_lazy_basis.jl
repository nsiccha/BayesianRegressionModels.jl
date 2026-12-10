using Test, LinearAlgebra, Random
using BayesianRegressionModels
using Enzyme
const Prep = BayesianRegressionModels.StatisticalPreparation

function sine_loss(width, x, coefficients)
    basis, _ = Prep.hsgp_basis(x; k=length(coefficients), domain=(-width, width))
    sum(abs2, basis * coefficients)
end

@testset "lazy HSGP matrices retain their mathematical entries and coefficient order" begin
    rng = Xoshiro(317)
    x = [-0.9, 0.1, 0.7, -0.2, 0.1]
    z = [0.2, 0.5, 1.7, 0.9, 0.5]
    modes = (3, 2)
    domain = ((-1.5, 1.5), (-0.5, 2.5))
    A, lambda = @inferred Prep.hsgp_basis(x, z; k=modes, domain)
    reference = [prod(sin(j[d] * pi / 3 * ((x, z)[d][i] - (0.0, 1.0)[d] + 1.5)) /
        sqrt(1.5) for d in 1:2) for i in eachindex(x), j in vec(collect(CartesianIndices(modes)))]
    @test A isa AbstractMatrix{Float64}
    @test !(A isa Matrix)
    @test Matrix(A) ≈ reference
    @test lambda ≈ [j[d]^2 * (pi / 3)^2 for j in vec(collect(CartesianIndices(modes))), d in 1:2]

    P, h = @inferred Prep.hsgp_periodic_basis(x; k=3, period=2.7)
    periodic = hcat([cos(j * 2pi / 2.7 * t) for t in x, j in 1:3],
        [sin(j * 2pi / 2.7 * t) for t in x, j in 1:3])
    @test !(P isa Matrix)
    @test Matrix(P) ≈ periodic
    @test h == [1, 2, 3, 1, 2, 3]

    for (basis, dense) in ((A, reference), (P, periodic))
        b = randn(rng, size(basis, 2))
        @test basis * b ≈ dense * b
        @test basis * complex.(b, reverse(b)) ≈ dense * complex.(b, reverse(b))
        @test transpose(basis) * x ≈ transpose(dense) * x
        @test basis * hcat(b, -b) ≈ dense * hcat(b, -b)
        @test basis[2:4, [1, 3]] ≈ dense[2:4, [1, 3]]
        out = fill(NaN, length(x))
        @test mul!(out, basis, b) === out
        @test out ≈ dense * b
        previous = copy(out)
        mul!(out, basis, b, 0.7, -0.2)
        @test out ≈ 0.7 .* (dense * b) .- 0.2 .* previous
        @test_throws DimensionMismatch basis * b[2:end]
        @test_throws DimensionMismatch mul!(zeros(length(x) + 1), basis, b)
        @test_throws BoundsError basis[0, 1]
        @test_throws BoundsError basis[1, size(basis, 2) + 1]
    end

    groups = ["a", "b", "b", "a", "b"]
    for (constructor, keywords) in ((Prep.hsgp_basis, (; k=3, domain=(-1.5, 1.5))),
            (Prep.hsgp_periodic_basis, (; k=3, period=2.7)))
        basis, _ = constructor(x; keywords...)
        grouped, _ = constructor(x; keywords..., by=groups)
        expected = zeros(length(x), 2 * size(basis, 2))
        for i in eachindex(x), m in axes(basis, 2)
            expected[i, 2m - (groups[i] == "a")] = basis[i, m]
        end
        @test !(grouped isa Matrix)
        @test Matrix(grouped) == expected
        b = randn(rng, size(grouped, 2))
        @test grouped * b ≈ expected * b
    end
end

@testset "native sine basis derivatives include coordinates, domain and coefficients" begin
    width = 1.7
    coefficients = [0.2, -0.5, 0.1, 0.3, -0.1]
    for x in (collect(range(-0.9, 0.8; length=7)), [0.7, -0.8, 0.1, 0.1])
        dx, dc = zeros(length(x)), zeros(length(coefficients))
        dw = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(sine_loss), Enzyme.Active,
            Enzyme.Active(width), Enzyme.Duplicated(x, dx),
            Enzyme.Duplicated(coefficients, dc))[1][1]
        dense(w) = [sin(k * pi / (2w) * (t + w)) / sqrt(w)
            for t in x, k in eachindex(coefficients)]
        field = dense(width) * coefficients
        slopes = [k * pi / (2width) * cos(k * pi / (2width) * (t + width)) / sqrt(width)
            for t in x, k in eachindex(coefficients)] * coefficients
        @test dc ≈ 2 .* (transpose(dense(width)) * field) rtol=2e-12 atol=2e-12
        @test dx ≈ 2 .* field .* slopes rtol=2e-12 atol=2e-12
        step = 1e-6
        @test dw ≈ (sum(abs2, dense(width + step) * coefficients) -
            sum(abs2, dense(width - step) * coefficients)) / (2step) rtol=2e-7 atol=2e-9
    end
end

@testset "lazy HSGP storage snapshots inputs and scales with points plus modes" begin
    for periodic in (false, true)
        make(x, k) = periodic ? Prep.hsgp_periodic_basis(x; k, period=3.7) :
            Prep.hsgp_basis(x; k, domain=(-1.5, 1.5))
        sizes = Int[]
        for n in (200, 800, 3200)
            x = collect(range(-1.0, 1.0; length=n))
            basis, metadata = make(x, n)
            push!(sizes, Base.summarysize((basis, metadata)))
            @test size(basis) == (n, periodic ? 2n : n)
        end
        @test sizes[2] < 4.1 * sizes[1]
        @test sizes[3] < 4.1 * sizes[2]
        x = [-0.7, 0.2, 0.9]
        basis, metadata = make(x, 3)
        before = Matrix(basis)
        x .= 0.5
        metadata .= 0
        @test Matrix(basis) == before
        materialized = Matrix(basis)
        materialized .= 0
        @test Matrix(basis) == before
        b = [0.7 * j for j in axes(basis, 2)]
        @test basis * b == basis * b
        @test Matrix(basis) == before
        empty_basis, _ = make(Float64[], 3)
        @test size(empty_basis, 1) == 0
        @test isempty(empty_basis * ones(size(empty_basis, 2)))
        singleton, _ = make([0.3], 3)
        @test singleton * b ≈ Matrix(singleton) * b
    end
end

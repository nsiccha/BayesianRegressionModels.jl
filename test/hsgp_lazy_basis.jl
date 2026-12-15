using Test, LinearAlgebra, Random
using BayesianRegressionModels
using Enzyme
const Prep = BayesianRegressionModels.StatisticalPreparation

Enzyme.require_dogfood_repairs(:fftw_complex_transforms, :complex_power_derivatives)

function sine_loss(width, x, coefficients)
    basis, _ = Prep.hsgp_basis(x; k=length(coefficients), domain=(-width, width))
    sum(abs2, basis * coefficients)
end

function uniform_range_loss(width, a, b, n, coefficients)
    x = collect(range(a, b; length=n))
    basis, _ = Prep.hsgp_basis(x; k=length(coefficients), domain=(-width, width))
    sum(abs2, basis * coefficients)
end

function periodic_loss(period, x, coefficients)
    basis, _ = Prep.hsgp_periodic_basis(x; k=length(coefficients) ÷ 2, period=period)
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
        v = randn(rng, size(grouped, 1))
        @test grouped * b ≈ expected * b
        @test transpose(grouped) * v ≈ transpose(expected) * v
        @test grouped' * v ≈ expected' * v
        out_gt = fill(NaN, size(grouped, 2))
        @test mul!(out_gt, grouped', v) === out_gt
        @test out_gt ≈ expected' * v
        prev_gt = copy(out_gt)
        mul!(out_gt, transpose(grouped), v, 0.7, -0.2)
        @test out_gt ≈ 0.7 .* (transpose(expected) * v) .- 0.2 .* prev_gt
    end
    # Uniform per-group panel basis: every group uses the O((n + M) log(n + M)) CZT action.
    x_panel = repeat(collect(range(-1.2, 1.2; length=9)), 2)
    g_panel = repeat(["a", "b"]; inner=9)
    for (constructor, keywords) in ((Prep.hsgp_basis, (; k=6, domain=(-1.5, 1.5))),
            (Prep.hsgp_periodic_basis, (; k=6, period=2.7)))
        grouped, _ = constructor(x_panel; keywords..., by=g_panel)
        @test all(gb -> gb.uniform, grouped.group_bases)
        dense_g = Matrix(grouped)
        b = randn(rng, size(grouped, 2))
        v = randn(rng, size(grouped, 1))
        @test grouped * b ≈ dense_g * b rtol=1e-12 atol=1e-12
        @test grouped' * v ≈ dense_g' * v rtol=1e-12 atol=1e-12
        B = randn(rng, size(grouped, 2), 3)
        C = fill(NaN, size(grouped, 1), 3)
        @test mul!(C, grouped, B) === C
        @test C ≈ dense_g * B rtol=1e-12 atol=1e-12
    end
end

@testset "native sine and periodic basis derivatives include domain, period, coefficients and irregular coordinates" begin
    width = 1.7
    coefficients = [0.2, -0.5, 0.1, 0.3, -0.1]
    # Irregular axis: full pointwise coordinate, domain and coefficient reverse derivatives.
    x_irr = [0.7, -0.8, 0.1, 0.1]
    dx, dc = zeros(length(x_irr)), zeros(length(coefficients))
    dw = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(sine_loss), Enzyme.Active,
        Enzyme.Active(width), Enzyme.Duplicated(x_irr, dx),
        Enzyme.Duplicated(coefficients, dc))[1][1]
    dense_irr(w) = [sin(k * pi / (2w) * (t + w)) / sqrt(w)
        for t in x_irr, k in eachindex(coefficients)]
    field_irr = dense_irr(width) * coefficients
    slopes_irr = [k * pi / (2width) * cos(k * pi / (2width) * (t + width)) / sqrt(width)
        for t in x_irr, k in eachindex(coefficients)] * coefficients
    @test dc ≈ 2 .* (transpose(dense_irr(width)) * field_irr) rtol=2e-12 atol=2e-12
    @test dx ≈ 2 .* field_irr .* slopes_irr rtol=2e-12 atol=2e-12
    step = 1e-6
    @test dw ≈ (sum(abs2, dense_irr(width + step) * coefficients) -
        sum(abs2, dense_irr(width - step) * coefficients)) / (2step) rtol=2e-7 atol=2e-9

    # Uniform 1D axis (CZT path): domain, grid endpoints and coefficient reverse derivatives.
    for (label, a, b, n) in (("ascending", -0.9, 0.8, 11), ("reversed", 0.8, -0.9, 9),
            ("zero-step", 0.3, 0.3, 8))
        x_uni = collect(range(a, b; length=n))
        basis, _ = Prep.hsgp_basis(x_uni; k=length(coefficients), domain=(-width, width))
        @test basis.uniform
        dc_u = zeros(length(coefficients))
        dw_u = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(sine_loss), Enzyme.Active,
            Enzyme.Active(width), Enzyme.Const(x_uni),
            Enzyme.Duplicated(coefficients, dc_u))[1][1]
        dense_u(w, lo, hi) = [sin(k * pi / (2w) * (t + w)) / sqrt(w)
            for t in range(lo, hi; length=n), k in eachindex(coefficients)]
        field_u = dense_u(width, a, b) * coefficients
        @test dc_u ≈ 2 .* (transpose(dense_u(width, a, b)) * field_u) rtol=2e-11 atol=2e-11
        @test dw_u ≈ (sum(abs2, dense_u(width + step, a, b) * coefficients) -
            sum(abs2, dense_u(width - step, a, b) * coefficients)) / (2step) rtol=2e-7 atol=2e-9

        # Grid endpoints (a, b) differentiate cleanly through CZT phase and step.
        dc_r = zeros(length(coefficients))
        dw_r, da_r, db_r = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(uniform_range_loss),
            Enzyme.Active, Enzyme.Active(width), Enzyme.Active(a), Enzyme.Active(b),
            Enzyme.Const(n), Enzyme.Duplicated(coefficients, dc_r))[1][1:3]
        @test dw_r ≈ dw_u rtol=1e-10 atol=1e-10
        @test da_r ≈ (sum(abs2, dense_u(width, a + step, b) * coefficients) -
            sum(abs2, dense_u(width, a - step, b) * coefficients)) / (2step) rtol=2e-7 atol=2e-8
        @test db_r ≈ (sum(abs2, dense_u(width, a, b + step) * coefficients) -
            sum(abs2, dense_u(width, a, b - step) * coefficients)) / (2step) rtol=2e-7 atol=2e-8
    end

    # Periodic uniform & irregular: period and coefficient reverse derivatives.
    period = 2.7
    pcoef = [0.2, -0.4, 0.3, -0.1, 0.25, -0.15]
    for (x_p, expect_uni) in ((collect(range(-0.5, 1.9; length=13)), true),
            (collect(range(1.9, -0.5; length=10)), true),
            (fill(0.4, 7), true), ([0.1, 0.4, 1.3, 1.8], false))
        pb, _ = Prep.hsgp_periodic_basis(x_p; k=3, period)
        @test pb.uniform == expect_uni
        dcp = zeros(length(pcoef))
        dp = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(periodic_loss), Enzyme.Active,
            Enzyme.Active(period), Enzyme.Const(x_p),
            Enzyme.Duplicated(pcoef, dcp))[1][1]
        dense_p(per) = hcat([cos(k * 2pi / per * t) for t in x_p, k in 1:3],
            [sin(k * 2pi / per * t) for t in x_p, k in 1:3])
        fp = dense_p(period) * pcoef
        @test dcp ≈ 2 .* (transpose(dense_p(period)) * fp) rtol=2e-11 atol=2e-11
        @test dp ≈ (sum(abs2, dense_p(period + step) * pcoef) -
            sum(abs2, dense_p(period - step) * pcoef)) / (2step) rtol=2e-7 atol=2e-8
    end
end

@testset "strict uniform grid detection covers edge grids without snapping" begin
    rng = Xoshiro(911)
    # At a large offset, a tolerance proportional to the absolute coordinates
    # would silently shift the third point by a quarter of a grid step.
    for origin in (0.0, 1e14, -1e14)
        grid = origin .+ [0.0, 1.0, 2.0, 3.0]
        irregular = origin .+ [0.0, 1.0, 2.25, 3.0]
        for (x, expected) in ((grid, true), (irregular, false))
            basis, _ = Prep.hsgp_basis(x; k=4, domain=(origin - 1, origin + 4))
            @test basis.uniform == expected
            @test basis * ones(4) ≈ Matrix(basis) * ones(4)
            shared = BayesianRegressionModels.brm_hsgp_shared_uniform_grid(repeat(x, 2), 2)
            @test shared[1] == expected
        end
    end
    for (label, x, M, expect_uni) in (
        ("n > M", collect(range(-1.5, 2.5; length=37)), 11, true),
        ("n < M", collect(range(0.0, 1.0; length=7)), 19, true),
        ("n == M", collect(range(-0.5, 1.5; length=16)), 16, true),
        ("reversed", collect(range(2.5, -1.5; length=23)), 9, true),
        ("zero-step", fill(0.4, 15), 8, true),
        ("singleton", [0.3], 6, false),
        ("empty", Float64[], 6, false),
        ("near-uniform non-snapped",
            collect(range(0.0, 1.0; length=20)) .+ [i == 10 ? 1e-6 : 0.0 for i in 1:20], 8, false),
    )
        s_basis, s_lam = Prep.hsgp_basis(x; k=M, domain=(-3.0, 3.5))
        @test s_basis.uniform == expect_uni
        u_s = randn(rng, M)
        v_s = randn(rng, length(x))
        w_eq = Prep.hsgp_sqrt_spd(s_lam, 1.2, 0.7) .* u_s
        w_mat = Prep.hsgp_matern_sqrt_spd(s_lam, 1.2, 0.7, 1.5) .* u_s
        D_s = Matrix(s_basis)
        @test s_basis * w_eq ≈ D_s * w_eq rtol=1e-12 atol=1e-12
        @test s_basis * w_mat ≈ D_s * w_mat rtol=1e-12 atol=1e-12
        @test transpose(s_basis) * v_s ≈ transpose(D_s) * v_s rtol=1e-12 atol=1e-12

        p_basis, p_h = Prep.hsgp_periodic_basis(x; k=M, period=3.2)
        @test p_basis.uniform == expect_uni
        u_p = Prep.hsgp_periodic_sqrt_spd(p_h, 1.1, 0.8) .* randn(rng, 2M)
        D_p = Matrix(p_basis)
        @test p_basis * u_p ≈ D_p * u_p rtol=1e-12 atol=1e-12
        @test transpose(p_basis) * v_s ≈ transpose(D_p) * v_s rtol=1e-12 atol=1e-12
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

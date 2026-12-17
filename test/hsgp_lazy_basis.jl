using Test, LinearAlgebra, Random
using BayesianRegressionModels
using Enzyme
const Prep = BayesianRegressionModels.StatisticalPreparation

const PB = Prep._HSGPBasis

Enzyme.require_dogfood_repairs(:fftw_complex_transforms, :complex_power_derivatives)

# One-axis bases that use the transform on every uniform grid.
# `hsgp_uniform_basis` and `hsgp_uniform_periodic_basis` store the entries of a small basis (`brm_hsgp_transform_pays`), so
# the transform is tested on small grids through these.
function sine_transform(x, K, lo, hi)
    grid = BayesianRegressionModels.brm_hsgp_uniform_grid(x)
    Prep._hsgp_sine_axis_on(grid[1], grid, x, K, (lo + hi) / 2, (hi - lo) / 2)
end
function periodic_transform(x, K, period)
    grid = BayesianRegressionModels.brm_hsgp_uniform_grid(x)
    Prep._hsgp_periodic_axis_on(grid[1], grid, x, K, 2pi / period)
end

function sine_loss(width, x, coefficients)
    basis = sine_transform(x, length(coefficients), -width, width)
    sum(abs2, basis * coefficients)
end

function uniform_range_loss(width, a, b, n, coefficients)
    x = collect(range(a, b; length=n))
    basis = sine_transform(x, length(coefficients), -width, width)
    sum(abs2, basis * coefficients)
end

function periodic_loss(period, x, coefficients)
    basis = periodic_transform(x, length(coefficients) ÷ 2, period)
    sum(abs2, basis * coefficients)
end

@testset "lazy HSGP matrices retain their mathematical entries and coefficient order" begin
    rng = Xoshiro(317)
    x = [-0.9, 0.1, 0.7, -0.2, 0.1]
    z = [0.2, 0.5, 1.7, 0.9, 0.5]
    modes = (3, 2)
    domain = ((-1.5, 1.5), (-0.5, 2.5))
    periodic = hcat([cos(j * 2pi / 2.7 * t) for t in x, j in 1:3],
        [sin(j * 2pi / 2.7 * t) for t in x, j in 1:3])
    # `hsgp_basis` and `hsgp_periodic_basis` return plain matrices.
    @test first(@inferred Prep.hsgp_basis(x, z; k=modes, domain)) isa Matrix{Float64}
    @test first(@inferred Prep.hsgp_basis(x; k=3, domain=(-1.5, 1.5))) isa Matrix{Float64}
    @test first(@inferred Prep.hsgp_periodic_basis(x; k=3, period=2.7)) isa Matrix{Float64}

    P, h = @inferred Prep.hsgp_uniform_periodic_basis(x; k=3, period=2.7)
    @test P isa PB
    @test h == [1, 2, 3, 1, 2, 3]

    # Irregular points keep their entries, evenly spaced ones none.
    S, lambda = @inferred Prep.hsgp_uniform_basis(x; k=4, domain=(-1.5, 1.5))
    @test lambda == last(Prep.hsgp_basis(x; k=4, domain=(-1.5, 1.5)))
    @test last(Prep.hsgp_uniform_basis(x; k=4)) ≈ last(Prep.hsgp_basis(x; k=4)) rtol=1e-14
    @test Matrix(first(Prep.hsgp_uniform_basis(x; k=4, c=2.0))) ≈ first(Prep.hsgp_basis(x; k=4, c=2.0)) rtol=1e-13
    sines = [sin(m * pi / 3 * (t + 1.5)) / sqrt(1.5) for t in x, m in 1:4]
    grid = collect(range(-0.9, 0.7; length=5))
    U = @inferred sine_transform(grid, 4, -1.5, 1.5)
    W = @inferred periodic_transform(grid, 3, 2.7)
    @test typeof(S) === typeof(U) === typeof(W) === typeof(P)
    @test (S.uniform, P.uniform, U.uniform, W.uniform) == (false, false, true, true)
    @test S.entries ≈ sines && P.entries ≈ periodic
    @test isempty(U.entries) && isempty(W.entries)
    uniform_sines = [sin(m * pi / 3 * (t + 1.5)) / sqrt(1.5) for t in grid, m in 1:4]
    uniform_periodic = hcat([cos(j * 2pi / 2.7 * t) for t in grid, j in 1:3],
        [sin(j * 2pi / 2.7 * t) for t in grid, j in 1:3])

    for (basis, dense) in ((P, periodic), (S, sines), (U, uniform_sines),
            (W, uniform_periodic))
        b = randn(rng, size(basis, 2))
        @test basis * b ≈ dense * b
        @test basis * complex.(b, reverse(b)) ≈ dense * complex.(b, reverse(b))
        @test transpose(basis) * x ≈ transpose(dense) * x
        @test basis * hcat(b, -b) ≈ dense * hcat(b, -b)
        @test basis' * hcat(x, -x) ≈ dense' * hcat(x, -x)
        @test basis' * basis ≈ dense' * dense
        @test basis * Diagonal(b) ≈ dense * Diagonal(b)
        # Element types no double-precision transform serves read the entries.
        @test basis * big.(b) ≈ Matrix(basis) * big.(b)
        @test (basis * big.(b)) isa Vector{BigFloat}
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
end

@testset "the one-axis products are unambiguous" begin
    for a in (PB,), wrap in (identity, T -> Transpose{Float64,T}, T -> Adjoint{Float64,T}),
            b in (Vector{Float64}, SubArray{Float64,1,Vector{Float64},Tuple{UnitRange{Int}},true},
                Matrix{Float64}, Vector{ComplexF64}, Diagonal{Float64,Vector{Float64}}, a)
        @test which(*, Tuple{wrap(a),b}) isa Method
        b <: Union{Vector{Float64},Matrix{Float64}} || continue
        @test which(mul!, Tuple{b,wrap(a),b,Bool,Bool}).module === Prep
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
        @test sine_transform(x_uni, length(coefficients), -width, width).uniform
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
        @test periodic_transform(x_p, 3, period).uniform == expect_uni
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
            basis = sine_transform(x, 4, origin - 1, origin + 4)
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
        stored, s_lam = Prep.hsgp_uniform_basis(x; k=M, domain=(-3.0, 3.5))
        s_basis = sine_transform(x, M, -3.0, 3.5)
        @test Matrix(s_basis) == Matrix(stored)
        @test s_basis.uniform == expect_uni
        u_s = randn(rng, M)
        v_s = randn(rng, length(x))
        w_eq = Prep.hsgp_sqrt_spd(s_lam, 1.2, 0.7) .* u_s
        w_mat = Prep.hsgp_matern_sqrt_spd(s_lam, 1.2, 0.7, 1.5) .* u_s
        D_s = Matrix(s_basis)
        @test s_basis * w_eq ≈ D_s * w_eq rtol=1e-12 atol=1e-12
        @test s_basis * w_mat ≈ D_s * w_mat rtol=1e-12 atol=1e-12
        @test transpose(s_basis) * v_s ≈ transpose(D_s) * v_s rtol=1e-12 atol=1e-12

        stored_periodic, p_h = Prep.hsgp_uniform_periodic_basis(x; k=M, period=3.2)
        p_basis = periodic_transform(x, M, 3.2)
        @test Matrix(p_basis) == Matrix(stored_periodic)
        @test p_basis.uniform == expect_uni
        u_p = Prep.hsgp_periodic_sqrt_spd(p_h, 1.1, 0.8) .* randn(rng, 2M)
        D_p = Matrix(p_basis)
        @test p_basis * u_p ≈ D_p * u_p rtol=1e-12 atol=1e-12
        @test transpose(p_basis) * v_s ≈ transpose(D_p) * v_s rtol=1e-12 atol=1e-12
    end
end

@testset "the transform is used only where it is expected to cost less" begin
    # (points, modes, whether the transform is used)
    for (n, M, expected) in ((200, 20, false), (800, 50, false), (200, 200, false),
            (3200, 50, false), (1200, 1200, false), (1600, 1600, true), (3200, 3200, true))
        x = collect(range(-1.0, 1.0; length=n))
        # A periodic basis has two columns per mode.
        for (basis, _) in (Prep.hsgp_uniform_basis(x; k=M, domain=(-1.5, 1.5)),
                Prep.hsgp_uniform_periodic_basis(x; k=M ÷ 2, period=2.7))
            @test basis.uniform == expected
            @test isempty(basis.entries) == expected
        end
        # Uneven points keep their entries at every size.
        n * M > 10^6 && continue
        bent = x .+ 1e-3 .* sin.(eachindex(x))
        @test !first(Prep.hsgp_uniform_basis(bent; k=M, domain=(-1.5, 1.5))).uniform
    end
    # The stored matrix never grows without bound along n = M.
    pays(n) = BayesianRegressionModels.brm_hsgp_transform_pays(n * n, n, n, 1)
    @test issorted(pays.(2 .^ (0:16)))
    @test pays(2^16) && !pays(1)
end

@testset "lazy HSGP storage snapshots inputs and scales with points plus modes" begin
    for periodic in (false, true)
        make(x, k) = periodic ? Prep.hsgp_uniform_periodic_basis(x; k, period=3.7) :
            Prep.hsgp_uniform_basis(x; k, domain=(-1.5, 1.5))
        sizes = Int[]
        for n in (200, 800, 3200)
            x = collect(range(-1.0, 1.0; length=n))
            basis = periodic ? periodic_transform(x, n, 3.7) : sine_transform(x, n, -1.5, 1.5)
            push!(sizes, Base.summarysize(basis))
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

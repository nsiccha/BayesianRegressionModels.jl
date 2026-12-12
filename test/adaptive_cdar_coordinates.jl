using Test, BayesianRegressionModels, LinearAlgebra, Random
import DifferentiationInterface as DI
import Enzyme

const BRM = BayesianRegressionModels

@testset "cdar group means retain sparse support and exact walk ownership" begin
    P = 4096
    groups = collect(1:P)
    intercept = BRM._AdaptiveNumericColumn(:Intercept, 1, ones(P))
    cat = BRM._AdaptiveCategoricalColumns(groups, groups .+ 1)
    projection = BRM._adaptive_cdar_group_means(groups, P, [intercept], [cat], ())
    columns, weights = BRM._adaptive_cdar_projection_weights(projection)
    @test size(weights) == (P, P + 1)
    @test length(BRM.nonzeros(parent(weights))) == 2P
    loc = BRM._CDARFixedLocation(first.(columns), last.(columns), weights,
                                 Int[], Int[], zeros(P, 0))
    x = collect(1.0:(P + 1))
    @test BRM._adaptive_cdar_fixed_location(x, loc, ()) == x[1] .+ x[2:end]
    @test BRM._adaptive_cdar_fixed_location(x, loc, (), P) == x[1] + x[end]

    times = [1, 4, 2, 4, 1, 3]
    codes = [1, 1, 2, 1, 3, 2]
    for order in (1, 2), constrained in (false, true)
        path = collect(2:(constrained ? 5 : 4))
        owner = constrained ? nothing :
            BRM._adaptive_walk_block(:walk, :t, 1:4, path, 1)
        walk = BRM._AdaptiveWalkTerm(:mu, :walk, order, constrained, 1,
                                     path, times, owner)
        pr = BRM._adaptive_cdar_group_means(codes, 4, (), (), (walk,))
        keys_, w = BRM._adaptive_cdar_projection_weights(pr)
        @test all(iszero, w[4, :])
        for g in 1:3, t in eachindex(path)
            rows = findall(==(g), codes)
            expected = sum(BRM._adaptive_walk_weight(walk, i, t) for i in rows) /
                       length(rows)
            j = findfirst(==((path[t], 1)), keys_)
            @test (isnothing(j) ? 0.0 : w[g, j]) == expected
        end
    end
end

function finite_jacobian(f, x; h=1e-5)
    reduce(hcat, map(eachindex(x)) do j
        a, b = copy(x), copy(x)
        a[j] += h
        b[j] -= h
        (f(a) - f(b)) / (2h)
    end)
end

@testset "common and contrast coordinates retain the Gaussian prior" begin
    rng = Xoshiro(67)
    for n in (1, 2, 5, 37)
        ids = collect(2:2:2n)
        x = randn(rng, 2n + 1)
        y = copy(x)
        BRM._adaptive_cdar_reflect!(y, x, ids)
        @test y[first(ids)] ≈ sum(x[ids]) / sqrt(n)
        @test sum(abs2, y) ≈ sum(abs2, x)
        @test y[1:2:end] == x[1:2:end]
        z = copy(y)
        BRM._adaptive_cdar_reflect!(z, z, ids)
        @test z ≈ x atol=2e-14
        if n <= 5
            H = finite_jacobian(x) do a
                b = copy(a)
                BRM._adaptive_cdar_reflect!(b, a, ids)
            end
            @test first(logabsdet(H)) ≈ 0 atol=1e-9
        end
    end
end

@testset "group common means with correlated coefficients and scale mixtures" begin
    K, G = 2, 4
    ids = reshape(collect(1:K*G), K, G)
    n = K*G + K + 1 + G
    rng = Xoshiro(91)
    for centered in (0.0, 1.0), mixed in (false, true)
        rb = BRM.RanefBlock(:groups, :rk_ranef_correlated, :g, nothing, nothing,
            collect(1:G), K, G, :z, centered == 0, false)
        ordinary = BRM.AdaptiveCenteringBlock(rb, centered, ids, [K*G+K+1],
            collect(K*G .+ (1:K)))
        b = mixed ? BRM._adaptive_derived_block(ordinary;
            mixing=collect(K*G+K+1 .+ (1:G))) : ordinary
        x = 0.4 .* randn(rng, n)
        y = copy(x)
        l1 = BRM._adaptive_cdar_common_from_model!(y, x, b)
        if centered == 0
            weights = mixed ? exp.(x[b.mixing]) : ones(G)
            @test y[ids[:, 1]] ≈ x[ids] * sqrt.(weights) / sqrt(G) atol=3e-14
            @test l1 ≈ K * log(sum(weights) / G) / 2 atol=3e-14
        end
        z = copy(y)
        l2 = BRM._adaptive_cdar_common_to_model!(z, y, b)
        @test z ≈ x atol=3e-14
        @test l1 ≈ -l2 atol=3e-14
        physical = centered == 1 ? x[ids] :
            reduce(hcat, [BRM._adaptive_block_cholesky(x, b, g) * x[ids[:, g]]
                          for g in 1:G])
        @test [BRM._adaptive_cdar_common_mean(b, y, k) for k in 1:K] ≈
            vec(sum(physical; dims=2)) / G atol=3e-14
        if mixed
            # Chain reads depend only on the common coordinates and Cholesky
            # factor. The full fixed rotation owns the per-group weights.
            without_mixing = view(y, 1:K*G+K+1)
            @test [BRM._adaptive_cdar_common_mean(b, without_mixing, k) for k in 1:K] ≈
                vec(sum(physical; dims=2)) / G atol=3e-14
        end
        map_to_model(a) = begin
            out = copy(a)
            BRM._adaptive_cdar_common_to_model!(out, a, b)
            out
        end
        @test first(logabsdet(finite_jacobian(map_to_model, y))) ≈ l2 atol=2e-8
        density(a) = begin
            out = copy(a)
            jac = BRM._adaptive_cdar_common_to_model!(out, a, b)
            -sum(abs2, out) / 2 + jac
        end
        @test DI.gradient(density, DI.AutoEnzyme(), y) ≈
            vec(finite_jacobian(a -> [density(a)], y)) atol=1e-7 rtol=1e-7
    end
end

@testset "stationary level paths: inverse, determinant, and derivatives" begin
    rng = Xoshiro(105)
    # Noncontiguous coordinates ensure neither map assumes the model's order.
    for (P, W) in ((1, 1), (1, 7), (3, 4)),
            bounds in ((0.0, Inf, 0.0, 1.0), (0.2, Inf, 0.1, 0.8),
                       (0.2, 2.0, 0.2, 0.95))
        ids = collect(3:P*W+2)
        n = P * W + 3
        sl, su, rl, ru = bounds
        block = BRM._CDARAdaptiveCenteringBlock(:mu, :path, P, W, ids,
            1, sl, su, 2, rl, ru, ones(P), nothing)
        x = 0.3 .* randn(rng, n)
        offset(a) = [a[end] * (1 + p / P) for p in 1:P]
        tolevel(a) = begin
            b = copy(a)
            BRM._adaptive_cdar_innovations_to_level!(b, a, block, offset(a))
            b
        end
        tomodel(a) = begin
            b = copy(a)
            BRM._adaptive_cdar_level_to_innovations!(b, a, block, offset(a))
            b
        end
        y = copy(x)
        forward = BRM._adaptive_cdar_innovations_to_level!(y, x, block, offset(x))
        z = copy(y)
        backward = BRM._adaptive_cdar_level_to_innovations!(z, y, block, offset(y))
        @test z ≈ x atol=3e-14
        @test forward ≈ -backward atol=3e-14
        @test first(logabsdet(finite_jacobian(tolevel, x))) ≈ forward atol=2e-8
        @test first(logabsdet(finite_jacobian(tomodel, y))) ≈ backward atol=2e-8
        # Compare with a separately built stationary innovation-to-state matrix.
        sigma = BRM._adaptive_constrain(x[1], sl, su)
        rho = BRM._adaptive_constrain(x[2], rl, ru)
        A = [t < s ? 0.0 : sigma * rho^(t-s) * (s == 1 ? 1.0 : sqrt(1-rho^2))
             for t in 1:W, s in 1:W]
        expected = reshape(x[ids], P, W) * transpose(A) .+ offset(x)
        @test reshape(y[ids], P, W) ≈ expected atol=2e-14
        @test diag(A * transpose(A)) ≈ fill(sigma^2, W) atol=2e-14
        @test y[1] ≈ x[1] + log1p(-rho^2) / 2
        aliased = copy(x)
        BRM._adaptive_cdar_innovations_to_level!(aliased, aliased, block, offset(x))
        @test aliased ≈ y
        BRM._adaptive_cdar_level_to_innovations!(aliased, aliased, block, offset(y))
        @test aliased ≈ x atol=3e-14
        # Includes scale, persistence and sampled-offset derivatives, and the
        # determinant's derivative: a copied model target changes only by this.
        density(a) = begin
            b = copy(a)
            jac = BRM._adaptive_cdar_level_to_innovations!(b, a, block, offset(a))
            -sum(abs2, b) / 2 + jac
        end
        ad = DI.gradient(density, DI.AutoEnzyme(), y)
        fd = vec(finite_jacobian(a -> [density(a)], y))
        @test ad ≈ fd atol=1e-7 rtol=1e-7
    end
end

@testset "correlated spatial levels and known hyperparameters" begin
    L = Matrix(cholesky(Symmetric([1.0 0.4; 0.4 2.0])).L)
    P, W = 2, 3
    block = BRM._CDARAdaptiveCenteringBlock(:mu, :path, P, W, collect(1:6),
        0, 0.7, 0.7, 0, 0.8, 0.8, [1.0, 2.0], L)
    x = collect(range(-0.4, 0.6; length=6))
    physical_offset = [0.2, -0.5]
    offset = L \ physical_offset
    y = copy(x)
    jac = BRM._adaptive_cdar_innovations_to_level!(y, x, block, offset)
    states = zeros(P, W)
    eta = reshape(x, P, W)
    states[:, 1] = 0.7 * L * eta[:, 1]
    for t in 2:W
        states[:, t] = 0.8 * states[:, t-1] + 0.7 * sqrt(1-0.8^2) * L * eta[:, t]
    end
    @test L * reshape(y, P, W) ≈ states .+ physical_offset atol=2e-14
    @test jac ≈ P * (W * log(0.7) + (W-1) * log1p(-0.8^2) / 2)
    z = copy(y)
    @test BRM._adaptive_cdar_level_to_innovations!(z, y, block, offset) ≈ -jac
    @test z ≈ x atol=2e-14
end

@testset "finite logit retains a positive innovation scale near one" begin
    block = BRM._CDARAdaptiveCenteringBlock(:mu, :path, 1, 2, [3, 4],
        1, 0.0, Inf, 2, 0.0, 1.0, [1.0], nothing)
    x = [0.0, 40.0, 0.0, 0.0]
    h = BRM._adaptive_cdar_log_complement(block, x)
    @test isfinite(h)
    @test h ≈ (log(2) - 40) / 2 atol=1e-14
    @test collect(BRM._adaptive_cdar_frame_scales(block, x)) ≈ [-h, 0.0]
end

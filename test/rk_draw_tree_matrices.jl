using Test, BayesianRegressionModels, TreeArrays, ReactiveKernels, ReactiveKernelsPPL

@test !isnothing(Base.get_extension(BayesianRegressionModels,
    :BayesianRegressionModelsTreeArraysExt))

@testset "Saved RK matrix values keep their shape and storage" begin
    scalar = [-0.2, 0.4, 0.7]
    vectors = [[1.0, 3.0], [2.0], Float64[]]
    source = reshape(collect(1.0:24.0), 6, 4)
    matrices = [view(source, 1:3, 1:2), view(source, 2:2, 3:3),
                view(source, 1:0, 1:4), view(source, 1:4, 1:0)]
    before = copy(source)
    tree = rk_draw_tree((; scalar, vectors, matrices))
    @test parent(tree.scalar) === scalar
    @test coords(tree.scalar, :draw) == eachindex(scalar)
    for (leaf, value) in zip(parent(tree.vectors), vectors)
        @test parent(leaf) === value
        @test coords(leaf, :element) == axes(value, 1)
    end
    @test coords(tree.matrices, :draw) == eachindex(matrices)
    for (leaf, value) in zip(parent(tree.matrices), matrices)
        @test parent(leaf) === value
        @test coords(leaf, :row) == axes(value, 1)
        @test coords(leaf, :column) == axes(value, 2)
    end
    @test source == before
    transposed = PermutedDimsArray(source, (2, 1))
    @test parent(only(parent(rk_draw_tree((; x=[transposed])).x))) === transposed
end

const MATRIX_MODEL = @brm begin
    theta ~ Normal(0, 1)
    mu = theta .+ x
    grid = hcat(mu, 2 .* mu)
    y .~ Normal.(mu, 1)
end

@testset "Ordinary model-scope matrices have row and column coordinates" begin
    for n in (1, 3, 7)
        x = collect(range(-0.8, 1.1; length=max(n, 2)))[1:n]
        rk = RKBRMI(MATRIX_MODEL((; x, y=zeros(n))))
        U = reshape([-0.2, 0.4, 0.7], 1, :)
        original = copy(U)
        raw = rk_draw_values(rk, U, (:theta, :mu, :grid))
        expected = [hcat(u .+ x, 2 .* (u .+ x)) for u in vec(U)]
        @test raw.grid == expected
        saved = rk_draw_tree(raw)
        direct = rk_draw_tree(rk, U, (:theta, :mu, :grid))
        for tree in (saved, direct)
            @test parent(tree.theta) == vec(U)
            @test coords(tree.grid, :draw) == axes(U, 2)
            for (j, leaf) in enumerate(parent(tree.grid))
                @test parent(leaf) == expected[j]
                @test coords(leaf, :row) == 1:n
                @test coords(leaf, :column) == 1:2
            end
        end
        @test all(parent(leaf) === value for (leaf, value) in zip(parent(saved.grid), raw.grid))
        @test U == original
        chains = rk_draw_tree(rk, [U, view(U, :, 1:1)], (:grid,))
        @test coords(chains, :chain) == 1:2
        @test coords(parent(chains)[2].grid, :draw) == 1:1
        @test parent(only(parent(parent(chains)[2].grid))) == first(expected)
    end
end

@testset "Matrix-valued plate cells retain their cell axis" begin
    rk = RKBRMI(@brm (; x=[[0.2], [-0.3, 0.7, 0.9]], y=[[0.1], [0.2, 0.3, -0.1]]) begin
        theta ~ Normal(0, 1)
        @plate for i in eachindex(x)
            mu[i] = theta .+ x[i]
            grid[i] = hcat(mu[i], 2 .* mu[i])
            total[i] = sum(mu[i])
            y[i] .~ Normal.(mu[i], 1)
        end
    end)
    U = reshape([-0.2, 0.4], 1, :)
    raw = rk_draw_values(rk, U, (:grid, :mu, :total))
    tree = rk_draw_tree(rk, U, (:grid, :mu, :total))
    for j in axes(U, 2)
        @test coords(parent(tree.grid)[j], :cell) == 1:2
        @test parent(parent(tree.total)[j]) == raw.total[j]
        for i in 1:2
            leaf = parent(parent(tree.grid)[j])[i]
            @test parent(leaf) == raw.grid[j][i]
            @test coords(leaf, :row) == axes(raw.grid[j][i], 1)
            @test coords(leaf, :column) == 1:2
            @test parent(parent(parent(tree.mu)[j])[i]) == raw.mu[j][i]
        end
    end
    # Saved nested values do not identify their cell axis; the backend form does.
    @test_throws "rk_draw_tree(rk, U, names) labels the cells" rk_draw_tree(raw)
end

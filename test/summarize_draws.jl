using Test, BayesianRegressionModels, TreeArrays
using Statistics

@testset "summaries — HDI/ETI values and error paths" begin
    draws = repeat(reshape(collect(1.0:100.0), 100, 1), 1, 2)
    rows = brm_summarize_draws(draws; probs=[0.9, 0.5], how=:eti)
    @test length(rows) == 2
    @test rows[1].element == 1
    @test rows[1].mean ≈ 50.5
    @test rows[1].q50 ≈ 50.5
    @test rows[1].lower_1 ≈ quantile(1.0:100.0, 0.05)
    @test rows[1].upper_1 ≈ quantile(1.0:100.0, 0.95)
    @test rows[1].lower_2 ≈ quantile(1.0:100.0, 0.25)
    @test rows[2].element == 2
    @test (rows[2].mean, rows[2].sd, rows[2].q50, rows[2].lower_1) ==
        (rows[1].mean, rows[1].sd, rows[1].q50, rows[1].lower_1)

    hdi = brm_summarize_draws(draws; probs=[0.9], how=:hdi)
    # TreeArrays selects ceil(p*n) draws, with the lowest interval winning ties.
    @test hdi[1].upper_1 - hdi[1].lower_1 ≈ 89.0
    @test count(v -> hdi[1].lower_1 <= v <= hdi[1].upper_1, 1.0:100.0) == 90
    skewed = reshape(exp.(collect(range(-2.0, 2.0; length=200))), 200, 1)
    hs = brm_summarize_draws(skewed; probs=[0.8], how=:hdi)
    es = brm_summarize_draws(skewed; probs=[0.8], how=:eti)
    @test hs[1].upper_1 - hs[1].lower_1 < es[1].upper_1 - es[1].lower_1
    covered = count(v -> hs[1].lower_1 <= v <= hs[1].upper_1, vec(skewed))
    @test covered / 200 >= 0.79 # window covers ~the mass

    @test_throws ArgumentError brm_summarize_draws(draws; how=:nope)
    @test_throws ErrorException brm_summarize_draws(draws; probs=Float64[])
    @test_throws ErrorException brm_summarize_draws(draws; probs=[0.5, 0.9])
    @test_throws ErrorException brm_summarize_draws(draws; probs=[1.0])
    @test_throws ErrorException brm_summarize_draws(ones(1, 3))
    bad = copy(draws)
    bad[1, 2] = NaN
    @test_throws ErrorException brm_summarize_draws(bad)
end

@testset "summary schema, interval counts and immutable inputs" begin
    expected_names = (:element, :mean, :sd, :q50, :lower_1, :upper_1, :lower_2, :upper_2)
    for T in (Int, Float32, Float64, BigFloat), how in (:hdi, :eti)
        backing = T[1 10 101; 2 20 102; 3 30 103; 100 40 104]
        saved = copy(backing)
        draws = @view backing[:, 1:2]
        rows = brm_summarize_draws(draws; probs=[0.6, 0.5], how)
        @test backing == saved
        @test length(rows) == 2
        for (i, row) in enumerate(rows)
            sample = Float64.(draws[:, i])
            @test keys(row) == expected_names
            @test row.element == i
            @test all(v -> v isa Float64, values(row)[2:end])
            @test row.mean ≈ mean(sample)
            @test row.sd ≈ std(sample; corrected=true)
            @test row.q50 ≈ quantile(sample, 0.5)
            if how === :eti
                @test [row.lower_1, row.upper_1] ≈ quantile(sample, [0.2, 0.8])
                @test [row.lower_2, row.upper_2] ≈ quantile(sample, [0.25, 0.75])
            end
        end
        if how === :hdi
            @test (rows[1].lower_1, rows[1].upper_1) == (1.0, 3.0)
            @test (rows[1].lower_2, rows[1].upper_2) == (1.0, 2.0)
            @test (rows[2].lower_1, rows[2].upper_1) == (10.0, 30.0)
        end
        @test isempty(brm_summarize_draws(zeros(T, 2, 0); how))
    end
    for p in (0.01, 0.5, 0.6, 0.999)
        row = only(brm_summarize_draws(reshape([2, 9], 2, 1); probs=[p]))
        @test (row.lower_1, row.upper_1) == (p <= 0.5 ? (2.0, 2.0) : (2.0, 9.0))
    end
    ties = only(brm_summarize_draws(reshape([5, 1, 5, 1], 4, 1); probs=[0.5, 0.5]))
    @test (ties.lower_1, ties.upper_1, ties.lower_2, ties.upper_2) == (1.0, 1.0, 1.0, 1.0)
    for p in (0.0, 1.0, -0.1, 1.1, NaN, Inf)
        @test_throws ErrorException brm_summarize_draws(ones(2, 1); probs=[p])
    end
    for value in (NaN, Inf, -Inf, big"1e1000")
        @test_throws ErrorException brm_summarize_draws(reshape([1, value], 2, 1))
    end
    @test_throws ErrorException brm_summarize_draws(zeros(0, 2))
    @test_throws ErrorException brm_summarize_draws(zeros(1, 0))
end

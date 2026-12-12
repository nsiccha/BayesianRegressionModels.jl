# Focused acceptance for the typed `mm(...)` random-effect term.
#
# Run (transpile + stanc/data checks; no BridgeStan compile):
#   julia --project=. test/multi_membership.jl

using Test
using BayesianRegressionModels
using StanBlocks
using Distributions: Exponential, Normal
using CategoricalArrays: categorical

weighted_builder = @brm begin
    sigma ~ Exponential(1)
    loc ~ 1 + (1 | mm(g1, g2; weights=(w1, w2)))
    y .~ Normal.(loc, sigma)
end

raw_builder = @brm begin
    sigma ~ Exponential(1)
    loc ~ 1 + (1 | mm(g1, g2; weights=(w1, w2), normalize=false))
    y .~ Normal.(loc, sigma)
end

equal_builder = @brm begin
    sigma ~ Exponential(1)
    loc ~ 1 + (1 | mm(g1, g2))
    y .~ Normal.(loc, sigma)
end

slope_builder = @brm begin
    sigma ~ Exponential(1)
    loc ~ 1 + (1 + x | mm(g1, g2; weights=(w1, w2)))
    y .~ Normal.(loc, sigma)
end

shared_source_builder = @brm begin
    sigma ~ Exponential(1)
    loc ~ 1 + w1 + (1 | mm(g1, g2; weights=(w1, w2)))
    y .~ Normal.(loc, sigma)
end

df = (
    g1 = ["a", "a", "b"],
    g2 = ["b", "c", "c"],
    w1 = [2.0, 1.0, 0.0],
    w2 = [1.0, 1.0, 3.0],
    x = [0.2, -0.1, 0.4],
    y = [0.1, 0.2, 0.3],
)

function mm_preproc(sb)
    entries = [(k, e) for (k, e) in sb.preproc if e.kind === :multi_membership]
    only(entries)
end

@testset "mm parses to a typed structural term" begin
    brmi = weighted_builder(df)
    _, rhs = getargs(linear_predictor_op(brmi, :loc), 2)
    ranef = last(getargs(rhs))
    term = last(getargs(ranef))
    @test term isa BayesianRegressionModels.MultiMembershipTerm
    @test Tuple(name(g) for g in getargs(term)) == (:g1, :g2)
    @test getkwargs(term).normalize
    @test Tuple(name(w) for w in getkwargs(term).weights) == (:w1, :w2)
    @test grouping_factors(brmi, :loc) == [:g1, :g2]
    @test dependencies(brmi, :loc).data == [:g1, :g2, :w1, :w2]

    one_group = @brm begin loc ~ 1 + (1 | mm(g1)) end
    wrong_arity = @brm begin loc ~ 1 + (1 | mm(g1, g2; weights=(w1,))) end
    wrong_policy = @brm begin loc ~ 1 + (1 | mm(g1, g2; normalize=1)) end
    @test_throws ArgumentError one_group(df)
    @test_throws ArgumentError wrong_arity(df)
    @test_throws ArgumentError wrong_policy(df)
end

@testset "fit materializes one shared level set and strict weights" begin
    sb = SBBRMI(weighted_builder(df); mod=@__MODULE__)
    idx_key, entry = mm_preproc(sb)
    @test entry.raw_ref.groups == (:g1, :g2)
    @test entry.raw_ref.weights == (:w1, :w2)
    @test entry.const_.levels == ["a", "b", "c"]
    @test sb.data[idx_key] == [1, 2, 1, 3, 2, 3]
    @test sb.data[entry.const_.weight_key] ≈ [2/3, 1/3, 1/2, 1/2, 0, 1]
    @test sb.data[entry.const_.n_groups_key] == 3
    @test sb.data[entry.const_.n_obs_key] == 3
    @test sb.data[entry.const_.n_memberships_key] == 2
    @test all(!haskey(sb.data, k) for k in (:g1, :g2, :w1, :w2))
    intercept_code = StanBlocks.stan_code(sb)
    @test occursin("multi_membership_intercept", intercept_code)
    @test StanBlocks.stanc_check(intercept_code; warn_pedantic=false).ok

    block = only(ranef_blocks(sb))
    @test block.family === :ranef_intercept_draws
    @test block.group == (:g1, :g2)
    @test block.levels == ["a", "b", "c"]
    @test (block.n_terms, block.n_groups) == (1, 3)

    # Either membership-column spelling selects the ONE shared block.
    unc = ["$(block.z).$g" for g in 1:block.n_groups]
    draws = fill(4.0, 2, length(unc))
    @test all(iszero, population_draws(sb, draws, unc; groups=:g1))
    @test all(iszero, population_draws(sb, draws, unc; groups=:g2))

    raw_sb = SBBRMI(raw_builder(df); mod=@__MODULE__)
    _, raw_entry = mm_preproc(raw_sb)
    @test raw_sb.data[raw_entry.const_.weight_key] == [2, 1, 1, 1, 0, 3]

    equal_sb = SBBRMI(equal_builder(df); mod=@__MODULE__)
    _, equal_entry = mm_preproc(equal_sb)
    @test equal_sb.data[equal_entry.const_.weight_key] == fill(0.5, 6)

    slope_sb = SBBRMI(slope_builder(df); mod=@__MODULE__)
    slope_block = only(ranef_blocks(slope_sb))
    @test slope_block.family === :ranef_correlated_draws
    @test slope_block.n_terms == 2
    code = StanBlocks.stan_code(slope_sb)
    @test occursin("multi_membership_correlated", code)
    @test occursin(string(slope_block.z), code)
    @test StanBlocks.stanc_check(code; warn_pedantic=false).ok

    shared_sb = SBBRMI(shared_source_builder(df); mod=@__MODULE__)
    @test haskey(shared_sb.data, :w1) # still needed by the population design
    @test !haskey(shared_sb.data, :w2)
    @test StanBlocks.stanc_check(StanBlocks.stan_code(shared_sb);
                                 warn_pedantic=false).ok
end

@testset "reprocess repeats validation and normalization" begin
    sb = SBBRMI(weighted_builder(df); mod=@__MODULE__)
    idx_key, entry = mm_preproc(sb)
    replay = reprocess(sb, df)
    @test replay.data == sb.data

    changed = merge(df, (; w1=[9.0, 1.0, 1.0], w2=[1.0, 3.0, 1.0]))
    changed_sb = reprocess(sb, changed)
    @test changed_sb.data[entry.const_.weight_key] ≈ [0.9, 0.1, 0.25, 0.75, 0.5, 0.5]
    @test changed_sb.data[idx_key] == sb.data[idx_key]

    @test_throws ErrorException reprocess(sb, merge(df, (; w1=[-1.0, 1.0, 1.0])))
    @test_throws ErrorException reprocess(sb, merge(df, (; w1=[NaN, 1.0, 1.0])))
    @test_throws ErrorException reprocess(sb, merge(df, (; w1=[0.0, 1.0, 1.0], w2=[0.0, 1.0, 1.0])))
    # Row 1's absent `g1` member has weight 2.0.
    @test_throws "an absent member's weight must be 0 or `missing`" reprocess(
        sb, merge(df, (; g1=Union{Missing,String}[missing, "a", "b"])))
    @test_throws ErrorException reprocess(sb, merge(df, (; g2=["b", "c", "new"])))

    expanded = reprocess(sb, merge(df, (; g2=["b", "c", "new"]));
                         freeze_constants=false)
    _, expanded_entry = mm_preproc(expanded)
    @test expanded_entry.const_.levels == ["a", "b", "c", "new"]
    @test expanded.data[expanded_entry.const_.n_groups_key] == 4

    # Raw weights are used as given, so replay accepts a row with no
    # membership; it still refuses what it refuses at fit.
    raw_sb = SBBRMI(raw_builder(df); mod=@__MODULE__)
    _, raw_entry = mm_preproc(raw_sb)
    raw_replay = reprocess(raw_sb,
        merge(df, (; w1=[0.0, 1.0, 1.0], w2=[0.0, 1.0, 1.0])))
    @test raw_replay.data[raw_entry.const_.weight_key] == [0, 0, 1, 1, 1, 1]
    @test_throws ErrorException reprocess(raw_sb, merge(df, (; w1=[-1.0, 1.0, 1.0])))
    @test_throws ErrorException reprocess(raw_sb, merge(df, (; w1=[NaN, 1.0, 1.0])))
end

# Exposure weights: most rows have weight zero in every slot (snag
# mm-normalize-fal-d416a914). Only normalization divides by a row's total.
exposure_df = (;
    y = [1.0, 2.0, 0.5, 1.5, 2.5, 0.0],
    g1 = ["a", "b", "none", "a", "none", "b"],
    g2 = ["b", "none", "none", "none", "none", "a"],
    w1 = [1.0, 0.5, 0.0, 1.0, 0.0, 1.0],
    w2 = [0.3, 0.0, 0.0, 0.0, 0.0, 1.0],
)

@testset "raw weights accept rows with no membership" begin
    sb = SBBRMI(raw_builder(exposure_df); mod=@__MODULE__)
    idx_key, entry = mm_preproc(sb)
    @test entry.const_.levels == ["a", "b", "none"]
    @test sb.data[idx_key] == [1, 2, 2, 3, 3, 3, 1, 3, 3, 3, 2, 1]
    @test sb.data[entry.const_.weight_key] ==
        [1.0, 0.3, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    @test StanBlocks.stanc_check(StanBlocks.stan_code(sb);
                                 warn_pedantic=false).ok

    # Normalizing divides by the total, so the default still needs one.
    err = try
        SBBRMI(weighted_builder(exposure_df); mod=@__MODULE__)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("positive total at row 3 to be normalized", err.msg)
    @test occursin("normalize=false", err.msg)
end

# A `missing` level marks an absent member (decision 0wliplh): its weight is 0
# under every weight form, it is never a level, and an absent slot reads level
# index 1. Rows: two members; `g2` absent (weight 0); `g2` absent (weight
# `missing`); two members.
absent_df = (;
    y = [1.0, 2.0, 0.5, 1.5],
    g1 = ["a", "b", "a", "c"],
    g2 = Union{Missing,String}["b", missing, missing, "a"],
    w1 = [1.0, 0.5, 2.0, 1.0],
    w2 = Union{Missing,Float64}[0.3, 0.0, missing, 1.0],
)
absent_idx = [1, 2, 2, 1, 1, 1, 3, 1]

equal_raw_builder = @brm begin
    sigma ~ Exponential(1)
    loc ~ 1 + (1 | mm(g1, g2; normalize=false))
    y .~ Normal.(loc, sigma)
end

@testset "a missing level marks an absent member" begin
    weighted = SBBRMI(weighted_builder(absent_df); mod=@__MODULE__)
    idx_key, entry = mm_preproc(weighted)
    @test entry.const_.levels == ["a", "b", "c"]
    @test weighted.data[idx_key] == absent_idx
    @test weighted.data[entry.const_.weight_key] ≈
        [1 / 1.3, 0.3 / 1.3, 1.0, 0.0, 1.0, 0.0, 0.5, 0.5]
    @test all(!haskey(weighted.data, k) for k in (:g1, :g2, :w1, :w2))
    @test StanBlocks.stanc_check(StanBlocks.stan_code(weighted);
                                 warn_pedantic=false).ok
    block = only(ranef_blocks(weighted))
    @test block.levels == ["a", "b", "c"]
    @test block.n_groups == 3

    raw = SBBRMI(raw_builder(absent_df); mod=@__MODULE__)
    _, raw_entry = mm_preproc(raw)
    @test raw.data[raw_entry.const_.weight_key] ==
        [1.0, 0.3, 0.5, 0.0, 2.0, 0.0, 1.0, 1.0]

    # Omitted weights: present members share a normalized row equally, and
    # keep 1/M without normalization.
    equal = SBBRMI(equal_builder(absent_df); mod=@__MODULE__)
    equal_idx, equal_entry = mm_preproc(equal)
    @test equal.data[equal_idx] == absent_idx
    @test equal.data[equal_entry.const_.weight_key] ==
        [0.5, 0.5, 1.0, 0.0, 1.0, 0.0, 0.5, 0.5]
    equal_raw = SBBRMI(equal_raw_builder(absent_df); mod=@__MODULE__)
    _, equal_raw_entry = mm_preproc(equal_raw)
    @test equal_raw.data[equal_raw_entry.const_.weight_key] ==
        [0.5, 0.5, 0.5, 0.0, 0.5, 0.0, 0.5, 0.5]
    @test StanBlocks.stanc_check(StanBlocks.stan_code(equal_raw);
                                 warn_pedantic=false).ok

    # A categorical column's `missing` is absent too, never a level.
    categorical_df = merge(absent_df, (; g2=categorical(absent_df.g2)))
    categorical_sb = SBBRMI(equal_builder(categorical_df); mod=@__MODULE__)
    categorical_idx, categorical_entry = mm_preproc(categorical_sb)
    @test categorical_entry.const_.levels == ["a", "b", "c"]
    @test categorical_sb.data[categorical_idx] == absent_idx

    # A row with every member absent: no contribution without normalization;
    # nothing to normalize with it.
    none_df = merge(absent_df,
        (; g1=Union{Missing,String}["a", "b", missing, "c"]))
    none_raw = SBBRMI(equal_raw_builder(none_df); mod=@__MODULE__)
    _, none_entry = mm_preproc(none_raw)
    @test none_raw.data[none_entry.const_.weight_key] ==
        [0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.5, 0.5]
    @test_throws "every `mm(...)` member is missing at row 3" SBBRMI(
        equal_builder(none_df); mod=@__MODULE__)
    @test_throws "positive total at row 3 to be normalized" SBBRMI(
        weighted_builder(merge(none_df, (; w1=[1.0, 0.5, 0.0, 1.0]))); mod=@__MODULE__)

    # An absent member weights nothing; a present one needs its weight.
    @test_throws "an absent member's weight must be 0 or `missing`" SBBRMI(
        weighted_builder(merge(absent_df,
            (; w2=Union{Missing,Float64}[0.3, 0.4, missing, 1.0]))); mod=@__MODULE__)
    @test_throws "a weight may be missing only where its member is" SBBRMI(
        weighted_builder(merge(absent_df,
            (; w2=Union{Missing,Float64}[missing, 0.0, missing, 1.0]))); mod=@__MODULE__)
    # Every column holds no level at all.
    @test_throws "grouping columns contain no levels" SBBRMI(equal_raw_builder(
        merge(absent_df, (; g1=fill(missing, 4), g2=fill(missing, 4))));
        mod=@__MODULE__)
end

@testset "replay with absent members keeps the fitted level set" begin
    sb = SBBRMI(weighted_builder(df); mod=@__MODULE__)
    idx_key, entry = mm_preproc(sb)
    replay = reprocess(sb, merge(df, (;
        g2=Union{Missing,String}["b", missing, "c"],
        w2=Union{Missing,Float64}[1.0, missing, 3.0])))
    @test replay.data[idx_key] == [1, 2, 1, 1, 2, 3]
    @test replay.data[entry.const_.weight_key] ≈ [2/3, 1/3, 1.0, 0.0, 0.0, 1.0]
    @test replay.data[entry.const_.n_groups_key] == 3
    @test_throws "has unseen level `new`" reprocess(sb, merge(df, (;
        g2=Union{Missing,String}["b", missing, "new"],
        w2=Union{Missing,Float64}[1.0, missing, 3.0])))

    # A fresh fit of the new rows takes their own levels, without `missing`.
    expanded = reprocess(sb, merge(df, (;
        g1=["a", "a", "z"], g2=Union{Missing,String}[missing, "c", "c"],
        w2=Union{Missing,Float64}[missing, 1.0, 3.0])); freeze_constants=false)
    expanded_idx, expanded_entry = mm_preproc(expanded)
    @test expanded_entry.const_.levels == ["a", "c", "z"]
    @test expanded.data[expanded_idx] == [1, 1, 1, 2, 3, 2]
    @test expanded.data[expanded_entry.const_.weight_key] ≈ [1.0, 0.0, 0.5, 0.5, 0.0, 1.0]
end

mixed_builder = @brm begin
    sigma ~ Exponential(1)
    loc ~ 1 + (1 | g1) + (1 | mm(g1, g2; weights=(w1, w2)))
    y .~ Normal.(loc, sigma)
end

@testset "mixed ordinary and multi-membership block metadata" begin
    sb = SBBRMI(mixed_builder(df); mod=@__MODULE__)
    blocks = ranef_blocks(sb)
    @test length(blocks) == 2
    ordinary, mm = blocks
    @test ordinary.family === :ranef_intercept
    @test ordinary.group === :g1
    @test ordinary.n_groups == 2
    # The multi-membership branch must bind its own raw factor tuple: before
    # the explicit assignment it read the ordinary block's stale `:g1`.
    @test mm.family === :ranef_intercept_draws
    @test mm.group == (:g1, :g2)
    @test mm.levels == ["a", "b", "c"]
    @test (mm.n_terms, mm.n_groups) == (1, 3)
    @test StanBlocks.stanc_check(StanBlocks.stan_code(sb);
                                 warn_pedantic=false).ok
end

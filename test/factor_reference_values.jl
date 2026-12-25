# `factor(x; ref=k)` on integer codes names the reference by its VALUE, whatever
# codes the column holds, on both back ends and on a replay with fewer levels.
using Test
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using StanBlocks
using CategoricalArrays: categorical
using Distributions

const BRM = BayesianRegressionModels

# One reference per declaration: `ref` is part of the formula.
referenced(ref::Int) = ref == 0 ? (@brm begin
        mu ~ 1 + factor(c; ref=0)
        y .~ Normal.(mu, 1.0)
    end) : ref == 1 ? (@brm begin
        mu ~ 1 + factor(c; ref=1)
        y .~ Normal.(mu, 1.0)
    end) : ref == 2 ? (@brm begin
        mu ~ 1 + factor(c; ref=2)
        y .~ Normal.(mu, 1.0)
    end) : (@brm begin
        mu ~ 1 + factor(c; ref=3)
        y .~ Normal.(mu, 1.0)
    end)
const DEFAULT = @brm begin
    mu ~ 1 + factor(c)
    y .~ Normal.(mu, 1.0)
end
frame(c) = (; c, y=zeros(length(c)))

# The level each coefficient compares with the reference, and the reference.
function coded(brmi)
    columns = [column for term in BRM._brm_additive_terms(
            last(BRM.getargs(BRM.linear_predictor_op(brmi, :mu), 2)))
        if !(term isa Integer) for column in BRM._brm_population_columns(term)]
    (; reference=BRM._brm_population_level_value(first(columns), 1),
       levels=[BRM._brm_population_level_value(column) for column in columns],
       values=[column.values for column in columns],
       block=first(columns).effect_block)
end

# Each row's predictor under intercept 0 and coefficients 1, 2, …: the
# coefficient of the row's own level, 0 at the reference.
function rk_rows(rk)
    names = coordinate_names(rk.model.layout)
    u = zeros(length(names))
    slopes = findall(name -> !occursin("Intercept", string(name)), names)
    u[slopes] .= 1:length(slopes)
    prepare_query(rk.model, rk_bound_plan(rk), (:mu,))(u)
end
stan_code_rows(sb, block) = sb.data[Symbol(block, :_idx)] .- 1

@testset "the reference is the named level for any integer codes" begin
    for (codes, ref, others, block) in (
            # Codes from 1 on keep the names and the order they had.
            ([1, 2, 3, 2], 2, [1, 3], :c__ref_2), ([1, 2, 3, 2], 3, [2, 1], :c__ref_3),
            ([1, 2, 3, 2], 1, [2, 3], :c), ([2, 3, 4, 3], 3, [2, 4], :c__ref_3),
            ([2, 3, 4, 3], 2, [3, 4], :c__ref_2),
            # Codes below 1.
            ([0, 1, 1, 0], 1, [0], :c__ref_1), ([0, 1, 2, 1], 2, [1, 0], :c__ref_2),
            ([0, 1, 2, 1], 0, [1, 2], :c), ([-1, 2, 0, 2], 2, [0, -1], :c__ref_2))
        for column in (codes, categorical(codes))
            brmi = referenced(ref)(frame(column))
            design = coded(brmi)
            @test design.reference == ref
            @test design.levels == others
            @test design.block === block
            expected = [something(findfirst(==(c), others), 0) for c in codes]
            @test rk_rows(RKBRMI(brmi)) == expected
            sb = SBBRMI(brmi; mod=@__MODULE__)
            @test stan_code_rows(sb, block) == expected
            descriptor = brm_descriptor(sb)
            link = only(e.link for e in BRM._brm_population_effect_entries(descriptor.plan.parent)
                if e.logical === :mu)
            effect = only(BRM._brm_categorical_effect_entries(descriptor, :mu, link))
            @test effect.reference_level == ref
            @test effect.nonreference_levels == others
        end
    end
    # Without `ref` the smallest level is the reference, as before.
    for (codes, reference) in (([0, 1, 1, 0], 0), ([2, 3, 4, 3], 2), ([1, 2, 1, 2], 1))
        design = coded(DEFAULT(frame(codes)))
        @test design.reference == reference
        @test design.block === :c
    end
end

@testset "a reference no row holds is refused" begin
    for (codes, ref) in (([1, 2, 4, 2], 3), ([2, 3, 2, 3], 1), ([1, 2, 1, 2], 0), ([1, 2, 1, 2], 3))
        brmi = referenced(ref)(frame(codes))
        refused = "`factor(c; ref=$ref)` ref is not an observed level (levels $(sort(unique(codes))))"
        @test_throws refused SBBRMI(brmi; mod=@__MODULE__)
        @test_throws refused RKBRMI(brmi)
    end
end

@testset "a replay reads the reference among the fitted levels" begin
    for (codes, ref, rows) in (([1, 2, 3, 2], 3, [1, 2]), ([1, 2, 3, 2], 3, [3]),
            ([0, 1, 2, 1], 2, [1, 2]), ([0, 1, 1, 0], 1, [1]), ([2, 3, 4, 3], 3, [1, 3]))
        brmi = referenced(ref)(frame(codes))
        rk = RKBRMI(brmi)
        fitted = rk_rows(rk)
        design = frame(codes[rows])
        @test rk_rows(reprocess(rk, design)) == fitted[rows]
        @test rk_rows(RKBRMI(referenced(ref)(design), brm_fitted_state(rk))) == fitted[rows]
        sb = SBBRMI(brmi; mod=@__MODULE__)
        block = coded(brmi).block
        @test stan_code_rows(reprocess(sb, design), block) == fitted[rows]
        plan = generative_plan(referenced(ref), frame(codes); mod=@__MODULE__)
        @test stan_code_rows(generative_plan(plan, design), block) == fitted[rows]
    end
end

const SLOPES = @brm begin
    mu ~ 1 + x + x & factor(c; ref=2)
    y .~ Normal.(mu, 1.0)
end
const GROUP_SLOPES = @brm begin
    mu ~ 1 + (1 + factor(c; ref=2) | g)
    y .~ Normal.(mu, 1.0)
end

@testset "interactions and group slopes read the same reference" begin
    data = (; c=[0, 1, 2, 0, 1, 2], x=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0], g=[1, 1, 1, 2, 2, 2],
        y=zeros(6))
    design = map(column -> column[[1, 4]], data)
    # Level 0 and level 1 have a column; the reference 2 has none.
    indicators = [Float64.(data.c .== 0), Float64.(data.c .== 1)]
    # RKBRMI refuses `factor()` inside `&`, so the interaction is read on Stan.
    for (model, kind, expected) in ((SLOPES, :interaction, [data.x .* i for i in indicators]),
            (GROUP_SLOPES, :ranef_factor_dummy, indicators))
        sb = SBBRMI(model(data); mod=@__MODULE__)
        keys_ = [key for (key, entry) in sb.preproc if entry.kind === kind]
        @test Set(sb.data[key] for key in keys_) == Set(expected)
        replay = reprocess(sb, design)
        for key in keys_
            @test replay.data[key] == sb.data[key][[1, 4]]
        end
    end
    rk = RKBRMI(GROUP_SLOPES(data))
    u = 0.1 .* (1:rk.model.layout.total)
    value(backend) = prepare_query(backend.model, rk_bound_plan(backend), (:mu,))(u)
    @test value(reprocess(rk, design)) ≈ value(rk)[[1, 4]] atol=1e-12
end

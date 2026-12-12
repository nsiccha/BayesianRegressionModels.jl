# Category labels must identify the indicator columns and travel with the
# corresponding numerical draw axes. No posterior sampling is needed here.
using Test, BayesianRegressionModels, StanBlocks, TreeArrays
import CategoricalArrays as CA

const DATA = (; c=repeat(["c", "a", "b"], 4), g=repeat(["east", "west"]; inner=6),
    x=collect(range(-1.0, 1.0; length=12)), y=zeros(12))

function carriers(d)
    names = String[]
    for o in d.outputs
        isnothing(o.dims) && continue
        if isempty(o.dims)
            push!(names, string(o.name))
        else
            append!(names, [string(o.name, '.', join(Tuple(i), '.'))
                for i in CartesianIndices(o.dims)])
        end
    end
    (; names, draws=reshape(collect(1.0:2length(names)), 2, :) ./ 100)
end

function check_labels(sb, data, expected)
    d = brm_descriptor(sb)
    (; names, draws) = carriers(d)
    entries = brm_ranef_draws(d, draws, names; group=:g)
    margins = [m for b in entries for m in b.margins]
    for (predictor, levels) in pairs(expected)
        @test [m.level for m in margins if m.predictor === predictor && !isnothing(m.level)] == levels
    end
    for m in margins
        @test keys(m) == (:predictor, :coefficient, :level)
        if !isnothing(m.level)
            @test sb.data[m.coefficient] == Float64.(data.c .== m.level)
            @test typeof(m.level) === eltype(expected[m.predictor])
        end
    end
    tree = brm_ranef_tree(d, draws, names; group=:g)
    for (entry, leaf) in zip(entries, parent(tree))
        @test coords(leaf.sd, :margin) == entry.margins
        @test coords(leaf.cor, :margin) == entry.margins
        @test coords(leaf.cor, :margin2) == entry.margins
        @test coords(leaf.effects, :level) == entry.levels
        @test coords(leaf.effects, :margin) == entry.margins
        @test parent(leaf.sd) == entry.sd
        @test parent(leaf.cor) == entry.cor
        @test parent(leaf.effects) == entry.effects
    end
    # Both axes of raw Cholesky output carry the same labels as the reader.
    for o in brm_outputs(d; component=:correlation_cholesky)
        entry = only(b for b in entries if b.binding === o.declaration.target)
        raw = brm_output_tree(d, draws, names; logical=o)
        @test coords(raw, :margin) == entry.margins
        @test coords(raw, :margin2) == entry.margins
    end
    entries
end

@testset "categorical margins follow the fitted indicators" begin
    cells = @brm begin mu ~ 1 + (0 + c | g); y .~ Normal.(mu, 1.0) end
    contrasts = @brm begin mu ~ 1 + (1 + c | g); y .~ Normal.(mu, 1.0) end
    independent = @brm begin mu ~ 1 + (0 + c || g); y .~ Normal.(mu, 1.0) end
    for (c, levels) in ((DATA.c, ["a", "b", "c"]),
            (CA.categorical(DATA.c; levels=["c", "a", "b"]), ["c", "a", "b"]),
            (repeat([30, 10, 20], 4), [10, 20, 30]),
            (repeat(Int32[30, 10, 20], 4), Int32[10, 20, 30]),
            (CA.categorical(repeat([30, 10, 20], 4); levels=[30, 10, 20]), [30, 10, 20]),
            (fill("only", 12), ["only"]))
        data = merge(DATA, (; c))
        for (builder, expected) in ((cells, levels), (contrasts, levels[2:end]), (independent, levels))
            sb = SBBRMI(builder(data); mod=@__MODULE__, total_groups=())
            entries = check_labels(sb, data, (; mu=expected))
            @test all(b -> b.levels == ["east", "west"], entries)
            if c === DATA.c
                subset = (; c=["c", "a"], g=["west", "east"], x=[0.1, -0.3], y=zeros(2))
                for replay in (reprocess(sb, subset), reprocess(sb, subset; resample_groups=[:g]))
                    replayed = check_labels(replay, subset, (; mu=expected))
                    @test [b.margins for b in replayed] == [b.margins for b in entries]
                end
            end
        end
    end
    for (builder, levels) in (
            (@brm(begin mu ~ 1 + (0 + factor(c; ref="c") | g); y .~ Normal.(mu, 1.0) end), ["c", "b", "a"]),
            (@brm(begin mu ~ 1 + (1 + factor(c; ref="c") | g); y .~ Normal.(mu, 1.0) end), ["b", "a"]),
            (@brm(begin mu ~ 1 + (0 + factor(c; cmc=false) | g); y .~ Normal.(mu, 1.0) end), ["b", "c"]))
        check_labels(SBBRMI(builder(DATA); mod=@__MODULE__, total_groups=()), DATA, (; mu=levels))
    end
    # Integer reference coding swaps the source values 1 and ref. The label
    # must undo that coding; reporting the dummy's numeric code is wrong.
    integer_data = merge(DATA, (; c=repeat([3, 1, 2], 4)))
    for (builder, levels) in (
            (@brm(begin mu ~ 1 + (0 + factor(c; ref=3) | g); y .~ Normal.(mu, 1.0) end), [3, 2, 1]),
            (@brm(begin mu ~ 1 + (1 + factor(c; ref=3) | g); y .~ Normal.(mu, 1.0) end), [2, 1]))
        sb = SBBRMI(builder(integer_data); mod=@__MODULE__, total_groups=())
        check_labels(sb, integer_data, (; mu=levels))
        subset = (; c=[3, 1], g=["west", "east"], x=[0.1, -0.3], y=zeros(2))
        check_labels(reprocess(sb, subset; resample_groups=[:g]), subset, (; mu=levels))
    end
end

@testset "linked shared margins retain fitted labels on replay" begin
    builder = @brm begin
        mu ~ 1 + (0 + c | p | g)
        log(sigma) ~ 1 + (1 + c | p | g)
        atanh(phi) ~ 1 + (0 + c | p | g)
        sd(mu, p, c_dummy_2) = 0.4
        y .~ Normal.(mu + phi, sigma)
    end
    sb = SBBRMI(builder(DATA); mod=@__MODULE__, total_groups=())
    expected = (; mu=["a", "b", "c"], sigma=["b", "c"], phi=["a", "b", "c"])
    fitted = only(check_labels(sb, DATA, expected))
    @test fitted.margins == ranefcoefnames(builder(DATA), :p)
    @test fitted.link == [m.predictor === :sigma ? log : m.predictor === :phi ? atanh : identity
        for m in fitted.margins]
    subset = (; c=["c", "a"], g=["west", "east"], x=[0.1, -0.3], y=zeros(2))
    for replay in (reprocess(sb, subset), reprocess(sb, subset; resample_groups=[:g]))
        result = only(check_labels(replay, subset, expected))
        @test result.margins == fitted.margins
    end
end

@testset "labels do not change draws or infer categories from column names" begin
    builder = @brm begin mu ~ 1 + (0 + c | g); y .~ Normal.(mu, 1.0) end
    twin = @brm begin
        mu ~ 1 + (0 + c_dummy_1 + c_dummy_2 + c_dummy_3 | g)
        y .~ Normal.(mu, 1.0)
    end
    data = (; DATA..., c_dummy_1=Float64.(DATA.c .== "a"),
        c_dummy_2=Float64.(DATA.c .== "b"), c_dummy_3=Float64.(DATA.c .== "c"))
    sb = SBBRMI(builder(DATA); mod=@__MODULE__, total_groups=())
    numeric = SBBRMI(twin(data); mod=@__MODULE__, total_groups=())
    @test StanBlocks.stan_code(sb) == StanBlocks.stan_code(numeric)
    @test BayesianRegressionModels.stan_data(sb) == BayesianRegressionModels.stan_data(numeric)
    d, dn = brm_descriptor(sb), brm_descriptor(numeric)
    (; names, draws) = carriers(d)
    a = only(brm_ranef_draws(d, draws, names))
    b = only(brm_ranef_draws(dn, draws, names))
    @test all(isnothing(m.level) for m in b.margins)
    @test Base.structdiff(a, NamedTuple{(:margins,)}) == Base.structdiff(b, NamedTuple{(:margins,)})
    @test [m.level for m in a.margins] == ["a", "b", "c"]
    # A first-appearance or swapped-label implementation fails this oracle.
    @test [m.level for m in a.margins] != unique(DATA.c)
    @test any(sb.data[m.coefficient] != Float64.(DATA.c .== wrong)
        for (m, wrong) in zip(a.margins, reverse(["a", "b", "c"])))
end

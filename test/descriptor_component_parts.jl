# test/descriptor_component_parts.jl — the parts of a component call carry the
# `component`, `predictors`, `term` and `labels` the same statements carry at
# model scope (snag `brm-descriptor-r-4216e0b0`).
#
# A record member's own `(1 | g)` block with a configured `sd(...)` prior (a
# reading-level group of a joint endpoint) emitted its scale as an unlabelled
# `:group_block` output, so `brm_outputs(d; submodel=…, component=(:scale,
# :log_scale))` found nothing and a consumer had to parse the emitted name.
# The runtime half reads each member's draws through the labels alone and
# checks them against each other: a one-margin block's effects are its scale
# times its standardized draws, and a scalar block's per-row contribution is
# `exp(log_scale)` times the standardized draw of the row's level.
#
# Run: julia --project=test test/descriptor_component_parts.jl

module DescriptorComponentParts

using Test, BayesianRegressionModels, StanBlocks, Distributions
const BRM = BayesianRegressionModels
const BS = StanBlocks.BridgeStan

@brm function reading_block(entry)
    base ~ 1 + entry.x
    reading_group = entry.reading_group
    reading_effect ~ 0 + (1 | reading_group)
    sd(reading_effect, reading_group) ~ Normal(0.0, entry.group_sd)
    loc = base .+ reading_effect
    return sum(loc)
end

# The same block, present only in the members that ask for it. Members share
# their stacked carriers, so a member without the block must report none.
@brm function guarded_block(entry)
    base ~ 1 + entry.x
    if entry.grouped
        reading_effect ~ 0 + (1 | entry.reading_group)
        sd(reading_effect, entry.reading_group) ~ Normal(0.0, entry.group_sd)
        curve = entry.weight .* reading_effect
    else
        curve = entry.no_curve
    end
    return sum(base .+ curve)
end

@brm function two_blocks(entry)
    unit = entry.unit
    site = entry.site
    shift ~ 1 + (1 | unit) + (1 | site)
    slope ~ 0 + (1 | q | unit)
    return sum(shift .+ slope)
end

@brm function unit_shift(unit, x)
    shift ~ 1 + x + (1 | unit)
    return sum(shift)
end

const readings = @brm begin
    for entry in records
        blocks[entry.id] ~ reading_block(entry)
    end
    y .~ Normal.(blocks, 1)
end

const guarded = @brm begin
    for entry in records
        blocks[entry.id] ~ guarded_block(entry)
    end
    y .~ Normal.(blocks, 1)
end

const blocks2 = @brm begin
    for entry in records
        blocks[entry.id] ~ two_blocks(entry)
    end
    y .~ Normal.(blocks, 1)
end

const plain = @brm begin
    left ~ unit_shift(unit_l, x_l)
    right ~ unit_shift(unit_r, x_r)
    yl ~ Normal(left, 1)
    yr ~ Normal(right, 1)
end

# Unequal level counts per member, so a member's carriers are segments of
# differently sized stacked vectors.
const reading_records = [
    (; id=:bcl6, reading_group=["r1", "r2", "r3", "r1"], x=[0.1, -0.2, 0.5, 0.4], group_sd=0.5),
    (; id=:ctd, reading_group=["q1", "q2"], x=[0.3, -0.4], group_sd=1.0)]
const unit_records = [
    (; id=:a, unit=["r", "s", "t", "r"], site=["c", "d", "d", "c"]),
    (; id=:b, unit=["v", "u", "v"], site=["d", "c", "d"])]
const plain_data = (; unit_l=["a", "b", "a"], x_l=[0.1, 0.2, 0.3], unit_r=["p", "q"],
                    x_r=[0.4, 0.5], yl=0.1, yr=0.2)

one_part(d; kw...) = only(brm_outputs(d; kw...))

# Constrained draws (with transformed parameters) at a few fixed points.
function constrained(sb, label)
    folder = joinpath(tempdir(), "brm-descriptor-component-parts")
    mkpath(folder)
    model = StanBlocks.stan_instantiate(sb; path=joinpath(folder, label * ".stan")).model
    names = BS.param_names(model; include_tp=true)
    n = BS.param_unc_num(model)
    points = (fill(0.3, n), collect(range(-0.7, 0.6; length=n)), [0.4sin(3i) for i in 1:n])
    names, [BS.param_constrain(model, u; include_tp=true) for u in points]
end

@testset "a record member's reading-group block is addressed by component" begin
    sb = SBBRMI(readings((; records=reading_records, y=[0.1, -0.2])); mod=@__MODULE__)
    d = brm_descriptor(sb)
    for key in (:bcl6, :ctd)
        member = (:blocks, key)
        scale = one_part(d; submodel=member, component=(:scale, :log_scale))
        @test scale.component === :scale
        @test scale.predictors == (:reading_effect,)
        # The parent still says where the output lives.
        @test scale.role === :group_block
        @test one_part(d; submodel=member, predictor=:reading_effect,
                       component=:standardized, kind=:parameter).kind === :parameter
        @test one_part(d; submodel=member, component=:effects).predictors == (:reading_effect,)
        beta = one_part(d; submodel=member, component=:coefficients)
        @test beta.labels == [:Intercept, :entry_x]
        @test beta.predictors == (:base,)
    end
    # The model-wide outputs carry the component, but not the member's own
    # predictor names, which name no model-scope predictor.
    stacked = one_part(d; component=:scale)
    @test stacked.predictors == () && stacked.role === :group_block
    @test isempty(brm_outputs(d; predictor=:reading_effect))

    names, draws = constrained(sb, "reading-members")
    columns = Dict(key => (;
        scale=brm_output_coordinates(one_part(d; submodel=(:blocks, key), component=:scale), names),
        z=brm_output_coordinates(one_part(d; submodel=(:blocks, key), component=:standardized,
                                          kind=:parameter), names),
        effects=brm_output_coordinates(one_part(d; submodel=(:blocks, key), component=:effects), names))
        for key in (:bcl6, :ctd))
    @test length(columns[:bcl6].scale) == length(columns[:ctd].scale) == 1
    @test columns[:bcl6].scale != columns[:ctd].scale
    @test length(columns[:bcl6].z) == length(columns[:bcl6].effects) == 3
    @test length(columns[:ctd].z) == length(columns[:ctd].effects) == 2
    for x in draws, key in (:bcl6, :ctd)
        c = columns[key]
        @test x[c.effects] ≈ only(x[c.scale]) .* x[c.z]
    end
end

@testset "a guarded block is found in exactly the members that have it" begin
    member(id, grouped, groups, x) = (; id, grouped, reading_group=groups, x,
        group_sd=0.5, weight=1.0, no_curve=zeros(length(x)))
    a = member(:a, true, ["r1", "r2", "r3", "r1"], [0.1, -0.2, 0.5, 0.4])
    for (label, b, b_scales) in (
            ("both grouped", member(:b, true, ["q1", "q2"], [0.3, -0.4]), 1),
            ("one grouped", member(:b, false, ["q1", "q2"], [0.3, -0.4]), 0))
        d = brm_descriptor(SBBRMI(guarded((; records=[a, b], y=[0.1, -0.2])); mod=@__MODULE__))
        @testset "$label" begin
            scale = one_part(d; submodel=(:blocks, :a), component=(:scale, :log_scale))
            @test scale.predictors == (:reading_effect,) && scale.member == 1
            @test length(brm_outputs(d; submodel=(:blocks, :b),
                                     component=(:scale, :log_scale))) == b_scales
            # Every member's own population block is labelled either way.
            @test one_part(d; submodel=(:blocks, :b), component=:coefficients).labels ==
                [:Intercept, :entry_x]
        end
    end
end

@testset "a member with several blocks tells them apart by predictor" begin
    sb = SBBRMI(blocks2((; records=unit_records, y=[0.1, -0.2])); mod=@__MODULE__)
    d = brm_descriptor(sb)
    for key in (:a, :b)
        member = (:blocks, key)
        @test length(brm_outputs(d; submodel=member, predictor=:shift, component=:log_scale)) == 2
        @test one_part(d; submodel=member, predictor=:slope, component=:scale).kind === :parameter
        @test one_part(d; submodel=member, predictor=:shift, component=:coefficients).labels ==
            [:Intercept]
    end
end

@testset "a plain component call's parts are addressed by component" begin
    sb = SBBRMI(plain(plain_data); mod=@__MODULE__)
    d = brm_descriptor(sb)
    names, draws = constrained(sb, "plain-calls")
    for (call, units, x) in ((:left, plain_data.unit_l, plain_data.x_l),
                             (:right, plain_data.unit_r, plain_data.x_r))
        log_scale = one_part(d; submodel=call, component=:log_scale)
        @test log_scale.predictors == (:shift,) && log_scale.role === :parameter
        beta = one_part(d; submodel=call, component=:coefficients)
        @test beta.labels == [:Intercept, :x]
        s = brm_output_coordinates(log_scale, names)
        z = brm_output_coordinates(one_part(d; submodel=call, component=:standardized), names)
        b = brm_output_coordinates(beta, names)
        @test length(s) == 1 && length(z) == length(unique(units)) && length(b) == 2
        # One contribution is the population block's, the other the
        # random-effect block's. The role is the parent's for both, so each is
        # recognized by the quantity it holds.
        contributions = [brm_output_coordinates(o, names)
                         for o in brm_outputs(d; submodel=call, component=:contribution)]
        @test length(contributions) == 2
        for draw in draws
            population(r) = draw[r] ≈ draw[b[1]] .+ draw[b[2]] .* x
            # Each row adds its level's standardized draw times the block's
            # SD, and rows of one level add the same value.
            group(r) = all(v -> any(w -> v ≈ exp(only(draw[s])) * w, draw[z]), draw[r]) &&
                all(draw[r][i] ≈ draw[r][j] for i in eachindex(units), j in eachindex(units)
                    if units[i] == units[j])
            @test count(population, contributions) == 1
            @test count(r -> group(r) && !population(r), contributions) == 1
        end
    end
end

end

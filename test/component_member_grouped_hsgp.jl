# test/component_member_grouped_hsgp.jl — a record member's own grouped HSGP
# in the population routes (snag `collection-membe-3ee26e7f`, principle
# `three-modes`).
#
# A component repeated over records can group a smooth by a record field of
# its own, `hsgp(entry.time; by = entry.time_subject)`. Each member then has its
# own fitted levels: a member that saw no reading of a subject has no
# coordinate for it. Its grouping is addressed by that record field, as a
# `parentblock` margin's is:
#
# - `reprocess(fit, rows; resample_groups = [:time_subject])` draws every
#   level its replay rows name, unseen ones included, from the member's fitted
#   law in generated quantities (RE resampled);
# - `population_draws(...; groups = :time_subject)` and
#   `population_model(...; groups = :time_subject)` set every member's curve to
#   zero (RE = 0), also on such a resample replay;
# - a frozen replay naming a level the member was not fitted on is refused
#   with the member and the selector that draws it.
#
# Toy data only.

using Test
using Random
using Statistics
using LinearAlgebra
using BayesianRegressionModels
using StanBlocks
import BridgeStan as BS
const BRM = BayesianRegressionModels

@brm function curve_block(entry)
    base ~ 1 + (1 | parentblock(:p) | entry.subject)
    deviation ~ 0 + hsgp(entry.time; k = 3, c = 1.5, by = entry.time_subject,
        extrapolate = :clamp)
    return sum(base) + sum(deviation)
end

const curve_builder = @brm begin
    root ~ 0 + (1 | p | subject)
    for entry in blocks
        readings[entry.id] ~ curve_block(entry)
    end
    primary .~ Normal.(root, 1)
    y .~ Normal.(readings, 1)
end

curve_record(id, subjects) = (; id, subject = subjects,
    time = repeat([0.0, 1.0, 2.0], length(subjects)),
    time_subject = repeat(subjects; inner = 3))

# Member `b` has no reading of subject 2.
const train = (; subject = [1, 2, 3],
    blocks = [curve_record(:a, [1, 2, 3]), curve_record(:b, [1, 3])],
    primary = [0.1, -0.2, 0.3], y = [0.4, -0.1])
# Every block reads every subject.
const full = (; train.subject,
    blocks = [curve_record(:a, [1, 2, 3]), curve_record(:b, [1, 2, 3])],
    train.primary, train.y)

const member = :readings_result_all_readings_member_all_
carrier(name) = Symbol(member, name)
const WEIGHTS = carrier(:zflat_hsgpw_entry_time_entry_time_subject)
const DEVIATION = carrier(:deviation)

kinds(sb) = Dict(o.name => o.kind for o in brm_descriptor(sb).outputs)
cells(sb) = only(e for e in values(sb.preproc) if e.kind === :collection_cells).const_

function constrained_by_name(sm, theta; seed = nothing)
    include_gq = !isnothing(seed)
    names = BS.param_names(sm; include_tp = true, include_gq)
    values = BS.param_constrain(sm, theta; include_tp = true, include_gq,
        rng = include_gq ? BS.StanRNG(sm, seed) : nothing)
    Dict(n => v for (n, v) in zip(names, values))
end
entries(d, prefix) = [d[k] for k in sort!([k for k in keys(d) if startswith(k, string(prefix, "."))];
                                          by = k -> parse(Int, split(k, '.')[end]))]

const fit = SBBRMI(curve_builder(train); mod = @__MODULE__)

@testset "a frozen replay names the member and the field that draws an unseen level" begin
    @test stan_code(reprocess(fit, train)) == stan_code(fit)
    for kw in ((;), (; resample_groups = [:subject]))
        err = try
            reprocess(fit, full; kw...)
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("record member `(:readings, :b)`", err.msg)
        @test occursin("unseen level `2`", err.msg)
        @test occursin("resample_groups=[:time_subject]", err.msg)
    end
    # The field is still selected by name only: `:subject` keeps the member's
    # fitted curves for fitted labels.
    k = kinds(reprocess(fit, train; resample_groups = [:subject]))
    @test k[WEIGHTS] === :parameter
    @test k[:b_p_subject_z_flat] === :generated_quantity
end

@testset "resample_groups names the member's record field" begin
    for (selected, parent_kind) in (([:subject, :time_subject], :generated_quantity),
                                    ([:time_subject], :parameter))
        replay = reprocess(fit, full; resample_groups = selected)
        k = kinds(replay)
        @test k[WEIGHTS] === :generated_quantity
        @test k[DEVIATION] === :generated_quantity
        @test k[carrier(:hsgp_entry_time_by_entry_time_subject_sigma)] === :parameter
        @test k[carrier(:hsgp_entry_time_by_entry_time_subject_rho_iso)] === :parameter
        @test k[:b_p_subject_z_flat] === parent_kind
        @test StanBlocks.stanc_check(stan_code(replay); warn_pedantic = false).ok
        record = cells(replay)
        @test [f.preproc[:entry_time_subject_idx].const_.levels for f in record.fits] ==
            [[1, 2, 3], [1, 2, 3]]
        index = stan_data(replay)[:readings_member_all_entry_time_subject_idx]
        @test index.mem == repeat(repeat(1:3; inner = 3), 2)
    end
    # Fitted labels only: the program is the same, each member over its levels.
    replay = reprocess(fit, train; resample_groups = [:time_subject])
    @test [f.preproc[:entry_time_subject_idx].const_.levels for f in cells(replay).fits] ==
        [[1, 2, 3], [1, 3]]
    @test stan_code(replay) == stan_code(reprocess(fit, full; resample_groups = [:time_subject]))
    @test_throws ArgumentError reprocess(fit, full; condition_groups = (time_subject = :y,))
    @test_throws "nosuchgroup" reprocess(fit, full; resample_groups = [:time_subject, :nosuchgroup])
end

const fit_model = StanBlocks.stan_instantiate(fit.model).model
const unc_fit = BS.param_unc_names(fit_model)
const draws = 0.3 .* randn(Xoshiro(3), 2, length(unc_fit))

@brm function constant_curve_block(entry)
    K = constant(3)
    base ~ 1 + (1 | parentblock(:p) | entry.subject)
    deviation ~ 0 + hsgp(entry.time; k = K, c = 1.5, by = entry.time_subject,
        extrapolate = :clamp)
    return sum(base) + sum(deviation)
end

@testset "a member's fitted basis size leaves the same population coordinates" begin
    builder = @brm begin
        root ~ 0 + (1 | p | subject)
        for entry in blocks
            readings[entry.id] ~ constant_curve_block(entry)
        end
        primary .~ Normal.(root, 1)
        y .~ Normal.(readings, 1)
    end
    bound = SBBRMI(builder(train); mod = @__MODULE__)
    @test population_draws(bound, draws, unc_fit; groups = :time_subject) ==
          population_draws(fit, draws, unc_fit; groups = :time_subject)
end

@testset "a redrawn member level has the member's fitted law" begin
    replay = reprocess(fit, full; resample_groups = [:subject, :time_subject])
    rp_model = StanBlocks.stan_instantiate(replay.model).model
    unc_rp = BS.param_unc_names(rp_model)
    moved = transport_draws(fit, replay, draws, unc_fit, unc_rp)
    position = Dict(n => i for (i, n) in enumerate(unc_fit))
    @test moved == draws[:, [position[n] for n in unc_rp]]
    theta = moved[1, :]
    fixed = constrained_by_name(rp_model, theta)
    sigma = entries(fixed, carrier(:hsgp_entry_time_by_entry_time_subject_sigma))
    sqrt_spd = entries(fixed, carrier(:hsgp_entry_time_by_entry_time_subject_sqrt_spd))
    @test length(sigma) == 2 && length(sqrt_spd) == 6
    record = cells(replay)
    PHI = record.fits[2].data[:PHI_hsgp_entry_time_by_entry_time_subject]
    idx = record.fits[2].data[:entry_time_subject_idx]
    spd_b = sqrt_spd[4:6]
    n = 3000
    z_b = Matrix{Float64}(undef, n, 9)
    field_b = Matrix{Float64}(undef, n, 9)
    follows = true
    for s in 1:n
        values = constrained_by_name(rp_model, theta; seed = s)
        z = entries(values, WEIGHTS)
        dev = entries(values, DEVIATION)
        length(z) == 18 && length(dev) == 18 || (follows = false; break)
        z_b[s, :] = z[10:18]
        field_b[s, :] = dev[10:18]
        W = permutedims(reshape(z[10:18], 3, 3))
        follows &= field_b[s, :] ≈ [dot(PHI[r, :], spd_b .* W[idx[r], :]) for r in 1:9]
        follows &= entries(values, carrier(:hsgp_entry_time_by_entry_time_subject_sigma)) == sigma
    end
    # Each row's curve is the member's basis at its level's fresh weights, at
    # the draw's fitted amplitude and length scale.
    @test follows
    @test all(abs.(vec(mean(z_b; dims = 1))) .< 0.1)
    @test all(abs.(vec(std(z_b; dims = 1)) .- 1) .< 0.06)
    # The level the member was not fitted on (rows 4:6) varies like the others.
    expected = [sum(abs2, PHI[r, :] .* spd_b) for r in 1:9]
    @test all(abs.(vec(var(field_b; dims = 1)) ./ expected .- 1) .< 0.1)
end

@testset "RE = 0: population_draws and population_model zero every member's curve" begin
    zeroed = population_draws(fit, draws, unc_fit; groups = :time_subject)
    changed = Set(unc_fit[vec(any(zeroed .!= draws; dims = 1))])
    @test changed == Set(n for n in unc_fit if startswith(n, string(WEIGHTS, ".")))
    @test length(changed) == 15
    pop = population_model(fit; groups = :time_subject)
    @test StanBlocks.stanc_check(stan_code(pop); warn_pedantic = false).ok
    pop_model = StanBlocks.stan_instantiate(pop.model).model
    @test BS.param_unc_names(pop_model) == unc_fit
    via_draws = constrained_by_name(fit_model, zeroed[1, :])
    via_model = constrained_by_name(pop_model, draws[1, :])
    @test all(iszero, entries(via_draws, DEVIATION))
    @test all(iszero, entries(via_model, DEVIATION))
    @test entries(via_model, :readings) ≈ entries(via_draws, :readings)
    # Both selections together zero the parent's and the member's effects.
    both = population_draws(fit, draws, unc_fit; groups = [:subject, :time_subject])
    @test all(iszero, both[:, findall(n -> startswith(n, "b_p_subject_z_flat."), unc_fit)])
    # A caller-module fit names its random-effect submodel through a
    # `GlobalRef`; its population program resolves it like a name.
    @test any(s -> Meta.isexpr(s, :call, 3) && s.args[2] === :b_p_subject &&
                   s.args[3].args[1] isa GlobalRef, fit.model.model.args)
    pop_subject = population_model(fit; groups = [:subject, :time_subject])
    @test StanBlocks.stanc_check(stan_code(pop_subject); warn_pedantic = false).ok
    both_model = StanBlocks.stan_instantiate(pop_subject.model).model
    values = constrained_by_name(both_model, draws[1, :])
    @test entries(values, :readings) ≈ entries(constrained_by_name(fit_model, both[1, :]), :readings)

    # A level the member was not fitted on: the population program of the
    # resample replay.
    replay = reprocess(fit, full; resample_groups = [:subject, :time_subject])
    pop_rp = population_model(replay; groups = [:subject, :time_subject])
    @test StanBlocks.stanc_check(stan_code(pop_rp); warn_pedantic = false).ok
    rp_model = StanBlocks.stan_instantiate(pop_rp.model).model
    unc_rp = BS.param_unc_names(rp_model)
    theta = transport_draws(fit, replay, draws, unc_fit, unc_rp)[1, :]
    for s in 1:3
        values = constrained_by_name(rp_model, theta; seed = s)
        @test all(iszero, entries(values, DEVIATION))
        @test all(iszero, entries(values, :root))
    end
end

# A member's own plain random-effect block (no `parentblock`) follows the same
# selector.
@brm function site_block(entry)
    shift ~ 0 + (1 | q | entry.site)
    return sum(shift)
end

const site_builder = @brm begin
    for entry in blocks
        readings[entry.id] ~ site_block(entry)
    end
    y .~ Normal.(readings, 1)
end

@testset "a member's own plain random-effect block resamples by its field" begin
    rec(id, sites) = (; id, site = sites)
    train = (; blocks = [rec(:a, [1, 2, 3]), rec(:b, [1, 3])], y = [0.4, -0.1])
    new = (; blocks = [rec(:a, [1, 2, 3]), rec(:b, [1, 2, 3])], y = [0.4, -0.1])
    sb = SBBRMI(site_builder(train); mod = @__MODULE__)
    @test_throws "resample_groups=[:site]" reprocess(sb, new)
    replay = reprocess(sb, new; resample_groups = [:site])
    @test StanBlocks.stanc_check(stan_code(replay); warn_pedantic = false).ok
    k = kinds(replay)
    z = only(n for n in keys(k) if endswith(String(n), "_z_flat"))
    @test k[z] === :generated_quantity
    @test [f.preproc[only(key for (key, e) in f.preproc if e.kind === :group_index)].const_.levels
           for f in cells(replay).fits] == [[1, 2, 3], [1, 2, 3]]
    # RE = 0 on its standardized draws and in the population program.
    sm = StanBlocks.stan_instantiate(sb.model).model
    unc = BS.param_unc_names(sm)
    u = 0.4 .* randn(Xoshiro(11), 1, length(unc))
    zero_u = population_draws(sb, u, unc; groups = :site)
    changed = unc[vec(zero_u .!= u)]
    @test !isempty(changed) && all(n -> occursin("_z_flat.", n), changed)
    @test all(iszero, entries(constrained_by_name(sm, zero_u[1, :]), :readings))
    pop = population_model(sb; groups = :site)
    pm = StanBlocks.stan_instantiate(pop.model).model
    @test BS.param_unc_names(pm) == unc
    @test all(iszero, entries(constrained_by_name(pm, u[1, :]), :readings))
    pop_rp = population_model(replay; groups = :site)
    @test StanBlocks.stanc_check(stan_code(pop_rp); warn_pedantic = false).ok
    rm = StanBlocks.stan_instantiate(pop_rp.model).model
    theta = transport_draws(sb, replay, u, unc, BS.param_unc_names(rm))[1, :]
    @test all(iszero, entries(constrained_by_name(rm, theta; seed = 1), :readings))
end

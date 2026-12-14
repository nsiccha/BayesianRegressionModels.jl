# Moved from src/start_values.jl: the definitions that use StanBlocks.

function brm_start(sb::SBBRMI, stan_model, inits::NamedTuple;
        base=zeros(Float64, BridgeStan.param_unc_num(stan_model)), term_inits=(),
        component_inits=())
    u0 = _brm_start_base_vector(base, BridgeStan.param_unc_num(stan_model), "compiled Stan model")
    iszero(length(u0)) && _brm_start_unsampled("the compiled Stan model", "sb, stan_model",
        inits, term_inits, component_inits)
    names = String.(BridgeStan.param_names(stan_model))
    d = brm_descriptor(sb)
    totals = total_effect_blocks(d.plan)
    writes = Tuple{Int,Float64}[]
    # What is written per block once every target is read: the coefficients
    # exact-total (`absorbed`) and S2Z (`s2z`) blocks absorbed, by predictor;
    # the effects of `|ID|`s those blocks claimed, by (block binding, column);
    # and the effects of conventional `|ID|` blocks.
    deferred = (; absorbed=Dict{Symbol,Vector{Pair{Symbol,Float64}}}(),
        s2z=Dict{Symbol,Vector{Pair{Symbol,Float64}}}(),
        claimed=Dict{Tuple{Symbol,Int},NamedTuple}(), blocks=NamedTuple[])
    total_latents = _brm_total_latent_kinds(parent(sb))
    # Values of a `T::shares(total)` cell latent, checked against the model's
    # once the point is built: they must sum to each cell's total.
    shares_values = Pair{Symbol,Vector{Float64}}[]
    shares_kinds = Dict{Symbol,Symbol}()
    bounded_shares = NamedTuple[]
    for target in _brm_start_targets(parent(sb), inits)
        # A cell latent with a given total starts at its shares' coordinates.
        if target.kind === :parameter && haskey(total_latents, target.name)
            push!(shares_values, target.name =>
                _brm_start_flat_values(target.name, brm_output(d, target.name), target.value))
            push!(shares_kinds, target.name => total_latents[target.name])
            if !isempty(brm_outputs(d; logical=Symbol(target.name, :_shares_excess)))
                push!(bounded_shares, target)
                continue
            end
            # A stick simplex depends on other starts. Invert it below.
            total_latents[target.name] === :stick_simplex && continue
            target = _brm_total_start_target(target, total_latents[target.name], d)
        end
        _brm_sb_start_writes!(writes, deferred, Val(target.kind), target, d,
            names, totals)
    end
    term_targets = _brm_start_term_targets(parent(sb), term_inits)
    _brm_sb_start_terms!(writes, term_targets, d, names)
    _brm_sb_start_totals!(writes, deferred, sb, d, names, totals)
    env = _brm_sb_start_components!(writes, deferred, sb, d, names, inits,
        component_inits, base)
    if _brm_start_prior_requested(base)
        append!(writes, _brm_sb_start_prior_writes(sb, d, names, writes, inits, term_targets; env))
    end
    θ = BridgeStan.param_constrain(stan_model, u0)
    _brm_sb_start_apply!(θ, writes, names)
    # An S2Z block's coordinates depend on its scale as written.
    s2z_writes = _brm_sb_start_s2z!(deferred, d, names, θ)
    writes = [writes; s2z_writes]
    _brm_sb_start_apply!(θ, writes, names)
    u = BridgeStan.param_unconstrain(stan_model, θ)
    for target in bounded_shares
        full = BridgeStan.param_constrain(stan_model, u; include_tp=true)
        full_names = String.(BridgeStan.param_names(stan_model; include_tp=true))
        present = full[_brm_element_coordinates(brm_output(d, target.name), full_names)]
        excess = full[_brm_element_coordinates(brm_output(d, Symbol(target.name, :_shares_excess)), full_names)]
        lower = present .- excess
        values = _brm_start_flat_values(target.name, brm_output(d, target.name), target.value)
        ends = something(brm_output(d, target.name).segments, [length(values)])
        coordinates = _brm_grouped_shares_coordinates(values, ends, lower)
        transformed = merge(target, (; name=_brm_total_coordinates_name(target.name), value=coordinates))
        cell_writes = Tuple{Int,Float64}[]
        _brm_sb_start_writes!(cell_writes, deferred, Val(transformed.kind), transformed, d, names, totals)
        append!(writes, cell_writes)
        _brm_sb_start_apply!(θ, cell_writes, names)
        u = BridgeStan.param_unconstrain(stan_model, θ)
    end
    all(isfinite, u) || error("brm_start: the Stan point is not finite")
    u = _brm_sb_start_block_effects(u, stan_model, d, deferred.blocks)
    for (name, values) in shares_values
        shares_kinds[name] === :stick_simplex &&
            _brm_sb_start_stick_coordinates!(u, stan_model, d, name, values)
    end
    check = BridgeStan.param_constrain(stan_model, u)
    for (i, value) in writes
        _brm_start_check("Stan value `$(names[i])`", check[i], value)
    end
    isempty(shares_values) || _brm_sb_start_check_shares(stan_model, d, u, shares_values, shares_kinds)
    u
end

# Read the model's concentration once at the started point. Each cell now
# has the same linear-time inverse as the RK geometry, including for a
# concentration computed inside the cell.
function _brm_sb_start_stick_coordinates!(u, stan_model, d, name, values)
    shown = _brm_cell_bijection_shown(name, :stick_simplex)
    starts, ends = _brm_total_cell_ranges(brm_output(d, name), length(values))
    full = BridgeStan.param_constrain(stan_model, u; include_tp=true)
    full_names = String.(BridgeStan.param_names(stan_model; include_tp=true))
    concentration = brm_output(d, _brm_stick_concentration_name(name))
    alpha = full[_brm_element_coordinates(concentration, full_names)]
    carrier = _brm_element_coordinates(brm_output(d, _brm_total_coordinates_name(name)),
        String.(BridgeStan.param_unc_names(stan_model)))
    length(carrier) == length(values) - length(ends) ||
        error("brm_start: incompatible coordinate count for cell latent `$shown`")
    # StanBlocks hoists a shared concentration outside the plate. A
    # cell-dependent concentration is packed in the same order as the weights.
    per_cell = length(alpha) == length(values)
    offset = 0
    for (first, last) in zip(starts, ends)
        w = view(values, first:last)
        all(>(0), w) && isapprox(sum(w), 1; rtol=1e-8) || error(
            "brm_start: cell latent `$shown`'s values must be positive and sum to 1 in each cell")
        s = _brm_stick_coordinates(w, per_cell ? view(alpha, first:last) : alpha)
        all(isfinite, s) || error("brm_start: cell latent `$shown` has no finite coordinates")
        u[view(carrier, offset+1:offset+length(s))] .= s
        offset += length(s)
    end
    u
end

# The start's values of a `T::shares(total)` latent are the model's only when
# they sum to each cell's total; otherwise refused, never rescaled.
function _brm_sb_start_check_shares(stan_model, d, u, shares_values, kinds=Dict{Symbol,Symbol}())
    θ = BridgeStan.param_constrain(stan_model, u; include_tp=true)
    names = String.(BridgeStan.param_names(stan_model; include_tp=true))
    for (name, values) in shares_values
        model_values = θ[_brm_element_coordinates(brm_output(d, name), names)]
        simplex = _brm_is_simplex_bijection(get(kinds, name, :shares))
        isapprox(model_values, values; rtol=1e-8) || error(
            "brm_start: cell latent `$(_brm_cell_bijection_shown(name, get(kinds, name, :shares)))`'s " *
            "values must " * (simplex ? "be positive and sum to 1 in each cell" :
                "sum to each cell's total") * "; the model's values for this start are " *
            "$(model_values), the given ones $(values)")
    end
end

# The effects of conventional `|ID|` blocks, written into the unconstrained
# point `u` that already holds every other start value. A block's effect
# carrier, the one `brm_ranef_draws` reads, is linear in the block's own
# coordinates (its standardized draws, or the effects themselves when centred)
# while its scales, correlation and mixing weights stay as they are at `u`. So
# the carrier's response to each coordinate is measured at `u`, and the
# coordinates that give the effects are solved for, whatever the block's
# emission. Levels without given effects keep their coordinates.
#
# Each measured point is constrained, transformed parameters included, into
# ONE buffer that the next point overwrites, its carriers are located through
# one name index built once, and only the given levels' effects are kept. So
# the solve holds one such vector plus the given levels' effects, whatever the
# model's size and the block's margins: the `n + 1` full vectors it used to
# hold twice over took 50 GB on a 623k-parameter model with ~11,000 levels
# (snag brm-start-explic-aaf34bf9).
function _brm_sb_start_block_effects(u, stan_model, d, pending)
    isempty(pending) && return u
    all_unc = String.(BridgeStan.param_unc_names(stan_model))
    all_full = String.(BridgeStan.param_names(stan_model; include_tp=true))
    full = Vector{Float64}(undef, length(all_full))
    u = copy(u)
    probe = similar(u)
    for entry in pending
        (; t, block, P) = entry
        # A component call's block is resolved by the call's own descriptor
        # among its own (prefix-stripped) names, at the parent's positions.
        prefix = get(entry, :prefix, nothing)
        block_d = get(entry, :d, d)
        unc = isnothing(prefix) ? all_unc : _brm_sb_component_local_names(all_unc, prefix)
        index = _BRMNameIndex(isnothing(prefix) ? all_full :
            _brm_sb_component_local_names(all_full, prefix))
        rows = _brm_start_level_positions(t.id, t.effects.levels, block.levels)
        D = t.effects.values[:, P]
        # Margins × given levels: the coordinates to solve for.
        position = ranef_coordinates(block, unc)[:, rows]
        # The given levels' effects, levels × margins, at an unconstrained point.
        effects(x) = _brm_sb_start_effects_at(stan_model, block_d, block, x, rows, index, full)
        E0 = effects(u)
        # Their response to a unit step of the given coordinates at `u`.
        function response(coordinates)
            copyto!(probe, u)
            probe[coordinates] .+= 1
            effects(probe) .- E0
        end
        solve! = _ranef_level_correlated(block.family) ?
            _brm_sb_start_correlated_levels! : _brm_sb_start_independent_levels!
        solve!(u, position, D .- E0, response, t, block)
        all(isfinite, u) || error("brm_start: the Stan point is not finite")
        _brm_start_check("effects of `|$(t.id)|`", effects(u), D)
    end
    u
end

# Given levels × margins effects of a conventional `block` at the unconstrained
# point `x`, read through the carriers `brm_ranef_draws` reads from the
# constrained and transformed parameters constrained into `full`, which the
# next call overwrites.
function _brm_sb_start_effects_at(stan_model, d, block, x, rows, index, full)
    BridgeStan.param_constrain!(stan_model, x, full; include_tp=true)
    _brm_ranef_block_effects(d, block, reshape(full, 1, :), index)[1, rows, :]
end

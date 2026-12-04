# ==============================================================================
# draw_tree_axes.jl — the coordinate axes of a formula term's array carriers,
# for `brm_output_tree` (ext/BayesianRegressionModelsTreeArraysExt.jl).
#
# A formula term (`mo`, `hsgp`, `s`, `t2`, `rw`, `dar`, `cdar`, `car`) owns
# vector and matrix parameters whose elements mean something: an increment into
# an ordinal level, a basis function, a step of a fitted time grid, an area.
# The labels come from what the emitter recorded for the term (its
# preprocessing record, the data it bound, the grouped-block plan), never from
# a parsed coordinate name, and they follow the same per-coordinate meaning
# `brm_coordinate_transport` pairs the carriers by.
# ==============================================================================

"""
    _brm_term_output_axes(d::BRMDescriptor, output::BRMOutput)

The labelled axes of a formula term's array-valued carrier `output`, or
`nothing` when `output` is not one. The result is `(; axes, layout)`: `axes`
are `name => labels` pairs in the order the tree presents them, and `layout`
gives their positions in the carrier's element order, fastest first (the
column-major order `_brm_element_coordinates` returns elements in). A term
carrier whose elements carry no recorded label keeps its named axis with
1-based positions.
"""
function _brm_term_output_axes(d::BRMDescriptor, output::BRMOutput)
    isnothing(output.dims) && return nothing
    grouped = _brm_grouped_hsgp_output_axes(d, output)
    isnothing(grouped) || return grouped
    owner = _brm_output_term_owner(d, output)
    isnothing(owner) && return nothing
    axes = _brm_term_carrier_axes(getf(owner.entry.value), owner.entry.value,
                                  Val(owner.carrier), d, output)
    isnothing(axes) && return nothing
    (; axes, layout=ntuple(identity, length(axes)))
end

# The formula term whose statement declares `output`, and the name of the
# carrier within that statement: `output` is `<statement>_<carrier>` exactly
# when the term's emitter declared that carrier (the forward rule
# `brm_term_coordinates` resolves parameter roles by).
function _brm_output_term_owner(d::BRMDescriptor, output::BRMOutput)
    isnothing(output.declaration) && return nothing
    for logical in output.predictors
        for entry in _brm_term_coordinate_entries(d.plan.parent, logical)
            owners = _brm_term_owners(d, logical, entry)
            length(owners) == 1 || continue
            declaration = only(owners).declaration
            declaration.target === output.declaration.target || continue
            stem = _brm_stan_name(declaration)
            for carrier in _brm_term_carriers(getf(entry.value), entry.value)
                Symbol(stem, :_, carrier) === output.name &&
                    return (; entry, carrier)
            end
            return nothing
        end
    end
    nothing
end

# The array carriers each term's emitter declares, by their local name in the
# term's statement (StanBlocks inlines `<statement>_<local>`).
_brm_term_carriers(_f, _t) = ()
_brm_term_carriers(::Union{typeof(mo),typeof(mo1)}, _t) = (:simplex_incr,)
_brm_term_carriers(::typeof(hsgp), _t) = (:beta_raw, :beta_partial, :sqrt_spd, :rho,
    :beta_scaled, :beta_level, :rho_vec, :sigma_vec, :r_rho, :eta_rho, :r_sigma, :eta_sigma)
_brm_term_carriers(::typeof(s), _t) = (:b_fixed, :b_pen_raw, :b_pen, :sd_pen)
_brm_term_carriers(::typeof(t2), _t) =
    (:b_fixed, :b_rr_raw, :b_rn_raw, :b_nr_raw, :b_rr, :b_rn, :b_nr, :sd_pen)

_brm_term_carrier_axes(_f, _t, _carrier, _d, _output) = nothing

# `mo(c)` / `mo1(c)`: increment `j` moves the effect from fitted level `j` into
# level `j + 1`, so each is labelled by the level it moves into. Both emitters
# record the fitted levels with the concentration (`_sb_mo_alpha!`).
function _brm_term_carrier_axes(::Union{typeof(mo),typeof(mo1)}, _t, ::Val{:simplex_incr},
                                d, output)
    entry = get(d.plan.preproc, Symbol(output.declaration.target, :_alpha), nothing)
    entry isa PreprocEntry && entry.kind === :mo_alpha || return nothing
    (:step => entry.const_.levels[2:end],)
end

# `hsgp(x...)`: weights and spectral densities are one per basis function
# (for several axes, the flat position `brm_coordinate_transport` pairs by; a
# periodic basis holds a cosine and a sine per harmonic), and length scales
# one per input axis, named by the axis column. A grouped term's
# (`by = g`) scaled weights are levels × basis (with `cor = multigroup(...)`,
# so are the level weights interpolated from its inducing grid), its spectral
# densities too when a hyper-predictor gives each level its own, and a
# hyper-predictor's per-level values are one per level of `g`.
const _BRM_HSGP_LEVEL_CARRIERS = (:rho_vec, :sigma_vec, :r_rho, :eta_rho, :r_sigma, :eta_sigma)
function _brm_term_carrier_axes(::typeof(hsgp), t, ::Val{carrier}, d, output) where {carrier}
    if carrier === :rho
        haskey(getkwargs(t), :periodic) && return nothing
        inputs = Symbol[name(_sb_named_inner(:hsgp, a)) for a in getargs(t)]
        return length(inputs) == prod(output.dims) ? (:input => inputs,) : nothing
    end
    block = haskey(getkwargs(t), :by) ?
        _brm_grouped_hsgp_block(d, output.declaration.target) : nothing
    if !isnothing(block) && length(output.dims) == 2
        carrier in (:beta_scaled, :beta_level, :sqrt_spd) &&
            output.dims == (length(block.levels), block.n_basis) || return nothing
        return (:level => block.levels, :basis => Base.OneTo(block.n_basis))
    end
    carrier in (:beta_raw, :beta_partial, :sqrt_spd) &&
        return (:basis => Base.OneTo(prod(output.dims)),)
    carrier in _BRM_HSGP_LEVEL_CARRIERS && !isnothing(block) &&
        return (:level => block.levels,)
    nothing
end

# `s(x)` and `t2(x, z)`: fixed (null-space) and penalized coefficients by
# their position within the block; the penalty scales by position, or for
# `t2` by the block each scales, the names `sd(lp, t2(x, z), block)` takes.
_brm_term_carrier_axes(::Union{typeof(s),typeof(t2)}, _t, ::Val, _d, output) =
    (:basis => Base.OneTo(prod(output.dims)),)
_brm_term_carrier_axes(::typeof(s), _t, ::Val{:sd_pen}, _d, output) =
    (:penalty => Base.OneTo(prod(output.dims)),)
_brm_term_carrier_axes(::typeof(t2), _t, ::Val{:sd_pen}, _d, output) =
    (:penalty => collect(_SB_T2_BLOCKS),)

# A grouped `hsgp(...; by = g)`: its standardized weights `zflat_<suffix>`
# (entry `(r - 1) * n_basis + j`, basis fastest), their rows × basis block
# `b_<suffix>`, and a hyper-predictor's per-level effects, labelled by the
# levels the grouping was coded through (`_grouped_hsgp_blocks`, the plan the
# emitter, prediction and coordinate transport read). With
# `cor = multigroup(...)` the rows are the points of an inducing grid every
# level shares, not levels; they are numbered, as coordinate transport
# addresses them (`point = r`).
function _brm_grouped_hsgp_block(d::BRMDescriptor, term::Symbol)
    blocks = [b for b in _grouped_hsgp_blocks(d.plan, d.stan) if b.term === term]
    length(blocks) == 1 ? only(blocks) : nothing
end
function _brm_grouped_hsgp_output_axes(d::BRMDescriptor, output::BRMOutput)
    for b in _grouped_hsgp_blocks(d.plan, d.stan)
        if output.name in (b.block, b.weights)
            n_rows, rest = divrem(prod(output.dims), b.n_basis)
            rest == 0 || return nothing
            rows = b.per_level ? (:level => b.levels) : (:point => Base.OneTo(n_rows))
            axes = (rows, :basis => Base.OneTo(b.n_basis))
            layout = output.name === b.weights ? (2, 1) : (1, 2)
            return (; axes, layout)
        end
        for h in b.hypers
            output.name === h.z && return (; axes=(:level => b.levels,), layout=(1,))
        end
    end
    nothing
end

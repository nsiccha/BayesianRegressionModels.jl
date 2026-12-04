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

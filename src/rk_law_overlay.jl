# A model BRM emits for RKPPL states each converted block as its law (decision
# `16n6qjf`, after the user's direction that "the model is the model" and a
# parametrization is a post hoc transformation of it). The program BRM samples
# is that model with BRM's standard reparametrization applied afterwards by
# RKPPL's `merge` (rkppl-use §12, "Replace"): a definition replaces the law's
# declaration, and the standardized draws it reads are declared fresh in the
# call's body. Coordinates, density and gradient equal the former non-centred
# emission exactly (`test/rk_law_overlay.jl`).

# The standard overlay of one law definition, written in that definition's own
# names: its arguments, its locals (declared or defined in its body or by
# these statements) and free names of the calling program.
struct _RKLawOverlay
    statements::Vector{Any}
end
Base.:(==)(a::_RKLawOverlay, b::_RKLawOverlay) = isequal(a.statements, b.statements)

# Records `callee`'s overlay. `laws === nothing` is an emission whose calls no
# overlay could reach (a component's submodel body, a collection cell) or the
# non-centred era 0: it keeps the non-centred bodies, so this is never called
# there.
function _rk_record_law!(laws::AbstractDict, callee::Symbol, statements)
    overlay = _RKLawOverlay(collect(Any, statements))
    previous = get(laws, callee, nothing)
    previous === nothing || previous == overlay || error(
        "RK backend: internal: definition `$callee` has two different standard overlays")
    laws[callee] = overlay
    callee
end

# Law eras. BRM converts block kinds to their law one landing at a time, and
# each landing is an era: era 0 is the non-centred bodies every BRM before
# 0.2.451 emitted, era 1 (0.2.451) states Gaussian group-level blocks with
# sampled scales and plain location-scale completions as their law, and era 2
# adds supplied-scale, known-correlation and one-margin Student-t group-level
# blocks, era 3 the basis weights of HSGP terms whose weights are independent
# (the term's submodel, `src/rk_smooth_program.jl`), era 4 correlated
# Student-t group-level blocks, era 5 the blocks inside a component's
# submodel (`_rk_submodel_rhs!`), and era 6 non-centred completions with known
# group totals (`mi(x)::shares(total, rows)`, `src/rk_missing_values.jl`). A
# fitted state, checkpoint
# or artifact stored in an earlier era is recognised by emitting it again in
# that era (`_rk_with_law_era`), as `_rk_with_legacy_smooth` does for older
# smooth terms.
const _RK_LAW_ERA = 6

# The era that first stated a law definition's block as its law, read off the
# base name its emitter gives the definition (`_rk_ast_group_component!`, an
# HSGP term's submodel `brm_…hsgp…`); a minted name keeps its base as a prefix.
# A correlated Student-t block's name also holds era 2's `brm_student_t_` (or
# `brm_scaled_`, `_known_cor_`): the newest era whose part it holds wins. A
# component's entry is `<target>_component` (era 5), whatever its target holds.
# One table serves both the emission and a stored program's text
# (`_rk_program_law_era`).
const _RK_LAW_ERA_NAMES = (2 => ("brm_scaled_", "brm_student_t_", "_known_cor_"),
    3 => ("hsgp",), 4 => ("student_t_correlated_", "student_t_known_cor_correlated_"),
    5 => ("_component",), 6 => ("brm_missing_totals", "brm_missing_shares"))
function _rk_law_era(callee)
    name = string(callee)
    maximum((era for (era, parts) in _RK_LAW_ERA_NAMES if any(part -> occursin(part, name), parts));
        init=1)
end

const _RK_LAW_SPELLING = gensym(:law_spelling)
_rk_law_spelling() = get(task_local_storage(), _RK_LAW_SPELLING, _RK_LAW_ERA)::Int
_rk_with_law_era(f, era::Int) = task_local_storage(f, _RK_LAW_SPELLING, era)
# Whether the emission in progress states a block whose definition is `base` as
# its law; `laws === nothing` is an emission no overlay reaches.
_rk_states_law(laws, base) = laws !== nothing && _rk_law_era(base) <= _rk_law_spelling()
_rk_default_laws() = _rk_law_spelling() == 0 ? nothing : Dict{Symbol,Any}()

# An older era as the function that emits it around its argument: the
# spellings `_rk_older_spellings` lists (src/rk_smooth_replay.jl).
struct _RKLawEra <: Function
    era::Int
end
(spelling::_RKLawEra)(f) = _rk_with_law_era(f, spelling.era)
# The non-centred bodies, the program of every BRM before 0.2.451.
const _rk_with_noncentred_bodies = _RKLawEra(0)

# The era of a stored program (its `statement:` and `overlay:` lines): the
# newest era among the law definitions its overlay re-spells, 0 when it has
# no overlay.
function _rk_program_law_era(program)
    callees = Dict{Symbol,Symbol}()
    era = 0
    for line in program, (prefix, kind) in (("statement: ", :statement), ("overlay: ", :overlay))
        startswith(line, prefix) || continue
        statement = Meta.parse(line[ncodeunits(prefix)+1:end]; raise=false)
        if kind === :statement
            Meta.isexpr(statement, :call, 3) && statement.args[1] === :~ &&
                statement.args[2] isa Symbol && Meta.isexpr(statement.args[3], :call) &&
                statement.args[3].args[1] isa Symbol &&
                (callees[statement.args[2]] = statement.args[3].args[1])
        else
            callee = get(callees, _rk_overlay_root(statement), nothing)
            era = max(era, callee === nothing ? 1 : _rk_law_era(callee))
        end
    end
    era
end

# The calling name an overlay statement re-spells: `b_g` of `b_g.z[…] .~ …`.
_rk_overlay_root(x) = nothing
_rk_overlay_root(x::Symbol) = x
function _rk_overlay_root(x::Expr)
    Meta.isexpr(x, :call) && x.args[1] in (:~, :.~) && return _rk_overlay_root(x.args[2])
    x.head in (:(=), :ref, :.) && return _rk_overlay_root(x.args[1])
    nothing
end

# The eras `laws` (an emitted program's law registry) were stated in.
_rk_program_law_eras(laws) = Set{Int}(_rk_law_era(name) for name in keys(laws))

# Renames law definitions together with the program's other symbols.
_rk_rename_laws(laws, renames) = isempty(renames) || isempty(laws) ? laws :
    Dict{Symbol,Any}(get(renames, name, name) => _RKLawOverlay(
        Any[_rk_rename_symbols(statement, renames) for statement in overlay.statements])
        for (name, overlay) in laws)

# The overlay statements of one call `lhs ~ callee(args...)`, in the calling
# program's names: a local of the call is the path `lhs.<local>`, an argument
# the expression the call passes. Property names, quoted symbols and free names
# keep their spelling.
function _rk_law_call_overlay(lhs::Symbol, call::Expr, parts, overlay::_RKLawOverlay)
    length(call.args) - 1 == length(parts.parameters) && all(a -> !Meta.isexpr(a, (:kw, :parameters)), call.args) ||
        error("RK backend: internal: law call `$call` does not pass `$(parts.name)`'s " *
            "$(length(parts.parameters)) positional arguments")
    arguments = Dict{Symbol,Any}(zip(parts.parameters, call.args[2:end]))
    locals = Set{Symbol}()
    foreach(statement -> _rk_source_outputs!(locals, statement), parts.statements.args)
    foreach(statement -> _rk_source_outputs!(locals, statement), overlay.statements)
    setdiff!(locals, parts.parameters)
    Any[_rk_law_path(statement, lhs, arguments, locals) for statement in overlay.statements]
end

_rk_law_path(x, lhs, arguments, locals) = x
function _rk_law_path(x::Symbol, lhs, arguments, locals)
    haskey(arguments, x) && return arguments[x]
    x in locals ? Expr(:., lhs, QuoteNode(x)) : x
end
function _rk_law_path(x::Expr, lhs, arguments, locals)
    # `a.b`: only the object is a name; `f.(args)` keeps its function.
    if x.head === :. && length(x.args) == 2
        object, field = x.args
        field isa QuoteNode && return Expr(:., _rk_law_path(object, lhs, arguments, locals), field)
        return Expr(:., object, _rk_law_path(field, lhs, arguments, locals))
    end
    if x.head === :call && !isempty(x.args) && x.args[1] isa Symbol
        return Expr(:call, x.args[1],
            (_rk_law_path(arg, lhs, arguments, locals) for arg in x.args[2:end])...)
    end
    Expr(x.head, (_rk_law_path(arg, lhs, arguments, locals) for arg in x.args)...)
end

# How often `names` occur in `x`, a call's head included.
function _rk_count_symbols!(counts::Dict{Symbol,Int}, x)
    if x isa Symbol
        haskey(counts, x) && (counts[x] += 1)
    elseif x isa Expr
        foreach(arg -> _rk_count_symbols!(counts, arg), x.args)
    end
    counts
end

# RKPPL's scoped merge reaches a generated submodel just as it reaches a
# fitted one. The declarations appended by that merge stay inside @generate,
# so their draws add neither fitted coordinates nor density. Do not descend
# into arbitrary syntax: plate/scan cells still need a different overlay.
function _rk_law_overlay!(statements, calls, parts, laws, statement)
    plain = _brm_undoc(statement)
    if Meta.isexpr(plain, :macrocall) && first(plain.args) === Symbol("@generate")
        body = last(plain.args)
        children = Meta.isexpr(body, :block) ? body.args : (body,)
        foreach(child -> _rk_law_overlay!(statements, calls, parts, laws, child), children)
        return
    end
    Meta.isexpr(plain, :call, 3) && plain.args[1] === :~ || return
    lhs, rhs = plain.args[2], plain.args[3]
    lhs isa Symbol && Meta.isexpr(rhs, :call) && haskey(parts, rhs.args[1]) || return
    callee = rhs.args[1]
    calls[callee] += 1
    append!(statements, _rk_law_call_overlay(lhs, rhs, parts[callee], laws[callee]))
end

"""
    _rk_law_overlay(emitted::_RKEmittedProgram) -> Union{Nothing,Expr}

The `merge` block that turns the program as written (`emitted.defs`,
`emitted.main`) into the program the backend samples: the standard overlay of
every main-block or `@generate` call of a law definition (`emitted.laws`), in
the calling program's names. `nothing` when the program states no law.

A law definition must be called only by statements `lhs ~ callee(…)` in the
main block or `@generate`: a scoped edit reaches no plate or scan cell, so any
other read of it is an emission error rather than a silently centred block.
"""
function _rk_law_overlay(emitted::_RKEmittedProgram)
    isempty(emitted.laws) && return nothing
    parts = Dict{Symbol,Any}()
    for definition in emitted.defs
        _rk_source_definition(definition).kind === :rkppl || continue
        part = _rk_definition_parts(definition)
        haskey(emitted.laws, part.name) && (parts[part.name] = part)
    end
    # A law whose definition a later pass dropped (nothing called it) has no
    # call to re-spell either.
    statements = Any[]
    calls = Dict{Symbol,Int}(name => 0 for name in keys(parts))
    for statement in emitted.main.args
        _rk_law_overlay!(statements, calls, parts, emitted.laws, statement)
    end
    # Each law name occurs once in its own signature and once per call above.
    reads = Dict{Symbol,Int}(name => 0 for name in keys(parts))
    _rk_count_symbols!(reads, emitted.main)
    foreach(definition -> _rk_count_symbols!(reads, definition), emitted.defs)
    for (name, count) in reads
        count == calls[name] + 1 || error("RK backend: internal: law definition `$name` is " *
            "read $(count - calls[name] - 1) time(s) outside a main-block or @generate call " *
            "`lhs ~ $name(…)`, where no standard overlay reaches")
    end
    isempty(statements) ? nothing : Expr(:block, statements...)
end

# The RK extension implements it: the `RKPPLModel` an `RKBRMI` samples, its
# model as written (`rkppl_model`) with the standard overlay merged in. Readers
# that pair a model with the backend's own binding (`rk_bound_plan`) need this
# one, not the model as written.
function _rk_target_model end

"""
    rkppl_overlay(rk::RKBRMI) -> Union{Nothing,Expr}

BRM's standard reparametrization of the blocks `rk`'s model states as their law,
as the `quote … end` block that `merge` applies to [`rkppl_model`](@ref)`(rk)`:
`merge(rkppl_model(rk), rkppl_overlay(rk))` is the model `rk` samples, with its
coordinates, log density and gradient. `nothing` when the model states no block
as its law.

The statements are written in the model's names (rkppl-use §12, "Replace"): a
group-level block `b_g ~ brm_group_effects(g_fit_levels)` stated as
`b[1:length(levels(g)), 1:1] .~ Normal.(0, tau[1])` gets

```julia
b_g.z[1:length(levels(g_fit_levels)), 1:1] .~ Normal.(0, 1)
b_g.b = b_g.z .* b_g.tau[1]
```

so its draws are the standardized `b_g.z` and its value `b_g.b` a definition. A
correlated block reads `b_g.b = b_g.z * transpose(b_g.tau .* b_g.L)`; a
non-centred completion (`completions = :noncentered`) gets `x.z_mis`, its
location and scale, and `x.y_mis = …`; one with known group totals
(`mi(x)::shares(total, rows)`) also gets the grouped entries' `x.z_shares`, their
share values `x.y_shares = …` and each group's term, which the overlay observes
through the placeholder the call passes (`x_shares_weights .~ …`). An HSGP term's submodel `hsgp_x` gets
`hsgp_x.beta_raw` (or `hsgp_x.z` when grouped) and `hsgp_x.beta`. Converted
blocks: Gaussian group-level blocks (with sampled, supplied or known scales and
correlation), Student-t group-level blocks, one-margin or correlated, plain
location-scale completions, completions with known group totals (unless their
free entries' law is not location-scale) and HSGP basis weights that are independent, also
inside a component's submodel, where the overlay reaches them through the call
(`mu.b_g.z`, `mu.inner.b_g.z` for a nested component). Others, a collection
cell's blocks among them, keep their non-centred bodies in the model itself.
Load ReactiveKernels and
ReactiveKernelsPPL first; treat the block as read-only.
"""
rkppl_overlay(backend::RKBRMI) = _rk_law_overlay(_rk_retained_program(backend))

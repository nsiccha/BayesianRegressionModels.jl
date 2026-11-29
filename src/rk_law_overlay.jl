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
# overlay could reach (a component's submodel body, a collection cell): it
# keeps the non-centred bodies, so this is never called there.
function _rk_record_law!(laws::AbstractDict, callee::Symbol, statements)
    overlay = _RKLawOverlay(collect(Any, statements))
    previous = get(laws, callee, nothing)
    previous === nothing || previous == overlay || error(
        "RK backend: internal: definition `$callee` has two different standard overlays")
    laws[callee] = overlay
    callee
end

# Inside `f`, `_rk_emit_ast` writes every block in its non-centred body
# (`laws = nothing`), the program every BRM before 0.2.451 emitted: a fitted
# state, checkpoint or artifact stored in that spelling is recognised by
# emitting it again, as `_rk_with_legacy_smooth` does for older smooth terms.
const _RK_NONCENTRED_BODIES = gensym(:noncentred_bodies)
_rk_noncentred_bodies() = get(task_local_storage(), _RK_NONCENTRED_BODIES, false)::Bool
_rk_with_noncentred_bodies(f) = task_local_storage(f, _RK_NONCENTRED_BODIES, true)
_rk_default_laws() = _rk_noncentred_bodies() ? nothing : Dict{Symbol,Any}()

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

"""
    _rk_law_overlay(emitted::_RKEmittedProgram) -> Union{Nothing,Expr}

The `merge` block that turns the program as written (`emitted.defs`,
`emitted.main`) into the program the backend samples: the standard overlay of
every main-block call of a law definition (`emitted.laws`), in the calling
program's names. `nothing` when the program states no law.

A law definition must be called only by main-block statements `lhs ~ callee(…)`:
a scoped edit reaches no plate or scan cell, so any other read of it is an
emission error rather than a silently centred block.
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
        plain = _brm_undoc(statement)
        Meta.isexpr(plain, :call, 3) && plain.args[1] === :~ || continue
        lhs, rhs = plain.args[2], plain.args[3]
        lhs isa Symbol && Meta.isexpr(rhs, :call) && haskey(parts, rhs.args[1]) || continue
        callee = rhs.args[1]
        calls[callee] += 1
        append!(statements, _rk_law_call_overlay(lhs, rhs, parts[callee], emitted.laws[callee]))
    end
    # Each law name occurs once in its own signature and once per call above.
    reads = Dict{Symbol,Int}(name => 0 for name in keys(parts))
    _rk_count_symbols!(reads, emitted.main)
    foreach(definition -> _rk_count_symbols!(reads, definition), emitted.defs)
    for (name, count) in reads
        count == calls[name] + 1 || error("RK backend: internal: law definition `$name` is " *
            "read $(count - calls[name] - 1) time(s) outside a main-block call " *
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
location and scale, and `x.y_mis = …`. Converted blocks: Gaussian group-level
blocks with sampled scales and plain location-scale completions. Others keep
their non-centred bodies in the model itself. Load ReactiveKernels and
ReactiveKernelsPPL first; treat the block as read-only.
"""
rkppl_overlay(backend::RKBRMI) = _rk_law_overlay(_rk_retained_program(backend))

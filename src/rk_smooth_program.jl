# A smooth term's two statements.
#
# `_rk_ast_term_hsgp` writes an `hsgp` term the way BRM emitted it through
# 0.2.425: copies of its basis counts and settings, its basis fit, its
# length-scale floor and a periodic term's prepared basis as main-block
# statements of their own, then the draw.
#
#     hsgp_t_modes = copy(hsgp_t_modes_fit)
#     hsgp_t_settings = copy(hsgp_t_settings_fit)
#     hsgp_t_fit = brm_hsgp_fit_graph(t_fit, hsgp_t_settings)
#     hsgp_t_rho_floor = brm_hsgp_rho_floor_graph(hsgp_t_fit, hsgp_t_modes)
#     hsgp_t ~ brm_hsgp_effect(t, hsgp_t_fit, hsgp_t_modes, hsgp_t_rho_floor)
#
# That spelling stays for replay only (`_rk_legacy_smooth`) and for a record
# member's term, whose statements are locals of its cell. Everywhere else the
# term is packaged here into two statements:
#
#     hsgp_t_basis = brm_hsgp_basis_fit(t_fit, hsgp_t_modes_fit, hsgp_t_settings_fit)
#     hsgp_t ~ brm_hsgp_effect(t, hsgp_t_basis)
#
# `<id>_basis` is the one value the term fits from its fit-role inputs: the
# tuple `(modes, settings)`, with the basis fit as a third element where the
# basis is fitted. It reads fit-role inputs alone, so it is a fitted value of
# the program like any other (`brm_fitted_state` exports it, a frozen replay
# binds it). The term's submodel reads the pieces it needs from it and
# computes what derives from them, the length-scale floor and a periodic
# term's basis, before it draws.
#
# The packaging rearranges the older spelling's statements and changes no
# numerical graph: the basis, spectral and floor graphs are the ones that
# spelling calls, with the same arguments. The draws, their order and their
# sizes are therefore the same, which is what lets a fitted state exported
# from the older program replay on this one (`_rk_checked_fitted_state`).

# Where each piece sits in `<id>_basis`.
const _RK_SMOOTH_BASIS_SLOTS = (modes=1, settings=2, fit=3)

# The term's statements, the sampled locals of a grouped or hyper-predicted
# term (`nothing` for an ungrouped one), and where its fitted interval is
# held (`nothing` when it has none): the main-block name of the fit vector in
# the older spelling, `basis => slot` in the packaged one.
function _rk_ast_value_hsgp(definitions, term, taken, bindings; collection_cell=false)
    (_rk_legacy_smooth() || collection_cell) &&
        return _rk_ast_term_hsgp(definitions, term, taken, bindings; collection_cell)
    first_new = length(definitions) + 1
    before = copy(taken)
    statements, locals, fit = _rk_ast_term_hsgp(definitions, term, taken, bindings)
    statements, basis = _rk_ast_package_hsgp!(definitions, taken, statements, fit, first_new,
        term.options.id)
    # The older spelling minted names for values this program does not hold.
    held = _rk_source_symbols!(Set{Symbol}(), Any[statements..., definitions[first_new:end]...])
    setdiff!(taken, setdiff(setdiff(taken, before), held))
    statements, locals, fit === nothing ? nothing : basis => _RK_SMOOTH_BASIS_SLOTS.fit
end

_rk_ast_definition_named(definitions, name) = findlast(definition ->
    _rk_source_definition(definition).name === name, definitions)

# The docstring of a definition the emitter wrote, as it was handed in.
_rk_ast_definition_doc(definition) = _brm_is_doc(definition) ?
    _RKDefinitionDoc(definition.args[3], definition.args[2]) : nothing

# The names a statement defines: `a = …` or `(a, b) = …`.
_rk_ast_assigned(lhs::Symbol) = Symbol[lhs]
_rk_ast_assigned(lhs::Expr) = Symbol[a for a in lhs.args if a isa Symbol]

function _rk_ast_package_hsgp!(definitions, taken, statements, fit, first_new, id)
    draw = last(statements)
    pre = statements[1:end-1]
    call = draw.args[3]
    callee, actuals = call.args[1], collect(Any, call.args[2:end])
    slot = _rk_ast_definition_named(definitions, callee)
    slot !== nothing && slot >= first_new || error(
        "RK backend: internal: smooth term `$id` has no effect definition of its own")
    effect = definitions[slot]
    deleteat!(definitions, slot)
    delete!(taken, callee)
    # The fitted copies of the term's sizes and settings open its statements.
    modes, settings = pre[1].args[1], pre[2].args[1]
    inputs = (pre[1].args[2].args[2], pre[2].args[2].args[2])
    derived = Expr[]
    basis_call = nothing
    for statement in pre[3:end]
        if statement.args[1] === fit
            basis_call = _rk_ast_basis_fit!(definitions, taken, statement.args[2], modes,
                settings, inputs, first_new, id)
        else
            push!(derived, statement)
        end
    end
    basis_call === nothing &&
        (basis_call = _rk_ast_basis_settings!(definitions, taken, inputs))
    basis = _rk_ast_fresh_name(string(id, "_basis"), taken)

    # The term's own main-block values become locals of its submodel. One that
    # the older spelling passes in keeps a formal's place; each takes a plain
    # name (`modes`, `fit`, `rho_floor`), free of the body's other names.
    inner = _brm_undoc(effect)
    formals = collect(Any, inner.args[1].args[2:end])
    body = inner.args[2]
    plain = Dict{Symbol,String}(modes => "modes", settings => "settings")
    fit === nothing || (plain[fit] = "fit")
    prefix = string(id, "_")
    order = Symbol[modes, settings]
    fit === nothing || push!(order, fit)
    for statement in derived, name in _rk_ast_assigned(statement.args[1])
        text = string(name)
        plain[name] = startswith(text, prefix) ? text[ncodeunits(prefix)+1:end] : text
        push!(order, name)
    end
    bound = Dict{Symbol,Vector{Symbol}}()
    kept_formals, kept_actuals = Any[], Any[]
    place = nothing
    for (formal, actual) in zip(formals, actuals)
        if actual isa Symbol && haskey(plain, actual)
            push!(get!(Vector{Symbol}, bound, actual), formal)
            place === nothing && (place = length(kept_formals) + 1)
        else
            push!(kept_formals, formal)
            push!(kept_actuals, actual)
        end
    end
    replaced = Set{Symbol}(formal for names in values(bound) for formal in names)
    used = setdiff(_rk_source_symbols!(Set{Symbol}(), Any[inner]), replaced)
    locals = Dict{Symbol,Symbol}()
    renames = Dict{Symbol,Symbol}()
    for name in order
        locals[name] = _rk_ast_fresh_name(plain[name], used)
        renames[name] = locals[name]
        foreach(formal -> renames[formal] = locals[name], get(bound, name, Symbol[]))
    end
    argument = _rk_ast_fresh_name("basis", used)

    body = _rk_rename_symbols(body, renames)
    prelude = Expr[]
    own = Set{Symbol}(values(locals))
    row_formals, row_actuals = Any[], Any[]
    for statement in derived
        lhs = _rk_rename_symbols(statement.args[1], renames)
        rhs = _rk_ast_named_floor!(definitions, taken,
            _rk_rename_symbols(statement.args[2], renames), locals, modes, settings, fit)
        rhs = _rk_ast_row_arguments!(row_formals, row_actuals, kept_formals, kept_actuals,
            used, definitions, rhs, own)
        push!(prelude, Expr(:(=), lhs, rhs))
    end
    reads = _rk_source_symbols!(Set{Symbol}(), Any[prelude..., body])
    pieces = Expr[]
    for (value, index) in ((modes, _RK_SMOOTH_BASIS_SLOTS.modes),
            (settings, _RK_SMOOTH_BASIS_SLOTS.settings), (fit, _RK_SMOOTH_BASIS_SLOTS.fit))
        value === nothing && continue
        locals[value] in reads &&
            push!(pieces, Expr(:(=), locals[value], Expr(:ref, argument, index)))
    end
    place === nothing && (place = length(kept_formals) + 1)
    insert!(kept_formals, place, argument)
    insert!(kept_actuals, place, basis)
    kept_formals, kept_actuals = [row_formals; kept_formals], [row_actuals; kept_actuals]
    name = _rk_ast_shared_definition!(definitions, taken, string(callee), kept_formals,
        Expr(:block, pieces..., prelude..., body.args...); doc=_rk_ast_definition_doc(effect))
    Expr[Expr(:(=), basis, basis_call), Expr(:call, :~, draw.args[2],
        Expr(:call, name, kept_actuals...))], basis
end

_rk_ast_definition_formals(definition) = let inner = _brm_undoc(definition)
    Meta.isexpr(inner, :macrocall) &&
        (inner = last(filter(arg -> !(arg isa LineNumberNode), inner.args[2:end])))
    collect(Any, inner.args[1].args[2:end])
end

# A value the submodel derives by calling a graph over a row input of the term
# (a periodic term's basis over its axis and mask) takes that input as an
# argument of the submodel, under the graph's own name for it; an input the
# submodel already takes is read under that argument.
function _rk_ast_row_arguments!(row_formals, row_actuals, formals, actuals, used,
        definitions, value, own)
    Meta.isexpr(value, :call) && value.args[1] isa Symbol || return value
    slot = _rk_ast_definition_named(definitions, value.args[1])
    slot === nothing && return value
    names = _rk_ast_definition_formals(definitions[slot])
    arguments = collect(Any, value.args[2:end])
    for (i, actual) in enumerate(arguments)
        actual isa Symbol && !(actual in own) || continue
        at = findfirst(isequal(actual), actuals)
        if at !== nothing
            arguments[i] = formals[at]
            continue
        end
        at = findfirst(isequal(actual), row_actuals)
        if at === nothing
            push!(row_formals, _rk_ast_fresh_name(string(names[i]), used))
            push!(row_actuals, actual)
            at = length(row_formals)
        end
        arguments[i] = row_formals[at]
    end
    Expr(:call, value.args[1], arguments...)
end

# The basis fit as the term's one fitted value: the older spelling's fit graph,
# reading the fit-role inputs themselves and returning the sizes and settings
# beside the fit. `call` is that spelling's `fitgraph(axes..., [modes,] settings)`
# over the fitted copies `modes` and `settings` of the fit-role `inputs`.
function _rk_ast_basis_fit!(definitions, taken, call, modes, settings, inputs, first_new, id)
    slot = _rk_ast_definition_named(definitions, call.args[1])
    slot !== nothing && slot >= first_new || error(
        "RK backend: internal: smooth term `$id` has no fit graph of its own")
    graph = definitions[slot]
    deleteat!(definitions, slot)
    delete!(taken, call.args[1])
    inner = last(filter(arg -> !(arg isa LineNumberNode), _brm_undoc(graph).args[2:end]))
    formals = collect(Any, inner.args[1].args[2:end])
    actuals = collect(Any, call.args[2:end])
    # A fit that needs no basis counts takes them all the same, to hold them.
    if !(:modes in formals)
        at = findfirst(==(:settings), formals)
        insert!(formals, at, :modes)
        insert!(actuals, at, modes)
    end
    actuals = Any[a === modes ? inputs[1] : a === settings ? inputs[2] : a for a in actuals]
    statements = collect(Any, inner.args[2].args)
    isequal(last(statements), Expr(:return, :fit)) || error(
        "RK backend: internal: the fit graph of smooth term `$id` does not return `fit`")
    statements[end] = Expr(:return, Expr(:tuple, :modes, :settings, :fit))
    doc = _rk_ast_definition_doc(graph)
    doc === nothing || (doc = _RKDefinitionDoc(string(
        "What an HSGP term takes from its training (fit-role) axes and its settings.\n\n",
        "Returns `(modes, settings, fit)`: the basis counts per axis, the term's settings and its fitted interval `fit`.\n\n",
        doc.markdown), doc.location))
    entry = _rk_ast_shared_definition!(definitions, taken, "brm_hsgp_basis_fit", formals,
        Expr(:block, statements...); kernel=true, doc)
    Expr(:call, entry, actuals...)
end

# A term with nothing to fit (a fixed domain without `orthogonal_to`, a
# periodic basis) holds its sizes and settings alone.
function _rk_ast_basis_settings!(definitions, taken, inputs)
    doc = @_rk_definition_doc """
        What an HSGP term with a fixed basis takes from its settings.

        Returns `(modes, settings)`: the basis counts per axis and the term's settings
        (a fixed domain's centers and half-widths, a periodic term's period, an anchor)."""
    entry = _rk_ast_shared_definition!(definitions, taken, "brm_hsgp_basis_settings",
        Any[:modes, :settings], Expr(:block, Expr(:return, Expr(:tuple, :modes, :settings)));
        kernel=true, doc)
    Expr(:call, entry, inputs...)
end

# The older spelling writes a fixed domain's length-scale floor out in the main
# block, once per term. Here it is one named graph over the term's sizes and
# settings, as a fitted domain's floor already is. Any other value is returned
# as it is.
function _rk_ast_named_floor!(definitions, taken, value, locals, modes, settings, fit)
    Meta.isexpr(value, :call) && value.args[1] isa Symbol &&
        _rk_ast_definition_named(definitions, value.args[1]) !== nothing && return value
    reads = _rk_source_symbols!(Set{Symbol}(), value)
    arguments = Any[locals[name] for name in (modes, settings, fit)
        if name !== nothing && locals[name] in reads]
    formals = Any[name === locals[modes] ? :modes : name === locals[settings] ? :settings : :fit
        for name in arguments]
    body = _rk_rename_symbols(value, Dict{Symbol,Symbol}(zip(arguments, formals)))
    doc = @_rk_definition_doc """
        The smallest length scale an HSGP term's basis resolves, per axis.

        For `m` basis functions on an axis of half-width `L` the floor is
        `(4L / pi) * sqrt(log(threshold) / (m^2 - 1))` (`0.0` for one function), below
        which the omitted frequencies would carry too much weight."""
    entry = _rk_ast_shared_definition!(definitions, taken, "brm_hsgp_rho_floor_graph", formals,
        Expr(:block, Expr(:(=), :rho_floor, body), Expr(:return, :rho_floor)); kernel=true, doc)
    Expr(:call, entry, arguments...)
end

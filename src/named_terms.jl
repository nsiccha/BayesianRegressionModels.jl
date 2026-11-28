# Named terms inside a formula (snag `one-formula-term-a80f94ef`, user pick on
# decision `1yer221`).
#
#     when ~ 1 + hsgp(month; …) +
#            (place = hsgp(east, north; …) + (1 | cell))[cell_pos] +
#            (season_cos = hsgp(east, north; …, at = cell_pos, multiply = wave_cos))
#
# A parenthesised `(name = terms)` summand names the value of `terms` on their
# own rows: an `at =` field on its distinct axis rows, a grouping on the rows of
# its own table. `name` is a model value like any formula's (`rk_draw_values`
# reads it, the descriptor lists it, its priors are addressed through it:
# `sd(season_cos, hsgp(east, north))`), and the formula adds it on its own rows:
# `(name = terms)[pos]` reads it at the positions `pos`; a lone `hsgp` term's own
# `at =` and `multiply =` read and scale it as they would the unnamed term.
#
# The rewrite happens before parsing, after the authored source is kept, so the
# source a builder prints is the one formula as written. Each named term becomes
# the formula `name ~ 0 + terms` beside its parent statement, and its summand
# becomes the coefficient-one read `offset(name)`, `offset(name[pos])` or
# `offset(name[at] .* multiply)`. That is the same model as writing the named
# formulas and the reads by hand; both backends take it as written.

const _BRM_NAMED_TERM_READ_KEYS = (:at, :multiply)

function _brm_desugar_named_terms(x, bound=nothing, seen=Set{Symbol}())
    x isa Expr || return x
    block = Meta.isexpr(x, :block)
    statements = block ? x.args : Any[x]
    bound = something(bound, _brm_named_term_bound(statements))
    changed = false
    out = Any[]
    for stmt in statements
        if Meta.isexpr(stmt, :block)
            push!(out, _brm_desugar_named_terms(stmt, bound, seen))
        elseif isxcall(stmt, :~) && length(stmt.args) == 3 && _brm_has_named_term(stmt.args[3])
            named = Any[]
            rhs = _brm_named_term_summands(stmt.args[3], named, bound, seen)
            append!(out, named)
            push!(out, Expr(:call, :~, stmt.args[2], rhs))
            changed = true
        else
            _brm_refuse_stray_named_term(stmt)
            push!(out, stmt)
        end
    end
    block ? Expr(:block, out...) : changed ? Expr(:block, out...) : x
end

# The names the block's own statements bind; a named term must not take one.
function _brm_named_term_bound(statements)
    bound = Set{Symbol}()
    for stmt in statements
        if Meta.isexpr(stmt, :block)
            union!(bound, _brm_named_term_bound(stmt.args))
        elseif (isxcall(stmt, :~) || Meta.isexpr(stmt, :(=), 2)) && length(stmt.args) >= 2
            lhs = Meta.isexpr(stmt, :(=)) ? stmt.args[1] : stmt.args[2]
            lhs isa Symbol && push!(bound, lhs)
            # `log(CL) ~ …` binds `CL`.
            Meta.isexpr(lhs, :call, 2) && lhs.args[2] isa Symbol && push!(bound, lhs.args[2])
        end
    end
    bound
end

_brm_is_named_term(x) = Meta.isexpr(x, :(=), 2) ||
    (Meta.isexpr(x, :ref) && length(x.args) >= 2 && Meta.isexpr(x.args[1], :(=), 2))

_brm_has_named_term(x) = _brm_is_named_term(x) ||
    (isxcall(x, :+) && any(_brm_has_named_term, x.args[2:end]))

# Rewrite the summands of a formula's right-hand side, collecting the named
# formulas their names bind.
function _brm_named_term_summands(x, named, bound, seen)
    if isxcall(x, :+)
        return Expr(:call, :+, map(a -> _brm_named_term_summands(a, named, bound, seen),
                                   x.args[2:end])...)
    end
    _brm_is_named_term(x) || return x
    positions = Meta.isexpr(x, :ref) ? x.args[2:end] : nothing
    binding = Meta.isexpr(x, :ref) ? x.args[1] : x
    name, terms = binding.args
    shown = Meta.isexpr(x, :ref) ? sprint(Base.show_unquoted, x) :
        "(" * sprint(Base.show_unquoted, x) * ")"
    name isa Symbol || error(
        "@brm: `$shown`: a named term is `(name = terms)` with a plain name on the left")
    name in seen && error(
        "@brm: `$shown`: the formula names two terms `$name`; give each its own name")
    name in bound && error(
        "@brm: `$shown`: `$name` is already bound by another statement of the model; " *
        "a named term takes a name no statement binds")
    push!(seen, name)
    summands = isxcall(terms, :+) ? terms.args[2:end] : Any[terms]
    any(s -> s === 0 || s === 1 || s === -1, summands) && error(
        "@brm: `$shown`: a named term has no intercept of its own (`0`, `1`); the " *
        "formula it is part of keeps `1 + …` outside the parentheses")
    any(_brm_has_named_term, summands) && error(
        "@brm: `$shown`: named terms do not nest; name each term of the formula once")
    read, own = _brm_named_term_read(name, summands, positions, shown)
    push!(named, Expr(:call, :~, name, Expr(:call, :+, 0, own...)))
    Expr(:call, :offset, read)
end

# A lone `hsgp` term's `at =` and `multiply =` move from the term to the read:
# the named value is the field on its own rows, which `at` reads and `multiply`
# scales on the formula's rows, as the unnamed term does.
function _brm_named_term_read(name, summands, positions, shown)
    read_keys = [_brm_term_read_keywords(s) for s in summands]
    if all(isempty, read_keys)
        read = positions === nothing ? name : Expr(:ref, name, positions...)
        return read, summands
    end
    (length(summands) == 1 && positions === nothing) || error(
        "@brm: `$shown`: `at =` and `multiply =` read one `hsgp` term onto the formula's " *
        "rows; a named sum of terms, or one read with `[positions]`, holds its terms on " *
        "their own rows: write `(name = terms)[positions]` with no `at =` inside")
    term, keys = only(summands), only(read_keys)
    read = haskey(keys, :at) ? Expr(:ref, name, keys[:at]) : name
    read = haskey(keys, :multiply) ? Expr(:call, :.*, read, keys[:multiply]) : read
    read, Any[_brm_strip_term_keywords(term, _BRM_NAMED_TERM_READ_KEYS)]
end

# `at` / `multiply` keywords of an `hsgp(...)` call, in either keyword spelling.
function _brm_term_read_keywords(term)
    found = Dict{Symbol,Any}()
    isxcall(term, :hsgp) || return found
    for arg in term.args[2:end]
        kws = Meta.isexpr(arg, :parameters) ? arg.args : Any[arg]
        for kw in kws
            Meta.isexpr(kw, :kw, 2) && kw.args[1] in _BRM_NAMED_TERM_READ_KEYS &&
                (found[kw.args[1]] = kw.args[2])
        end
    end
    found
end

function _brm_strip_term_keywords(term, keys)
    keep(kw) = !(Meta.isexpr(kw, :kw, 2) && kw.args[1] in keys)
    args = Any[]
    for arg in term.args[2:end]
        if Meta.isexpr(arg, :parameters)
            kws = filter(keep, arg.args)
            isempty(kws) || push!(args, Expr(:parameters, kws...))
        elseif keep(arg)
            push!(args, arg)
        end
    end
    Expr(:call, term.args[1], args...)
end

# A `(name = …)` only names a summand of a formula. Elsewhere at the top of a
# statement's right-hand side it would read as an ordinary assignment.
function _brm_refuse_stray_named_term(stmt)
    Meta.isexpr(stmt, :(=), 2) && return nothing
    isxcall(stmt, :~) && length(stmt.args) == 3 || return nothing
    rhs = stmt.args[3]
    Meta.isexpr(rhs, :call) || return nothing
    for arg in rhs.args[2:end]
        _brm_is_named_term(arg) && Meta.isexpr(arg, :(=)) && !isxcall(rhs, :+) && error(
            "@brm: `$(sprint(Base.show_unquoted, stmt))`: `(name = …)` names a term of a " *
            "formula, a summand of its `+`; it is not a value of `$(rhs.args[1])(…)`")
    end
    nothing
end

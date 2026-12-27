# A parent block spans the parent and whichever members explicitly select it.
# Every member has a margin in the shared draw matrix. Row and margin indices
# are bound data, including when some members have no observations.
struct _BRMMemberCodes <: AbstractVector{Int}
    rows::Vector{Int}
    extent::Symbol
    collection::Symbol
    keys::Vector{Union{Int,Symbol}}
    logical::Symbol
    predictor::Symbol
    id::Symbol
    # The member's own quantity its margins are measured in, or `nothing` when
    # the block's draws are already on the member predictor's scale.
    reference::Union{Nothing,Symbol}
end
Base.size(c::_BRMMemberCodes) = size(c.rows)
Base.getindex(c::_BRMMemberCodes, i::Int) = c.rows[i]
Base.IndexStyle(::Type{_BRMMemberCodes}) = IndexLinear()
_brm_fit_levels(c::_BRMMemberCodes) = collect(eachindex(c.keys))

# The member margins of every parent block, one entry per member statement and
# group of members that share it.
function _brm_member_codes(brmi)
    out = _BRMMemberCodes[]
    for column in _brm_operation_values(brmi)
        column isa NamedColumn && parent(column) isa DataColumn || continue
        codes = parent(parent(column))
        codes isa _BRMMemberCodes && push!(out, codes)
    end
    out
end

# The margins of block `id` that a member measures in a quantity of its own:
# `margin`, the position in `ranefcoefnames(brmi, id)`; `member`, the member's
# `(collection, key)`; and `reference`, the quantity's name in the member. The
# block holds such a margin divided by the reference.
function _brm_member_references(brmi, id::Symbol)
    out = NamedTuple{(:margin, :member, :reference),Tuple{Int,Tuple{Symbol,Union{Int,Symbol}},Symbol}}[]
    for codes in _brm_member_codes(brmi)
        codes.id === id && !isnothing(codes.reference) || continue
        margins = findall(m -> m.predictor === codes.predictor, ranefcoefnames(brmi, id))
        for (margin, key) in zip(margins, codes.keys)
            push!(out, (; margin, member=(codes.collection, key), codes.reference))
        end
    end
    out
end

# Where one such reference sits among the posterior draws.
function _brm_member_reference_coordinate(d, r, constrained_names, caller)
    outputs = _brm_submodel_carriers(d, _brm_submodel_entry(d, r.member), r.reference)
    coordinates = length(outputs) == 1 ?
        _brm_emitted_coordinates(only(outputs), constrained_names) : Int[]
    length(coordinates) == 1 || error(
        "$caller: member `$(r.member)` measures its margin in `$(r.reference)`, " *
        "which resolves to $(length(coordinates)) of the given names; pass draws " *
        "that include the member's parameters and transformed parameters " *
        "(`include_tp=true`)")
    (; output=only(outputs), coordinate=only(coordinates))
end

function _brm_parent_block(term)
    isxcall(term, :|) && length(term.args) == 3 || return nothing
    lhs, group = term.args[2:3]
    isxcall(lhs, :|) && length(lhs.args) == 3 || return nothing
    effect, marker = lhs.args[2:3]
    isxcall(marker, :parentblock) || return nothing
    id = _brm_parentblock_id(marker)
    effect == 1 || throw(ArgumentError("@brm: parentblock currently takes an intercept margin, (1 | parentblock(:id) | group)"))
    (; id, group)
end

# The name a member predictor binds: `x` for `x ~ ...` and for a linked
# `f(x) ~ ...`, which binds `x` on the response scale.
_brm_parent_target(lhs::Symbol) = lhs
_brm_parent_target(lhs) = Meta.isexpr(lhs, :call, 2) && lhs.args[2] isa Symbol ? lhs.args[2] : nothing

# ---- SD statements on a member's margin in the parent's block ---------------
#
# `sd(base, parentblock(:p)) ~ law` in a member sets the SD prior of the margin
# `base` contributes to the parent's `|p|` block. The parent samples the block,
# so the statement moves there, onto that member's margin. What it reads has to
# exist there as well: numbers, record fields and component inputs do, a
# quantity the member declares does not.
#
# An R2D2 reference is the exception, because it only scales the margin:
#
#     tau[j] = reference[j] * sqrt(phi[j] * R2 / (1 - R2))
#
# The parent then gives the margin a reference of one and the member multiplies
# its draws by the reference. Effects, correlations and density are those of the
# formula above, and every member declaration keeps its own coordinates.

# One member statement `sd(<lp|:>, parentblock(:id)[, Intercept]) ~ law`, or
# `= value` for a known SD; `nothing` for any other statement.
function _brm_parent_sd(stmt)
    _is_prior_address_statement(stmt) || return nothing
    lhs = _brm_statement_lhs(stmt)
    optional = _is_optional_prior_lhs(lhs)
    address = optional ? _optional_prior_address(lhs) : lhs
    any(x -> isxcall(x, :parentblock), address.args) || return nothing
    slots = _prior_address(address.args[1], map(_prior_slot, address.args[2:end]))
    spelling = string(address)
    predictor = length(slots) >= 3 && slots[3] !== _EFFECT_COLON ? slots[3] : nothing
    coefficient = length(slots) == 4 ? slots[4] : nothing
    coefficient in (nothing, :Intercept) || throw(ArgumentError(
        "@brm: `$spelling`: a member has one margin in its parent's block, its " *
        "intercept; write `sd($(something(predictor, :(:))), $(address.args[3]))`"))
    source = _brm_undoc(stmt)
    known = Meta.isexpr(source, :(=))
    law = known ? _brm_known_value_expr(last(source.args), address) : last(source.args)
    (; spelling, id=_brm_parentblock_id(address.args[3]), predictor, optional, known, law,
       rank=count(!isnothing, (predictor, coefficient)))
end

# The statement that sets the SD of `target`'s margin in block `id`: the most
# specific one, as for the parent's own margins.
function _brm_parent_sd_statement(statements, target, id)
    reaching = [s for s in statements if s.id === id && s.predictor in (nothing, target)]
    isempty(reaching) && return nothing
    rank = maximum(s.rank for s in reaching)
    winners = [s for s in reaching if s.rank == rank]
    length(winners) == 1 || throw(ArgumentError("@brm: " *
        join(("`$(s.spelling)`" for s in winners), " and ") *
        " are equally specific and both set the SD of `$target`'s margin"))
    only(winners)
end

function _brm_check_parent_sds(statements, margins)
    for s in statements
        s.optional || any(((target, id),) -> id === s.id && s.predictor in (nothing, target), margins) ||
            throw(ArgumentError("@brm: `$(s.spelling)` matches no margin of this member. " *
                (isempty(margins) ? "It has no `(1 | parentblock(:$(s.id)) | group)` term." :
                 "Its margins are " * join(("`$target` in `|$id|`" for (target, id) in margins), ", ") * ".")))
    end
end

# The parent's `sd(:, id) ~ r2d2(...)`: the one budget that allocates every
# margin of the block.
function _brm_parent_budget(statements, id, scope)
    for stmt in statements
        _is_prior_address_statement(stmt) || continue
        lhs = _brm_statement_lhs(stmt)
        _is_optional_prior_lhs(lhs) && (lhs = _optional_prior_address(lhs))
        isxcall(lhs, :sd) && length(lhs.args) >= 3 && lhs.args[3] === id &&
            all(==(_EFFECT_COLON), lhs.args[[2; 4:end]]) || continue
        law = last(_brm_undoc(stmt).args)
        _brm_is_r2d2(law, scope) && return _brm_law_keywords(law)
    end
    nothing
end

_brm_is_r2d2(law, scope) =
    Meta.isexpr(law, :call) && _sb_cell_binding(scope, first(law.args)) === r2d2

function _brm_law_keywords(law)
    out = OrderedDict{Symbol,Any}()
    for arg in law.args[2:end], kw in (Meta.isexpr(arg, :parameters) ? arg.args : (arg,))
        Meta.isexpr(kw, :kw, 2) ? (out[kw.args[1]] = kw.args[2]) :
        Meta.isexpr(arg, :parameters) && kw isa Symbol ? (out[kw] = kw) :
            throw(ArgumentError("@brm: `$law` takes keyword arguments only"))
    end
    out
end

# What a member's statement may read from the parent's point of view.
struct _BRMMemberReads
    name::Symbol                    # the component's, for messages
    record::Symbol
    inputs::Dict{Symbol,Any}        # other component inputs => the call's arguments
    assignments::Dict{Symbol,Any}   # the member's `name = value` statements
    declared::Set{Symbol}           # everything else the member's body binds
    component::Module
    parent::Module
end

function _brm_member_reads(loop, selected, parent)
    record = loop.component.inputs[loop.record]
    inputs = Dict{Symbol,Any}(formal => arg for (i, (formal, arg)) in
        enumerate(zip(loop.component.inputs, loop.arguments)) if i != loop.record)
    assignments, declared = Dict{Symbol,Any}(), Set{Symbol}()
    for stmt in selected
        _is_prior_address_statement(stmt) && continue
        source = _brm_undoc(stmt)
        if Meta.isexpr(source, :(=), 2) && first(source.args) isa Symbol
            assignments[first(source.args)] = last(source.args)
        else
            _brm_bound_names!(declared, source)
        end
    end
    _BRMMemberReads(loop.component.name, record, inputs, assignments, declared,
        loop.component.scope, parent)
end

function _brm_bound_names!(out, ex)
    ex isa Expr || return out
    if Meta.isexpr(ex, :(=), 2) || isxcall(ex, :~) || isxcall(ex, :.~)
        lhs = Meta.isexpr(ex, :(=)) ? first(ex.args) : ex.args[2]
        Meta.isexpr(lhs, :call, 2) && (lhs = lhs.args[2])
        Meta.isexpr(lhs, :ref) && (lhs = first(lhs.args))
        for name in (Meta.isexpr(lhs, (:tuple, :vect)) ? lhs.args : (lhs,))
            name isa Symbol && push!(out, name)
        end
    end
    foreach(arg -> _brm_bound_names!(out, arg), ex.args)
    out
end

# The first quantity `ex` reads that only exists inside the member, following
# its assignments, or `nothing`.
_brm_member_local(ex, reads) = nothing
function _brm_member_local(ex::Symbol, reads)
    ex in reads.declared && return ex
    haskey(reads.assignments, ex) ? _brm_member_local(reads.assignments[ex], reads) : nothing
end
function _brm_member_local(ex::Expr, reads)
    Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode &&
        return _brm_member_local(ex.args[1], reads)
    args = Meta.isexpr(ex, (:call, :kw)) ? ex.args[2:end] : ex.args
    for arg in args
        found = _brm_member_local(arg, reads)
        isnothing(found) || return found
    end
    nothing
end

_brm_reads_record(ex, reads) = false
_brm_reads_record(ex::Symbol, reads) = haskey(reads.assignments, ex) ?
    _brm_reads_record(reads.assignments[ex], reads) : ex === reads.record
_brm_reads_record(ex::Expr, reads) = any(arg -> _brm_reads_record(arg, reads), ex.args)

# Rewrite `ex`, which reads nothing the member declares, from the member's scope
# into the parent's. `field(key)` supplies a record field. A component reads
# only its inputs, so any other name is refused as in the component's body: it
# must not capture a parameter or data column of the caller.
_brm_parent_value(ex, reads, field) = ex
function _brm_parent_value(ex::Symbol, reads, field)
    haskey(reads.assignments, ex) && return _brm_parent_value(reads.assignments[ex], reads, field)
    haskey(reads.inputs, ex) && return reads.inputs[ex]
    _brm_is_literal_name(ex) && return ex
    throw(ArgumentError(ex === reads.record ?
        "@brm: use a field of component record `$ex` in a prior" :
        "component `$(reads.name)` reads undeclared input `$ex`"))
end
function _brm_parent_value(ex::Expr, reads, field)
    key = _brm_record_field_name(ex, reads.record)
    isnothing(key) || return field(key)
    if Meta.isexpr(ex, :., 2)
        return ex.args[2] isa QuoteNode ?
            Expr(:., _brm_parent_value(ex.args[1], reads, field), ex.args[2]) :
            Expr(:., _brm_parent_function(ex.args[1], reads),
                _brm_parent_value(ex.args[2], reads, field))
    elseif Meta.isexpr(ex, :call)
        return Expr(:call, _brm_parent_function(first(ex.args), reads),
            (_brm_parent_value(arg, reads, field) for arg in ex.args[2:end])...)
    elseif Meta.isexpr(ex, :kw, 2)
        return Expr(:kw, first(ex.args), _brm_parent_value(last(ex.args), reads, field))
    elseif Meta.isexpr(ex, :parameters)
        return Expr(:parameters, (_brm_parent_value(
            arg isa Symbol ? Expr(:kw, arg, arg) : arg, reads, field) for arg in ex.args)...)
    end
    Expr(ex.head, (_brm_parent_value(arg, reads, field) for arg in ex.args)...)
end

# A called function, `f` or `Module.f`, is the one the component's module binds;
# the model that calls the component may live in another module.
function _brm_parent_function(f, reads)
    reads.component === reads.parent && return f
    Meta.isexpr(f, :., 2) && return Expr(:., _brm_parent_function(f.args[1], reads), f.args[2])
    f isa Symbol && isdefined(reads.component, f) ? GlobalRef(reads.component, f) : f
end

# Move a member's SD statement onto its margins in the parent's block. Returns
# the reference the member multiplies its draws by, or `nothing` when the
# parent's SD is already on the member predictor's scale.
function _brm_hoist_parent_sd!(out, columns, statement, reads, budget, fresh; loop, records,
        positions, keys, effect, margin, id, df)
    (; spelling, law, known) = statement
    shown = "$spelling $(known ? "=" : "~") $law"
    refuse(name) = throw(ArgumentError(
        "@brm: `$shown` reads `$name`, which each member of `$(loop.target)` " *
        "declares itself. The parent samples this SD before any member exists, so " *
        "the statement can read numbers, record fields and component inputs. " *
        "To measure the margin in units of `$name`, write " *
        "`$spelling ~ r2d2(reference_scale=$name)`."))
    function value(i, key)
        x = _brm_record_field(records[positions[i]], key)
        x isa Real && !(x isa Bool) || throw(ArgumentError(
            "@brm: `$shown` reads `$(reads.record).$key`, which must be one number per " *
            "member; `$(loop.target)[$(repr(keys[positions[i]]))]` has $(repr(x))"))
        x
    end
    address(i) = Expr(:call, :sd, effect, id, Symbol(margin, :_dummy_, i))
    if !_brm_is_r2d2(law, reads.component)
        found = _brm_member_local(law, reads)
        isnothing(found) || refuse(found)
        state(lhs, rhs) = push!(out, known ? Expr(:(=), lhs, rhs) : Expr(:call, :~, lhs, rhs))
        if _brm_reads_record(law, reads)
            for i in eachindex(positions)
                state(address(i), _brm_parent_value(law, reads, function (key)
                    column = fresh(string(key, "_", i))
                    columns[column] = value(i, key)
                    column
                end))
            end
        else
            state(Expr(:call, :sd, effect, id), _brm_parent_value(law, reads, identity))
        end
        return nothing
    end
    known && throw(ArgumentError("@brm: `$shown`: write `~` for an R2D2 prior"))
    keywords = _brm_law_keywords(law)
    extra = [k for k in Base.keys(keywords) if k !== :reference_scale]
    isnothing(budget) || isempty(extra) || throw(ArgumentError(
        "@brm: `$shown`: the parent's `sd(:, $id) ~ r2d2(...)` owns the one R² and " *
        "concentration of block `|$id|`, so a member's statement sets only " *
        "`reference_scale`; drop " * join(("`$k`" for k in extra), ", ")))
    haskey(keywords, :reference_scale) || throw(ArgumentError(
        "@brm: `$shown` needs `reference_scale=`, the SD this margin's variance is " *
        "measured against, such as the member's residual scale"))
    for k in extra
        found = _brm_member_local(keywords[k], reads)
        isnothing(found) || refuse(found)
    end
    reference = keywords[:reference_scale]
    # A number, a data field or a parent quantity can be the block's reference
    # itself, which keeps `tau` the margin's SD. Anything else scales the draws.
    direct = false
    if isnothing(_brm_member_local(reference, reads))
        direct = _brm_parent_value(reference, reads, identity) isa Union{Real,Symbol}
        for i in eachindex(positions)
            _brm_check_reference(reference, reads, key -> value(i, key), df, shown)
        end
    end
    for i in eachindex(positions)
        function field(key)
            column = fresh(string(key, "_", i))
            columns[column] = value(i, key)
            column
        end
        prior = Any[Expr(:kw, k, _brm_parent_number(
            _brm_parent_value(keywords[k], reads, key -> value(i, key)), df)) for k in extra]
        push!(prior, Expr(:kw, :reference_scale,
            direct ? _brm_parent_value(reference, reads, field) : 1.0))
        push!(out, Expr(:call, :~, address(i),
            Expr(:call, GlobalRef(@__MODULE__, :r2d2), prior...)))
    end
    direct ? nothing : reference
end

# The numeric settings of `r2d2` are formula constants; a component input names
# the caller's data.
_brm_parent_number(x, df) = x
_brm_parent_number(x::Symbol, df) =
    hasproperty(df, x) && getproperty(df, x) isa Real ? getproperty(df, x) : x

# A reference read directly from data is checked here, where the member and the
# authored spelling are known.
function _brm_check_reference(reference, reads, field, df, shown)
    x = _brm_parent_value(reference, reads, field)
    x isa Symbol && hasproperty(df, x) && (x = getproperty(df, x))
    x isa Union{Real,AbstractArray} || return
    x isa Real && isfinite(x) && x > 0 || throw(ArgumentError(
        "@brm: `$shown`: a margin's reference scale is one finite, strictly positive " *
        "number; got $(repr(x))"))
    nothing
end

function _brm_parent_margins!(out, columns, occupied, loop, records, positions, keys, variant,
        selected, index, df, group_sources, parent_statements, parent_scope)
    declarations, ports, arguments = Any[], Symbol[], Any[]
    record = loop.component.inputs[loop.record]
    sd_statements = NamedTuple[]
    selected = filter(selected) do stmt
        statement = _brm_parent_sd(stmt)
        isnothing(statement) && return true
        push!(sd_statements, statement)
        false
    end
    reads = _brm_member_reads(loop, selected, parent_scope)
    margins, budgets = Tuple{Symbol,Symbol}[], NamedTuple[]
    for stmt in selected
        if !isxcall(stmt, :~) || isnothing(_brm_parent_target(stmt.args[2]))
            push!(declarations, stmt)
            continue
        end
        lhs, formula = stmt.args[2:end]
        target = _brm_parent_target(lhs)
        terms = isxcall(formula, :+) ? formula.args[2:end] : Any[formula]
        shared = map(_brm_parent_block, terms)
        if all(isnothing, shared)
            push!(declarations, stmt)
            continue
        end
        fresh(stem) = _rk_ast_fresh_name(string(loop.target, "_", variant, "_", target, "_", stem), occupied)
        local_terms = terms[isnothing.(shared)]
        # A member with terms of its own keeps its authored predictor. Each
        # margin then enters as a fixed summand gathered at the member's own
        # rows, which also give the predictor its row axis. A linked predictor
        # is kept the same way, with `0` for its own terms when it has none,
        # so it still binds `x` on the response scale.
        own = !isempty(local_terms) && local_terms != [0]
        predictor = own || !(lhs isa Symbol)
        own || (local_terms = Any[0])
        summands = Any[]
        for spec in filter(!isnothing, shared)
            push!(margins, (target, spec.id))
            field = _brm_record_field_name(spec.group, record)
            source, slices = if !isnothing(field)
                field, [_brm_record_field(records[i], field) for i in positions]
            else
                p = findfirst(isequal(spec.group), loop.component.inputs)
                isnothing(p) && throw(ArgumentError("@brm: parentblock groups come from a record field or a component input"))
                arg = loop.arguments[p]
                arg isa Symbol || throw(ArgumentError("@brm: parentblock needs a named grouping column"))
                arg, fill(getproperty(df, arg), length(positions))
            end
            all(x -> x isa AbstractVector, slices) || throw(ArgumentError("@brm: parentblock needs a grouping vector for every member"))
            group, margin, rows, effect, port = fresh(:group), fresh(:margin), fresh(:rows), fresh(:effect), fresh(:input)
            budget = _brm_parent_budget(parent_statements, spec.id, parent_scope)
            include = _brm_included_components(budget)
            isempty(include) || push!(budgets, (; target, spec.id, include))
            statement = _brm_parent_sd_statement(sd_statements, target, spec.id)
            reference = isnothing(statement) ? nothing :
                _brm_hoist_parent_sd!(out, columns, statement, reads, budget, fresh;
                    loop, records, positions, keys, effect, margin, id=spec.id, df)
            # An expression gets a name, so its value is an output of the member.
            if !(reference isa Union{Nothing,Symbol})
                name = fresh(:reference)
                push!(declarations, Expr(:(=), name, reference))
                reference = name
            end
            scaled(draws) = isnothing(reference) ? draws : :($draws .* $reference)
            columns[group] = reduce(vcat, slices)
            isnothing(group_sources) || (group_sources[group] = source)
            columns[margin] = _BRMMemberCodes(reduce(vcat, [fill(i, length(x)) for (i,x) in enumerate(slices)]),
                fresh(:members), loop.target, keys[positions], target, effect, spec.id, reference)
            ends = cumsum(length.(slices))
            columns[rows] = [collect(stop-length(x)+1:stop) for (stop,x) in zip(ends,slices)]
            push!(out, :($effect ~ 0 + (0 + $margin | $(spec.id) | $group)))
            if predictor
                member_rows = fresh(:input_rows)
                append!(ports, (port, member_rows))
                append!(arguments, (effect, :($rows[$index])))
                push!(summands, :(offset($(scaled(:($port[$member_rows]))))))
            else
                push!(ports, port)
                push!(arguments, :($effect[$rows[$index]]))
                push!(summands, scaled(port))
            end
        end
        if predictor
            push!(declarations, Expr(:call, :~, lhs, Expr(:call, :+, local_terms..., summands...)))
        else
            value = length(summands) == 1 ? only(summands) : Expr(:call, :+, summands...)
            push!(declarations, Expr(:(=), target, value))
        end
    end
    _brm_check_parent_sds(sd_statements, margins)
    declarations, ports, arguments, budgets
end

# The components a block-wide budget allocates beside its margins, as authored:
# `include=:population` or `include=(:population, :contrasts)`.
function _brm_included_components(budget)
    isnothing(budget) && return ()
    include = get(budget, :include, nothing)
    names = Meta.isexpr(include, (:tuple, :vect)) ? include.args : (include,)
    Tuple(x.value for x in names if x isa QuoteNode && x.value isa Symbol && x.value !== :ranef)
end

# `include=` allocates the population coefficients of every predictor in the
# block. A member samples its coefficients itself, and the parent's shares do not
# reach them, so a member that has some is refused instead of being left out of
# the budget it was asked to join. `axis.budgets` lists the member predictors in
# a block with such a budget; structured and group-level terms are not part of it.
function _brm_check_member_budgets(axis, component, call)
    isempty(axis.budgets) && return nothing
    instance = _brm_coefficient_formula(_brm_component_instance(component, call))
    for (; target, id, include) in axis.budgets
        layout = _sb_coefficient_layout(instance, target)
        isnothing(layout) && continue
        labels = Symbol[]
        :population in include && append!(labels,
            (c.label for c in layout.columns if c.label !== :Intercept))
        :contrasts in include && append!(labels, (e.address for e in layout.cats))
        isempty(labels) || throw(ArgumentError(
            "the parent's `sd(:, $id) ~ r2d2(...; include=...)` allocates the population " *
            "coefficients of every predictor in `|$id|`, but the members of " *
            "`$(axis.collection)` sample the coefficients of `$target` " *
            "($(join(("`$label`" for label in labels), ", "))) themselves, where the " *
            "parent's shares do not reach them. Drop `include=`, or move those terms to a " *
            "member predictor without `parentblock(:$id)`"))
    end
    nothing
end

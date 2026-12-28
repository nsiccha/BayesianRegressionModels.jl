# src/rk_adaptive_population.jl — population-coefficient cells of an RKBRMI
# (snag adaptive-centrin-fe1c24fa; the SBBRMI rule and its block form are in
# src/adaptive_population_centering.jl).
#
# RK writes each coefficient's prior into its retained program, so the cells
# are read from there:
#
# - `pop_<lp> ~ brm_population_effects(X, ncoef, loc, scale)`, whose definition
#   draws `beta_pop[1:ncoef] .~ Normal.(loc, scale)`: coefficient `j` is
#   `pop_<lp>.beta_pop.<j>`, compiled centred, with location `loc[j]` and scale
#   `scale[j]` (one value for all coefficients, or a vector). The whole-predictor
#   R2D2 scale is written out there as
#   `tau * sqrt((phi[k] * R2) / <x>_fit_var)`.
# - `<lp>_<coef> ~ brm_horseshoe(tau, ...)`, whose definition draws `lambda` and
#   `raw` and returns `raw * lambda * <factors>`: the cell is `<lhs>.raw`,
#   compiled non-centred, with scale `lambda * <factors>`.
#
# A scale compiles through the same `_AdaptiveLogScale` compiler as on SBBRMI,
# reading RK's layout (`_RKScaleContext`): a scalar coordinate under `exp` is a
# log scale, one under `logistic` on (0, 1) a unit-interval value, one with
# other non-negative bounds a bounded value, a `simplex` entry a Dirichlet share,
# and a bound data value or a program assignment of one a constant.

struct _RKScaleContext
    pos::Dict{String,Int}
    transforms::Vector{Symbol}
    bounds::Vector{Union{Nothing,Tuple{Float64,Float64}}}
    assignments::Dict{Symbol,Any}
    values::Dict{Symbol,Any}
    ambiguous::Set{Symbol}
end

# A bound data scalar or vector named `sym`, or `nothing`.
_rk_scale_value(ctx::_RKScaleContext, sym::Symbol) = get(ctx.values, sym, nothing)

function _rk_scale_atom!(acc, i, w, ctx, owner, name)
    b = ctx.bounds[i]
    isnothing(b) && _adaptive_r2d2_refuse(owner, name,
        "RK samples `$name` under the transform `$(repr(ctx.transforms[i]))`, not " *
        "as a positive scale")
    lower, upper = b
    lower >= 0 || _adaptive_r2d2_refuse(owner, name,
        "`$name` has bounds ($lower, $upper); only a non-negative lower bound keeps " *
        "it positive")
    if b == (0.0, Inf)
        acc.linear[i] = get(acc.linear, i, 0.0) + w
    elseif b == (0.0, 1.0)
        a, c = get(acc.unit, i, (0.0, 0.0))
        acc.unit[i] = (a + w, c)
    else
        key = (i, lower, upper)
        acc.bounded[key] = get(acc.bounded, key, 0.0) + w
    end
    acc
end

function _adaptive_log_symbol!(acc, sym::Symbol, w, ctx::_RKScaleContext, owner, depth)
    sym in ctx.ambiguous && _adaptive_r2d2_refuse(owner, sym,
        "`$sym` is assigned more than once in the RK program")
    i = get(ctx.pos, String(sym), 0)
    i == 0 || return _rk_scale_atom!(acc, i, w, ctx, owner, sym)
    v = _rk_scale_value(ctx, sym)
    v isa Real && return _adaptive_log_form!(acc, v, w, ctx, owner, depth)
    _adaptive_r2d2_refuse(owner, sym,
        "`$sym` is neither a bound data scalar, a program assignment, nor a sampled scalar")
end

function _adaptive_log_entry!(acc, v, j, w, ctx::_RKScaleContext, owner)
    expr = :($v[$j])
    v isa Symbol && j isa Integer && j >= 1 || _adaptive_r2d2_refuse(owner, expr,
        "only a literal index into a named vector is supported")
    first_share = get(ctx.pos, "$v.1", 0)
    if first_share != 0 && ctx.transforms[first_share] === :simplex
        coords = Int[]
        while (i = get(ctx.pos, "$v.$(length(coords) + 1)", 0)) != 0
            ctx.transforms[i] === :simplex || _adaptive_r2d2_refuse(owner, expr,
                "`$v` mixes simplex and other coordinates")
            push!(coords, i)
        end
        j <= length(coords) + 1 || _adaptive_r2d2_refuse(owner, expr,
            "simplex `$v` has $(length(coords) + 1) entries")
        key = (coords, Int(j))
        acc.simplex[key] = get(acc.simplex, key, 0.0) + w
        return acc
    end
    i = get(ctx.pos, "$v.$j", 0)
    i == 0 || return _rk_scale_atom!(acc, i, w, ctx, owner, expr)
    data = _rk_scale_value(ctx, v)
    data isa AbstractVector{<:Real} && j <= length(data) &&
        return _adaptive_log_form!(acc, data[j], w, ctx, owner, 0)
    _adaptive_r2d2_refuse(owner, expr, "`$v` is not a sampled or bound vector")
end

function _adaptive_log1m!(acc, one_, s, w, ctx::_RKScaleContext, owner)
    expr = :($one_ - $s)
    one_ isa Real && one_ == 1 && s isa Symbol || _adaptive_r2d2_refuse(owner, expr,
        "only `1 - R2` subtracts")
    i = get(ctx.pos, String(s), 0)
    i != 0 && ctx.bounds[i] == (0.0, 1.0) || _adaptive_r2d2_refuse(owner, expr,
        "`$s` is not a sampled unit-interval scalar")
    a, c = get(acc.unit, i, (0.0, 0.0))
    acc.unit[i] = (a, c + w)
    acc
end

# The retained program's definitions by name: `(parameters, body statements)`.
# A statistical value is a `ReactiveKernels.@kernel` definition.
function _rk_population_definitions(emitted)
    out = Dict{Symbol,Tuple{Vector{Symbol},Vector{Any}}}()
    for d in emitted.defs
        d = _rk_definition_body(d)
        Meta.isexpr(d, (:(=), :function), 2) && Meta.isexpr(d.args[1], :call) || continue
        signature = d.args[1]
        signature.args[1] isa Symbol && all(a -> a isa Symbol, signature.args[2:end]) ||
            continue
        body = d.args[2]
        statements = Meta.isexpr(body, :block) ?
            Any[s for s in body.args if !(s isa LineNumberNode)] : Any[body]
        out[signature.args[1]] = (Symbol[a for a in signature.args[2:end]], statements)
    end
    out
end

# `(loc, scale)` parameters of a definition drawing `beta_pop[1:ncoef] .~
# Normal.(loc, scale)`, with `ncoef` its second parameter, or `nothing`.
function _rk_population_normal_roles(parameters, statements)
    length(parameters) >= 2 || return nothing
    for s in statements
        Meta.isexpr(s, :call, 3) && s.args[1] === :.~ || continue
        lhs, law = s.args[2], s.args[3]
        lhs == Expr(:ref, :beta_pop, Expr(:call, :(:), 1, parameters[2])) || continue
        Meta.isexpr(law, :., 2) && law.args[1] === :Normal &&
            Meta.isexpr(law.args[2], :tuple, 2) || return nothing
        loc, scale = law.args[2].args
        loc in parameters && scale in parameters || return nothing
        return (loc, scale)
    end
    nothing
end

# The factors besides `raw` and `lambda` of a Horseshoe definition's return
# `raw * lambda * <factors>`, or `nothing` when the definition is not one.
function _rk_population_horseshoe_factors(parameters, statements)
    draws = Set{Symbol}(s.args[2] for s in statements
                        if Meta.isexpr(s, :call, 3) && s.args[1] === :~ &&
                           s.args[2] isa Symbol)
    :raw in draws && :lambda in draws || return nothing
    returned = [s.args[1] for s in statements if Meta.isexpr(s, :return, 1)]
    length(returned) == 1 && Meta.isexpr(only(returned), :call) &&
        only(returned).args[1] === :* || return nothing
    factors = only(returned).args[2:end]
    count(==(:raw), factors) == 1 && count(==(:lambda), factors) == 1 || return nothing
    Any[f for f in factors if f !== :raw]
end

_rk_substitute(x, map) = x isa Symbol ? get(map, x, x) :
    x isa Expr ? Expr(x.head, Any[_rk_substitute(a, map) for a in x.args]...) : x

struct _RKScaleSource
    ctx::_RKScaleContext
    definitions::Dict{Symbol,Tuple{Vector{Symbol},Vector{Any}}}
end

# Intern each operation by its resolved operands. A child in a key is a node
# (identity comparison), never a copy of the child's expression tree. Keep the
# original spelling for diagnostics, even for an exponentially shared expression.
mutable struct _RKScaleNode
    source::Expr
    expression::Expr
    weight::Union{Nothing,Float64}
end
Base.show(io::IO, node::_RKScaleNode) = Base.show_unquoted(io, node.source)

# Read only the dependencies of this scale. A call gets its own local bindings,
# but two calls with the same arguments share their result. Check recursion by
# callee, not by arguments: a recursive call can change them on every step.
function _rk_scale_graph(scale, source, owner)
    (; ctx, definitions) = source
    nodes = _RKScaleNode[]
    cache = Dict{Any,Any}()
    active = Set{Symbol}()
    function resolve(x, locals)
        if x isa Symbol
            haskey(locals, x) && return locals[x]
            haskey(ctx.assignments, x) || return x
            (haskey(ctx.pos, String(x)) || haskey(ctx.values, x)) && return x
            x in ctx.ambiguous && _adaptive_r2d2_refuse(owner, x, "it is assigned more than once")
            haskey(cache, x) && return cache[x]
            x in active && _adaptive_r2d2_refuse(owner, x, "its assignment is cyclic")
            push!(active, x)
            value = resolve(ctx.assignments[x], (;))
            delete!(active, x)
            return cache[x] = value
        end
        x isa Expr || return x
        call = Meta.isexpr(x, :call)
        call && isempty(x.args) && _adaptive_r2d2_refuse(owner, x, "the call has no callee")
        args = Any[call && i == 1 ? a : resolve(a, locals) for (i, a) in pairs(x.args)]
        key = Expr(x.head, args...)
        haskey(cache, key) && return cache[key]
        if call && first(args) isa Symbol && haskey(definitions, first(args))
            name = first(args)
            parameters, body = definitions[name]
            length(parameters) == length(args) - 1 && allunique(parameters) ||
                _adaptive_r2d2_refuse(owner, x, "the arguments do not match helper `$name`")
            name in active && _adaptive_r2d2_refuse(owner, x, "helper `$name` is recursive")
            push!(active, name)
            bindings = Dict{Symbol,Any}(zip(parameters, args[2:end]))
            for (i, s) in pairs(body)
                if i < length(body) && Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol
                    bindings[first(s.args)] = resolve(last(s.args), bindings)
                elseif i == length(body) && Meta.isexpr(s, :return, 1)
                    value = resolve(only(s.args), bindings)
                    delete!(active, name)
                    return cache[key] = value
                else
                    break
                end
            end
            _adaptive_r2d2_refuse(owner, x,
                "helper `$name` must have only local assignments followed by one return")
        end
        node = _RKScaleNode(x, key, nothing)
        push!(nodes, node)
        cache[key] = node
    end
    root = resolve(scale, (;))
    (; root, nodes)
end

# The log compiler distributes a weight to each operand. Resolve a shared
# operand once, after all its users have contributed. A net weight of zero
# still needs validation, unlike a local that the result never reads.
function _adaptive_log_form!(acc, node::_RKScaleNode, w, ctx::_RKScaleContext, owner, depth)
    node.weight = something(node.weight, 0.0) + w
    acc
end

function _adaptive_log_form!(acc, scale, w, source::_RKScaleSource, owner, depth)
    ctx = source.ctx
    if scale isa Real || (scale isa Symbol && !haskey(ctx.assignments, scale))
        return _adaptive_log_form!(acc, scale, w, ctx, owner, depth)
    end
    graph = _rk_scale_graph(scale, source, owner)
    _adaptive_log_form!(acc, graph.root, w, ctx, owner, depth)
    for node in Iterators.reverse(graph.nodes)
        isnothing(node.weight) && continue
        _adaptive_log_form!(acc, node.expression, node.weight, ctx, owner, depth)
    end
    acc
end

# Coefficient `j` of `n`'s entry of an RK prior argument: a scalar for every
# coefficient, entry `j` of a vector literal or bound data vector, or entry `j`
# of an assignment to a vector literal.
function _rk_population_entry(ctx::_RKScaleContext, value, j, n)
    value isa Real && return value
    if Meta.isexpr(value, :vect)
        length(value.args) == n || return _AdaptivePopulationSkip(:shape)
        return value.args[j]
    end
    value isa Symbol || return value
    v = _rk_scale_value(ctx, value)
    v isa Real && return v
    v isa AbstractVector{<:Real} && return length(v) == n ? v[j] :
        _AdaptivePopulationSkip(:shape)
    rhs = get(ctx.assignments, value, nothing)
    Meta.isexpr(rhs, :vect) && return _rk_population_entry(ctx, rhs, j, n)
    value
end

function _rk_scale_context(rk::RKBRMI, pos, transforms, bounds)
    plan = _rk_regression(rk.plan)
    emitted = _rk_retained_program(rk)
    assignments = Dict{Symbol,Any}()
    ambiguous = Set{Symbol}()
    calls = Dict{Symbol,Expr}()
    broadcasts = Dict{Symbol,Expr}()
    for s in emitted.main.args
        s isa LineNumberNode && continue
        s = _brm_undoc(s)
        if Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol
            haskey(assignments, s.args[1]) && push!(ambiguous, s.args[1])
            assignments[s.args[1]] = s.args[2]
        elseif Meta.isexpr(s, :call, 3) && s.args[1] === :~ && s.args[2] isa Symbol &&
                Meta.isexpr(s.args[3], :call)
            calls[s.args[2]] = s.args[3]
        elseif Meta.isexpr(s, :call, 3) && s.args[1] === :.~ &&
                Meta.isexpr(s.args[2], :ref) && s.args[2].args[1] isa Symbol
            broadcasts[s.args[2].args[1]] = s.args[3]
        end
    end
    values = Dict{Symbol,Any}(pairs(rk_bound_data(rk)))
    for (k, v) in plan.columns
        haskey(values, k) || (values[k] = v)
    end
    definitions = _rk_population_definitions(emitted)
    ctx = _RKScaleContext(pos, transforms, bounds, assignments, values, ambiguous)
    (; plan, source=_RKScaleSource(ctx, definitions), calls, broadcasts)
end

"""
    _rk_adaptive_population_cells(rk::RKBRMI, layout) -> (; blocks, unsupported, constants)

The population-coefficient cells of an `RKBRMI` over `layout` (an
`_RKAdaptiveLayout`), the RK counterpart of
[`_adaptive_population_cells`](@ref) with the same block form and the same
rules: a coefficient whose prior scale compiles to a constant gets no cell and
is listed in `constants` with its `coordinate`, `location` and `log_scale`, and
one whose prior does not compile is listed in `unsupported` with its
`coordinate` and keeps its emitted frame. RK's plan terms say where each coefficient is drawn: in its
predictor's population component (an intercept or numeric column), as a factor
block `<lp>_<term>[...] .~ Normal.(loc, scale)` (one coefficient per level
column), as its own `<lp>_<term> ~ Normal(loc, scale)`, or in a Horseshoe block
`<lp>_<term> ~ brm_horseshoe(...)`. Coefficients of a design several predictors
share are drawn as one joint block only under literal priors, which give no
cell.
"""
function _rk_adaptive_population_cells(rk::RKBRMI, layout)
    blocks = R2D2AdaptiveCenteringBlock[]
    unsupported = NamedTuple[]
    constants = NamedTuple[]
    (; plan, source, calls, broadcasts) =
        _rk_scale_context(rk, layout.pos, layout.transforms, layout.bounds)
    (; ctx, definitions) = source
    scalar(name) = (i = get(layout.pos, String(name), 0);
                    i != 0 && layout.transforms[i] === :identity ? i : 0)
    for predictor in _brm_statements(plan.predictors)
        logical = predictor.name
        coefficient(term) = Symbol(logical, "_", term.addressee)
        own(term) = haskey(calls, coefficient(term))
        # The population component's coefficients, in its design's column order.
        component = [t for t in predictor.terms
                     if t.kind in (:intercept, :continuous) && !own(t)]
        lhs = Symbol(:pop_, _rk_ast_linked_target(predictor))
        call = get(calls, lhs, nothing)
        if !isempty(component) && !isnothing(call) && haskey(definitions, call.args[1])
            parameters, statements = definitions[call.args[1]]
            roles = _rk_population_normal_roles(parameters, statements)
            n = length(call.args) >= 3 ? call.args[3] : nothing
            carrier = Symbol(lhs, ".beta_pop")
            if !isnothing(roles) && length(call.args) - 1 == length(parameters) &&
                    n == length(component) && scalar("$carrier.$n") != 0 &&
                    !haskey(layout.pos, "$carrier.$(n + 1)")
                argument = Dict(zip(parameters, call.args[2:end]))
                loc_arg, scale_arg = argument[roles[1]], argument[roles[2]]
                for (j, term) in enumerate(component)
                    coordinate = scalar("$carrier.$j")
                    coordinate == 0 && continue
                    _rk_population_cell!(blocks, unsupported, constants, source, logical,
                        term.addressee, carrier, coordinate,
                        _rk_population_entry(ctx, loc_arg, j, n),
                        _rk_population_entry(ctx, scale_arg, j, n), scale_arg)
                end
            end
        end
        for term in predictor.terms
            name = coefficient(term)
            if term.kind === :factor && haskey(broadcasts, name)
                law = broadcasts[name]
                labels = get(term.options, :labels, ())
                n = length(labels)
                Meta.isexpr(law, :., 2) && law.args[1] === :Normal &&
                    Meta.isexpr(law.args[2], :tuple, 2) && n > 0 &&
                    scalar("$name.$n") != 0 && !haskey(layout.pos, "$name.$(n + 1)") ||
                    continue
                loc_arg, scale_arg = law.args[2].args
                for (j, label) in enumerate(labels)
                    _rk_population_cell!(blocks, unsupported, constants, source, logical,
                        label, name,
                        scalar("$name.$j"), _rk_population_entry(ctx, loc_arg, j, n),
                        _rk_population_entry(ctx, scale_arg, j, n), scale_arg)
                end
            elseif haskey(calls, name)
                law = calls[name]
                if law.args[1] === :Normal && length(law.args) == 3
                    coordinate = scalar(name)
                    coordinate == 0 || _rk_population_cell!(blocks, unsupported,
                        constants, source, logical, term.addressee, name, coordinate,
                        law.args[2], law.args[3])
                elseif haskey(definitions, law.args[1])
                    _rk_horseshoe_cell!(blocks, unsupported, source,
                        definitions[law.args[1]], law, logical, term.addressee, name,
                        scalar)
                end
            end
        end
    end
    (; blocks, unsupported, constants)
end

# The cell of a Horseshoe coefficient `name ~ f(args...)`: its standardized draw
# `name.raw`, compiled non-centred, over the scale `name.lambda * <factors>`.
function _rk_horseshoe_cell!(blocks, unsupported, source, (parameters, statements), call,
                             logical, label, name, scalar)
    factors = _rk_population_horseshoe_factors(parameters, statements)
    isnothing(factors) && return nothing
    length(call.args) - 1 == length(parameters) || return nothing
    raw = scalar("$name.raw")
    raw == 0 && return nothing
    substitution = Dict{Symbol,Any}(zip(parameters, call.args[2:end]))
    substitution[:lambda] = Symbol(name, ".lambda")
    scale = Expr(:call, :*, (_rk_substitute(f, substitution) for f in factors)...)
    program = try
        _adaptive_log_scale_program(scale, source, Symbol(logical, :., label))
    catch err
        err isa _AdaptiveScaleRefusal || rethrow()
        push!(unsupported, (; predictor=logical, coefficient=label, coordinate=raw,
                            reason=_adaptive_scale_refusal_reason(err)))
        return nothing
    end
    push!(blocks, _adaptive_population_block(logical, label, Symbol(name, ".raw"), raw,
                                             0.0, 0.0, program))
    nothing
end

function _rk_population_cell!(blocks, unsupported, constants, source, logical, label,
                              carrier, coordinate, loc, scale, scale_arg=scale)
    refuse(reason) = (push!(unsupported, (; predictor=logical, coefficient=label,
                                          coordinate, reason)); nothing)
    scale isa _AdaptivePopulationSkip && return refuse(
        "its prior scale `$scale_arg` is not one expression per coefficient")
    program = try
        _adaptive_log_scale_program(scale, source, Symbol(logical, :., label))
    catch err
        err isa _AdaptiveScaleRefusal || rethrow()
        return refuse(_adaptive_scale_refusal_reason(err))
    end
    loc = loc isa Symbol ? _rk_scale_value(source.ctx, loc) : loc
    constant = loc isa Real && isfinite(loc)
    if isempty(_adaptive_scale_coordinates(program))
        # No cell: a control would only rescale the draw.
        constant && isfinite(program.constant) && push!(constants, (; predictor=logical,
            coefficient=label, coordinate, location=Float64(loc),
            log_scale=program.constant))
        return nothing
    end
    constant || return refuse(
        "its prior location `$loc` is not a constant")
    push!(blocks, _adaptive_population_block(logical, label, carrier, coordinate,
                                             1.0, loc, program))
    nothing
end

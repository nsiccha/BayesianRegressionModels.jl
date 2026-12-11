# Comprehensions and generators in model-scope value expressions.
#
#     dg[1:n] .~ Normal.(0, 1)
#     lo[1:m] .~ Normal.(0, 1)
#     A = [i == j ? exp(dg[i]) : i > j ? lo[pos[i, j]] : 0.0 for i in 1:n, j in 1:n]
#
# is Julia, with Julia's value, as an `@plate` cell body is. `@brm` keeps the
# expression verbatim in an `ExprColumn(_brm_comprehension, body, reads...)`
# (macro.jl `_brm_comprehension_column`): `body` is the authored expression as
# a lambda over the names it reads from the model, and `reads` are their
# columns, so the dependency order, the data a backend binds and the length
# probe see them like any other read. RKBRMI emits the expression into the
# model's program with those names as the program spells them; RKPPL runs it in
# the generated kernel and differentiates it with the rest of the model.
# Stan's model scope has no comprehension, so SBBRMI refuses it by name.

_brm_comprehension_formals(lambda::Expr) = Tuple(lambda.args[1].args)
_brm_comprehension_expr(body::_BRMInlineBody) = _brm_inline_expr(body).args[2]

# The comprehension's value at concrete values of its reads (the length probe,
# `_brm_eval_prepared_expr`). The builder interpreter evaluates it, so no method
# is defined and nothing is compiled per model.
function _brm_comprehension(body::_BRMInlineBody, values...)
    lambda = _brm_inline_expr(body)
    scope = _BRMScope(_brm_inline_scope(body))
    for (formal, value) in zip(_brm_comprehension_formals(lambda), values)
        scope.vars[formal] = value
    end
    _brm_interpret(lambda.args[2], scope)
end

# The length probe fills sampled values with placeholders at their declared
# shapes and evaluates the comprehension on them, as it evaluates a call.
_brm_probe_call(f::typeof(_brm_comprehension), args, _kwargs) = f(args...)

# Every read is a whole value: the comprehension indexes it itself, so a data
# matrix is not one row per observation and the result is not row-aligned.
_brm_comprehension_read(read::NamedColumn, _axes) = _BRMPreparedRef(name(read), :whole)
_brm_comprehension_read(read, axes) = _brm_prepare_expr(read, axes)
function _brm_prepare_call_expr(callable::typeof(_brm_comprehension), expression, axes)
    body, reads... = getargs(expression)
    _BRMPreparedExpr(callable,
        (body, map(read -> _brm_comprehension_read(read, axes), reads)...), (;))
end

# RKBRMI: the authored expression, its calls bound as in a `do` body, its reads
# spelled as the program spells them, and its comprehensions and
# generator-consuming calls written as module calls. Its arithmetic is Julia's,
# not a Stan cell's.
function _rk_value_expr!(bindings, expression::_BRMPreparedExpr{typeof(_brm_comprehension)},
        taken)
    body = first(expression.args)
    lambda = _brm_inline_expr(body)
    renamed = Dict{Symbol,Any}()
    for (formal, read) in zip(_brm_comprehension_formals(lambda), Base.tail(expression.args))
        value = _rk_value_expr!(bindings, read, taken)
        value === formal || (renamed[formal] = value)
    end
    scope = _brm_inline_scope(body)
    bound = _rk_kernel_bind_calls(lambda.args[2], scope, bindings, taken; julia=true)
    _brm_julia_calls(_brm_substitute_free(bound, renamed), scope)
end

# RKPPL runs a module call, one whose callee is a `GlobalRef`, as Julia in the
# generated kernel, and a generator in its arguments binds its own names there
# (rkppl-use, module calls). It takes no comprehension as a value and reads a
# bare `sum` in its own vocabulary, which has no generator. So a comprehension
# is the module call `Base.collect(generator)` (`T[…]` is `Base.collect(T, …)`):
# the same value and element type. A call that consumes a generator,
# `sum(exp(d[k]) for k in 1:n)`, calls its binding in the model's module.
_brm_julia_calls(x, _scope) = x
function _brm_julia_calls(x::Expr, scope)
    args = Any[_brm_julia_calls(arg, scope) for arg in x.args]
    collect = GlobalRef(Base, :collect)
    Meta.isexpr(x, :comprehension, 1) && return Expr(:call, collect, only(args))
    Meta.isexpr(x, :typed_comprehension, 2) && return Expr(:call, collect, args...)
    callee = Meta.isexpr(x, :call) ? first(args) : nothing
    if callee isa Symbol && isdefined(scope, callee) && any(_brm_is_generator, args[2:end])
        args[1] = GlobalRef(Base.binding_module(scope, callee), callee)
    end
    Expr(x.head, args...)
end

# Replace the free names of an expression, keeping Julia's scoping: a name a
# generator or lambda binds is its own below that binding. Call heads, keyword
# names and field names are not reads.
_brm_substitute_free(x, _values) = x
_brm_substitute_free(x::Symbol, values) = get(values, x, x)
function _brm_substitute_free(x::Expr, values)
    isempty(values) && return x
    sub(a) = _brm_substitute_free(a, values)
    if Meta.isexpr(x, :->)
        inner = _brm_unbind(values, _brm_bound_symbols!(Set{Symbol}(), x.args[1]))
        return Expr(:->, x.args[1], _brm_substitute_free(x.args[2], inner))
    elseif Meta.isexpr(x, :generator)
        inner = values
        function specification(spec)
            if Meta.isexpr(spec, :(=), 2)
                source = _brm_substitute_free(spec.args[2], inner)
                inner = _brm_unbind(inner, _brm_bound_symbols!(Set{Symbol}(), spec.args[1]))
                return Expr(:(=), spec.args[1], source)
            elseif Meta.isexpr(spec, :filter)
                specs = map(specification, spec.args[2:end])
                return Expr(:filter, _brm_substitute_free(first(spec.args), inner), specs...)
            end
            _brm_substitute_free(spec, inner)
        end
        specs = map(specification, x.args[2:end])
        return Expr(:generator, _brm_substitute_free(first(x.args), inner), specs...)
    elseif Meta.isexpr(x, :kw, 2)
        return Expr(:kw, x.args[1], sub(x.args[2]))
    elseif _brm_is_broadcast_call(x)
        return Expr(:., x.args[1], sub(x.args[2]))
    elseif Meta.isexpr(x, :.)
        return Expr(:., sub(x.args[1]), x.args[2:end]...)
    elseif Meta.isexpr(x, (:call, :macrocall))
        return Expr(x.head, x.args[1], map(sub, x.args[2:end])...)
    end
    Expr(x.head, map(sub, x.args)...)
end
_brm_unbind(values, names) = isempty(names) ? values :
    filter(pair -> !(first(pair) in names), values)

# SBBRMI: a SLIC model block states no comprehension (StanBlocks admits them
# only in a `@deffun` body).
_sb_scalar_expr(x::ExprColumn{typeof(_brm_comprehension)}, _data) = error(
    "SBBRMI: the model-scope comprehension or generator `$x` has no Stan form: StanBlocks " *
    "admits comprehensions only inside a `@deffun` body. Compute the value with " *
    "a function that has a StanBlocks `@deffun` method and call it (`A = f(...)`), " *
    "or use RKBRMI, which evaluates the comprehension as Julia.")

# Printed as written.
Base.show(io::IO, x::ExprColumn{typeof(_brm_comprehension)}) =
    print(io, _brm_comprehension_expr(first(getargs(x))))

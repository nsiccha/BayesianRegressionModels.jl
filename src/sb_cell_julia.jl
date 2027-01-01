# ---- Julia-first kernel cells on StanBlocks ---------------------------------
#
# A kernel cell (`@plate for`, or the deprecated `kernel(...) do`) is ordinary
# Julia source. RKBRMI evaluates it as written. StanBlocks traces most of the
# same source unchanged: operators, dotted broadcasts, indexing, and every
# function whose Stan builtin shares its Julia name (`exp`, `log`, `sum`,
# `abs2.`, ...). This pass supplies the SB backend's remaining Stan spellings:
#
# - a deterministic call whose Julia callable is a differently named Stan
#   builtin, or a same-named one StanBlocks does not bind (`logistic` ->
#   `inv_logit`, LogExpFunctions' `logit` -> `logit`, `normcdf` -> `Phi`, `cumsum` ->
#   `cumulative_sum`, `fill`/`zeros`/`ones` -> `rep_vector`/`rep_matrix`,
#   `vcat` -> `append_row`, ...);
# - distribution statistics over an explicit constructor (`mean`/`var` of
#   lower-truncated LogNormal, and its separate `logcdf`/`logccdf`), using the numerical
#   primitives in StanBlocks (`sb_distribution_statistics.jl`);
# - an observation constructor from Distributions (`y ~ Normal(mu, s)`),
#   through the `_sb_stan_distribution_call` table the top-level likelihoods
#   use, also as the family of `censored`/`truncated`/`interval_censored`/
#   `weighted`.
#
# A call is matched by the callable the cell's own module binds, never by its
# spelling, so a caller function that happens to be named `logistic` is left
# to StanBlocks. Everything else passes through unchanged: StanBlocks
# spellings keep their current Stan source, and a caller helper resolves to the
# `@deffun` of the same name, whose Julia methods are what RKBRMI calls.
#
# A model-scope expression (`u = vcat(a, b)`, a likelihood argument) holds the
# callable `@brm` evaluated, and `_sb_scalar_expr` spells it through the same
# `_sb_julia_stan_call` table.

# The plate slices each positional once. An integer vector therefore binds
# a scalar index, while a vector of index vectors still binds a vector.
# Use the final parameter names: a slice can be aliased when the cell also
# reads the whole input, and grouping introduces its own row parameters.
# A component the cell calls reads the enclosing model's scalar data
# (`captures`) and leaves the data its own body owns in that model's `data`,
# named after the `plate` (`_sb_component_cell_call`).
struct _SBCellScope
    mod::Module
    integer_params::Set{Symbol}
    data::Dict{Symbol,Any}
    captures::Dict{Symbol,Any}
    plate::Symbol
    # What the cell reads by name from outside it: plate outputs, and data vectors,
    # whose index Stan reads as Julia does. `written`: the arrays it fills by index.
    outputs::Set{Symbol}
    vectors::Set{Symbol}
    written::Set{Symbol}
    # The names of true/false vectors that Stan stores as numbers, and what each name
    # holds of true/false values (`_sb_flags`).
    masks::Set{Symbol}
    flags::Dict{Symbol,Any}
    # Whether each of the cell's own names holds one number (`_sb_is_one_number`).
    single::Dict{Symbol,Bool}
    # The types that each of the cell's own names can have in Julia (`_sb_kinds`).
    kinds::Dict{Symbol,Any}
    # The cell's own names, among `outputs`, for the cells that a component's plate filled.
    returned::Set{Symbol}
end
function _SBCellScope(mod, data, names, params, plate, cell)
    indices = Set{Symbol}(param for (key, param) in zip(names, params)
        if get(data, key, nothing) isa AbstractVector{<:Integer})
    captured = _brm_operation_references!(Set{Symbol}(), cell)
    flags = _sb_cell_flags(captured, names, params, data)
    scope = _SBCellScope(mod, indices, data, _sb_cell_scalar_captures(data, cell), plate,
        filter(key -> _sb_names_plate_output(key, data), captured),
        filter(key -> get(data, key, nothing) isa AbstractVector, captured),
        _sb_cell_written!(Set{Symbol}(), cell),
        Set{Symbol}(name for (name, held) in flags
            if _sb_is_mask(held) && (name in params || isnothing(_sb_data_flags(get(data, name, nothing))))), flags,
        _sb_cell_singles(names, params, data), _sb_cell_kinds(names, params, data), Set{Symbol}())
    _sb_name_ahead!(scope, cell)
end
# What the names a cell reads hold of true/false values. A parameter is one cell's part.
function _sb_cell_flags(captured, names, params, data)
    flags = Dict{Symbol,Any}(key => _sb_name_flags(key, data) for key in captured)
    for (key, param) in zip(names, params)
        flags[param] = _sb_part_flags(_sb_name_flags(key, data))
    end
    filter!(entry -> !isnothing(last(entry)), flags)
end
# The types of one cell's part of each input (`_sb_kinds`). `data` has a grouped input by
# cell, under a name of its own, and can hold another type than the model's column.
_sb_cell_kinds(names, params, data) = Dict{Symbol,Any}(
    param => _sb_part_kinds(_sb_name_kinds(key, data)) for (key, param) in zip(names, params))
function _sb_name_kinds(key, data)
    names = _sb_flag_names()
    isnothing(names) || !haskey(names.declared, key) ? (haskey(data, key) ? _sb_data_kinds(data[key]) : _SB_KINDS) :
        _sb_kinds(names.declared[key])
end
# The model's definition comes first: the build stores a true/false response as numbers.
# In a component the data can be its input.
function _sb_name_flags(key, data)
    held = _sb_named_flags(key)
    isnothing(held) ? _sb_data_flags(get(data, key, nothing)) : held
end
function _sb_names_plate_output(key, data)
    key in get(data, _SB_KERNEL_OUTPUT_READS_KEY, ()) && return true
    values = get(data, _SB_CELL_FORMULA_BINDINGS_KEY, nothing)
    values !== nothing && haskey(values, key) && _sb_plate_output(values[key], data)
end
_sb_cell_written!(written, @nospecialize(_x)) = written
_sb_cell_written!(written, x::_BRMInlineBody) = _sb_cell_written!(written, _brm_inline_expr(x))
function _sb_cell_written!(written, x::Expr)
    target = Meta.isexpr(x, :(=), 2) ? x.args[1] : isxcall(x, :~) ? x.args[2] : nothing
    Meta.isexpr(target, :ref) && target.args[1] isa Symbol && push!(written, target.args[1])
    foreach(arg -> _sb_cell_written!(written, arg), x.args)
    written
end

# The scalar data fields and resolved constants the cell reads by name, as
# `_rk_cell_scalar_captures` gives them to RKBRMI's component cells: a declared
# length or a data-only argument is computed from their values.
function _sb_cell_scalar_captures(data, cell)
    captures = Dict{Symbol,Any}()
    for key in _brm_operation_references!(Set{Symbol}(), cell)
        haskey(data, key) || continue
        column = NamedColumn(key, DataColumn(data[key]))
        _brm_data_scalar_name(column) === nothing || (captures[key] = column)
    end
    captures
end
_sb_cell_scalar_index(index, scope) = index isa Integer || Meta.isexpr(index, :brm_plate_index)
_sb_cell_scalar_index(index::Symbol, scope::_SBCellScope) = index in scope.integer_params

# The value `head` names in `scope`, or `nothing` when nothing binds it there.
# A name BRM exports that `scope` does not bind, because it only `import`s BRM
# or because two packages it `using`s export the name, is BRM's binding, as in
# a formula (`_brm_scoped_name`).
_sb_cell_binding(scope, head) = nothing
_sb_cell_binding(scope::_SBCellScope, head::Union{Symbol,Expr}) =
    _sb_cell_binding(scope.mod, head)
_sb_cell_binding(scope, component::BRMComponent) = component
# A whole-array call the cell reader marked (`_brm_julia_body`).
_sb_cell_binding(scope, call::_BRMJuliaCall) = call
_sb_cell_binding(scope::Module, head::Symbol) =
    isdefined(scope, head) ? getfield(scope, head) : _brm_export_binding(head)
_sb_cell_binding(scope, head::GlobalRef) =
    isdefined(head.mod, head.name) ? getfield(head.mod, head.name) : nothing
function _sb_cell_binding(scope::Module, head::Expr)
    Meta.isexpr(head, :., 2) && head.args[2] isa QuoteNode || return nothing
    owner = _sb_cell_binding(scope, head.args[1])
    field = head.args[2].value
    owner isa Module && field isa Symbol && isdefined(owner, field) ?
        getfield(owner, field) : nothing
end

# The Stan builtin and its operands, shared by ordinary calls, broadcasts and links.
_sb_julia_stan_builtin(callable, args) = (nothing, args)
_sb_julia_stan_builtin(::typeof(LogExpFunctions.logistic), args) = (:inv_logit, args)
# Stan's `logit` shares the Julia name, but a lowered call can carry
# LogExpFunctions' function itself (a model-scope expression, a component
# member's body), which StanBlocks cannot type; the bare name is StanBlocks'
# own builtin (snag `member-logit-cal-dda1b06a`).
_sb_julia_stan_builtin(::typeof(LogExpFunctions.logit), args) = (:logit, args)
_sb_julia_stan_builtin(::typeof(LogExpFunctions.log1pexp), args) = (:log1p_exp, args)
# log(exp(x) - exp(0)) stays finite for large finite x and accurate near zero.
_sb_julia_stan_builtin(::typeof(LogExpFunctions.logexpm1), args) =
    length(args) == 1 ? (:log_diff_exp, (only(args), 0.0)) : (nothing, args)
_sb_julia_stan_builtin(::typeof(LogExpFunctions.log1mexp), args) = (:log1m_exp, args)
_sb_julia_stan_builtin(::typeof(LogExpFunctions.logsumexp), args) = (:log_sum_exp, args)
# The standard normal CDF and its inverse, one argument each, and StatsFuns'
# location-scale forms `normcdf(mu, sigma, x)` and `norminvcdf(mu, sigma, p)`,
# which the Stan backend computes as StatsFuns does (`brm_normcdf`).
_sb_julia_stan_builtin(::typeof(StatsFuns.normcdf), args) =
    length(args) == 3 ? (brm_normcdf, args) : (:Phi, args)
_sb_julia_stan_builtin(::typeof(StatsFuns.norminvcdf), args) =
    length(args) == 3 ? (brm_norminvcdf, args) : (:inv_Phi, args)
_sb_julia_stan_builtin(::typeof(cumsum), args) = (:cumulative_sum, args)
_sb_julia_stan_builtin(::_BRMMatrixProduct, args) = (:*, args)
_sb_julia_stan_builtin(::typeof(_brm_dotted_product), args) = (:.*, args)
_sb_julia_stan_builtin(::_BRMRowScale, args) = (brm_scale_matrix_rows, args)


# The Stan call for a Julia call, or `nothing` to keep the authored call.
function _sb_julia_stan_call(callable, args)
    name, operands = _sb_julia_stan_builtin(callable, args)
    name === nothing ? nothing : Expr(:call, name, operands...)
end
# `1 - inv_logit(x)` is `inv_logit(-x)`: the difference rounds to zero from
# x ≈ 37 and loses accuracy well before, the negated form is exact. A model-scope
# probability the model gives by name (`logit(p) ~ ...`, `p = logistic(x)`) is
# recognized before lowering, by `_sb_logistic_complement` (sbimpl.jl).
_sb_negated_inv_logit(x) = Expr(:call, :inv_logit, Expr(:call, :-, x))
_sb_is_inv_logit(x) = Meta.isexpr(x, :call, 2) && x.args[1] === :inv_logit
_sb_julia_stan_call(::typeof(-), args) =
    length(args) == 2 && first(args) isa Real && isone(first(args)) &&
        _sb_is_inv_logit(last(args)) ?
        _sb_negated_inv_logit(last(args).args[2]) : nothing
# A cell's Bernoulli or binomial observation of `inv_logit(x)` is scored by
# Stan's logit-native log-pmf of `x`, as a model-scope one is
# (`_sb_logit_likelihood!`). Only the observation itself: a combinator's family
# (`censored`, `truncated`) needs a CDF, which the logit forms do not have.
# A cell's observation is scalar, and Stan Math has no `binomial_logit_rng`:
# its predictive draw is StanBlocks' own scalar `binomial_logit_rng`
# (StanBlocks 0.2.71, snag StanBlocks `sbbrmi-on-a-brm-234397df`).
function _sb_cell_logit_law(law)
    Meta.isexpr(law, :call) || return law
    family, args = first(law.args), law.args[2:end]
    any(a -> Meta.isexpr(a, :parameters) || Meta.isexpr(a, :kw), args) && return law
    family === :bernoulli && length(args) == 1 && _sb_is_inv_logit(only(args)) &&
        return Expr(:call, :bernoulli_logit, only(args).args[2])
    family === :binomial && length(args) == 2 && _sb_is_inv_logit(last(args)) &&
        return Expr(:call, :binomial_logit, first(args), last(args).args[2])
    law
end

# Constructors whose Stan builtin depends on the result's rank.
_sb_julia_stan_call(::typeof(fill), args) =
    length(args) == 2 ? Expr(:call, :rep_vector, args...) :
    length(args) == 3 ? Expr(:call, :rep_matrix, args...) : nothing
_sb_julia_stan_call(::typeof(zeros), args) = _sb_julia_stan_call(fill, Any[0.0; args])
_sb_julia_stan_call(::typeof(ones), args) = _sb_julia_stan_call(fill, Any[1.0; args])
_sb_julia_stan_call(::typeof(_brm_cell_vector_arg), args) =
    Expr(:call, brm_cell_vector_arg, args...)


# `size(M, 1)`, also as the `end` of `M[end, 1]`.
_sb_julia_stan_call(::typeof(size), args) =
    length(args) == 2 ? Expr(:ref, Expr(:call, :dims, first(args)), last(args)) : nothing
# Stan concatenates two values at a time.
_sb_julia_stan_call(::typeof(vcat), args) = length(args) < 2 ? nothing :
    foldl((a, b) -> Expr(:call, :append_row, a, b), args)
# The square matrix with a vector on its diagonal.
_sb_julia_stan_call(::Type{Diagonal}, args) =
    length(args) == 1 ? Expr(:call, :diag_matrix, args...) : nothing
_sb_julia_stan_call(::typeof(diagm), args) =
    length(args) == 1 ? Expr(:call, :diag_matrix, args...) : nothing
# A matrix's transpose (`permutedims(Θ)` turns a column-stochastic matrix into
# the row-stochastic one a hidden Markov chain takes).
_sb_julia_stan_call(::typeof(permutedims), args) =
    length(args) == 1 ? Expr(:call, :transpose, args...) : nothing
# A real array's adjoint (`v'`) is its transpose, and Julia's `dot` is Stan's
# `dot_product`.
_sb_julia_stan_call(::typeof(adjoint), args) =
    length(args) == 1 ? Expr(:call, :transpose, args...) : nothing
_sb_julia_stan_call(::typeof(dot), args) =
    length(args) == 2 ? Expr(:call, :dot_product, args...) : nothing

# Julia's whole-array call of an operator the backends otherwise read by entry
# (`_brm_julia_values` marks it): the matrix functions Stan has, under their
# Stan names. Stan has no other one, and the model says so when SBBRMI builds
# it; nothing is read by entry in its place (user decision
# `BayesianRegressionModels:snag.rkbrmi-data-matr-1e10eb6b/decisions/2026-12-11T14-15-43-216-0qvzfus`).
function _sb_julia_stan_call(call::_BRMJuliaCall, args)
    f = call.f
    f === (*) && length(args) >= 2 && return foldl((x, y) -> Expr(:call, :*, x, y), args)
    f === exp && length(args) == 1 && return Expr(:call, :matrix_exp, args...)
    f === (^) && length(args) == 2 && last(args) isa Integer && last(args) >= 0 &&
        return Expr(:call, :matrix_power, args...)
    name = nameof(f)
    reason = f === (^) ? "Stan takes a matrix only to an integer power of 0 or more, " *
        "written as a number or, in a `@plate` cell, read from an integer column" :
        "Stan has no such `$name`"
    throw(ArgumentError(
        "SBBRMI: Julia's undotted `$name` acts on these operands as whole arrays, and " *
        "$reason. RKBRMI runs Julia's call where it has a derivative " *
        "for it. For one value per entry, " *
        "write the dotted call (`$(Base.isoperator(name) ? "x .$name y" : "$name.(x)")`)."))
end

_sb_cell_combinator(head) =
    head in (:censored, :truncated, :interval_censored, :weighted)

_sb_cell_keyword_argument(arg) = Meta.isexpr(arg, (:parameters, :kw))

function _sb_cell_broadcast_call(head, args, scope)
    name, operands = _sb_julia_stan_builtin(_sb_cell_binding(scope, head), args)
    Expr(:., something(name, head), Expr(:tuple, operands...))
end

# A call of `&`, `|`, `xor` or `!` as the arithmetic that Stan has (`sb_true_false.jl`), or
# `nothing` for another function.
function _sb_cell_logic(x, head, operands, scope; dotted=false)
    if head isa Symbol && length(string(head)) > 1 && startswith(string(head), '.')
        head, dotted = Symbol(string(head)[2:end]), true
    end
    f = _sb_flags_function(head, scope)
    f isa Base.Broadcast.BroadcastFunction && ((f, dotted) = (f.f, true))
    f in _SB_FLAG_LOGIC ? _sb_flag_arithmetic(x, f, dotted, operands, scope) : nothing
end

# One call argument in StanBlocks spelling; keyword names stay as written.
_sb_cell_argument(arg, scope) = _sb_cell_value(arg, scope)
function _sb_cell_argument(arg::Expr, scope)
    Meta.isexpr(arg, :kw, 2) &&
        return Expr(:kw, arg.args[1], _sb_cell_value(arg.args[2], scope))
    Meta.isexpr(arg, :parameters) &&
        return Expr(:parameters, (_sb_cell_argument(a, scope) for a in arg.args)...)
    _sb_cell_value(arg, scope)
end

_sb_cell_keywords!(keywords, arg) = keywords
_sb_cell_keywords!(keywords, arg::Symbol) = push!(keywords, arg => arg)
function _sb_cell_keywords!(keywords, arg::Expr)
    if Meta.isexpr(arg, :kw, 2)
        push!(keywords, arg.args[1] => arg.args[2])
    elseif Meta.isexpr(arg, :parameters)
        foreach(a -> _sb_cell_keywords!(keywords, a), arg.args)
    end
    keywords
end

# `end` in the index of a matrix, which another index inside it does not share.
_sb_cell_last_index(x, last) = x === :end ? last : x
_sb_cell_last_index(x::Expr, last) = x.head === :ref ? x :
    Expr(x.head, (_sb_cell_last_index(a, last) for a in x.args)...)
# A deterministic cell expression in StanBlocks spelling.
_sb_cell_value(x, scope) = x
_sb_cell_value(x::Symbol, scope::_SBCellScope) = x in scope.masks ? Expr(:call, brm_mask, x) : x
function _sb_cell_value(x::Expr, scope)
    if x.head === :call
        # A list that holds an array (`julia_cells.jl` marks it).
        _brm_cell_is_list(x) && throw(_sb_array_list_error(_brm_cell_text(_brm_cell_unmarked(x))))
        head = first(x.args)
        callable = _sb_cell_binding(scope, head)
        logic = _sb_cell_logic(x, head, x.args[2:end], scope)
        logic === nothing || return _sb_cell_value(logic, scope)
        # `getindex(x, i)` is `x[i]`, whose index Stan reads otherwise.
        _sb_cell_function(callable) === getindex && return _sb_cell_value(Expr(:ref, x.args[2:end]...), scope)
        read = _sb_cell_output_read(callable, x.args[2:end], scope)
        read === nothing || return read
        args = Any[_sb_cell_argument(a, scope) for a in x.args[2:end]]
        _sb_cell_whole_outputs!(args, x.args[2:end], head, callable, scope)
        if callable isa _BRMCellODE
            # Keep the array-of-vectors return of the old Stan spelling.
            _brm_ode_stan_times(args) && return Expr(:call, nameof(callable), args...)
            operands = _brm_ode_operands(callable, args)
            operands[4] = Expr(:call, :to_array_1d, operands[4])
            solve = callable === ode_rk45 ? :ode_rk45_tol : :ode_bdf_tol
            return Expr(:call, ranef_b_matrix, Expr(:call, solve, operands...))
        end
        if !any(_sb_cell_keyword_argument, args)
            statistic = _sb_distribution_statistic(callable, args, scope)
            statistic === nothing || return statistic
            # `M ^ k[i]`: the cell's formal is the integer Stan's power takes.
            callable === _BRMJuliaCall(^) && length(args) == 2 && !(last(args) isa Integer) &&
                _sb_cell_scalar_index(last(args), scope) &&
                return Expr(:call, :matrix_power, args...)
            rewritten = callable === nothing ? nothing : _sb_julia_stan_call(callable, args)
            rewritten === nothing || return rewritten
        end
        compared = length(args) == 2 ? findfirst(f -> head === Symbol('.', nameof(f)), _SB_COMPARISONS) : nothing
        compared === nothing || return _sb_dotted_comparison(nameof(_SB_COMPARISONS[compared]), args...)
        return Expr(:call, head, args...)
    elseif _brm_is_broadcast_call(x)
        logic = _sb_cell_logic(x, first(x.args), x.args[2].args, scope; dotted=true)
        logic === nothing || return _sb_cell_value(logic, scope)
        # `f.(out)` calls `f` with each cell, and Stan's `f` takes the stored numbers.
        return _sb_cell_broadcast_call(first(x.args), map(x.args[2].args) do a
            a isa Symbol && a in scope.outputs ? Expr(:call, brm_plate_scalars, a) :
                _sb_cell_argument(a, scope)
        end, scope)
    elseif x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode
        return Expr(:., _sb_cell_value(x.args[1], scope), x.args[2])
    elseif Meta.isexpr(x, :generator)
        inner = _sb_generator_scope(scope, x)
        return Expr(:generator, _sb_cell_value(x.args[1], inner),
            (_sb_cell_iterator(spec, scope, inner) for spec in x.args[2:end])...)
    elseif Meta.isexpr(x, (:(=), :~), 2) && Meta.isexpr(x.args[1], :ref)
        # The entry a statement writes, not one it reads.
        target = x.args[1]
        return Expr(x.head, Expr(:ref, target.args[1],
                (_sb_cell_value(a, scope) for a in target.args[2:end])...),
            _sb_cell_entry_value!(scope, x, target))
    elseif Meta.isexpr(x, (:(=), :kw), 2) && x.args[1] isa Symbol
        # The name a statement or a keyword gives. A cell stores a true/false array as
        # numbers, and each read of its name says what it is.
        x.head === :(=) || return Expr(x.head, x.args[1], _sb_cell_value(x.args[2], scope))
        # Arrays that a component returned have no second name: StanBlocks refuses the view.
        value = x.args[2] isa Symbol && x.args[2] in scope.returned ?
            Expr(:call, brm_collected_cells, x.args[2]) : _sb_cell_whole_value(x.args[2], scope)
        flags = _sb_flags(x.args[2], scope)
        _sb_name_flags!(scope, x.args[1], flags, _sb_kinds(x.args[2], scope))
        return Expr(:(=), x.args[1], _sb_is_mask(flags) ? _sb_mask_numbers(value) : value)
    elseif Meta.isexpr(x, :ref, 2)
        return _sb_flag_read(_sb_cell_index_read(x.args[1], x.args[2], scope), _sb_flags(x, scope))
    elseif Meta.isexpr(x, :ref, 3) && x.args[3] === :(:) &&
            _sb_cell_scalar_index(x.args[2], scope) && isnothing(_sb_flags(x.args[1], scope))
        # A single row is a vector in Julia and a row_vector in Stan.
        return Expr(:call, :transpose, Expr(:ref, _sb_cell_value(x.args[1], scope), x.args[2:3]...))
    elseif x.head === :ref && length(x.args) > 2
        object = _sb_cell_value(x.args[1], scope)
        indices = Any[_sb_cell_index(index, index, scope) for index in x.args[2:end]]
        read = Expr(:ref, object, (_sb_cell_scalar_index(index, scope) ? index :
            _sb_axis_indices(object, indices)[d] for (d, index) in enumerate(indices))...)
        return _sb_flag_read(read, _sb_flags(x, scope))
    end
    Expr(x.head, (_sb_cell_value(a, scope) for a in x.args)...)
end

# `x[index]` with one index. It counts a matrix's entries by column in Julia and
# names a row in Stan. A cell's locals and inputs have shapes that only StanBlocks
# knows, so `brm_linear_read` chooses. A plate output keeps its index, which
# `_brm_plate_cell_refs` reads by cell.
function _sb_cell_index_read(object, index, scope)
    name = object isa Symbol ? object : nothing
    if name in scope.outputs
        index === :(:) && return Expr(:call, brm_plate_scalars, name)
        at = _sb_cell_index(index, _sb_cell_last_index(index, Expr(:call, brm_plate_count, name)), scope)
        return name in scope.returned ? Expr(:call, brm_plate_cell, name, at) : Expr(:ref, name, at)
    end
    if name in scope.vectors || name in scope.written
        index === :end && return Expr(:call, brm_linear_last, name)
        return Expr(:ref, name, _sb_cell_index(index, _sb_cell_last_index(index,
            Expr(:call, brm_linear_count, name)), scope))
    end
    value = _sb_cell_value(object, scope)
    index === :(:) && return Expr(:call, brm_linear_read, value)
    index === :end && return Expr(:call, brm_linear_last, value)
    Expr(:call, brm_linear_read, value,
        _sb_cell_index(index, _sb_cell_last_index(index, Expr(:call, brm_linear_count, value)), scope))
end

# An index as the cell writes it, `index`, and with `end` replaced, `value`.
function _sb_cell_index(@nospecialize(index), @nospecialize(value), scope)
    flags = _sb_flags(index, scope)
    _sb_check_index(flags, () -> _sb_index_text(index))
    _sb_index_value(_sb_cell_value(value, scope), flags)
end
_sb_index_value(@nospecialize(value), @nospecialize(flags)) = flags === _SBStanResult ?
    Expr(:call, brm_one_position, value) : _sb_flag_read(value, flags)
# `brm_mask` says that the numbers Stan has are true/false (`sb_true_false.jl`).
_sb_flag_read(@nospecialize(read), @nospecialize(flags)) = _sb_is_mask(flags) ?
    Expr(:call, brm_mask, _sb_unmasked(read)) : read
_sb_unmasked(@nospecialize(x)) = x
_sb_unmasked(x::Expr) = Meta.isexpr(x, :call, 2) && first(x.args) === brm_mask ? last(x.args) : x
_sb_mask_numbers(@nospecialize(x)) = Expr(:call, brm_mask_numbers, _sb_unmasked(x))
# The loop of a `@scan`. Its own names hide the cell's. StanBlocks refuses a step that
# gives another name of the cell a new value.
function _sb_cell_loop(x::Expr, scope)
    over = _sb_cell_iterator(x.args[1], scope)
    outside = [(name, _sb_flags(name, scope), get(scope.kinds, name, nothing))
        for (name, _) in _sb_item_names(x.args[1], scope)]
    _sb_name_items!(scope, x.args[1], scope)
    body = _sb_cell_block(x.args[2], scope)
    for (name, held, kinds) in outside
        _sb_name_flags!(scope, name, held)
        isnothing(kinds) ? delete!(scope.kinds, name) : (scope.kinds[name] = kinds)
    end
    Expr(:for, over, body)
end
# What a loop or generator runs over, `m in keep`. `inner` also has its names.
_sb_cell_iterator(spec, scope, inner=scope) = _sb_cell_value(spec, scope)
function _sb_cell_iterator(spec::Expr, scope, inner=scope)
    spec.head === :block && return Expr(:block, (_sb_cell_iterator(s, scope, inner) for s in spec.args)...)
    spec.head === :filter && return Expr(:filter, _sb_cell_value(spec.args[1], inner),
        (_sb_cell_iterator(s, scope, inner) for s in spec.args[2:end])...)
    Meta.isexpr(spec, :(=), 2) || return _sb_cell_value(spec, scope)
    Expr(:(=), spec.args[1], _sb_cell_whole_value(spec.args[2], scope))
end
# A name for a plate output, and `for p in out`, have its cells.
_sb_cell_whole_value(@nospecialize(x), scope) = x isa Symbol && x in scope.outputs ?
    Expr(:call, brm_plate_cells, x) : _sb_cell_value(x, scope)
# The value of `x[i] = value`. BRM does not follow what the other entries hold.
function _sb_cell_entry_value!(scope, x, target)
    target.args[1] isa Symbol && !isnothing(_sb_flags(x.args[2], scope)) &&
        _sb_name_flags!(scope, target.args[1], Any)
    _sb_cell_value(x.args[2], scope)
end

# `out` or `out[idx]` of a plate output the cell captures: its name, and the index.
_sb_cell_captured(@nospecialize(_x), _scope) = nothing
_sb_cell_captured(x::Symbol, scope) = x in scope.outputs ? (x,) : nothing
function _sb_cell_captured(x::Expr, scope)
    Meta.isexpr(x, :ref, 2) && x.args[1] isa Symbol && x.args[1] in scope.outputs ||
        return nothing
    read = _sb_cell_index_read(x.args[1], x.args[2], scope)
    Meta.isexpr(read, :ref) ? Tuple(read.args) :
        first(read.args) === brm_plate_cell ? Tuple(read.args[2:end]) : (x.args[1],)
end
_sb_cell_function(@nospecialize(f)) = f
_sb_cell_function(call::_BRMJuliaCall) = call.f
# The reads of a whole output that act on its cells, as at model scope
# (`_sb_plate_output_read`).
function _sb_cell_output_read(@nospecialize(callable), operands, scope)
    f = _sb_cell_function(callable)
    if f === eachindex && length(operands) == 1
        cells = _sb_cell_captured(only(operands), scope)
        return cells === nothing || length(cells) > 1 ? nothing :
            Expr(:call, :(:), 1, Expr(:call, brm_plate_count, only(cells)))
    end
    reduction = _sb_plate_reduction_of(f)
    flat = f === reduce && length(operands) == 2 &&
        _sb_cell_binding(scope, first(operands)) === vcat
    (flat || reduction !== nothing && length(operands) == 1) || return nothing
    cells = _sb_cell_captured(last(operands), scope)
    cells === nothing ? nothing : Expr(:call, flat ? brm_plate_flat : reduction, cells...)
end
# Any other Julia function of a whole output, and an operator, takes the cells,
# where Stan has the numbers of all of them. The two agree where each cell holds
# one number, which `brm_plate_scalars` asks for. A caller's function takes what
# its Stan method declares.
function _sb_cell_whole_outputs!(args, operands, head, @nospecialize(callable), scope)
    f = _sb_cell_function(callable)
    operator = head isa Symbol && Base.isoperator(head) || f !== callable ||
        f isa Union{_BRMMatrixProduct,_BRMRowScale} || f === _brm_dotted_product
    operator || _brm_is_julia_library(f) || return args
    entrywise = operator || !isnothing(_brm_entrywise_callable(f))
    for (i, operand) in enumerate(operands)
        cells = _sb_cell_captured(operand, scope)
        cells === nothing || entrywise && length(cells) > 1 ||
            (args[i] = Expr(:call, brm_plate_scalars, cells...))
    end
    args
end

# An observation's law in StanBlocks spelling: a Distributions constructor
# becomes its Stan family call, and a combinator spells its family argument.
# Any other family head is a StanBlocks family token and stays as written
# (Stan's `logistic` family is not the Julia `logistic` function).
# `lhs` is the value the law observes, which a `family_by` law reads its rows
# by; `nothing` where the law is not an observation's.
function _sb_cell_family(x, scope; lhs=nothing)
    Meta.isexpr(x, :call) || return _sb_cell_value(x, scope)
    head = first(x.args)
    callable = _sb_cell_binding(scope, head)
    x = _brm_cell_bound_arguments(callable, x)
    callable isa BRMComponent && return _sb_component_cell_call(callable, x, scope, lhs)
    callable === family_by && return _sb_cell_family_by(x, scope, lhs)
    callable === LocationScale && return _sb_cell_location_scale(x, scope)
    callable === Ordinal && return _sb_cell_ordinal(x, scope)
    callable === coarsened && return _sb_cell_coarsened(x, scope)
    args = Any[_sb_cell_argument(a, scope) for a in x.args[2:end]]
    if callable isa Type && callable <: Distribution
        positional = Tuple(filter(!_sb_cell_keyword_argument, args))
        keywords = foldl(_sb_cell_keywords!, filter(_sb_cell_keyword_argument, args);
            init=Pair{Symbol,Any}[])
        return _sb_cell_distribution_call(callable, positional, NamedTuple(keywords))
    elseif head isa Symbol && _sb_cell_combinator(head)
        family = findfirst(!_sb_cell_keyword_argument, x.args[2:end])
        family === nothing || (args[family] = _sb_cell_family(x.args[1 + family], scope; lhs))
        call = head in (:censored, :truncated) ? _sb_cell_open_bounds(head, args) :
            Expr(:call, head, args...)
        # Open outer sides are gone by now, and with them the wrapper if both were.
        family === nothing || first(call.args) !== head ||
            _sb_check_cell_family_by_outer_bound(head, x.args[1 + family], scope)
        return call
    end
    Expr(:call, head, args...)
end

# The keywords of a cell's bounded law by name. Julia's parser refuses a repeated
# keyword, but a model built from an `Expr` can hold one.
function _sb_cell_bound_sides(given, prefix)
    sides = Dict{Symbol,Any}()
    for keyword in given
        Meta.isexpr(keyword, :kw, 2) || continue
        side, value = keyword.args
        haskey(sides, side) && error("$prefix repeats `$side`")
        sides[side] = value === :nothing ? nothing : value
    end
    sides
end

# A bounded cell law without its open sides (`_sb_open_bounds`). StanBlocks reads
# `nothing` as an open side but refuses the name `Inf`. A law whose every given
# bound is open is its base law: the family call, or the call of a family token
# (`truncated(normal, mu, sigma; upper=Inf)`) on its arguments.
function _sb_cell_open_bounds(head, args)
    opens(arg) = Meta.isexpr(arg, :kw, 2) &&
        (arg.args[1] === :lower && _brm_open_endpoint(arg.args[2], -Inf) ||
         arg.args[1] === :upper && _brm_open_endpoint(arg.args[2], Inf))
    absent(arg) = Meta.isexpr(arg, :kw, 2) && arg.args[2] in (nothing, :nothing)
    given = Any[k for arg in args if _sb_cell_keyword_argument(arg)
                for k in (Meta.isexpr(arg, :parameters) ? arg.args : (arg,))]
    bounds = _sb_cell_bound_sides(given, "sbimpl: in-cell `$head`")
    _brm_refuse_empty_bounds(get(bounds, :lower, nothing), get(bounds, :upper, nothing),
        "sbimpl: in-cell `$head`")
    any(opens, given) || return Expr(:call, head, args...)
    kept = filter(k -> !opens(k) && !absent(k), given)
    positional = filter(!_sb_cell_keyword_argument, args)
    isempty(kept) || return Expr(:call, head, Expr(:parameters, kept...), positional...)
    length(positional) == 1 ? only(positional) : Expr(:call, positional...)
end

# `y[i] ~ family_by(code[i], D1(…), …, DK(…))` in a cell observes the generated
# family a formula response does (`_sb_family_by_family`): each row by the law
# its code selects. The cell observes one value or a vector of them;
# `brm_family_by_at` / `brm_family_by_int_at` read the code and every law
# argument at the observed values, repeating one given for all of them.
function _sb_cell_family_by(x, scope, lhs)
    usage = "write `y[i] ~ family_by(code[i], D1(…), …, DK(…))`"
    lhs === nothing && error(
        "sbimpl: an in-cell `family_by` law reads the rows of the value it observes; $usage")
    raw = x.args[2:end]
    length(raw) >= 2 && !any(_sb_cell_keyword_argument, raw) || error(
        "sbimpl: an in-cell `family_by` takes a code and its laws, positionally; $usage")
    code, laws = raw[1], raw[2:end]
    supports = Set{Any}()
    descriptions = Any[]
    actuals = Any[Expr(:call, brm_family_by_int_at, lhs, _sb_cell_value(code, scope))]
    for (k, law) in enumerate(laws)
        law, evidence, bounds = _sb_cell_family_by_bounds(law, scope, k)
        constructor = Meta.isexpr(law, :call) ?
            _sb_cell_family_binding(scope, first(law.args)) : nothing
        constructor === LocationScale || constructor isa Type && constructor <: Distribution ||
            error("sbimpl: law $k `$law` of an in-cell `family_by` must be a " *
                  "Distributions constructor call; $usage")
        shape = constructor === LocationScale ?
            (Distributions.Univariate, Distributions.Continuous) :
            _brm_distribution_shape(constructor, ())
        first(shape) === Distributions.Univariate || error(
            "sbimpl: law $k `$law` of an in-cell `family_by` must be a scalar law")
        push!(supports, last(shape))
        call = _sb_cell_family(law, scope)
        Meta.isexpr(call, :call) && !any(_sb_cell_keyword_argument, call.args[2:end]) ||
            error("sbimpl: law $k `$law` of an in-cell `family_by` translates to `$call`, " *
                  "not a family call with positional arguments")
        name, args = first(call.args), call.args[2:end]
        int_positions = _sb_mixture_int_positions(constructor)
        last(shape) === Distributions.Discrete && (int_positions = (int_positions...,
            (length(args)+1:length(args)+length(bounds))...))
        push!(descriptions, (; family=_sb_vector_prior_selector(name, parentmodule(constructor)),
                               n_args=length(args), int_positions,
                               (evidence === nothing ? (;) : (; evidence))...))
        append!(args, bounds)
        for (j, arg) in enumerate(args)
            integer = j in int_positions
            integer || !(arg isa Integer) || (arg = Float64(arg))
            push!(actuals, Expr(:call, integer ? brm_family_by_int_at : brm_family_by_at,
                lhs, arg))
        end
    end
    length(supports) == 1 || error(
        "sbimpl: the laws of an in-cell `family_by` must share one value support " *
        "(all continuous or all discrete)")
    Expr(:call, _sb_family_by_family(Tuple(descriptions), only(supports) === Distributions.Discrete),
        actuals...)
end

# A `truncated` or `censored` law of an in-cell `family_by`: its base law, which
# sides are bounded, and the bounds as cell values. Any other law is itself.
function _sb_cell_family_by_bounds(law, scope, k)
    law = _brm_cell_base_call(law)
    callable = Meta.isexpr(law, :call) ? _sb_cell_binding(scope, first(law.args)) : nothing
    callable in (truncated, censored) || return law, nothing, Any[]
    kind = callable === truncated ? :truncated : :censored
    prefix = "sbimpl: law $k `$law` of an in-cell `family_by`"
    call = _brm_cell_bound_arguments(callable, law)
    given = Any[b for arg in call.args[2:end] if _sb_cell_keyword_argument(arg)
                for b in (Meta.isexpr(arg, :parameters) ? arg.args : (arg,))]
    positional = filter(!_sb_cell_keyword_argument, call.args[2:end])
    length(positional) == 1 && Meta.isexpr(only(positional), :call) &&
        all(b -> Meta.isexpr(b, :kw, 2) && b.args[1] in (:lower, :upper), given) || error(
        "$prefix takes one distribution call and its `lower` and `upper` bounds")
    sides = _sb_cell_bound_sides(given, prefix)
    lower, upper = get(sides, :lower, nothing), get(sides, :upper, nothing)
    lower === nothing && upper === nothing && error("$prefix needs a non-nothing bound")
    _brm_refuse_empty_bounds(lower, upper, "$prefix:")
    lower, upper = _sb_open_bounds(lower, upper)
    lower === nothing && upper === nothing && return only(positional), nothing, Any[]
    only(positional), (; kind, lower=lower !== nothing, upper=upper !== nothing),
        Any[_sb_cell_value(b, scope) for b in (lower, upper) if b !== nothing]
end

# The refusal of `_sb_check_family_by_outer_bound`, for a cell's law.
function _sb_check_cell_family_by_outer_bound(wrapper, base, scope)
    wrapper in (:truncated, :censored, :interval_censored) && Meta.isexpr(base, :call) &&
        _sb_cell_binding(scope, first(base.args)) === family_by || return
    for (k, law) in enumerate(base.args[3:end])
        evidence = _sb_cell_family_by_bounds(law, scope, k)[2]
        evidence !== nothing && evidence.kind === :censored &&
            _sb_family_by_outer_bound_error(wrapper, k)
    end
end

# `LocationScale(location, scale, base)` observes its base law shifted and
# scaled through the top-level likelihood's composition (`_sb_affine_call`), so
# `TDist(nu)` is Stan's `student_t(nu, location, scale)`. It needs its own
# branch: Julia answers `LocationScale <: Distribution` false, because its type
# parameters have dependent bounds.
function _sb_cell_location_scale(x, scope)
    usage = "write `LocationScale(location, scale, TDist(nu))`"
    raw = x.args[2:end]
    length(raw) == 3 && !any(_sb_cell_keyword_argument, raw) || error(
        "sbimpl: an in-cell `LocationScale` takes a location, a scale and a base law; $usage")
    location, scale, base = raw
    base = _brm_cell_base_call(base)
    constructor = Meta.isexpr(base, :call) ? _sb_cell_binding(scope, first(base.args)) : nothing
    constructor isa Type && constructor <: Distribution &&
        _brm_distribution_shape(constructor, ()) ==
            (Distributions.Univariate, Distributions.Continuous) || error(
        "sbimpl: an in-cell `LocationScale` base `$base` must be a continuous univariate " *
        "distribution call; $usage")
    base_args = Any[_sb_cell_argument(a, scope) for a in base.args[2:end]]
    keywords = foldl(_sb_cell_keywords!, filter(_sb_cell_keyword_argument, base_args);
        init=Pair{Symbol,Any}[])
    call = _sb_stan_distribution_call(constructor,
        Tuple(filter(!_sb_cell_keyword_argument, base_args)), NamedTuple(keywords))
    _sb_affine_call(constructor, _sb_cell_value(location, scope),
        _sb_cell_value(scale, scope), Tuple(call.args[2:end]), first(call.args))
end

# `Ordinal(structure, link, eta, thresholds[, discrimination])` in a cell: the
# executable distribution, with thresholds the cell gives (an examiner's own
# ordered vector, say). The structure and link are tags, resolved by the
# callable the cell's module binds, and become the integer codes BRM's Stan
# ordinal functions take; the other arguments are cell values. Discrimination is
# the fifth argument or `discrimination=`, one by default.
function _sb_cell_ordinal(x, scope)
    usage = "write `Ordinal(Cumulative() | StoppingRatio(), LogitLink() | " *
        "ProbitLink() | CloglogLink(), eta, thresholds[, discrimination])`"
    raw = x.args[2:end]
    positional = filter(!_sb_cell_keyword_argument, raw)
    keywords = foldl(_sb_cell_keywords!, filter(_sb_cell_keyword_argument, raw);
        init=Pair{Symbol,Any}[])
    length(positional) in (4, 5) || error(
        "sbimpl: an in-cell `Ordinal` observation takes its thresholds explicitly " *
        "(the cell has no fitted level table to allocate them from); $usage")
    for (key, _) in keywords
        key === :discrimination || error(
            "sbimpl: an in-cell `Ordinal` takes only the `discrimination` keyword, got `$key`")
    end
    length(positional) == 5 && !isempty(keywords) && error(
        "sbimpl: an in-cell `Ordinal` got its discrimination twice, as the fifth " *
        "argument and as `discrimination=`")
    structure = _sb_cell_ordinal_tag(positional[1], scope, OrdinalStructure, usage)
    link = _sb_cell_ordinal_tag(positional[2], scope, OrdinalLink, usage)
    discrimination = length(positional) == 5 ? positional[5] :
        isempty(keywords) ? 1.0 : last(only(keywords))
    Expr(:call, brm_ordinal_explicit, _sb_cell_value(positional[3], scope),
        _sb_cell_value(_brm_cell_thresholds(scope, positional[4]), scope),
        _sb_cell_value(discrimination, scope),
        _sb_ordinal_structure_code(structure), _sb_ordinal_link_code(link))
end

# `y_min[rows[e]] ~ coarsened(Ordinal(structure, link, eta, thresholds[, d]);
# upper = y_max[rows[e]])` in a cell: each entry is evidence that its category
# lies in the inclusive code range `y_min..y_max` under the thresholds the cell
# gives (snag ordinal-explicit-149b4a5f). Both ends are codes
# 1:(length(thresholds) + 1), as the in-cell `Ordinal`'s response is; the
# Stan program's data check refuses a code outside them or an upper code below
# its lower one, as it does for the in-cell `Ordinal`.
function _sb_cell_coarsened(x, scope)
    usage = "write `coarsened(Ordinal(structure, link, eta, thresholds[, " *
        "discrimination]); upper = y_max[...])`"
    raw = x.args[2:end]
    positional = filter(!_sb_cell_keyword_argument, raw)
    keywords = foldl(_sb_cell_keywords!, filter(_sb_cell_keyword_argument, raw);
        init=Pair{Symbol,Any}[])
    length(positional) == 1 && length(keywords) == 1 && first(only(keywords)) === :upper ||
        error("sbimpl: an in-cell `coarsened` takes one `Ordinal(...)` base and " *
              "exactly the `upper` keyword; $usage")
    base = only(positional)
    Meta.isexpr(base, :call) && _sb_cell_binding(scope, first(base.args)) === Ordinal ||
        error("sbimpl: an in-cell `coarsened` observes an `Ordinal(...)` base, got " *
              "`$base`; $usage")
    law = _sb_cell_ordinal(base, scope)
    Expr(:call, brm_ordinal_explicit_range,
        _sb_cell_value(last(only(keywords)), scope), law.args[2:end]...)
end

function _sb_cell_ordinal_tag(arg, scope, expected, usage)
    tag = Meta.isexpr(arg, :call) && length(arg.args) == 1 ?
        _sb_cell_binding(scope, first(arg.args)) : nothing
    tag isa Type && tag <: expected || error(
        "sbimpl: an in-cell `Ordinal` needs a `$expected` tag call, got `$arg`; $usage")
    _brm_ordinal_tag(tag, expected; prefix="sbimpl")
end

# A Distributions constructor in a cell observation: the top-level table, except
# for laws that only a cell observes.
_sb_cell_distribution_call(callable, positional, keywords) =
    _sb_stan_distribution_call(callable, positional, keywords)
# `y[rows[i]] ~ MvNormal(location, covariance)` is one joint density of the
# cell's slice. Julia gives an empty slice log density 0, which Stan's
# `multi_normal` refuses, so the cell observes `brm_mvnormal` instead.
function _sb_cell_distribution_call(::Type{<:MvNormal}, positional, keywords)
    isempty(keywords) || error(
        "sbimpl: an in-cell `MvNormal` observation takes no keywords, got ",
        "$(collect(keys(keywords)))")
    length(positional) == 2 || error(
        "sbimpl: an in-cell observation `y[rows[i]] ~ MvNormal(location, covariance)` ",
        "takes a location vector and a covariance matrix; got $(length(positional)) arguments")
    Expr(:call, brm_mvnormal, positional...)
end


# An unbound family token (`normal`) names the StanBlocks family of that name.
function _sb_cell_family_binding(scope, head)
    callable = _sb_cell_binding(scope, head)
    callable === nothing && head isa Symbol ? _brm_stan_token(head) : callable
end

_sb_cell_statement(x, scope) = _sb_cell_value(x, scope)

function _sb_cell_statements(statements, scope)
    out = Any[]
    for statement in statements
        _sb_note_single!(scope, statement)
        # A hidden Markov observation is its emission locals and the
        # forward-algorithm family (sb_hidden_markov.jl).
        if _sb_is_cell_hidden_markov(statement, scope)
            append!(out, _sb_cell_hidden_markov(statement, scope))
            continue
        end
        # A latent in total coordinates is two statements (cell_total_coordinates.jl).
        total = _sb_cell_total_coordinates(statement, scope)
        total === nothing ? push!(out, _sb_cell_statement(statement, scope)) :
            append!(out, total)
    end
    out
end
_sb_cell_block(x, scope) = Meta.isexpr(x, :block) ?
    Expr(:block, _sb_cell_statements(x.args, scope)...) : _sb_cell_statement(x, scope)

# StanBlocks traces a cell in statement order. A bare local prior can be
# authored after its readers, just like a model-scope prior. Schedule those
# declarations through the shared dependency walk, retaining the relative
# order of every other statement (including assignments and entire scans).
# This operates on one cell only; it never moves a draw across a plate or
# changes the sequential steps inside a scan.
_sb_cell_unwrap_local(x) = Meta.isexpr(x, :local, 1) ? only(x.args) : x
function _sb_cell_prior_order(statements, inputs)
    assignments = Dict{Symbol,Vector{Int}}()
    for (i, statement) in enumerate(statements)
        s = _sb_cell_unwrap_local(statement)
        Meta.isexpr(s, :(=), 2) || continue
        name = _sb_bound_name(s.args[1])
        name === nothing || push!(get!(assignments, name, Int[]), i)
    end
    declarations = Dict{Symbol,Int}()
    for (i, statement) in enumerate(statements)
        s = _sb_cell_unwrap_local(statement)
        isxcall(s, :~) || continue
        name = _sb_bound_name(s.args[2])
        name === nothing && continue
        # An input or an assigned value is observed, not a fresh draw. An
        # explicit `local` declaration instead shadows that outer binding.
        _sb_local_name(statement) === nothing &&
            (name in inputs || haskey(assignments, name)) && continue
        get!(declarations, name, i)
    end
    isempty(declarations) && return statements
    priors = Set(values(declarations))
    keys = [Symbol(:cell_statement_, i) for i in eachindex(statements)]
    dependencies = [Set{Int}() for _ in statements]
    previous = nothing
    for (i, statement) in enumerate(statements)
        prior = i in priors
        s = _sb_cell_unwrap_local(statement)
        refs = _brm_cell_value_refs!(Set{Symbol}(), prior ? s.args[3] : s)
        union!(dependencies[i], (j for (name, j) in declarations if name in refs && j != i))
        if prior
            # Preserve the version of an ordinary cell value read by a prior:
            # its preceding assignment stays before it, and the next write
            # stays after it. A forward dependency is retained as well, so a
            # real cycle fails instead of changing the law.
            for name in refs
                writers = get(assignments, name, Int[])
                isempty(writers) && continue
                before = findlast(<(i), writers)
                producer = before === nothing ? first(writers) : writers[before]
                push!(dependencies[i], producer)
                after = findfirst(>(max(i, producer)), writers)
                after === nothing || push!(dependencies[writers[after]], i)
            end
        else
            previous === nothing || push!(dependencies[i], previous)
            previous = i
        end
    end
    operations = [_BRMPreparedOperation(keys[i], :cell, statement,
        Tuple(keys[j] for j in sort!(collect(dependencies[i]))))
        for (i, statement) in enumerate(statements)]
    byname = Dict(op.name => op.expression for op in operations)
    Any[byname[key] for key in _brm_operation_order(operations)]
end

# ---- `AR1Normal` in a cell: the BRM-owned AR(1) submodel ---------------------
#
# The `@slic` submodels `y[p] ~ AR1Normal(...)` calls (`ar1_normal.jl`): the
# exact AR(1) density over one series, at the recorded integer times or one
# step apart. `obs` is the caller's observed series; without it the submodel
# draws the series. A mean, scale or persistence that varies along the series
# is read per step (`mu[t]`); a shared one is read as its one value (`sigma`).
# StanBlocks substitutes each argument where the body reads it, so a shared
# value filled to the series' length would be rebuilt at every step, and the
# gradient would grow with the square of the series' length.
function _sb_ar1_normal_body(along::NTuple{3,Bool}, timed::Bool)
    mu, sigma, phi = map((:mu, :sigma, :phi), along) do name, varies
        t -> varies ? :($name[$t]) : name
    end
    step = timed ? quote
        k = time[t] - time[t - 1]
        obs[t] ~ normal($(mu(:t)) + $(phi(:t)) ^ k * (obs[t - 1] - $(mu(:(t - 1)))),
            $(sigma(:t)) * sqrt((1 - $(phi(:t)) ^ (2 * k)) / (1 - $(phi(:t)) ^ 2)))
    end : quote
        obs[t] ~ normal($(mu(:t)) + $(phi(:t)) * (obs[t - 1] - $(mu(:(t - 1)))), $(sigma(:t)))
    end
    quote
        @scan begin
            obs[1] ~ normal($(mu(1)), $(sigma(1)) / sqrt(1 - $(phi(1)) ^ 2))
            for t in 2:n
                $(step.args...)
            end
        end
    end
end

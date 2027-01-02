# Shared BRMI analysis used before a concrete backend emits or executes a model.
# Nothing in this file may depend on StanBlocks (or on any other backend): package
# extensions must be able to consume this layer after all backends become weak
# dependencies.

struct _BRMGroupDeclaration{E,EF,G,D}
    predictor::Symbol
    expression::E
    effects::EF
    raw_group::G
    explicit_id::Union{Nothing,Symbol}
    id::Union{Nothing,Symbol}
    uncorrelated::Bool
    descriptor::D
end

# Preparation consumes a model as syntax. Encoding the complete source tree in
# this carrier's type forces every later planner to compile again per formula.
# Retain the original values, including callable identity, as runtime fields.
"""
    _BRMBackendContext

Backend-neutral facts collected from a data-bound [`BRMI`](@ref): raw data,
likelihood-decorator prepass state, observed row axes and explicit gather
consumer axes. It also caches grouped-term source declarations in
formula order. Concrete backends own all later representation choices.
"""
struct _BRMBackendContext{D<:AbstractDict,PP<:AbstractDict,TO<:AbstractDict,RA<:AbstractDict,TP}
    parent::BRMI
    data::D
    prepass::PP
    target_obs::TO
    target_axes::RA
    term_priors::TP
    group_declarations::Tuple
end

# Backend-neutral construction replay. Concrete backends consume the same
# rebound BRMI rather than each maintaining a tree walker over formula values.
function reprocess end

_brm_df_has_column(df, key::Symbol) = hasproperty(df, key)
# Fetch a raw column from a new df via the BRM `Data` wrapper (the same accessor
# the `@brm` builder uses), unwrapped to a plain vector. Errors if absent.
function _brm_df_column(df, key::Symbol)
    column = getproperty(Data(df), key)
    data = parent(column)
    data isa DataColumn || error(
        "BRM replay: new data has no column `$key`")
    parent(data)
end

# A pass of `_brm_rebind_value`, which holds each definition it has rebuilt in
# its field `rebuilt`. `_BRMRebindFrame` is the pass over the replay frame `df`.
abstract type _BRMRebindPass end
struct _BRMRebindFrame{D} <: _BRMRebindPass
    df::D
    rebuilt::_BRMRebuiltDeclarations
    calls::IdDict{_BRMComponentCall,_BRMComponentCall}
end
_brm_rebind_pass(df) = _brm_rebind_frame(_brm_owned_data(df))
_brm_rebind_frame(df) = _BRMRebindFrame(df, _BRMRebuiltDeclarations(),
    IdDict{_BRMComponentCall,_BRMComponentCall}())
_brm_rebind_pass(pass::_BRMRebindPass) = pass
_brm_df_has_column(frame::_BRMRebindFrame, key::Symbol) = _brm_df_has_column(frame.df, key)
_brm_df_column(frame::_BRMRebindFrame, key::Symbol) = _brm_df_column(frame.df, key)

_brm_rebind_value(x, _df) = x
_brm_rebind_value(x::Tuple, df) =
    map(value -> _brm_rebind_value(value, df), x)
_brm_rebind_value(x::AbstractArray, df) =
    map(value -> _brm_rebind_value(value, df), x)
_brm_rebind_value(x::NamedTuple, df) = NamedTuple{keys(x)}(
    map(value -> _brm_rebind_value(value, df), values(x)))
_brm_rebind_value(x::NestedPredictorFormula, df) =
    NestedPredictorFormula(_brm_rebind_value(parent(x), df))
_brm_rebind_value(x::LikelihoodColumn, df) = LikelihoodColumn(
    _brm_rebind_value(parent(x), df), _brm_rebind_value(rhs(x), df))
_brm_rebind_value(x::JointResponseColumn, df) = JointResponseColumn(
    map(value -> _brm_rebind_value(value, df), joint_response_columns(x)), x.impute)
_brm_rebind_value(x::NamedColumn, df) = _brm_rebind_value(x, _brm_rebind_pass(df))
function _brm_rebind_value(x::NamedColumn, df::_BRMRebindFrame)
    column_name = name(x)
    payload = parent(x)
    if payload isa DataColumn || payload isa MissingColumn
        if _brm_df_has_column(df, column_name)
            return NamedColumn(
                column_name, DataColumn(_brm_df_column(df, column_name)))
        end
        payload isa DataColumn && error(
            "BRM replay: new data has no column `$column_name`, which was " *
            "data-backed in the fitted BRMI")
        return NamedColumn(column_name, MissingColumn())
    end
    _brm_rebuild_declaration(x, df, df.rebuilt)
end
function _brm_rebind_value(@nospecialize(x::ExprColumn), df)
    rebind(@nospecialize(value)) = _brm_rebind_value(value, df)
    args = _brm_map_operands(rebind, getargs(x))
    rebound_kwargs = _brm_map_operands(rebind, getkwargs(x))
    # A fresh fit binds the call's constants to the new arguments. A
    # frozen replay and syntax-only passes keep the fitted outcomes.
    if x isa ExprColumn{_BRMComponentCall} && df isa _BRMRebindFrame &&
            !(df.df isa _BRMReplayData)
        # A declaration and a read may hold separate copies of the syntax.
        # Both refer to one call and must share its new binding too.
        binding = get!(df.calls, getfield(x, :f)) do
            _BRMComponentCall(getf(x); cells=_brm_call_cells(x))
        end
        return _brm_respelled_as(x, binding, args...; rebound_kwargs...)
    end
    _brm_respelled(x, args...; rebound_kwargs...)
end
function _brm_rebind_value(x::ExprColumn{typeof(assign)}, df)
    lhs, rhs = getargs(x, 2)
    # The assignment target is a declaration, even when a same-named raw
    # column exists. Only its inputs acquire the replay dataframe's values.
    kwargs = getkwargs(x)
    rebound_kwargs = NamedTuple{keys(kwargs)}(
        map(value -> _brm_rebind_value(value, df), values(kwargs)))
    rebound = _brm_rebind_value(rhs, df)
    if rebound isa ExprColumn{typeof(constant)}
        value = _brm_replay_constant(df, lhs)
        isnothing(value) || (rebound = _brm_constant_with(rebound, Some(value)))
    end
    ExprColumn(assign, lhs, rebound; rebound_kwargs...)
end
function _brm_rebind_value(x::MultiMembershipTerm, df)
    groups = map(
        value -> _brm_rebind_value(value, df), getfield(x, :groups))
    old_weights = getfield(x, :weights)
    weights = isnothing(old_weights) ? nothing : map(
        value -> _brm_rebind_value(value, df), old_weights)
    MultiMembershipTerm(
        groups...; weights, normalize=getfield(x, :normalize))
end
Base.@nospecializeinfer function _brm_rebind_brmi(@nospecialize(brmi::BRMI), @nospecialize(df))
    operations = brmi.operations
    pass = _brm_rebind_pass(df)
    BRMI(_brm_map_operands((@nospecialize(value)) -> _brm_rebind_value(value, pass), operations),
        brmi.documentation)
end

# ---- `name = constant(expr)`: data-calibrated scalars and arrays ----------
#
# The builder evaluates every constant when it binds the data, and the model
# keeps the value on the declaration. A backend resolves every constant
# declaration before lowering: the declared name becomes an ordinary data field
# (`NamedColumn(name, DataColumn(value))`), exactly what a data container
# carrying that field produces, so every downstream rule for named scalar or
# array data applies unchanged. The value is the model's, or the fitted one when
# replay supplies it. `SBBRMI` records it as a `:constant` preprocessing entry
# whose `raw_ref` is the `_BRMConstantSource`.

# Identity of a constant across builder runs: what it computes, not the
# closure or data it computed it from.
struct _BRMConstantSource
    expression::Any
    inputs::Tuple{Vararg{Symbol}}
end
Base.:(==)(a::_BRMConstantSource, b::_BRMConstantSource) =
    a.expression == b.expression && a.inputs == b.inputs
Base.isequal(a::_BRMConstantSource, b::_BRMConstantSource) = a == b
Base.hash(a::_BRMConstantSource, h::UInt) =
    hash(a.inputs, hash(a.expression, hash(:_BRMConstantSource, h)))
Base.show(io::IO, a::_BRMConstantSource) = print(io, "constant(", a.expression, ")")

_brm_constant_source(node::ExprColumn{typeof(constant)}) =
    (spec = first(getargs(node)); _BRMConstantSource(spec.expression, spec.inputs))

_brm_is_constant_declaration(@nospecialize(_x)) = false
_brm_is_constant_declaration(@nospecialize(x::ExprColumn{typeof(assign)})) =
    last(getargs(x, 2)) isa ExprColumn{typeof(constant)}

# The constant itself is the declaration's whole definition, so only the
# NamedColumn that carries it changes; every other node is rebuilt unchanged
# by the shared rebind map.
struct _BRMConstantSubstitution <: _BRMRebindPass
    values::Dict{Symbol,Any}
    rebuilt::_BRMRebuiltDeclarations
end
_BRMConstantSubstitution(values) =
    _BRMConstantSubstitution(values, _BRMRebuiltDeclarations())
function _brm_rebind_value(x::NamedColumn, s::_BRMConstantSubstitution)
    payload = parent(x)
    haskey(s.values, name(x)) && _brm_is_constant_declaration(payload) &&
        return NamedColumn(name(x), DataColumn(s.values[name(x)]))
    payload isa Union{DataColumn,MissingColumn} && return x
    _brm_rebuild_declaration(x, s, s.rebuilt)
end

# Rebinding a constant to a replay frame keeps it evaluable there when the
# frame carries its inputs, and leaves an absent input unbound instead of
# refusing: frozen replay restores the fitted value without reading them. The
# value of the old inputs is dropped, and the new ones are not evaluated here,
# because a frozen replay never needs them to be (`_brm_evaluate_constants`).
function _brm_rebind_value(x::ExprColumn{typeof(constant)}, df)
    inputs = map(input -> _brm_rebind_constant_input(input, df), Base.tail(getargs(x)))
    _brm_constant_with(ExprColumn(constant, first(getargs(x)), inputs...), nothing)
end
# The value a replay frame already carries for the constant `key`, or `nothing`
# (`_BRMReplayData`, rk_reprocess.jl).
_brm_replay_constant(_df, _key) = nothing
_brm_replay_constant(frame::_BRMRebindFrame, key::Symbol) =
    _brm_replay_constant(frame.df, key)
_brm_rebind_constant_input(input, _df) = input
_brm_rebind_constant_input(input::NamedColumn, df) =
    _brm_df_has_column(df, name(input)) ?
        NamedColumn(name(input), DataColumn(_brm_df_column(df, name(input)))) :
        NamedColumn(name(input), MissingColumn())

_brm_constant_argument(_key, input::_BRMConstantScopeValue) = input.value
_brm_constant_argument(key, input::NamedColumn) =
    _brm_constant_argument(key, input, parent(input))
_brm_constant_argument(_key, _input, payload::DataColumn) = parent(payload)
_brm_constant_argument(key, input, ::_BRMComponentInput) =
    _brm_constant_model_input(key, name(input))
_brm_constant_argument(key, input, ::MissingColumn) = error(
    "BRM: `$key = constant(...)` reads `$(name(input))`, which the data " *
    "does not supply and the builder's scope does not define")

_brm_constant_is_bound(node::ExprColumn{typeof(constant)}) =
    all(input -> input isa _BRMConstantScopeValue || parent(input) isa DataColumn,
        Base.tail(getargs(node)))

# The same constant, holding `outcome` (`_BRMConstantSpec`).
function _brm_constant_with(node::ExprColumn{typeof(constant)}, outcome)
    spec = first(getargs(node))
    ExprColumn(constant,
        _BRMConstantSpec(spec.expression, spec.inputs, spec.evaluate, outcome),
        Base.tail(getargs(node))...)
end

# What the expression makes of its inputs, all bound: the only place a constant
# is evaluated outside RKBRMI's graph. A failure is a result too, kept as text
# (an exception can hold a module, which `deepcopy` of a model refuses).
#
# `spec.evaluate` is the closure the `@brm` expansion defined. A body built
# from a runtime string and `Core.eval`'d inside a function defines it in a
# world newer than that function's, and the model is bound in the same
# function, so the closure is called in the newest world (snag
# `declared-a-data-8e5f1f07`).
function _brm_constant_outcome(node::ExprColumn{typeof(constant)}, key::Symbol=:_)
    arguments = map(input -> _brm_constant_argument(key, input), Base.tail(getargs(node)))
    value = try
        Base.invokelatest(first(getargs(node)).evaluate, arguments...)
    catch err
        err isa InterruptException && rethrow()
        return _BRMConstantFailure(true, sprint(showerror, err))
    end
    admitted = _brm_constant_value(value)
    isnothing(admitted) || return Some(admitted)
    _BRMConstantFailure(false, "$(repr(value)) (::$(typeof(value)))")
end

# The constant as the builder binds it: evaluated, when the data supplies every
# input. A component's body is bound to its call's arguments instead
# (`_BRMCellFormulaInputs`), which leaves its constants unevaluated.
function _brm_bind_constant(@nospecialize(_df), spec::_BRMConstantSpec, inputs...)
    node = ExprColumn(constant, spec, inputs...)
    _brm_constant_is_bound(node) ? _brm_constant_with(node, _brm_constant_outcome(node)) : node
end

# The constant's value, or the error of an expression that gave none. An array
# is copied: the model's own value is shared by every backend built from it.
function _brm_evaluate_constant(key::Symbol, node::ExprColumn{typeof(constant)}; prefix)
    spec = first(getargs(node))
    outcome = isnothing(spec.outcome) ? _brm_constant_outcome(node, key) : spec.outcome
    outcome isa Some && return copy(something(outcome))
    declaration = "`$key = constant($(spec.expression))`"
    outcome.threw && error("$prefix: evaluating $declaration failed: ", outcome.detail)
    error("$prefix: $declaration evaluated to $(outcome.detail); a constant is one " *
        "finite real number or an array of them")
end

# The constants of a model, by name, set to the given outcomes.
struct _BRMConstantOutcomes <: _BRMRebindPass
    outcomes::Dict{Symbol,Any}
    rebuilt::_BRMRebuiltDeclarations
end
_BRMConstantOutcomes(outcomes) =
    _BRMConstantOutcomes(outcomes, _BRMRebuiltDeclarations())
function _brm_rebind_value(x::NamedColumn, s::_BRMConstantOutcomes)
    payload = parent(x)
    payload isa Union{DataColumn,MissingColumn} && return x
    outcome = get(s.outcomes, name(x), nothing)
    if outcome isa _BRMComponentCall && payload isa ExprColumn{typeof(~)}
        return get!(s.rebuilt, x) do
            lhs, call = getargs(_brm_rebind_value(payload, s), 2)
            prepared = _brm_respelled_as(call, outcome, getargs(call)...; getkwargs(call)...)
            NamedColumn(name(x), _brm_respelled(payload, lhs, prepared; getkwargs(payload)...))
        end
    end
    !isnothing(outcome) && _brm_is_constant_declaration(payload) ||
        return _brm_rebuild_declaration(x, s, s.rebuilt)
    get!(s.rebuilt, x) do
        lhs, node = getargs(payload, 2)
        NamedColumn(name(x), ExprColumn(assign, lhs,
            _brm_constant_with(node, outcome); getkwargs(payload)...))
    end
end
_brm_rebind_value(x::ExprColumn{typeof(constant)}, ::_BRMConstantOutcomes) = x

"""
    _brm_evaluate_constants(brmi; fitted) -> BRMI

Give every constant of `brmi` the value a backend reads: `fitted(name, source)`,
the one a replay restores from its fit, or else the model's own. A model bound by
its builder holds its constants already and is returned unchanged; only one a
replay rebound to new data (`_brm_rebind_brmi`) evaluates them here, once. A
constant whose input is unbound stays unevaluated for `_brm_resolve_constants`
to refuse.
"""
Base.@nospecializeinfer function _brm_evaluate_constants(@nospecialize(brmi::BRMI);
        fitted=(_name, _source) -> nothing, call=nothing)
    # A component can be instantiated repeatedly. Bind its constants when
    # its arguments first become available, then reuse those outcomes.
    outcomes = isnothing(call) ? Dict{Symbol,Any}() : call.outcomes
    for (key, op) in _brm_operation_entries(brmi)
        op isa NamedColumn && !haskey(outcomes, key) || continue
        if parent(op) isa ExprColumn{typeof(~)}
            rhs = last(getargs(parent(op)))
            rhs isa ExprColumn && getf(rhs) isa BRMComponent || continue
            # A nested call's body is rebuilt on every visit. Keep its
            # binding in the enclosing call. A saved fit needs a private
            # binding so opening it cannot change the supplied model.
            frozen = _brm_frozen_replay()
            if !isnothing(call) || !(rhs isa ExprColumn{_BRMComponentCall}) ||
                    (!isnothing(frozen) && !isnothing(frozen.fits))
                outcomes[key] = _brm_component_call(key, getf(rhs), call)
            end
            continue
        end
        _brm_is_constant_declaration(parent(op)) || continue
        node = last(getargs(parent(op), 2))
        value = if isnothing(call) || isnothing(call.saved)
            fitted(key, _brm_constant_source(node))
        else
            haskey(call.saved, key) || _brm_fit_not_exported(:constant, key)
            call.saved[key]
        end
        held = first(getargs(node)).outcome
        if !isnothing(value)
            held isa Some && isequal(something(held), value) || (outcomes[key] = Some(value))
        elseif isnothing(held) && _brm_constant_is_bound(node)
            outcomes[key] = _brm_constant_outcome(node)
        end
    end
    isempty(outcomes) ? brmi : _brm_rebind_brmi(brmi, _BRMConstantOutcomes(outcomes))
end

# A constant is one finite real number, or an array of finite real numbers
# whose shape its evaluation fixes. Its shape is not restricted here: the value
# becomes a data field, so it goes wherever a data field of that shape does. An
# array is copied into a fresh `Array` of its elements' promoted type, so the
# fitted value never aliases a data column or anything else the expression
# returned.
_brm_constant_value(_value) = nothing
_brm_constant_value(value::Real) = value isa Bool || !isfinite(value) ? nothing : value
function _brm_constant_value(value::AbstractArray)
    all(v -> v isa Real && !(v isa Bool) && isfinite(v), value) || return nothing
    T = isempty(value) ? Float64 :
        isconcretetype(eltype(value)) ? eltype(value) : mapreduce(typeof, promote_type, value)
    Array{T}(value)
end

"""
    _brm_resolve_constants(brmi; fitted, require_fitted, prefix) -> (resolved, constants)

Replace every `name = constant(expr)` declaration of `brmi` by a data field
holding its value (a scalar or an array). `fitted(name, source)` returns a
value restored from a fitted model, or `nothing` to take the model's own
(`_brm_evaluate_constant`). With `require_fitted=true`, the model's own value
must already be bound. Returns the resolved `BRMI` and one `(; name, value, source,
node)` per constant, in formula order. A model without constants is returned
unchanged.
"""
Base.@nospecializeinfer function _brm_resolve_constants(@nospecialize(brmi::BRMI);
        fitted=(_name, _source) -> nothing, require_fitted::Bool=false, prefix::AbstractString="BRM")
    resolved = Any[]
    for (key, op) in _brm_operation_entries(brmi)
        op isa NamedColumn && _brm_is_constant_declaration(parent(op)) || continue
        node = last(getargs(parent(op), 2))
        source = _brm_constant_source(node)
        value = fitted(key, source)
        if require_fitted && isnothing(value) && isnothing(first(getargs(node)).outcome)
            error("$prefix: missing fitted constant `$key`. Rebuild the model that produced the draws.")
        end
        isnothing(value) && (value = _brm_evaluate_constant(key, node; prefix))
        push!(resolved, (; name=key, value, source, node))
    end
    isempty(resolved) && return brmi, ()
    values = Dict{Symbol,Any}(c.name => c.value for c in resolved)
    _brm_rebind_brmi(brmi, _BRMConstantSubstitution(values)), Tuple(resolved)
end

# ---- data-only assignments: `name = f(columns...)` ------------------------
#
# An assignment whose right-hand side reads data alone (data columns, scalar
# data fields, resolved constants, other such assignments) is itself data, so
# every site that accepts a raw column accepts it (user decision `1tb1jrg`). A
# backend resolves it, after the constants, into an ordinary data field holding
# its value, as `_brm_resolve_constants` does. Its right-hand side is evaluated
# with the model-scope semantics RKBRMI emits (`_rk_value_expr!`): arithmetic,
# comparisons and built-in math apply per element, indexing and vector literals
# keep their own meaning, and any other call takes whole arrays. SBBRMI binds
# the value as data; RKBRMI computes it in its graph from the assignment's own
# inputs (`_rk_attach_data_assignments!`). A call with no Julia method for its
# data (a Stan-only `@deffun`) leaves the assignment as it is.
struct _BRMDataAssignmentSubstitution <: _BRMRebindPass
    values::Dict{Symbol,Any}
    rebuilt::_BRMRebuiltDeclarations
end
_BRMDataAssignmentSubstitution(values) =
    _BRMDataAssignmentSubstitution(values, _BRMRebuiltDeclarations())
function _brm_rebind_value(x::NamedColumn, s::_BRMDataAssignmentSubstitution)
    payload = parent(x)
    haskey(s.values, name(x)) && payload isa ExprColumn{typeof(assign)} &&
        return NamedColumn(name(x), DataColumn(s.values[name(x)]))
    payload isa Union{DataColumn,MissingColumn} && return x
    _brm_rebuild_declaration(x, s, s.rebuilt)
end

struct _BRMDataAssignments
    values::Dict{Symbol,Any}
    inputs::Dict{Symbol,Set{Symbol}}
    unresolved::Set{Symbol}
    prefix::String
    # Whether the assignments are observed (`ly = log.(yp)`, then `ly .~ …`).
    # Such a value is data, also where it reads a response: a read of `yp`
    # below `yp .~ …` is its observed column. Any other assignment reads that
    # response as a model value, which a prior draw simulates.
    observed::Bool
end
_BRMDataAssignments(prefix; observed=false) = _BRMDataAssignments(Dict{Symbol,Any}(),
    Dict{Symbol,Set{Symbol}}(), Set{Symbol}(), prefix, observed)
_brm_observes_assignment(op) = parent(op) isa ExprColumn{typeof(~)}

_brm_is_elementwise_builtin(f) = haskey(_RK_DERIVED_BINOPS, f) ||
    haskey(_RK_DERIVED_CMP, f) || haskey(_RK_DERIVED_MATH, f)

# A value a data field can hold.
_brm_is_data_value(_x) = false
_brm_is_data_value(::Union{Real,AbstractString}) = true
_brm_is_data_value(::AbstractArray) = true

# The value of a data-only node, or `nothing` when it reads a model value (a
# parameter, a predictor, an assignment that is not data-only) or calls
# something without a Julia method for its data. `inputs` collects the data
# fields it reads.
_brm_data_assignment_value(x, state, inputs) =
    _brm_data_assignment_value(x, state, inputs, state.observed)
_brm_data_assignment_value(x::Real, _state, _inputs, _observed) = x
# The whole dimension of an index, `d[:, 2]`.
_brm_data_assignment_value(x::Colon, _state, _inputs, _observed) = x
_brm_data_assignment_value(_x, _state, _inputs, _observed) = nothing
function _brm_data_assignment_value(x::NamedColumn, state, inputs, observed)
    backing = parent(x)
    # A builder without y resolves a read above `y ~ ...` to the declaration.
    # A fitted data assignment read its raw column, even on a later replay
    # that supplies y again.
    if backing isa DataColumn || observed
        data = _brm_julia_data(x)
        isnothing(data) || (push!(inputs, name(x)); return data)
    end
    backing isa ExprColumn{typeof(assign)} || return nothing
    value = _brm_data_assignment!(state, name(x), last(getargs(backing, 2)))
    value === nothing || push!(inputs, name(x))
    value
end
function _brm_data_assignment_value(@nospecialize(x::ExprColumn), state, inputs, observed)
    f = getf(x)
    (f === assign || f === (~) || _brm_is_term_head(f) ||
        (f isa Type && f <: Distributions.Distribution)) && return nothing
    evaluate(@nospecialize(arg)) = _brm_data_assignment_value(arg, state, inputs, observed)
    args = _brm_map_operands(evaluate, getargs(x))
    any(isnothing, _brm_operands(args)) && return nothing
    kwargs = _brm_map_operands(evaluate, getkwargs(x))
    any(isnothing, _brm_operands(kwargs)) && return nothing
    # Propagate the missing input through data calls. Only a consumer that
    # needs values or a length during planning has to refuse the design.
    for arg in Any[args..., kwargs...]
        arg isa _BRMAbsentResponse && return arg
    end
    # A predictor's shape check can reach this call during syntax binding.
    # Leave caller-defined functions for the backend, as in _brm_probe_value.
    _brm_check_probe_call(f, args, kwargs)
    value = try
        _brm_assigned_call(f, args, kwargs)
    catch err
        error("$(state.prefix): evaluating the data-only call `$x` failed: ",
            sprint(showerror, err))
    end
    value === nothing ? nothing : something(value)
end

# What a call in an assignment computes from the values of its operands, in
# `Some`, or `nothing` when `f` has no Julia method for them. The plain node of
# an operator or math function is its entrywise call, indexing and vector
# literals keep their own meaning, and any other call takes whole arrays. A
# formula's calls apply to each entry instead (`_brm_data_call`).
function _brm_assigned_call(f, args::Tuple, kwargs::NamedTuple)
    if isempty(kwargs)
        (f === getindex || f === Base.vect) && return Some(f(args...))
        _brm_is_elementwise_builtin(f) && return Some(broadcast(f, args...))
    end
    hasmethod(f, Tuple{map(typeof, args)...}, keys(kwargs)) || return nothing
    Some(Base.invokelatest(f, args...; kwargs...))
end

# The assignment an operation declares: the assignment itself, or the one an
# observation statement observes under the same name (`ly = log(yp)` followed
# by `ly ~ Normal(mu, sigma)` takes the name `ly` for the observation).
_brm_assignment_column(_op) = nothing
function _brm_assignment_column(op::NamedColumn)
    payload = parent(op)
    payload isa ExprColumn{typeof(assign)} && return op
    payload isa ExprColumn{typeof(~)} || return nothing
    lhs = first(getargs(payload))
    lhs isa NamedColumn && name(lhs) === name(op) &&
        parent(lhs) isa ExprColumn{typeof(assign)} ? lhs : nothing
end

function _brm_data_assignment!(state::_BRMDataAssignments, key::Symbol, rhs)
    haskey(state.values, key) && return state.values[key]
    key in state.unresolved && return nothing
    inputs = Set{Symbol}()
    frozen = _brm_frozen_replay()
    observed = state.observed || frozen !== nothing && frozen.fits !== nothing &&
        haskey(frozen.fits, (:data_assignment, key))
    value = _brm_data_assignment_value(rhs, state, inputs, observed)
    # A value no data field can hold (a tuple) keeps its assignment, and so
    # does every assignment that reads it.
    (value === nothing || !_brm_is_data_value(value)) &&
        (push!(state.unresolved, key); return nothing)
    state.inputs[key] = inputs
    state.values[key] = value
end

# An unavailable call tells us neither whether it produced a column nor its
# element type. Keep that distinction from the fit without retaining rows.
# Older exports lack this metadata and keep the omitted input's element type.
function _brm_assignment_column_value(key, value)
    frozen = _brm_frozen_replay()
    frozen === nothing && return value
    tag = (:data_assignment, key)
    if value isa _BRMAbsentResponse
        kind = if frozen.fits === nothing
            column = get(frozen.training, key, nothing)
            column isa AbstractArray ? eltype(column) : :scalar
        else
            get(frozen.fits, tag, eltype(value))
        end
        value = kind isa Type ? _BRMAbsentResponse{kind}(value.name) : nothing
    else
        kind = value isa AbstractArray ? eltype(value) : :scalar
    end
    _brm_record_fit(frozen, tag, kind)
    value
end

"""
    _brm_resolve_data_assignments(brmi; prefix) -> (resolved, assignments)

Replace every column-valued data-only assignment of `brmi` (one that reads at
least one data field and no model value) by a data field holding its value. A
scalar one stays a model value, which such a column computes inline, unless a
`~` statement observes it: what a likelihood reads is always data. Returns
the resolved `BRMI` and one `(; name, value, node, inputs)` per resolved
assignment in formula order: `node` is its right-hand side as written and
`inputs` the data fields and resolved assignments it reads. A model without
one is returned unchanged.
"""
Base.@nospecializeinfer function _brm_resolve_data_assignments(@nospecialize(brmi::BRMI);
        prefix::AbstractString="BRM")
    read = _BRMDataAssignments(prefix)
    observing = _BRMDataAssignments(prefix; observed=true)
    resolved = Any[]
    for (key, op) in _brm_operation_entries(brmi)
        assignment = _brm_assignment_column(op)
        assignment === nothing && continue
        node = last(getargs(parent(assignment), 2))
        observed = _brm_observes_assignment(op)
        state = observed ? observing : read
        value = _brm_data_assignment!(state, key, node)
        (value === nothing || isempty(state.inputs[key]) && !observed) && continue
        value = _brm_assignment_column_value(key, value)
        value === nothing && continue
        # A literal alone (`n = 3`) reads no data and stays a model constant. A
        # scalar (`m = mean(x)`) stays a model value that a prior or bound reads
        # by name; a column assignment that reads it computes it inline.
        value isa AbstractArray || observed || continue
        push!(resolved, (; name=key, value, node, inputs=state.inputs[key]))
    end
    isempty(resolved) && return brmi, ()
    values = Dict{Symbol,Any}(a.name => a.value for a in resolved)
    _brm_rebind_brmi(brmi, _BRMDataAssignmentSubstitution(values)), Tuple(resolved)
end

# Materialise a user data vector without silently deleting missing rows. A
# likelihood decorator may deliberately keep its response out of this generic
# data dict and model the missing values itself; that decision is made by the
# prepass below.
function _brm_data_vec(col_name::Symbol, raw)
    if eltype(raw) >: Missing
        any(ismissing, raw) && _brm_refuse_missing(col_name, all(ismissing, raw))
        return collect(nonmissingtype(eltype(raw)), raw)
    end
    raw
end
function _brm_refuse_missing(column, all_missing=false)
    redirect = all_missing ?
        " If `$column` is the response and you want prior draws, " *
        "omit the column from the data instead of filling it with " *
        "`missing` — an omitted response builds the unconditioned " *
        "(prior) program with the model unchanged (Stan backend)." : ""
    error(
        "BRM backend lowering: data column `$column` contains " *
        "`missing` values. BRM never silently drops rows. Either " *
        "drop/impute them before building the model, or use a " *
        "response decorator that models missing observations " *
        "explicitly." * redirect)
end
# A record or a tuple keeps its fields. The element type of one that mixes numbers and
# arrays is `Any`, as of a column that may hold `missing`. A `missing` inside a field
# matters only where the model reads that field (`_sb_stan_data_part`).
function _brm_data_vec(col_name::Symbol, raw::Union{Tuple,NamedTuple})
    any(ismissing, raw) && _brm_refuse_missing(col_name)
    map(_brm_data_field, raw)
end
_brm_data_field(value) = value
_brm_data_field(value::Union{Tuple,NamedTuple}) = map(_brm_data_field, value)
_brm_data_field(value::AbstractArray) = eltype(value) >: Missing && !any(ismissing, value) ?
    collect(nonmissingtype(eltype(value)), value) : value

# Generic likelihood-LHS prepass. Each decorator claims its own bucket in the
# context; no concrete backend or walker needs to know the decorator list.
_brm_visit_op!(_, @nospecialize(_op)) = nothing
_brm_visit_op!(ctx, @nospecialize(op::NamedColumn)) = _brm_visit_op!(ctx, parent(op))
_brm_visit_op!(ctx, @nospecialize(op::ExprColumn{typeof(~)})) =
    _brm_register_sampling_lhs!(ctx, first(getargs(op, 2)))

_brm_register_sampling_lhs!(_, @nospecialize(_lhs)) = nothing
_brm_register_sampling_lhs!(ctx::AbstractDict,
                            lhs::ExprColumn{typeof(mi)}) =
    _brm_register_skipped_inner!(ctx, only(getargs(lhs)))

Base.@nospecializeinfer function _brm_sampling_prepass(@nospecialize(brmi::BRMI))
    prepass = Dict{Symbol,Any}()
    for op in _brm_operation_values(brmi)
        _brm_visit_op!(prepass, op)
    end
    prepass
end

_brm_register_skipped_inner!(_, _) = nothing
# A skipped column never reaches the materialized data as itself, yet it can be
# the only observation that sizes an intercept-only predictor (`log(sigma) ~ 1`
# read by `mi(y) ~ ...`), so its row count is recorded beside the skip.
function _brm_register_skipped_inner!(ctx::AbstractDict, inner::NamedColumn)
    push!(get!(ctx, :skip_data, Set{Symbol}()), name(inner))
    rows = _brm_skipped_column_rows(parent(inner))
    isnothing(rows) || (get!(ctx, :skipped_rows, Dict{Symbol,Int}())[name(inner)] = rows)
    nothing
end
_brm_skipped_column_rows(backing::DataColumn) = _brm_skipped_column_rows(parent(backing))
_brm_skipped_column_rows(raw::AbstractVector) = length(raw)
_brm_skipped_column_rows(_) = nothing

# The row count of observation source `source` when the backends materialize
# it themselves (an `mi(...)` column), else `nothing`.
_brm_skipped_observation_rows(context, source) =
    get(get(context.prepass, :skipped_rows, Dict{Symbol,Int}()), source, nothing)

# Multi-membership-only sources are Julia-side preprocessing inputs, not raw
# backend data. A source also used elsewhere remains ordinary model data.
# `seen` holds the definitions entered so far, here and in the walkers below.
_brm_collect_mm_sources!(_, @nospecialize(_x), _seen) = nothing
_brm_collect_mm_sources!(out, @nospecialize(x::NamedColumn), seen) =
    _brm_first_visit!(seen, x) ? _brm_collect_mm_sources!(out, parent(x), seen) : nothing
_brm_collect_mm_sources!(out, @nospecialize(x::ExprColumn), seen) =
    _brm_foreach_child((@nospecialize(a)) -> _brm_collect_mm_sources!(out, a, seen), x)
function _brm_collect_mm_sources!(out, @nospecialize(x::MultiMembershipTerm), _seen)
    foreach(g -> push!(out, name(g)), getargs(x))
    weights = getfield(x, :weights)
    isnothing(weights) || foreach(w -> push!(out, name(w)), weights)
end
function _brm_collect_mm_sources!(out, @nospecialize(x::JointResponseColumn), seen)
    foreach(a -> _brm_collect_mm_sources!(out, a, seen), joint_response_columns(x))
end

_brm_collect_non_mm_sources!(_, @nospecialize(_x)) = nothing
function _brm_collect_non_mm_sources!(out, @nospecialize(x::NamedColumn))
    parent(x) isa DataColumn && push!(out, name(x))
    nothing
end
_brm_collect_non_mm_sources!(out, @nospecialize(x::ExprColumn)) =
    _brm_foreach_child((@nospecialize(a)) -> _brm_collect_non_mm_sources!(out, a), x)
_brm_collect_non_mm_sources!(_, @nospecialize(_x::ExprColumn{typeof(constant)})) = nothing
_brm_collect_non_mm_sources!(_, @nospecialize(_x::MultiMembershipTerm)) = nothing
function _brm_collect_non_mm_sources!(out, @nospecialize(x::JointResponseColumn))
    foreach(a -> _brm_collect_non_mm_sources!(out, a), joint_response_columns(x))
end

# HSGP `rows=` axes (decision 1fk9b29). A data column read only as the axis of
# `rows=`-masked HSGP terms may hold `missing` in the rows no mask carries: those
# rows contribute nothing, so they read as an inert 0.0. Any other read of the
# column keeps the never-drop-a-row refusal above. `refs.masked` maps each axis
# to its NamedColumn and its terms' mask columns. `refs.component` collects
# arguments prepared by a component's own mi(...) declaration. `refs.other`
# collects ordinary data-column reads.
_brm_classify_data_refs!(_refs, @nospecialize(_x), _seen) = nothing
function _brm_classify_data_refs!(refs, @nospecialize(x::NamedColumn), seen)
    parent(x) isa DataColumn && push!(refs.other, name(x))
    _brm_first_visit!(seen, x) && _brm_classify_data_refs!(refs, parent(x), seen)
    nothing
end
function _brm_classify_data_refs!(refs, @nospecialize(x::ExprColumn), seen)
    rows = getf(x) === hsgp ? get(getkwargs(x), :rows, nothing) : nothing
    rows isa NamedColumn && parent(rows) isa DataColumn || return _brm_foreach_child(
        (@nospecialize(a)) -> _brm_classify_data_refs!(refs, a, seen), x)
    for axis in getargs(x)
        if axis isa NamedColumn && parent(axis) isa DataColumn
            push!(last(get!(refs.masked, name(axis), (axis, NamedColumn[]))), rows)
        else
            _brm_classify_data_refs!(refs, axis, seen)
        end
    end
    _brm_foreach_item((@nospecialize(a)) -> _brm_classify_data_refs!(refs, a, seen), getkwargs(x))
end
_brm_classify_data_refs!(_refs, @nospecialize(_x::ExprColumn{typeof(constant)}), _seen) = nothing
# A component's mi(v) owns the raw argument just as a model-scope mi(v)
# owns its column. Only exempt it in the caller if no other read needs it
# as ordinary data. Match the selected body's formal to the actual argument.
function _brm_classify_data_refs!(refs,
        @nospecialize(x::ExprColumn{F}), seen) where {F<:Union{BRMComponent,_BRMComponentCall}}
    component = getf(x)
    args = _brm_component_arguments(component, x)
    skipped = nothing
    for (input, arg) in zip(component.inputs, args)
        if arg isa NamedColumn && parent(arg) isa DataColumn && parent(parent(arg)) isa AbstractVector
            if skipped === nothing
                instance = _brm_component_instance(component, x; prepare=false)
                skipped = get(_brm_sampling_prepass(instance), :skip_data, ())
            end
            if input in skipped
                push!(refs.component, name(arg))
                continue
            end
        end
        _brm_classify_data_refs!(refs, arg, seen)
    end
end
function _brm_classify_data_refs!(refs, @nospecialize(x::MultiMembershipTerm), seen)
    foreach(a -> _brm_classify_data_refs!(refs, a, seen), getargs(x))
    weights = getfield(x, :weights)
    isnothing(weights) || foreach(a -> _brm_classify_data_refs!(refs, a, seen), weights)
end
_brm_classify_data_refs!(refs, @nospecialize(x::JointResponseColumn), seen) =
    foreach(a -> _brm_classify_data_refs!(refs, a, seen), joint_response_columns(x))

# A top-level data binding (`t = <column>`) declares the column; it is not a read.
Base.@nospecializeinfer function _brm_data_refs(@nospecialize(brmi::BRMI))
    refs = (; masked=Dict{Symbol,Tuple{NamedColumn,Vector{NamedColumn}}}(),
            component=Set{Symbol}(), other=Set{Symbol}())
    seen = _BRMVisitedDeclarations()
    for op in _brm_operation_values(brmi)
        op isa NamedColumn && parent(op) isa DataColumn && continue
        _brm_classify_data_refs!(refs, op, seen)
    end
    component = setdiff(refs.component, refs.other, keys(refs.masked))
    masked = filter(entry -> !(first(entry) in refs.other || first(entry) in refs.component),
        refs.masked)
    (; component, masked)
end

# Each masked-only HSGP axis, with the mask columns of the terms reading it.
_brm_masked_axis_refs(@nospecialize(brmi::BRMI)) = _brm_data_refs(brmi).masked

# The rows any of an axis's masks carries; `masks` pairs each mask's column
# name with its values.
_brm_masked_axis_union(n::Int, masks) =
    reduce((a, b) -> a .| b, (_brm_hsgp_row_mask(raw, n, source) for (source, raw) in masks);
           init=falses(n))

function _brm_masked_axis_rows(masked)
    Dict{Symbol,BitVector}(axis => _brm_masked_axis_union(
            length(parent(parent(column))), [(name(m), parent(parent(m))) for m in masks])
        for (axis, (column, masks)) in masked)
end

# Each masked-only HSGP axis's column as the data holds it.
Base.@nospecializeinfer _brm_masked_axis_columns(@nospecialize(brmi::BRMI)) =
    Dict{Symbol,Any}(axis => parent(parent(column))
        for (axis, (column, _)) in _brm_masked_axis_refs(brmi))

const _BRM_NO_MASKED_AXES = Dict{Symbol,BitVector}()

_brm_collect_data!(_data, @nospecialize(_x), _seen; skip=Set{Symbol}(),
                   masked=_BRM_NO_MASKED_AXES) = nothing
function _brm_collect_data!(data, @nospecialize(x::NamedColumn), seen; skip=Set{Symbol}(),
                            masked=_BRM_NO_MASKED_AXES)
    backing = parent(x)
    if backing isa DataColumn && !(name(x) in skip)
        data[name(x)] = haskey(masked, name(x)) ?
            _brm_axis_values(parent(backing), masked[name(x)],
                             "BRM backend lowering: data column `$(name(x))`") :
            _brm_data_vec(name(x), parent(backing))
    end
    _brm_first_visit!(seen, x) && _brm_collect_data!(data, backing, seen; skip, masked)
    nothing
end
_brm_collect_data!(data, @nospecialize(x::ExprColumn), seen; skip=Set{Symbol}(),
                   masked=_BRM_NO_MASKED_AXES) =
    _brm_foreach_child((@nospecialize(a)) -> _brm_collect_data!(data, a, seen; skip, masked), x)
# The model reads a constant's value, never its inputs: `expr` takes them whole,
# once, when the constant resolves (`_brm_resolve_constants`), so a column only
# a constant reads may hold `missing`. Backends resolve constants before
# building this context; the preparation passes over the unresolved model (the
# descriptor's and description's semantics, response pruning, covariate
# resampling) skip them here and in the two source walkers above, so they
# collect the columns the backend does.
_brm_collect_data!(_data, @nospecialize(_x::ExprColumn{typeof(constant)}), _seen;
                   skip=Set{Symbol}(), masked=_BRM_NO_MASKED_AXES) = nothing
function _brm_collect_data!(data, @nospecialize(x::MultiMembershipTerm), seen; skip=Set{Symbol}(),
                            masked=_BRM_NO_MASKED_AXES)
    foreach(a -> _brm_collect_member_data!(data, a, seen; skip, masked), getargs(x))
    weights = getfield(x, :weights)
    isnothing(weights) || foreach(a -> _brm_collect_member_data!(data, a, seen; skip, masked), weights)
end
# An `mm(...)` column may hold `missing`: it marks an absent member, which
# `_brm_prepare_mm` validates and weights 0. Any other read of the same column
# keeps the never-drop-a-row refusal (`_brm_data_vec`), whichever is collected
# first.
_brm_collect_member_data!(data, @nospecialize(x), seen; skip=Set{Symbol}(),
                          masked=_BRM_NO_MASKED_AXES) =
    _brm_collect_data!(data, x, seen; skip, masked)
function _brm_collect_member_data!(data, @nospecialize(x::NamedColumn), seen; skip=Set{Symbol}(),
                                   masked=_BRM_NO_MASKED_AXES)
    backing = parent(x)
    backing isa DataColumn && !(name(x) in skip) && !haskey(masked, name(x)) ||
        return _brm_collect_data!(data, x, seen; skip, masked)
    raw = parent(backing)
    get!(data, name(x)) do
        raw isa AbstractVector && eltype(raw) >: Missing && !any(ismissing, raw) ?
            collect(nonmissingtype(eltype(raw)), raw) : raw
    end
    _brm_collect_data!(data, backing, seen; skip, masked)
end
function _brm_joint_response_values(x::JointResponseColumn;
                                    prefix="BRM backend lowering", allow_imputation=false)
    x.impute && !allow_imputation && error(
        "$prefix: joint `mi([...])` completion is supported by the StanBlocks backend only")
    columns = joint_response_columns(x)
    names = joint_response_names(x)
    all(c -> parent(c) isa DataColumn, columns) || error(
        "$prefix: joint response $(collect(names)) requires every outcome to " *
        "be a data-backed column")
    raw = map(columns) do column
        values = parent(parent(column))
        values isa AbstractVector || error(
            "$prefix: joint outcome `$(name(column))` must be a vector, got " *
            "$(typeof(values))")
        value_type = nonmissingtype(eltype(values))
        value_type <: Real || error(
            "$prefix: joint outcome `$(name(column))` must be real-valued, got " *
            "element type $(eltype(values))")
        !x.impute && any(ismissing, values) && error(
            "$prefix: joint outcome `$(name(column))` contains `missing`. " *
            "`MvNormalCholesky` uses an aligned complete-row likelihood and " *
            "never silently drops or factorizes missing outcome patterns. " *
            "Use `mi([$(join(string.(names), ", "))])` for a partially observed joint block.")
        collected = Float64[ismissing(value) ? 0.0 : value for value in values]
        all(isfinite, collected) || error(
            "$prefix: joint outcome `$(name(column))` contains non-finite values")
        collected
    end
    lengths = map(length, raw)
    all(==(first(lengths)), lengths) || error(
        "$prefix: joint outcomes $(collect(names)) must be row-aligned and have " *
        "equal lengths, got $(collect(lengths))")
    first(lengths) > 0 || error(
        "$prefix: joint outcomes $(collect(names)) must contain at least one row")
    # StanBlocks' top-level ragged-observation contract is the representation
    # that preserves one JOINT density contribution per aligned row.  All cells
    # have the same width here, but keeping the outer row collection explicit
    # prevents a dense matrix from being interpreted as elementwise observations.
    [Float64[values[row] for values in raw] for row in eachindex(first(raw))]
end

# Row-major flat positions are the public block's ordered (row, column) axis.
# Packing never mutates the caller's columns and permits every missing pattern.
function _brm_joint_missing_plan(x::JointResponseColumn; prefix="BRM")
    rows = _brm_joint_response_values(x; prefix, allow_imputation=true)
    raw = map(c -> parent(parent(c)), joint_response_columns(x))
    indices = Int[(row - 1) * length(raw) + column
               for row in eachindex(rows) for column in eachindex(raw)
               if ismissing(raw[column][row])]
    observed = Int[(row - 1) * length(raw) + column
                for row in eachindex(rows) for column in eachindex(raw)
                if !ismissing(raw[column][row])]
    values = Float64[value for row in rows for value in row]
    (; rows, missing_indices=indices, observed_indices=observed,
       observed_values=values[observed])
end

# Pack one ordered response vector per aligned row before concrete emission.
# The target-to-observation map sizes intercept-only mean predictors from the
# explicit scalar row count, while StanBlocks sees a top-level RaggedVector and
# therefore emits one joint density / predictive vector per row.
function _brm_collect_data!(data, @nospecialize(x::JointResponseColumn), _seen; skip=Set{Symbol}(),
                            masked=_BRM_NO_MASKED_AXES)
    values = _brm_joint_response_values(x; allow_imputation=x.impute)
    data[_joint_response_data_key(x)] = values
    data[_joint_response_n_key(x)] = length(values)
    nothing
end

_brm_is_nothing_column(x::NamedColumn) =
    name(x) === :nothing && parent(x) isa MissingColumn

_brm_observation_name(@nospecialize(_lhs)) = nothing
_brm_observation_name(@nospecialize(lhs::NamedColumn)) =
    parent(lhs) isa DataColumn ? name(lhs) : nothing
_brm_observation_name(@nospecialize(lhs::ExprColumn{typeof(ragged)})) =
    _brm_observation_name(first(getargs(lhs)))
_brm_observation_name(@nospecialize(lhs::JointResponseColumn)) = _joint_response_data_key(lhs)
function _brm_observation_name(@nospecialize(lhs::ExprColumn))
    args = getargs(lhs)
    length(args) == 1 ? _brm_observation_name(only(args)) : nothing
end

_brm_collect_rhs_refs!(_target_obs, @nospecialize(_x), _obs_name) = nothing
function _brm_collect_rhs_refs!(target_obs, @nospecialize(x::NamedColumn), obs_name)
    !_brm_is_nothing_column(x) && get!(target_obs, name(x), obs_name)
    nothing
end
_brm_collect_rhs_refs!(target_obs, @nospecialize(x::ExprColumn), obs_name) =
    _brm_foreach_child((@nospecialize(a)) -> _brm_collect_rhs_refs!(target_obs, a, obs_name), x)
_brm_collect_rhs_refs!(target_obs, @nospecialize(x::Tuple), obs_name) =
    _brm_foreach_item((@nospecialize(a)) -> _brm_collect_rhs_refs!(target_obs, a, obs_name), x)
function _brm_collect_rhs_refs!(target_obs, @nospecialize(x::AbstractVector), obs_name)
    foreach(a -> _brm_collect_rhs_refs!(target_obs, a, obs_name), x)
end

Base.@nospecializeinfer function _brm_collect_target_obs(@nospecialize(brmi::BRMI))
    target_obs = Dict{Symbol,Symbol}()
    for op_nc in _brm_operation_values(brmi)
        op_nc isa NamedColumn || continue
        op = parent(op_nc)
        op isa ExprColumn || continue
        getf(op) === (~) || continue
        lhs, rhs = getargs(op, 2)
        obs_name = lhs isa JointResponseColumn ?
            _joint_response_n_key(lhs) : _brm_observation_name(lhs)
        isnothing(obs_name) && continue
        get!(target_obs, obs_name, obs_name)
        _brm_collect_rhs_refs!(target_obs, rhs, obs_name)
    end
    target_obs
end

# A declared gather supplies a predictor's row axis even when its response is
# absent or withheld. Keep this distinct from observed-likelihood activity.
_brm_collect_target_axes!(axes, @nospecialize(_node), _seen) = nothing
function _brm_collect_target_axes!(axes, @nospecialize(node::NamedColumn), seen)
    _brm_first_visit!(seen, node) && _brm_collect_target_axes!(axes, parent(node), seen)
    nothing
end
function _brm_collect_target_axes!(axes, @nospecialize(node::ExprColumn), seen)
    args = getargs(node)
    if getf(node) === ragged && length(args) in (2, 3)
        value, group = args[1], args[2]
        if value isa NamedColumn && group isa NamedColumn && parent(group) isa DataColumn
            sources = get!(axes, name(value), Symbol[])
            name(group) in sources || push!(sources, name(group))
        end
    end
    _brm_foreach_child((@nospecialize(arg)) -> _brm_collect_target_axes!(axes, arg, seen), node)
end
Base.@nospecializeinfer function _brm_collect_target_axes(@nospecialize(brmi::BRMI))
    axes = Dict{Symbol,Vector{Symbol}}()
    seen = _BRMVisitedDeclarations()
    foreach((@nospecialize(node)) -> _brm_collect_target_axes!(axes, node, seen), _brm_operation_values(brmi))
    axes
end
_brm_data_rows(values) = length(values)
_brm_data_rows(values::AbstractMatrix) = size(values, 1)

function _brm_declared_row_axis(context::_BRMBackendContext, target::Symbol)
    sources = get(context.target_axes, target, Symbol[])
    isempty(sources) && return nothing
    all(source -> haskey(context.data, source), sources) || error(
        "BRM preparation: declared row-axis data for predictor `$target` are absent")
    lengths = [_brm_data_rows(context.data[source]) for source in sources]
    all(==(first(lengths)), lengths) || error(
        "BRM preparation: predictor `$target` has declared consumer axes of " *
        "different lengths: $(collect(zip(sources, lengths)))")
    first(sources)
end

"""
    _brm_direct_observations(brmi::BRMI; prefix="BRM backend lowering")

Backend-neutral enumeration of observed likelihood statements: every `name ~
distribution` operation whose LHS names response data. Returns `(key, lhs,
rhs)` records in operation order. Concrete backends admit or reject each
record's decorators, family, and shape. Each record's type embeds its whole
formula tree; planners that only read them as syntax use the vector form,
`_brm_direct_observation_list`, which iterates without compiling per model.
"""
Base.@nospecializeinfer _brm_direct_observations(@nospecialize(brmi::BRMI); prefix="BRM backend lowering") =
    Tuple(_brm_direct_observation_list(brmi; prefix))

Base.@nospecializeinfer function _brm_direct_observation_list(@nospecialize(brmi::BRMI);
        prefix="BRM backend lowering", require_observation=true)
    found = Any[]
    for (key, op_nc) in _brm_operation_entries(brmi)
        op_nc isa NamedColumn || continue
        op = parent(op_nc)
        op isa ExprColumn{typeof(~)} || continue
        lhs, rhs = getargs(op, 2)
        isnothing(_brm_observation_name(lhs)) && continue
        push!(found, (; key, lhs, rhs))
    end
    require_observation && isempty(found) && error(
        "$prefix: direct execution requires at least one observed likelihood")
    found
end

# ---- shared response composition -----------------------------------------

"""
    _BRMResponseModifierPlan

Backend-neutral syntax and materialized bounds for one response wrapper. The
`base` remains a formula distribution expression; concrete backends decide how
to represent its density. Bounds are raw formula values in the syntax plan and
scalars/vectors after materialization.
"""
struct _BRMResponseModifierPlan{B,L,U}
    kind::Symbol
    base::B
    lower::L
    upper::U
end

struct _BRMObservationWeightPlan{D,V<:AbstractVector,C<:AbstractVector}
    kind::Symbol
    distribution::D
    source::Symbol
    values::V
    # The weight column as the data hold it, checked like `values`. An RK
    # program binds it unchanged, so a design's weights stay a raw input.
    column::C
end

"""
    _BRMMissingResponsePlan

Backend-neutral materialization of `mi(y)`: the original partly-missing row
axis, the observed and missing row indices, and the concrete observed values.
Concrete backends decide how missing rows become latent variables and how the
merged response is exposed.
"""
struct _BRMMissingResponsePlan{Y<:AbstractVector,O<:AbstractVector{Int},
                               M<:AbstractVector{Int},V<:AbstractVector,T}
    source::Symbol
    values::Y
    observed_indices::O
    missing_indices::M
    observed_values::V
    # `nothing`, or the group totals of `mi(x)::shares(total, rows)`
    # (`_BRMMissingTotals`): the missing entries are then ordered with the free
    # ones first and each group's after them.
    totals::T
end
_BRMMissingResponsePlan(source, values, observed_indices, missing_indices, observed_values) =
    _BRMMissingResponsePlan(source, values, observed_indices, missing_indices,
                            observed_values, nothing)

function _brm_missing_response_plan(lhs; prefix="BRM backend lowering")
    lhs isa ExprColumn && getf(lhs) === mi || return nothing
    totals = _brm_mi_totals_spec(lhs; prefix)
    kwargs = Base.structdiff(getkwargs(lhs), NamedTuple{_BRM_MI_TOTAL_KEYS})
    population_value = kwargs == (; _brm_population_value=Val(:fresh_covariate))
    (isempty(kwargs) || population_value) || error(
        "$prefix: `mi(response)` accepts no keywords")
    args = getargs(lhs)
    length(args) == 1 || error(
        "$prefix: `mi(response)` expects exactly one argument")
    inner = only(args)
    inner isa NamedColumn || error(
        "$prefix: `mi(...)` expects one named response column, got " *
        "$(typeof(inner))")
    backing = parent(inner)
    backing isa DataColumn || error(
        "$prefix: `mi($(name(inner)))` requires a raw data column with " *
        "missing values, got backing $(typeof(backing))")
    raw = parent(backing)
    # A complete real column has the same observed law and an empty missing
    # coordinate set. Reusing the declaration must not depend on its eltype
    # admitting Missing or force the caller to rewrite its scientific body.
    _brm_missing_response_plan(name(inner), raw; prefix,allow_complete=true, totals)
end

function _brm_missing_response_plan(source::Symbol, raw; prefix="BRM backend lowering",allow_complete=true,
                                    totals=nothing)
    raw isa AbstractVector || error(
        "$prefix: `mi($source)` requires a vector response")
    (allow_complete || Missing <: eltype(raw)) || error(
        "$prefix: `mi($source)` requires a column whose element type " *
        "admits `missing` (got $(eltype(raw))); drop `mi(...)` when there are no NAs")
    value_type = nonmissingtype(eltype(raw))
    value_type <: Real || error(
        "$prefix: `mi($source)` currently requires a real-valued response; " *
        "got non-missing element type $value_type")
    observed_indices = findall(!ismissing, raw)
    missing_indices = findall(ismissing, raw)
    isempty(missing_indices) && !allow_complete && error(
        "$prefix: `mi($source)` found no missing values; drop the wrapper")
    observed_values = collect(value_type, raw[observed_indices])
    isnothing(totals) && return _BRMMissingResponsePlan(
        source, collect(raw), observed_indices, missing_indices,
        observed_values)
    ordered, group_totals = _brm_missing_totals(source, raw, missing_indices, totals; prefix)
    _BRMMissingResponsePlan(
        source, collect(raw), observed_indices, ordered,
        observed_values, group_totals)
end

_brm_observation_weight_kind(f) =
    f === aweights || f === AnalyticWeights ? :analytic :
    f === fweights || f === FrequencyWeights ? :frequency :
    f === weights || f === Weights ? :power :
    f === pweights || f === ProbabilityWeights ? :probability :
    f === uweights || f === UnitWeights ? :unit : nothing

# `nobs === nothing` is an omitted response: there are no response values to
# match, and the weights still describe the rows the response would have.
# Checks the weight column as the data hold it, without copying it.
function _brm_check_observation_weight_values(
        kind::Symbol, raw, nobs::Union{Integer,Nothing}, target::Symbol, source::Symbol;
        prefix="BRM backend lowering")
    raw isa AbstractVector{<:Real} || error(
        "$prefix: weight column `$source` for response `$target` must be a real " *
        "vector, got $(typeof(raw))")
    isnothing(nobs) || length(raw) == nobs || error(
        "$prefix: weight column `$source` has length $(length(raw)) but response " *
        "`$target` has length $nobs")
    all(isfinite, raw) || error(
        "$prefix: weight column `$source` for response `$target` contains " *
        "non-finite values")
    if kind === :analytic
        all(>(0), raw) || error(
            "$prefix: analytic/precision weights for response `$target` must be " *
            "strictly positive")
    elseif kind === :frequency
        all(x -> x >= 0 && isinteger(x), raw) || error(
            "$prefix: frequency weights for response `$target` must be " *
            "nonnegative integer-valued counts")
    elseif kind === :power
        all(>=(0), raw) || error(
            "$prefix: power-likelihood weights for response `$target` must be " *
            "nonnegative")
    else
        error("$prefix: internal unsupported observation-weight kind `$kind`")
    end
    raw
end

_brm_prepare_observation_weight_values(kind::Symbol, raw, nobs::Union{Integer,Nothing},
        target::Symbol, source::Symbol; prefix="BRM backend lowering") =
    collect(Float64, _brm_check_observation_weight_values(kind, raw, nobs, target, source;
        prefix))

# The number of rows a response holds; `nothing` when it is omitted.
_brm_observation_count(::Nothing) = nothing
_brm_observation_count(response) = length(response)

# `response === nothing` (or an omitted replay response) plans the weights of
# an omitted response.
function _brm_observation_weight_plan(rhs, target::Symbol, response;
                                      prefix="BRM backend lowering")
    rhs isa ExprColumn && getf(rhs) === weighted || return nothing
    isnothing(response) || response isa AbstractVector || error(
        "$prefix: weighted response `$target` must be a one-dimensional " *
        "observation vector; got $(typeof(response))")
    (; kind, distribution, source_column) = _brm_observation_weight_syntax(
        rhs, target; prefix)
    source = name(source_column)
    raw = parent(parent(source_column))
    values = _brm_prepare_observation_weight_values(
        kind, raw, _brm_observation_count(response), target, source; prefix)
    _BRMObservationWeightPlan(kind, distribution, source, values, raw)
end

# The wrappers an observation's law may stand in, and the law inside them.
const _BRM_RESPONSE_WRAPPERS = (weighted, censored, truncated, interval_censored, coarsened)
Base.@nospecializeinfer function _brm_unwrapped_response_law(@nospecialize(law))
    while law isa ExprColumn && getf(law) in _BRM_RESPONSE_WRAPPERS && !isempty(getargs(law))
        law = first(getargs(law))
    end
    law
end

# The weight kind, the base distribution and the weight column of a
# `weighted(distribution, constructor(column))` likelihood, read from its
# syntax alone; `nothing` for any other likelihood.
function _brm_observation_weight_syntax(rhs, target::Symbol; prefix="BRM backend lowering")
    rhs isa ExprColumn && getf(rhs) === weighted || return nothing
    isempty(getkwargs(rhs)) || error(
        "$prefix: `weighted(distribution, weights)` accepts no keywords")
    args = getargs(rhs)
    length(args) == 2 || error(
        "$prefix: `weighted(distribution, weights)` expects exactly two arguments")
    distribution, weight = args
    distribution isa ExprColumn || error(
        "$prefix: first argument of `weighted` for response `$target` must be a " *
        "distribution call, got $(typeof(distribution))")
    weight isa ExprColumn || error(
        "$prefix: second argument of `weighted` must be a StatsBase weight " *
        "constructor, got $(typeof(weight))")
    isempty(getkwargs(weight)) || error(
        "$prefix: `weighted(..., $(getf(weight))(...))` does not accept weight " *
        "constructor keywords")
    kind = _brm_observation_weight_kind(getf(weight))
    isnothing(kind) && error(
        "$prefix: unsupported weight constructor `$(getf(weight))`; use " *
        "`aweights`, `fweights`, or `weights`")
    kind === :probability && error(
        "$prefix: `ProbabilityWeights` sampling-weight semantics are not " *
        "implemented; they are not interchangeable with likelihood weights")
    kind === :unit && error(
        "$prefix: omit `weighted(...)` for unit weights; write the base " *
        "distribution directly")
    weight_args = getargs(weight)
    length(weight_args) == 1 || error(
        "$prefix: `weighted` expects a one-column StatsBase weight constructor " *
        "such as `aweights(k)`, `fweights(n)`, or `weights(w)`; got " *
        "$(length(weight_args)) arguments for response `$target`")
    source_column = only(weight_args)
    source_column isa NamedColumn && parent(source_column) isa DataColumn || error(
        "$prefix: weights for response `$target` must be built from one raw " *
        "dataframe column, got $(typeof(source_column))")
    (; kind, distribution, source_column)
end

# A cell observation whose weight is a StatsBase constructor keeps that
# constructor's formula-level meaning, in the call form
# `weighted(Family(args...), constructor(v))` and in the token form
# `weighted(family, constructor(v), args...)` alike: `weights(w)` and
# `fweights(n)` scale each row's log density exactly as the bare weight `v`
# does, and `aweights(k)` is the precision weight of a Normal,
# `Normal(m, s ./ sqrt.(k))`. Each backend rewrites the authored law with this
# before its own translation. `callable(head)` resolves a call head or family
# token in the cell's scope (`nothing` when unbound); `normal(c)` says whether
# `c` is a Normal family. A bare weight leaves `law` unchanged.
function _brm_cell_typed_weight(callable, law, prefix; normal=(c -> c === Normal))
    keyword(arg) = Meta.isexpr(arg, (:parameters, :kw))
    positions = [i for i in 2:length(law.args) if !keyword(law.args[i])]
    length(positions) >= 2 || return law
    family, weight = law.args[positions[1]], law.args[positions[2]]
    # Both bare weights and StatsBase weights can wrap a broadcast law.
    # Keep its arguments intact for nested wrappers and cell calculations.
    if _brm_is_broadcast_call(family)
        family = _brm_cell_base_call(family)
        args = copy(law.args)
        args[positions[1]] = family
        law = Expr(:call, args...)
    end
    Meta.isexpr(weight, :call) || return law
    constructor = callable(first(weight.args))
    kind = _brm_observation_weight_kind(constructor)
    kind === nothing && return law
    label = nameof(constructor)
    kind === :probability && error(
        "$prefix: `$label(...)` sampling-weight semantics are not implemented; " *
        "they are not interchangeable with likelihood weights")
    kind === :unit && error(
        "$prefix: omit `weighted(...)` for unit weights; write the base " *
        "distribution directly")
    arguments = weight.args[2:end]
    length(arguments) == 1 && !keyword(only(arguments)) || error(
        "$prefix: `$label(...)` in a cell takes exactly one weight value")
    value = only(arguments)
    if kind !== :analytic
        args = copy(law.args)
        args[positions[2]] = value
        return Expr(:call, args...)
    end
    head, args = if Meta.isexpr(family, :call)
        length(law.args) == 3 || error(
            "$prefix: `weighted(Family(args...), $label(...))` takes no further " *
            "arguments; the family's arguments belong on its call")
        first(family.args), family.args[2:end]
    else
        family, Any[law.args[i] for i in 2:length(law.args) if i ∉ positions[1:2]]
    end
    normal(callable(head)) || error(
        "$prefix: analytic weights `$label(...)` support only Normal " *
        "observations; this cell observes `$head`")
    !any(keyword, args) && length(args) <= 2 || error(
        "$prefix: `$head` takes at most a location and a scale under `$label(...)`")
    location = length(args) >= 1 ? args[1] : 0.0
    scale = length(args) == 2 ? args[2] : 1.0
    Expr(:call, head, location, :($scale ./ sqrt.($value)))
end

_brm_normalize_response_bound(::Nothing) = nothing
_brm_normalize_response_bound(x::NamedColumn) =
    _brm_is_nothing_column(x) ? nothing : x
_brm_normalize_response_bound(x) = x

# `omitted`: the response itself is omitted, so the statement draws from the
# base law and no endpoint is conditioned on. A `coarsened` upper column is then
# never read and may be omitted too; observed, it must be data.
function _brm_response_modifier_plan(wrapper, args, kwargs::NamedTuple;
                                     prefix="BRM backend lowering", omitted::Bool=false)
    kind = wrapper === truncated || wrapper === :truncated ? :truncated :
           wrapper === censored || wrapper === :censored ? :censored :
           wrapper === interval_censored || wrapper === :interval_censored ?
               :interval_censored : nothing
    if isnothing(kind) && (wrapper === coarsened || wrapper === :coarsened)
        length(args) == 1 || error(
            "$prefix: `coarsened` expects one base `Ordinal(...)` argument")
        keys(kwargs) == (:upper,) || error(
            "$prefix: `coarsened` requires exactly the `upper` keyword; the " *
            "response column holds each row's lowest category")
        base = only(args)
        base isa ExprColumn && getf(base) === Ordinal || error(
            "$prefix: `coarsened` supports an `Ordinal(structure, link, eta)` or " *
            "`Ordinal(structure, link, eta, thresholds[, discrimination])` base; got " *
            "`$(base isa ExprColumn ? nameof(getf(base)) : typeof(base))`")
        upper = _brm_normalize_response_bound(kwargs.upper)
        upper isa NamedColumn && (parent(upper) isa DataColumn ||
            omitted && parent(upper) isa MissingColumn) || error(
            "$prefix: `coarsened` `upper` must name an observed data column of " *
            "category labels")
        return _BRMResponseModifierPlan(:coarsened, base, nothing, upper)
    end
    isnothing(kind) && return nothing

    if kind === :interval_censored
        length(args) == 1 || error(
            "$prefix: `interval_censored` expects one base distribution argument")
        keys(kwargs) == (:upper,) || error(
            "$prefix: `interval_censored` requires exactly the `upper` keyword; " *
            "the response column is the interval lower endpoint")
        base = only(args)
        return _BRMResponseModifierPlan(
            kind, base, nothing,
            _brm_normalize_response_bound(kwargs.upper))
    end

    length(args) in (1, 3) || error(
        "$prefix: `$kind` expects a base distribution and either keyword " *
        "bounds or positional `(lower, upper)` bounds, got $(length(args)) arguments")
    lower, upper = if length(args) == 3
        isempty(kwargs) || error(
            "$prefix: `$kind` cannot mix positional bounds with keyword bounds")
        (_brm_normalize_response_bound(args[2]),
         _brm_normalize_response_bound(args[3]))
    else
        unknown = setdiff(collect(keys(kwargs)), [:lower, :upper])
        isempty(unknown) || error(
            "$prefix: `$kind` accepts only `lower` and `upper` keywords, got $unknown")
        (_brm_normalize_response_bound(get(kwargs, :lower, nothing)),
         _brm_normalize_response_bound(get(kwargs, :upper, nothing)))
    end
    isnothing(lower) && isnothing(upper) && error(
        "$prefix: `$kind` needs at least one non-`nothing` bound")
    omitted || _brm_refuse_empty_bounds(lower, upper, "$prefix: `$kind`")
    _BRMResponseModifierPlan(kind, first(args), lower, upper)
end

function _brm_response_modifier_plan(rhs;
                                     prefix="BRM backend lowering", omitted::Bool=false)
    rhs isa ExprColumn || return nothing
    _brm_response_modifier_plan(
        getf(rhs), getargs(rhs), getkwargs(rhs); prefix, omitted)
end

function _brm_materialize_response_bound(bound, data::AbstractDict, n::Integer,
                                         label::Symbol;
                                         prefix="BRM backend lowering")
    isnothing(bound) && return nothing
    raw = if bound isa NamedColumn && parent(bound) isa DataColumn
        get(data, name(bound), parent(parent(bound)))
    else
        _brm_materialize_data_expression(bound)
    end
    raw isa Real || raw isa AbstractVector{<:Real} || error(
        "$prefix: response $label bound must be a numeric scalar or a pure " *
        "expression over raw numeric data columns")
    raw isa Real && return raw
    length(raw) == n || error(
        "$prefix: response $label bound has $(length(raw)) rows; expected $n")
    collect(raw)
end

_brm_response_bound_at(bound::Real, _i) = bound
_brm_response_bound_at(bound::AbstractVector, i) = bound[i]

function _brm_materialize_bounded_response(
        spec::_BRMResponseModifierPlan, target::Symbol,
        response::AbstractVector, data::AbstractDict;
        support_kind::Symbol=:continuous,
        prefix="BRM backend lowering")
    spec.kind in (:truncated, :censored) || error(
        "$prefix: internal response modifier `$(spec.kind)` is not a bounded " *
        "response distribution")
    n = length(response)
    lower = _brm_materialize_response_bound(
        spec.lower, data, n, :lower; prefix)
    upper = _brm_materialize_response_bound(
        spec.upper, data, n, :upper; prefix)
    support_kind in (:continuous, :discrete) || error(
        "$prefix: internal unsupported bounded-response support `$support_kind`")
    if support_kind === :discrete
        all(x -> x isa Integer && !(x isa Bool), response) || error(
            "$prefix: `$(spec.kind)` discrete base family requires an integer response")
        for (label, bound) in ((:lower, lower), (:upper, upper))
            isnothing(bound) && continue
            values = bound isa AbstractVector ? bound : (bound,)
            all(x -> x isa Integer && !(x isa Bool), values) || error(
                "$prefix: `$(spec.kind)` discrete $label bounds must be integers")
        end
    end
    for i in eachindex(response)
        lo = isnothing(lower) ? nothing : _brm_response_bound_at(lower, i)
        hi = isnothing(upper) ? nothing : _brm_response_bound_at(upper, i)
        (isnothing(lo) || isnothing(hi) || lo <= hi) || error(
            "$prefix: `$(spec.kind)` response `$target` row $i: lower bounds must not exceed upper bounds")
        (isnothing(lo) || lo <= response[i]) &&
        (isnothing(hi) || response[i] <= hi) || error(
            "$prefix: `$(spec.kind)` response `$target` contains values outside its bounds at row $i")
    end
    _BRMResponseModifierPlan(spec.kind, spec.base, lower, upper)
end

# `coarsened(Ordinal(...); upper)`: the observed labels of a row's upper
# category, read from the data the backend plans with.
function _brm_coarsened_upper_labels(upper::NamedColumn, data::AbstractDict)
    raw = get(data, name(upper), parent(parent(upper)))
    raw isa AbstractVector || error(
        "BRM: `coarsened` upper column `$(name(upper))` must be a vector of labels")
    raw
end

# Both endpoints of coarsened ordinal evidence as 1-based codes into the
# response's fitted `levels`: every upper label must be one of them (a
# `CategoricalVector` declares levels a plain vector never observed), and no
# row's upper category may precede its lower one.
function _brm_coarsened_codes(target::Symbol, levels, lower::AbstractVector,
                              upper::AbstractVector; prefix="BRM")
    length(upper) == length(lower) || error(
        "$prefix: `coarsened` response `$target` has $(length(lower)) rows but " *
        "its `upper` column has $(length(upper))")
    lo = _brm_apply_fitted_levels(levels, lower; prefix)
    values = upper isa CA.CategoricalVector ? CA.unwrap.(upper) : upper
    lookup = Dict(level => index for (index, level) in enumerate(levels))
    hi = Vector{Int}(undef, length(values))
    for (row, label) in enumerate(values)
        haskey(lookup, label) || error(
            "$prefix: `coarsened` response `$target` row $row: upper label " *
            "`$label` is not one of the response's levels $(collect(levels)). " *
            "Declare the full ordered level set on the response, for example " *
            "`categorical(y_min; levels=0:4, ordered=true)`")
        hi[row] = lookup[label]
        lo[row] <= hi[row] || error(
            "$prefix: `coarsened` response `$target` row $row: upper category " *
            "`$label` precedes the lower category `$(levels[lo[row]])`")
    end
    (lo, hi)
end

# Both endpoints of coarsened evidence over an explicit-threshold `Ordinal`
# (snag ordinal-explicit-149b4a5f): category codes 1:K, K =
# length(thresholds) + 1, exactly as the explicit form's response holds them
# (`_brm_ordinal_codes`), so there is no level table and every category the
# thresholds define stays in the model. No row's upper code may be below its
# lower one; a code beyond K is the evaluated program's data check, since the
# thresholds the model gives fix K.
function _brm_coarsened_explicit_codes(target::Symbol, lower::AbstractVector,
                                       upper::AbstractVector, upper_name;
                                       prefix="BRM")
    length(upper) == length(lower) || error(
        "$prefix: `coarsened` response `$target` has $(length(lower)) rows but " *
        "its `upper` column `$upper_name` has $(length(upper))")
    lo = _brm_ordinal_codes(target, lower; prefix)
    hi = _brm_ordinal_codes(Symbol(upper_name), upper; prefix)
    for row in eachindex(lo, hi)
        lo[row] <= hi[row] || error(
            "$prefix: `coarsened` response `$target` row $row: upper category code " *
            "$(hi[row]) is below the lower code $(lo[row])")
    end
    (lo, hi)
end

function _brm_materialize_interval_response(
        spec::_BRMResponseModifierPlan, target::Symbol,
        response::AbstractVector, data::AbstractDict;
        support_kind::Symbol=:continuous,
        prefix="BRM backend lowering")
    spec.kind === :interval_censored || error(
        "$prefix: internal response modifier `$(spec.kind)` is not interval evidence")
    n = length(response)
    upper = _brm_materialize_response_bound(
        spec.upper, data, n, :upper; prefix)
    isnothing(upper) && error(
        "$prefix: `interval_censored` requires an upper bound")
    support_kind in (:continuous, :discrete) || error(
        "$prefix: internal unsupported interval-response support `$support_kind`")
    if support_kind === :discrete
        all(x -> x isa Integer && !(x isa Bool), response) || error(
            "$prefix: `interval_censored` discrete base family requires integer " *
            "lower endpoints")
        values = upper isa AbstractVector ? upper : (upper,)
        all(x -> x isa Integer && !(x isa Bool), values) || error(
            "$prefix: `interval_censored` discrete upper bounds must be integers")
    end
    all(eachindex(response)) do i
        response[i] < _brm_response_bound_at(upper, i)
    end || error(
        "$prefix: `interval_censored` lower endpoints must be strictly below " *
        "upper endpoints for response `$target`")
    _BRMResponseModifierPlan(:interval_censored, spec.base, nothing, upper)
end

Base.@nospecializeinfer function _brm_backend_context(@nospecialize(brmi::BRMI);
                              data::AbstractDict=Dict{Symbol,Any}(),
                              retain_mm_sources::Bool=false)
    prepass = _brm_sampling_prepass(brmi)
    skip_data = copy(get(prepass, :skip_data, Set{Symbol}()))
    seen = _BRMVisitedDeclarations()
    mm_sources = Set{Symbol}()
    non_mm_sources = Set{Symbol}()
    for op in _brm_operation_values(brmi)
        payload = op isa NamedColumn ? parent(op) : op
        _brm_collect_mm_sources!(mm_sources, payload, seen)
        _brm_collect_non_mm_sources!(non_mm_sources, payload)
    end
    mm_only = setdiff(mm_sources, non_mm_sources)
    prepass[:mm_only] = mm_only
    retain_mm_sources || union!(skip_data, mm_only)
    refs = _brm_data_refs(brmi)
    union!(skip_data, refs.component)
    prepass[:skip_data] = skip_data

    masked = _brm_masked_axis_rows(refs.masked)
    seen = _BRMVisitedDeclarations()
    for op in _brm_operation_values(brmi)
        # A retained column only `mm(...)` reads may hold `missing`, which
        # marks an absent member there (`_brm_collect_member_data!`).
        op isa NamedColumn && name(op) in mm_only ?
            _brm_collect_member_data!(data, op, seen; skip=skip_data, masked) :
            _brm_collect_data!(data, op, seen; skip=skip_data, masked)
    end

    _BRMBackendContext(brmi, data, prepass, _brm_collect_target_obs(brmi),
                       _brm_collect_target_axes(brmi),
                       _brm_resolve_term_priors(brmi),
                       _brm_group_declarations(brmi))
end

# ---- narrow shared population design --------------------------------------

struct _BRMPopulationPreprocess{C,R,D<:Tuple}
    kind::Symbol
    const_::C
    raw_ref::R
    dependencies::D
end
_BRMPopulationPreprocess(kind::Symbol, const_, raw_ref) =
    _BRMPopulationPreprocess(kind, const_, raw_ref, ())

struct _BRMPopulationColumn{A<:Tuple,V<:AbstractVector,P}
    label::Symbol
    effect_addresses::A
    effect_block::Symbol
    source::Union{Nothing,Symbol}
    values::V
    preprocess::P
end

struct _BRMPopulationFixedTerm{V<:AbstractVector,P}
    label::Symbol
    source::Symbol
    values::V
    preprocess::P
end

# Column and offset lists describe the formula. Only the numeric storage
# types are relevant to code working with the design matrix and fixed values.
struct _BRMPopulationDesign{M<:AbstractMatrix,V<:AbstractVector}
    target::Symbol
    columns::Union{Tuple,AbstractVector}
    matrix::M
    row_source::Symbol
    fixed_terms::Tuple
    fixed::V

    function _BRMPopulationDesign(target::Symbol, @nospecialize(columns::Union{Tuple,AbstractVector}),
            matrix::M, row_source::Symbol, @nospecialize(fixed_terms::Tuple),
            fixed::V) where {M<:AbstractMatrix,V<:AbstractVector}
        new{M,V}(target, columns, matrix, row_source, fixed_terms, fixed)
    end
end

_brm_replay_expression(value::Number, _data) = value
_brm_replay_column(data, key) = data[key]
_brm_replay_column(lookup::Function, key) = lookup(key)
_brm_replay_expression(value::NamedColumn, data) = _brm_replay_column(data, name(value))
function _brm_broadcast_data_call(f, args::Tuple, kwargs::NamedTuple)
    isempty(kwargs) && return broadcast(f, args...)
    nargs = length(args)
    names = keys(kwargs)
    broadcast(args..., values(kwargs)...) do values...
        f(values[1:nargs]...; NamedTuple{names}(values[nargs+1:end])...)
    end
end
_brm_broadcast_data_call(call::_BRMBroadcastCall, args::Tuple, kwargs::NamedTuple) =
    call(args...; kwargs...)
# A data formula call broadcasts over its inputs, with two exceptions. `x[i]`
# with a vector of integer positions `i` reads `x` on its own axis, one value per
# position, so a per-group field is read onto rows (`age[subject]`). A reduction
# of one value, `mean(x)`, is one number, as it is in a model-scope value.
_brm_data_call(f, args::Tuple, kwargs::NamedTuple) =
    _brm_is_whole_reduction(f, args, kwargs) ? f(only(args)) :
        _brm_broadcast_data_call(f, args, kwargs)
_brm_data_call(::typeof(getindex), args::Tuple{AbstractVector,AbstractVector},
               ::NamedTuple{()}) = _brm_gather(args...)

_brm_gather(values::AbstractVector, index::AbstractVector; prefix="BRM") =
    values[_brm_gather_positions(index, length(values); prefix)]

function _brm_gather_positions(index::AbstractVector, n::Integer; prefix="BRM")
    all(i -> i isa Integer && !(i isa Bool), index) || error(
        "$prefix: `x[i]` reads `x` at integer positions, but `i` holds " *
        "$(eltype(index)) values; pass the position (1:$n) of each row's " *
        "value in `x`")
    bad = findfirst(i -> !(1 <= i <= n), index)
    isnothing(bad) || error(
        "$prefix: `x[i]` position $(index[bad]) (row $bad) is outside 1:$n; " *
        "`x` holds $n values, one per position")
    Vector{Int}(index)
end

function _brm_replay_expression(value::ExprColumn, data)
    _brm_data_call(
        getf(value),
        map(argument -> _brm_replay_expression(argument, data),
            getargs(value)),
        map(argument -> _brm_replay_expression(argument, data),
            getkwargs(value)))
end
function _brm_replay_expression(source::_BRMIndexedSource, data)
    field = collect(Float64, _brm_replay_expression(source.value, data))
    _BRMIndexedValues(field, _brm_gather_positions(
        _brm_replay_expression(source.index, data), length(field);
        prefix="BRM replay"))
end

_brm_population_preproc_entry(preprocess::_BRMPopulationPreprocess) =
    _BRMPreprocEntry(
        preprocess.kind, preprocess.const_, preprocess.raw_ref,
        preprocess.kind === :population_factor_dummy)

_brm_population_replay_input(::Union{
        Val{:zscale},Val{:standardize},Val{:center}},
        column, preprocess, data, _cache) =
    preprocess.raw_ref isa Union{AbstractColumn,_BRMIndexedSource} ?
        _brm_replay_expression(preprocess.raw_ref, data) : data[column.source]

_brm_population_replay_input(::Val{:protect}, _column, preprocess, data, _cache) =
    _brm_replay_expression(preprocess.raw_ref, data)

_brm_population_replay_input(::Union{Val{:matrix_column},Val{:population_factor_dummy}},
        column, _preprocess, data, _cache) = data[column.source]

function _brm_population_replay_input(::Val{:interaction}, _column,
                                      preprocess, data, cache)
    for dependency in preprocess.dependencies
        _brm_replay_population_column(dependency, data, cache)
    end
    left, right = preprocess.raw_ref
    left_values = get(cache, left, get(data, left, nothing))
    right_values = get(cache, right, get(data, right, nothing))
    isnothing(left_values) && error(
        "BRM replay: interaction input `$left` is unavailable")
    isnothing(right_values) && error(
        "BRM replay: interaction input `$right` is unavailable")
    (left_values, right_values)
end

_brm_population_replay_input(::Val{Kind}, _column, _preprocess, _data,
                             _cache) where {Kind} = error(
    "BRM replay: unsupported population preprocessing kind `$(Kind)`")

function _brm_replay_population_column(column, data, cache)
    haskey(cache, column.label) && return cache[column.label]
    preprocess = column.preprocess
    values = if isnothing(column.source)
        nothing
    elseif isnothing(preprocess)
        collect(Float64, data[column.source])
    else
        kind = Val(preprocess.kind)
        input = _brm_population_replay_input(
            kind, column, preprocess, data, cache)
        replay = _brm_replay_preprocess(
            _brm_population_preproc_entry(preprocess), input;
            freeze=true, prefix="BRM replay")
        replay.values.primary
    end
    isnothing(values) || (cache[column.label] = values)
    values
end

_brm_mm_group_names(term::MultiMembershipTerm) =
    Tuple(name(group) for group in getargs(term))
_brm_mm_weight_names(term::MultiMembershipTerm) = begin
    weights = getfield(term, :weights)
    isnothing(weights) ? nothing : Tuple(name(weight) for weight in weights)
end
function _brm_mm_suffix(term::MultiMembershipTerm)
    groups = join(String.(_brm_mm_group_names(term)), "__")
    weights = _brm_mm_weight_names(term)
    weighted = isnothing(weights) ? "" : "__w__$(join(String.(weights), "__"))"
    raw = getfield(term, :normalize) ? "" : "__raw"
    Symbol("mm__", groups, weighted, raw)
end
# The `mm(...)` call as a formula writes it, for messages.
function _brm_mm_spelling(term::MultiMembershipTerm)
    groups = join(String.(_brm_mm_group_names(term)), ", ")
    weights = _brm_mm_weight_names(term)
    options = String[]
    isnothing(weights) || push!(options, "weights=($(join(String.(weights), ", ")))")
    getfield(term, :normalize) || push!(options, "normalize=false")
    isempty(options) ? "mm($groups)" : "mm($groups; $(join(options, ", ")))"
end

_brm_mm_values(raw::CA.CategoricalVector) = CA.unwrap.(raw)
_brm_mm_values(raw::AbstractVector) = raw
# A `missing` label marks an absent member, never a level.
_brm_mm_level_pool(raw::CA.CategoricalVector) = collect(CA.levels(raw))
_brm_mm_level_pool(raw::AbstractVector) = collect(skipmissing(unique(raw)))

function _brm_mm_fit_levels(raw_groups; prefix="BRM backend lowering")
    pooled = Any[]
    for raw in raw_groups
        append!(pooled, _brm_mm_level_pool(raw))
    end
    unique!(pooled)
    try
        sort!(pooled)
    catch
        error("$prefix: `mm(...)` grouping levels must be mutually orderable " *
              "so one shared level index can be fitted (got $(repr(pooled)))")
    end
    pooled
end

function _brm_prepare_mm(raw_groups::Tuple, raw_weights, normalize::Bool;
                         levels=nothing,
                         group_names=ntuple(i -> Symbol(:group_, i),
                                            length(raw_groups)),
                         weight_names=nothing,
                         prefix="BRM backend lowering")
    n_memberships = length(raw_groups)
    n_memberships >= 2 || error(
        "$prefix: internal — multi-membership preprocessing received " *
        "$n_memberships groups")
    all(group -> group isa AbstractVector, raw_groups) || error(
        "$prefix: every `mm(...)` group must resolve to a vector column")
    n_obs = length(first(raw_groups))
    group_values = map(_brm_mm_values, raw_groups)
    for membership in 1:n_memberships
        values = group_values[membership]
        length(values) == n_obs || error(
            "$prefix: `mm(...)` group column `$(group_names[membership])` " *
            "has $(length(values)) rows; expected $n_obs to match " *
            "`$(group_names[1])`")
    end
    # A `missing` label marks an absent member: the row has no member in that
    # slot, so the slot's weight is 0 (decision 0wliplh).
    present = BitMatrix(undef, n_obs, n_memberships)
    for membership in 1:n_memberships, observation in 1:n_obs
        present[observation, membership] =
            !ismissing(group_values[membership][observation])
    end

    fitted_levels = isnothing(levels) ?
        _brm_mm_fit_levels(raw_groups; prefix) : collect(levels)
    isempty(fitted_levels) && error(
        "$prefix: `mm(...)` grouping columns contain no levels")
    level_map = Dict(level => index
                     for (index, level) in enumerate(fitted_levels))
    group_idx = Vector{Int}(undef, n_obs * n_memberships)
    for observation in 1:n_obs, membership in 1:n_memberships
        slot = (observation - 1) * n_memberships + membership
        # An absent member's weight is 0, so any valid level index serves.
        if !present[observation, membership]
            group_idx[slot] = 1
            continue
        end
        level = group_values[membership][observation]
        haskey(level_map, level) || error(
            "$prefix: replay: `mm(...)` group column " *
            "`$(group_names[membership])` has unseen level `$(level)` at row " *
            "$observation (training levels: $(fitted_levels)). Re-fit with " *
            "`freeze_constants=false` or resample every membership column " *
            "to derive a new shared level set.")
        group_idx[slot] = level_map[level]
    end

    weights = Vector{Float64}(undef, n_obs * n_memberships)
    if isnothing(raw_weights)
        # Equal `1/M` weights per slot. Normalization divides a row by its
        # total, so the row's present members share it equally.
        for observation in 1:n_obs
            n_present = count(@view present[observation, :])
            normalize && n_present == 0 && error(
                "$prefix: every `mm(...)` member is missing at row " *
                "$observation, so its equal weights have no total to be " *
                "normalized; with `normalize=false` a row whose members are " *
                "all missing gets no contribution from the block")
            share = normalize ? inv(Float64(n_present)) :
                inv(Float64(n_memberships))
            for membership in 1:n_memberships
                weights[(observation - 1) * n_memberships + membership] =
                    present[observation, membership] ? share : 0.0
            end
        end
    else
        length(raw_weights) == n_memberships || error(
            "$prefix: internal — `mm(...)` has $n_memberships groups but " *
            "$(length(raw_weights)) weights")
        names = isnothing(weight_names) ?
            ntuple(i -> Symbol(:weight_, i), n_memberships) : weight_names
        for membership in 1:n_memberships
            values = raw_weights[membership]
            values isa AbstractVector || error(
                "$prefix: `mm(...)` weight `$(names[membership])` must " *
                "resolve to a vector column")
            length(values) == n_obs || error(
                "$prefix: `mm(...)` weight column `$(names[membership])` " *
                "has $(length(values)) rows; expected $n_obs")
            for observation in 1:n_obs
                value = values[observation]
                slot = (observation - 1) * n_memberships + membership
                if !present[observation, membership]
                    ismissing(value) || value isa Real && iszero(value) || error(
                        "$prefix: `mm(...)` group column " *
                        "`$(group_names[membership])` is missing at row " *
                        "$observation, which marks no member in that slot, " *
                        "but its weight `$(names[membership])` is " *
                        "$(repr(value)); an absent member's weight must be 0 " *
                        "or `missing`")
                    weights[slot] = 0.0
                    continue
                end
                ismissing(value) && error(
                    "$prefix: `mm(...)` weight `$(names[membership])` is " *
                    "missing at row $observation, where group column " *
                    "`$(group_names[membership])` names a member; a weight " *
                    "may be missing only where its member is")
                value isa Real || error(
                    "$prefix: `mm(...)` weight `$(names[membership])` at row " *
                    "$observation must be real; got $(repr(value))")
                isfinite(value) || error(
                    "$prefix: `mm(...)` weight `$(names[membership])` at row " *
                    "$observation must be finite; got $(repr(value))")
                value >= 0 || error(
                    "$prefix: `mm(...)` weight `$(names[membership])` at row " *
                    "$observation must be nonnegative; got $(repr(value))")
                converted = Float64(value)
                isfinite(converted) || error(
                    "$prefix: `mm(...)` weight `$(names[membership])` at row " *
                    "$observation cannot be represented as finite Float64")
                weights[slot] = converted
            end
        end
        # Only normalization divides by a row's total, so only it needs a
        # positive one. Raw weights are used as given: a row whose weights
        # are all zero (an exposure no member has, or no member at all) gets
        # no contribution.
        for observation in 1:n_obs
            row = ((observation - 1) * n_memberships + 1):(observation * n_memberships)
            total = sum(@view weights[row])
            isfinite(total) || error(
                "$prefix: `mm(...)` weights have a non-finite total at row " *
                "$observation")
            normalize || continue
            total > 0 || error(
                "$prefix: `mm(...)` weights must have a positive total at " *
                "row $observation to be normalized; with " *
                "`normalize=false` they are used as given, and a row whose " *
                "weights are all zero gets no contribution from the block")
            @views weights[row] ./= total
        end
    end
    (; levels=fitted_levels, group_idx, weights, n_obs, n_memberships)
end

struct _BRMRandomEffectPlan{L<:AbstractVector,I<:AbstractVector{Int},
                            S<:AbstractVector,
                            C<:Tuple,M<:AbstractMatrix,
                            SP<:AbstractVector,
                            SF<:AbstractVector{Int},SR<:AbstractVector{Float64}}
    predictor::Symbol
    id::Union{Nothing,Symbol}
    group::Symbol
    by::Union{Nothing,Symbol}
    levels::L
    strata::S
    indices::I
    stratum_indices::Vector{Int}
    group_strata::Vector{Int}
    columns::C
    matrix::M
    intercept_only::Bool
    zero_correlation::Bool
    centered::Bool
    sd_prior::SP
    sd_family::SF
    sd_rate::SR
    lkj_eta::Float64
end

struct _BRMMultiMembershipPlan{L<:AbstractVector,I<:AbstractVector{Int},
                               C<:Tuple,M<:AbstractMatrix,
                               W<:AbstractVector{Float64}}
    predictor::Symbol
    id::Union{Nothing,Symbol}
    group::Symbol
    by::Nothing
    levels::L
    strata::Vector{Any}
    indices::I
    stratum_indices::Vector{Int}
    group_strata::Vector{Int}
    columns::C
    matrix::M
    intercept_only::Bool
    zero_correlation::Bool
    centered::Bool
    sd_prior::Vector{Any}
    sd_family::Vector{Int}
    sd_rate::Vector{Float64}
    lkj_eta::Float64
    groups::Tuple
    weight_sources::Union{Nothing,Tuple}
    weights::W
    n_obs::Int
    n_memberships::Int
    normalize::Bool
end

# A grouping column's values. An assignment that reads a model value is no
# data column, so it cannot group.
function _brm_group_values(context, group::Symbol)
    haskey(context.data, group) || error(
        "BRM backend lowering: grouping `$group` is not data. An assignment ",
        "groups only when it reads data alone, not a sampled parameter, a ",
        "predictor or a modelled value")
    context.data[group]
end

_brm_additive_terms(@nospecialize(rhs)) = begin
    terms = Any[]
    _brm_collect_additive_terms!(terms, rhs)
    terms
end
_brm_collect_additive_terms!(terms, @nospecialize(x::ExprColumn{typeof(+)})) =
    _brm_foreach_item((@nospecialize(a)) -> _brm_collect_additive_terms!(terms, a), getargs(x))
function _brm_collect_additive_terms!(terms, x::Integer)
    x == 0 || push!(terms, x)
    nothing
end
_brm_collect_additive_terms!(terms, @nospecialize(x)) = push!(terms, x)

_brm_is_grouped_term(term::ExprColumn) =
    getf(term) === (|) || getf(term) === doublepipe
_brm_is_grouped_term(_term) = false

_brm_group_id(::Nothing) = nothing
_brm_group_id(value::Symbol) = value
_brm_group_id(value::AbstractString) = Symbol(value)
_brm_group_id(value) = error(
    "BRM backend lowering: `gr(...; id=...)` expects a Symbol or String; " *
    "got $(typeof(value))")

# A grouping is named by a data column, by a response the model observes or by an
# assignment: a data-only one is resolved into a data column before any backend
# reads its values (`_brm_resolve_data_assignments`), and a backend refuses any
# other where it reads them (`_brm_group_values`).
_brm_is_grouping_column(x) = x isa NamedColumn &&
    (parent(x) isa DataColumn || parent(x) isa ExprColumn{typeof(assign)} ||
     !isnothing(_brm_observed_column(parent(x))))

# The data column a declaration observes (`n .~ Poisson.(2.0)` with data `n`),
# which a read of `n` below it stands for, or `nothing`. A completed covariate
# (`mi(n) .~ …`) has sampled entries, so it is none.
_brm_observed_column(@nospecialize(_declaration)) = nothing
function _brm_observed_column(@nospecialize(declaration::ExprColumn{typeof(~)}))
    lhs = first(getargs(declaration))
    lhs isa NamedColumn && parent(lhs) isa DataColumn ? parent(lhs) : nothing
end
# A component's argument is what its caller passes.
_brm_observed_column(input::_BRMComponentInput) =
    input.value isa NamedColumn ? _brm_observed_column(parent(input.value)) : nothing

# Labels read through positions (`kreis[gem_b]`, a level table's labels at a
# part's rows) are a gather, which a grouping or term reads once it is named: a
# data-only assignment `kreis_gem_b = kreis[gem_b]` is a data column at every
# such site. Written inline it would have no name for a prior, an NLME keyword
# or the descriptor to address (principle `1mwjios`), so the refusal names the
# assignment to write (design decision `0mtr2eb`, snag
# `groupings-over-a-cb504b6a`).
_brm_inline_gather_hint(_x) = ""
function _brm_inline_gather_hint(x::ExprColumn{typeof(getindex)})
    args = getargs(x)
    length(args) == 2 || return ""
    gathered = Symbol(_brm_indexed_name(args[1]), :_, _brm_indexed_name(args[2]))
    ". A gather is read once it has a name: write `$gathered = $(repr(x))` as " *
        "its own statement and use `$gathered` here"
end

function _brm_random_effect_group(raw)
    if _brm_is_grouping_column(raw)
        return (; group=raw, by=nothing, id=nothing)
    end
    raw isa ExprColumn && getf(raw) === gr || error(
        "BRM backend lowering: random-effect group must be one raw data " *
        "column or `gr(group; by=..., id=...)`; got `$(repr(raw))`",
        _brm_inline_gather_hint(raw))
    args = getargs(raw)
    length(args) == 1 || error(
        "BRM backend lowering: `gr(...)` expects exactly one positional " *
        "group; got $(length(args))")
    group = only(args)
    _brm_is_grouping_column(group) || error(
        "BRM backend lowering: `gr(...)` group must be one raw data column; " *
        "got `$(repr(group))`", _brm_inline_gather_hint(group))
    kwargs = getkwargs(raw)
    unknown = setdiff(Set(keys(kwargs)), Set((:by, :id, :cor)))
    isempty(unknown) || error(
        "BRM backend lowering: `gr(...)` has unsupported keyword(s) " *
        "$(sort!(collect(unknown)))")
    by = get(kwargs, :by, nothing)
    if !isnothing(by)
        _brm_is_grouping_column(by) || error(
            "BRM backend lowering: `gr(...; by=...)` must name one raw data " *
            "column; got `$(repr(by))`", _brm_inline_gather_hint(by))
    end
    # `cor=` correlates the levels of `group` (src/level_correlation.jl).
    cor = get(kwargs, :cor, nothing)
    if !isnothing(cor)
        what = "gr($(name(group)); cor=$(_brm_level_cor_label(cor)))"
        _brm_check_block_level_correlation(cor; what)
        isnothing(by) || error(
            "BRM backend lowering: `gr($(name(group)); by=..., cor=...)` is not " *
            "implemented: a level correlation over a stratified block has no " *
            "single level ordering yet. Use `gr($(name(group)); cor=...)` " *
            "without `by=`")
    end
    (; group, by, id=_brm_group_id(get(kwargs, :id, nothing)), cor)
end

function _brm_group_declaration(predictor::Symbol, term::ExprColumn)
    args = getargs(term)
    length(args) in (2, 3) || error(
        "BRM backend lowering: grouped term `$(repr(term))` does not have " *
        "the expected `(effects | group)` or `(effects | ID | group)` shape")
    inner = first(args)
    explicit_id = length(args) == 3 ? args[2] : nothing
    if !isnothing(explicit_id) && !(explicit_id isa Symbol)
        error("BRM backend lowering: shared random-effect ID must be a " *
              "symbol; got `$(repr(explicit_id))`")
    end
    raw_group = last(args)
    uncorrelated = getf(term) === doublepipe

    if raw_group isa MultiMembershipTerm
        descriptor = raw_group
        id = explicit_id
    else
        parsed = _brm_random_effect_group(raw_group)
        if !isnothing(explicit_id) && !isnothing(parsed.id)
            error("BRM backend lowering: `(effects | ID | group)` cannot " *
                  "also carry `gr(...; id=...)`")
        end
        id = isnothing(explicit_id) ? parsed.id : explicit_id
        descriptor = isnothing(parsed.by) ? parsed.group :
            (parsed.group, parsed.by)
    end
    _BRMGroupDeclaration(
        predictor, term, Tuple(_brm_additive_terms(inner)), raw_group,
        explicit_id, id, uncorrelated, descriptor)
end

# The `~` expression of an operation whose formula terms declare the observation
# model's random-effect groups, else `nothing`. Hyper-predictor ranefs lower
# through their own per-level blocks, not through the shared group
# declarations.
function _brm_group_declaring_expression(@nospecialize(operation))
    expression = operation isa NamedColumn ? parent(operation) : operation
    expression isa ExprColumn && getf(expression) === (~) || return nothing
    isnothing(_hyper_predictor_statement(expression)) || return nothing
    expression
end

Base.@nospecializeinfer function _brm_group_declarations(@nospecialize(brmi::BRMI))
    declarations = _BRMGroupDeclaration[]
    for (predictor, operation) in _brm_operation_entries(brmi)
        expression = _brm_group_declaring_expression(operation)
        isnothing(expression) && continue
        _, rhs = getargs(expression, 2)
        for term in _brm_additive_terms(rhs)
            _brm_is_grouped_term(term) || continue
            push!(declarations, _brm_group_declaration(predictor, term))
        end
    end
    Tuple(declarations)
end

# The raw data column a declaration groups by (the stratified `gr(g; by=b)`
# groups by `g`), or `nothing` for a multi-membership `mm(...)` block.
_brm_grouping_column(d::_BRMGroupDeclaration) = _brm_grouping_column(d.descriptor)
_brm_grouping_column(g::NamedColumn) = name(g)
_brm_grouping_column(g::Tuple{NamedColumn,NamedColumn}) = name(first(g))
_brm_grouping_column(::MultiMembershipTerm) = nothing

function _brm_group_strata(group_indices, stratum_indices, n_groups,
                           group::Symbol, by::Symbol)
    length(group_indices) == length(stratum_indices) || error(
        "BRM backend lowering: group `$group` and stratum `$by` have " *
        "different row counts")
    mapping = zeros(Int, n_groups)
    for (group_index, stratum_index) in zip(group_indices, stratum_indices)
        if mapping[group_index] == 0
            mapping[group_index] = stratum_index
        elseif mapping[group_index] != stratum_index
            error("BRM backend lowering: gr($group, by=$by): group level " *
                  "$group_index straddles multiple strata " *
                  "($(mapping[group_index]) vs $stratum_index)")
        end
    end
    mapping
end

Base.@nospecializeinfer function _brm_simple_random_effect_plans(
        @nospecialize(brmi::BRMI), target::Symbol, context::_BRMBackendContext;
        required::Bool=false,
        random_effect_columns=_brm_random_effect_columns,
        select=Returns(true))
    grouped = filter(declaration -> declaration.predictor === target &&
                                    select(declaration),
                     context.group_declarations)
    plans = ()
    seen = Set{Any}()
    for declaration in grouped
        term = declaration.expression
        zero_correlation = declaration.uncorrelated
        group_raw = declaration.raw_group
        multi_membership = group_raw isa MultiMembershipTerm
        prepared_mm = nothing
        groups = ()
        weight_sources = nothing
        normalize = true
        if multi_membership
            zero_correlation && error(
                "BRM backend lowering: `mm(...)` is one shared correlated " *
                "membership block and does not support `||`")
            groups = _brm_mm_group_names(group_raw)
            weight_sources = _brm_mm_weight_names(group_raw)
            normalize = getfield(group_raw, :normalize)
            id = declaration.id
            key = (:mm, id, groups, weight_sources, normalize)
            # As below, one predictor may spell a shared-ID block in several
            # terms, prepared at its first declaration.
            key in seen && !isnothing(id) && continue
            key in seen && error(
                "BRM backend lowering: predictor `$target` repeats " *
                "multi-membership block `mm($(join(groups, ", ")))`")
            push!(seen, key)
            raw_groups = Tuple(context.data[group_name]
                               for group_name in groups)
            raw_weights = isnothing(weight_sources) ? nothing :
                Tuple(context.data[weight] for weight in weight_sources)
            prepared_mm = _brm_prepare_mm(
                raw_groups, raw_weights, normalize;
                group_names=groups, weight_names=weight_sources)
            group = _brm_mm_suffix(group_raw)
            by = nothing
            levels = prepared_mm.levels
            indices = prepared_mm.group_idx
            strata = Any[]
            stratum_indices = Int[]
            group_strata = Int[]
        else
            descriptor = declaration.descriptor
            id = declaration.id
            group_column = descriptor isa Tuple ? first(descriptor) : descriptor
            by_column = descriptor isa Tuple ? last(descriptor) : nothing
            group = name(group_column)
            by = isnothing(by_column) ? nothing : name(by_column)
            if zero_correlation && !isnothing(id)
                required && error(
                    "BRM backend lowering: shared `(effects | ID | group)` " *
                    "blocks are correlated; `||` cannot carry an ID")
                return nothing
            end
            zero_correlation && !isnothing(by) && error(
                "BRM backend lowering: zero-correlation `||` is not " *
                "supported for stratified `gr($group, by=$by)` blocks")
            key = (id, group, by)
            # One predictor may spell a shared-ID block in several terms.
            # Its complete design is prepared at the first declaration.
            key in seen && !isnothing(id) && continue
            key in seen && error(
                "BRM backend lowering: predictor `$target` repeats " *
                "random-effect block " *
                "$(isnothing(id) ? "" : "ID `$id`, ")group `$group`")
            push!(seen, key)
            raw = _brm_group_values(context, group)
            raw isa AbstractVector || error(
                "BRM backend lowering: grouping column `$group` must be a " *
                "vector")
            # A frozen replay keeps the training groups (`_brm_fitted`). A
            # shared `|ID|` whose predictors join several columns codes each
            # into their joint levels.
            joint = isnothing(id) || !isnothing(by) ? Symbol[] :
                _brm_joint_group_columns(context.group_declarations, id)
            levels, (n_levels, indices) = if length(joint) > 1
                levels = collect(_brm_fitted_joint_levels(id, joint, context.data;
                    prefix="BRM backend lowering"))
                levels, (length(levels), _brm_apply_fitted_levels(levels, raw))
            else
                levels = collect(_brm_fitted_levels(group, raw))
                levels, _brm_fit_frozen(group) ?
                    (length(levels), _brm_apply_fitted_levels(levels, raw)) :
                    _brm_level_index(raw)
            end
            length(levels) == n_levels || error(
                "BRM backend lowering: inconsistent fitted levels for " *
                "group `$group`")
            strata = Any[]
            stratum_indices = Int[]
            group_strata = Int[]
            if !isnothing(by)
                raw_strata = _brm_group_values(context, by)
                raw_strata isa AbstractVector || error(
                    "BRM backend lowering: stratum column `$by` must be a " *
                    "vector")
                length(raw_strata) == length(raw) || error(
                    "BRM backend lowering: group `$group` and stratum `$by` " *
                    "have different row counts")
                strata = collect(_brm_fit_levels(raw_strata))
                n_strata, raw_stratum_indices = _brm_level_index(raw_strata)
                length(strata) == n_strata || error(
                    "BRM backend lowering: inconsistent fitted levels for " *
                    "stratum `$by`")
                stratum_indices = collect(Int, raw_stratum_indices)
                group_strata = _brm_group_strata(
                    indices, stratum_indices, n_levels, group, by)
            end
        end
        raw_columns = Any[]
        effects = isnothing(declaration.id) ? declaration.effects :
            Tuple(t for d in grouped for t in d.effects
                if d.id === declaration.id &&
                   _sb_group_desc_matches(d.descriptor, declaration.descriptor))
        # Per-level coding of the first categorical term of an intercept-free
        # random-effect LHS (decision `0wfo466`) -- the population rule, applied
        # to all of this predictor's effects in the block.
        cellmeans_block = _brm_cellmeans_block(effects)
        for inner_term in effects
            cellmeans = !isnothing(cellmeans_block) &&
                _brm_categorical_term_block(inner_term) === cellmeans_block &&
                !_brm_requests_treatment_coding(inner_term)
            cellmeans && (cellmeans_block = nothing)
            columns = random_effect_columns(inner_term; cellmeans)
            if isnothing(columns) || !all(_brm_random_effect_geometry_column, columns)
                required && error(
                    "BRM backend lowering: random-slope designs support the " *
                    "backend-neutral population column surface (continuous, " *
                    "categorical, transformed, and interaction columns); " *
                    "got `$(repr(inner_term))` in `$(repr(term))`")
                return nothing
            end
            append!(raw_columns, columns)
        end
        isempty(raw_columns) && error(
            "BRM backend lowering: random-effect term `$(repr(term))` has no columns")
        n = multi_membership ? prepared_mm.n_obs : length(indices)
        columns = map(raw_columns) do column
            values = isnothing(column.source) ? ones(Float64, n) : column.values
            length(values) == n || error(
                "BRM backend lowering: random-effect predictor `$target` and " *
                "group `$group` have different row counts")
            _BRMPopulationColumn(
                column.label, column.effect_addresses, column.effect_block,
                column.source, values, column.preprocess)
        end
        matrix = hcat((column.values for column in columns)...)
        intercept_only = length(columns) == 1 &&
                         only(columns).label === :Intercept
        n_terms = length(columns)
        if multi_membership
            plans = (plans..., _BRMMultiMembershipPlan(
                target, id, group, nothing, levels, Any[], indices,
                Int[], Int[], Tuple(columns), matrix, intercept_only, false,
                false, Any[nothing for _ in 1:n_terms], zeros(Int, n_terms),
                ones(Float64, n_terms), 1.0,
                groups, weight_sources, prepared_mm.weights,
                prepared_mm.n_obs, prepared_mm.n_memberships, normalize))
        else
            plans = (plans..., _BRMRandomEffectPlan(
                target, id, group, by, levels, strata, indices,
                stratum_indices, group_strata, Tuple(columns), matrix,
                intercept_only, zero_correlation, false,
                Any[nothing for _ in 1:n_terms], zeros(Int, n_terms),
                ones(Float64, n_terms), 1.0))
        end
    end
    plans
end

function _brm_population_column(term::Integer)
    term == 1 || return nothing
    (; label=:Intercept, effect_addresses=(:Intercept,),
       effect_block=:Intercept, source=nothing,
       values=nothing, preprocess=nothing)
end
function _brm_population_column(term::NamedColumn)
    backing = parent(term)
    backing isa DataColumn || return nothing
    raw = parent(backing)
    raw isa AbstractVector{<:Real} || return nothing
    eltype(raw) <: Integer && return nothing
    (; label=name(term), effect_addresses=(name(term),),
       effect_block=name(term), source=name(term),
       values=collect(Float64, raw), preprocess=nothing)
end

# Fit/apply split for the vector-wise standardisers. `_brm_fit_*` computes the
# data-derived constant; `_brm_apply_*` applies a (possibly frozen) constant to
# a vector, which a replay reuses for prediction.
_brm_fit_zscale(v::AbstractVector{<:Real}) = let
    fit = _brm_fit_zscale_numeric(v, :predictor,
        message -> ArgumentError("BRM preparation: $message"))
    (fit.mean, fit.scale)
end
_brm_apply_zscale(c::Tuple, v::AbstractVector{<:Real}) =
    (v .- c[1]) ./ c[2]
_brm_fit_center(v::AbstractVector{<:Real}) = sum(v) / length(v)
_brm_apply_center(mu::Real, v::AbstractVector{<:Real}) = v .- mu

# The data columns an expression's rows come from. A scalar field is one value on
# every row, so it never gives a row axis.
_brm_data_expression_sources!(sources, term::NamedColumn) = begin
    parent(term) isa DataColumn && !(parent(parent(term)) isa Number) &&
        push!(sources, name(term))
    sources
end
_brm_data_expression_sources!(sources, term::ExprColumn) = begin
    foreach(arg -> _brm_data_expression_sources!(sources, arg), getargs(term))
    foreach(arg -> _brm_data_expression_sources!(sources, arg), values(getkwargs(term)))
    sources
end
# A gather `x[i]` lies on its index's rows; `x` keeps its own axis.
_brm_data_expression_sources!(sources, term::ExprColumn{typeof(getindex)}) =
    length(getargs(term)) == 2 ?
        _brm_data_expression_sources!(sources, last(getargs(term))) :
        invoke(_brm_data_expression_sources!, Tuple{Any,ExprColumn}, sources, term)
_brm_data_expression_sources!(sources, _term) = sources
_brm_data_expression_sources(term) =
    _brm_data_expression_sources!(Symbol[], term)

# Whether an expression reads a model value (a sampled parameter, an authored
# assignment or a predictor) rather than raw data alone.
_brm_reads_model_value(term::NamedColumn) = !(parent(term) isa DataColumn)
_brm_reads_model_value(term::ExprColumn) =
    any(_brm_reads_model_value, getargs(term)) ||
    any(_brm_reads_model_value, values(getkwargs(term)))
_brm_reads_model_value(_term) = false

# Whether an expression's value changes with what the model samples: it reads
# a parameter, a predictor, a cell's output or a value computed from one. An
# authored assignment counts by what it reads, so one of literals alone does
# not (a data-only assignment is a data column once
# `_brm_resolve_data_assignments` has bound it).
_brm_reads_sampled(term) = _brm_reads_sampled(term, _BRMVisitedDeclarations())
_brm_reads_sampled(term::NamedColumn, seen) =
    _brm_first_visit!(seen, term) ? _brm_named_reads_sampled(parent(term), seen) : false
_brm_reads_sampled(term::ExprColumn, seen) =
    any(arg -> _brm_reads_sampled(arg, seen), getargs(term)) ||
    any(arg -> _brm_reads_sampled(arg, seen), values(getkwargs(term)))
# `constant(expr)` reads fields of the data, never a model value.
_brm_reads_sampled(::ExprColumn{typeof(constant)}, _seen) = false
_brm_reads_sampled(terms::Union{Tuple,AbstractArray{<:AbstractColumn},AbstractArray{Any}}, seen) =
    any(term -> _brm_reads_sampled(term, seen), terms)
_brm_reads_sampled(_term, _seen) = false
_brm_named_reads_sampled(::DataColumn, _seen) = false
_brm_named_reads_sampled(::ExprColumn{typeof(constant)}, _seen) = false
_brm_named_reads_sampled(op::ExprColumn{typeof(assign)}, seen) =
    _brm_reads_sampled(last(getargs(op, 2)), seen)
_brm_named_reads_sampled(_parent, _seen) = true

# A BRM DSL term head (`mo`, `me`, `s`, `t2`, `gp`, `hsgp`, `ar`, `dar`, `mo1`) is a
# parameter-owning special term, NOT a pure data function: it carries no method
# that accepts a materialized data value, so broadcasting it as if it were
# `log`/`*` throws a bare `MethodError` (`mo(::Int64)`). Such a term is never
# materialisable as a population data column — reuse the canonical `_TERM_HEADS`
# set so a new special term is covered without editing here too.
_brm_is_term_head(f) = f isa Function && nameof(f) in _TERM_HEADS

_brm_materialize_data_expression(x::Number) = x
_brm_materialize_data_expression(x::NamedColumn) = begin
    backing = parent(x)
    backing isa DataColumn ? parent(backing) : nothing
end
function _brm_materialize_data_expression(x::ExprColumn)
    _brm_is_term_head(getf(x)) && return nothing
    args = map(_brm_materialize_data_expression, getargs(x))
    kwargs = map(_brm_materialize_data_expression, getkwargs(x))
    any(isnothing, args) && return nothing
    any(isnothing, values(kwargs)) && return nothing
    _brm_data_call(getf(x), args, kwargs)
end
_brm_materialize_data_expression(_x) = nothing

function _brm_materialize_count_argument(argument, n::Integer, role::AbstractString;
                                         prefix="BRM backend lowering")
    raw = _brm_materialize_data_expression(argument)
    isnothing(raw) && error(
        "$prefix: $role must be a nonnegative integer constant or a pure " *
        "expression over raw numeric data columns")
    values = raw isa AbstractVector ? raw : fill(raw, n)
    length(values) == n || error(
        "$prefix: $role has $(length(values)) rows; expected $n")
    all(x -> x isa Integer && !(x isa Bool) && x >= 0, values) || error(
        "$prefix: $role must contain only nonnegative integers")
    Int.(values)
end

function _brm_validate_binomial_response(response::AbstractVector, trials,
                                         target::Symbol;
                                         prefix="BRM backend lowering")
    length(response) == length(trials) || error(
        "$prefix: Binomial response `$target` has $(length(response)) rows; " *
        "expected $(length(trials))")
    all(eachindex(response)) do i
        y = response[i]
        y isa Integer && !(y isa Bool) && 0 <= y <= trials[i]
    end || error(
        "$prefix: Binomial response `$target` must contain integer counts " *
        "between zero and its row's trial count")
    Int.(response)
end

# The training fit a replay re-emission reuses: `fitted(label, kind, raw_ref)`
# returns the constant recorded for that column, or `nothing` to fit it here.
_brm_unfitted(_label, _kind, _raw_ref) = nothing

# The fitted transforms a formula term applies, by head; `nothing` otherwise.
_brm_transform_kind(_f) = nothing
_brm_transform_kind(::typeof(zscale)) = :zscale
_brm_transform_kind(::typeof(standardize)) = :standardize
_brm_transform_kind(::typeof(center)) = :center

_brm_fit_transform(kind::Symbol, values) =
    kind === :center ? _brm_fit_center(values) : _brm_fit_zscale(values)
_brm_apply_transform(kind::Symbol, const_, values) =
    kind === :center ? _brm_apply_center(const_, values) :
                       _brm_apply_zscale(const_, values)

# The fitted constant of transform `kind` over `values` (the axis `inner`
# lives on), or the record a replay re-emission reuses under `raw_ref`.
function _brm_transform_fit(kind::Symbol, label::Symbol, inner, values,
                            raw_ref, fitted)
    const_ = fitted(label, kind, raw_ref)
    isnothing(const_) || return const_
    _brm_fitted_values(values -> _brm_fit_transform(kind, values), kind, label,
        inner, values)
end

# The one input of a transform term, or `nothing` for another arity. A keyword
# is refused, never ignored: the term would silently keep its row-level fit.
function _brm_transform_input(term::ExprColumn; prefix="BRM backend lowering")
    kwargs = getkwargs(term)
    head = nameof(getf(term))
    isempty(kwargs) || error(
        "$prefix: `$head(x)` takes no keywords (got " *
        join(("`$k`" for k in keys(kwargs)), ", ") * "). To fit it over one " *
        "value per group, pass `x` with one value per group and read it onto " *
        "rows by position: `$head(x)[group]`")
    args = getargs(term)
    length(args) == 1 ? only(args) : nothing
end

function _brm_population_column(term::ExprColumn, fitted=_brm_unfitted)
    kind = _brm_transform_kind(getf(term))
    if isnothing(kind)
        values = _brm_materialize_data_expression(term)
        values isa AbstractVector{<:Real} || return nothing
        sources = _brm_data_expression_sources(term)
        isempty(sources) && return nothing
        label = _brm_expression_col_name(term)
        preprocess = _BRMPopulationPreprocess(
            :protect, nothing, term)
        return (; label, effect_addresses=(label,), effect_block=label,
                source=first(sources), values=collect(Float64, values),
                preprocess)
    end
    inner = _brm_transform_input(term)
    isnothing(inner) && return nothing
    raw = _brm_materialize_data_expression(inner)
    raw isa AbstractVector{<:Real} || return nothing
    sources = _brm_data_expression_sources(inner)
    isempty(sources) && return nothing

    values = collect(Float64, raw)
    label = _brm_wrapper_col_name(kind, inner)
    const_ = _brm_transform_fit(kind, label, inner, values, inner, fitted)
    preprocess = _BRMPopulationPreprocess(kind, const_, inner)
    (; label, effect_addresses=(label,), effect_block=label,
       source=first(sources), values=_brm_apply_transform(kind, const_, values),
       preprocess)
end

# `f(x)[i]` with `f` a fitted transform, and `x[i]`: `x` holds one value per
# group on its own axis, and each row reads its group's value at the integer
# position `i` (`standardize(age)[subject]`). The transform fits over `x`'s own
# values, so every group weighs once however many rows read it; the transform
# of an indexed vector, `standardize(age[subject])`, fits over the rows.
function _brm_population_column(term::ExprColumn{typeof(getindex)},
                                fitted=_brm_unfitted)
    args = getargs(term)
    length(args) == 2 && isempty(getkwargs(term)) || return invoke(
        _brm_population_column, Tuple{ExprColumn,Any}, term, fitted)
    source, index = args
    kind = source isa ExprColumn ? _brm_transform_kind(getf(source)) : nothing
    inner = isnothing(kind) ? source : _brm_transform_input(source)
    isnothing(inner) && return nothing
    raw = _brm_materialize_data_expression(inner)
    raw isa AbstractVector{<:Real} || return nothing
    sources = _brm_data_expression_sources(inner)
    isempty(sources) && return nothing
    index_values = _brm_materialize_data_expression(index)
    index_values isa AbstractVector || return nothing

    field = collect(Float64, raw)
    positions = _brm_gather_positions(index_values, length(field);
        prefix="BRM backend lowering")
    label = _brm_indexed_col_name(kind, inner, index)
    if isnothing(kind)
        preprocess = _BRMPopulationPreprocess(:protect, nothing, term)
        return (; label, effect_addresses=(label,), effect_block=label,
                source=first(sources), values=field[positions], preprocess)
    end
    raw_ref = _BRMIndexedSource(inner, index)
    const_ = _brm_transform_fit(kind, label, inner, field, raw_ref, fitted)
    preprocess = _BRMPopulationPreprocess(kind, const_, raw_ref)
    (; label, effect_addresses=(label,), effect_block=label,
       source=first(sources),
       values=_brm_apply_transform(kind, const_, field)[positions], preprocess)
end

_brm_population_column(_term) = nothing
_brm_population_column(term, _fitted) = _brm_population_column(term)

function _brm_population_fixed_term(term)
    term isa ExprColumn && getf(term) === offset || return nothing
    args = getargs(term)
    length(args) == 1 || error(
        "BRM backend lowering: `offset(x)` expects exactly one positional " *
        "argument, got $(length(args))")
    isempty(getkwargs(term)) || error(
        "BRM backend lowering: `offset(x)` does not accept keyword arguments")
    inner = only(args)
    # An offset of a model value has no data values: it is a population term
    # for the backend's `population_columns` hook (below by default).
    _brm_reads_model_value(inner) && return nothing
    values = _brm_materialize_data_expression(inner)
    # Nor has a scalar field's: it is one value on every row of the predictor.
    values isa Real && return nothing
    values isa AbstractVector{<:Real} || _brm_data_offset_error()
    sources = _brm_data_expression_sources(inner)
    isempty(sources) && error(
        "BRM backend lowering: `offset(...)` has no raw data row axis")
    label = _brm_wrapper_col_name(:offset, inner)
    preprocess = _BRMPopulationPreprocess(:protect, nothing, inner)
    _BRMPopulationFixedTerm(
        label, first(sources), collect(Float64, values), preprocess)
end

# ---- frozen replay: fits read the training columns --------------------------
#
# A frozen replay (`reprocess(rk::RKBRMI, new_data)`) plans the new data with
# every data-fitted quantity taken from the TRAINING data: level sets,
# standardization anchors, basis fits. Planning runs under this task-local
# context, and each fit site reads its source column through
# `_brm_fit_source(name, values)`, which answers the training column of the
# same name. Outside a replay it returns `values` unchanged. Group columns in
# `resample` keep the replay data's own levels (new-population prediction).
#
# A fit that planning computes in Julia (a level set, a spline fit) goes
# through `_brm_fitted`, keyed by what it fits. An export (`brm_fitted_state`)
# replays the training data and `record`s every such fit; a data-free replay
# (`RKBRMI(brmi, state)`) has no training columns and reads each fit from
# `fits` instead.
struct _BRMFrozenReplay
    training::Dict{Symbol,Any}
    resample::Set{Symbol}
    fits::Union{Nothing,Dict{Tuple{Symbol,Symbol},Any}}
    record::Union{Nothing,Dict{Tuple{Symbol,Symbol},Any}}
end
_BRMFrozenReplay(training, resample) = _BRMFrozenReplay(training, resample, nothing, nothing)

const _BRM_FROZEN_REPLAY = :BayesianRegressionModels_frozen_replay

_brm_frozen_replay() = get(task_local_storage(), _BRM_FROZEN_REPLAY, nothing)
# `f(args...)` in the scope of `frozen`. Pass a model in `args`: a closure over it
# compiles again for every model, since its type spells the model's columns.
Base.@nospecializeinfer function _brm_with_frozen_replay(@nospecialize(f), frozen::_BRMFrozenReplay,
        @nospecialize(args...))
    previous = _brm_enter_task_local!(_BRM_FROZEN_REPLAY, frozen)
    try
        return f(args...)
    finally
        _brm_leave_task_local!(_BRM_FROZEN_REPLAY, previous)
    end
end

# A response without values. It answers the response's element type, so
# planning takes the ordinary route, and holds no values: reading its values
# or its length is an error. The RK planner leaves it unbound
# (`_rk_bind_source_column!`).
#
# - A response the replay data omit (a prediction design) stays an
#   observation: the fit conditioned on it, and RKPPL binds the observation
#   without a value.
# - An `omitted` response is one the model never conditions on: the data of
#   the fit hold no column for it. It is declared like any response and is not
#   among the conditioned names (`_rk_conditioned_names`), so RKPPL's activity
#   analysis decides its role and the roles of what only it reads.
#
# `cells` is the number of cells the new design gives the plate that reads the
# response, where the design determines it.
struct _BRMAbsentResponse{T} <: AbstractVector{T}
    name::Symbol
    omitted::Bool
    cells::Union{Nothing,Int}
end
_BRMAbsentResponse{T}(name::Symbol, omitted::Bool=false) where {T} =
    _BRMAbsentResponse{T}(name, omitted, nothing)
_brm_with_cells(x::_BRMAbsentResponse{T}, cells) where {T} =
    _BRMAbsentResponse{T}(x.name, x.omitted, cells)
# A column of the response's type and `cells` entries for a program that reads
# nothing but its length, or `nothing`. A value read by accident shows.
function _brm_length_column(x::_BRMAbsentResponse{T}) where {T}
    unread = _brm_unread_value(T)
    x.cells === nothing || unread === nothing ? nothing :
        T[_brm_unread_value(T) for _ in 1:x.cells]
end
_brm_unread_value(::Type) = nothing
_brm_unread_value(::Type{T}) where {T<:AbstractFloat} = T(NaN)
_brm_unread_value(::Type{T}) where {T<:Integer} = typemin(T)
function _brm_unread_value(::Type{Vector{T}}) where {T}
    unread = _brm_unread_value(T)
    unread === nothing ? nothing : T[unread]
end
_brm_absent_read(x::_BRMAbsentResponse) = error(
    x.omitted ? "RK backend: the data hold no column for response `$(x.name)`, whose " *
        "values this model reads while planning; supply `$(x.name)`" :
    "RK reprocess: `new_data` omits response `$(x.name)`, which " *
        "this model reads while planning the replay; supply `$(x.name)`")
Base.size(x::_BRMAbsentResponse) = _brm_absent_read(x)
Base.getindex(x::_BRMAbsentResponse, ::Int) = _brm_absent_read(x)
Base.show(io::IO, x::_BRMAbsentResponse) = print(io, "<absent response `", x.name, "`>")
Base.show(io::IO, ::MIME"text/plain", x::_BRMAbsentResponse) = show(io, x)
# An omitted response's weights describe the design's rows.
_brm_observation_count(::_BRMAbsentResponse) = nothing

function _brm_fit_source(name::Symbol, values)
    frozen = _brm_frozen_replay()
    frozen === nothing && return values
    name in frozen.resample && return values
    frozen.fits === nothing || _brm_fit_not_exported(:column, name)
    get(frozen.training, name, values)
end

# The values a fit-role input (`_rk_fit_twin!`) binds. A data-free replay binds
# the exported fitted values in place of every fit-role input, so it plans with
# the replay data's own values, which no bound value is computed from.
function _brm_fit_input_source(name::Symbol, values)
    frozen = _brm_frozen_replay()
    # A data-free replay retains scalar inputs, whose literals must stay the
    # fit's even when a constant's raw input is supplied with another value.
    frozen === nothing || frozen.fits === nothing ||
        return get(frozen.training, name, values)
    _brm_fit_source(name, values)
end

# A grouping may take new levels even when a predictor reads the same column.
function _brm_fit_frozen(name::Symbol; predictor=false)
    frozen = _brm_frozen_replay()
    frozen === nothing && return false
    !predictor && name in frozen.resample && return false
    frozen.fits !== nothing || haskey(frozen.training, name)
end

# `fit(values)` for the data column `name`, keyed by `tag` (what it fits): the
# training column's fit on a frozen replay, recorded when exporting, or the
# exported fit on a data-free replay.
function _brm_fitted(fit, tag::Symbol, name::Symbol, values)
    frozen = _brm_frozen_replay()
    frozen === nothing && return fit(values)
    name in frozen.resample && return _brm_record_fit(frozen, (tag, name), fit(values))
    _brm_frozen_fit(frozen, (tag, name)) do
        fit(get(frozen.training, name, values))
    end
end
_brm_fitted_levels(name::Symbol, values) = _brm_fitted(_brm_fit_levels, :levels, name, values)

# A factor's coefficients stay fixed when the grouping of the same name is
# redrawn. In an ordinary fit both can share :levels. Once they diverge, keep
# :levels for the group and preserve the predictor's levels on every re-export.
# :factor_levels (unwrapped values) and :observed_levels belong only to predictors.
function _brm_predictor_levels(fit, tag::Symbol, name::Symbol, values; optional=false)
    frozen = _brm_frozen_replay()
    frozen === nothing && return fit(values)
    key = (tag, name)
    separate = (:predictor_levels, name)
    if frozen.fits !== nothing
        tag === :levels && haskey(frozen.fits, separate) && (key = separate)
        # Older states can lack a slope's fit. As before, plan on the rows
        # and let the program comparison refuse a changed set of coefficients.
        optional && !haskey(frozen.fits, key) && return fit(values)
    end
    output = tag === :levels && name in frozen.resample ? separate : key
    _brm_frozen_fit(frozen, key; output) do
        fit(get(frozen.training, name, values))
    end
end
_brm_predictor_levels(name::Symbol, values) =
    _brm_predictor_levels(_brm_fit_levels, :levels, name, values)
# The sorted string levels of `factor(name)`, whose first one is the default
# reference.
_brm_fitted_string_levels(name::Symbol, values) = _brm_predictor_levels(
    raw -> _brm_fit_levels(_brm_factor_values(raw)), :factor_levels, name, values; optional=true)

# The plain grouping columns a shared `|ID|` names, in appearance order: more
# than one when predictors on different row sets join its levels by label.
_brm_joint_group_columns(declarations, id::Symbol) =
    unique(name(d.descriptor) for d in declarations
           if d.id === id && !d.uncorrelated && d.descriptor isa NamedColumn)

# The joint levels of a joined `|ID|` block's `columns`: fitted from the
# training columns on a frozen replay, recorded when exporting, or read from the
# exported fits on a data-free replay (`_brm_fitted`, keyed by the ID).
function _brm_fitted_joint_levels(id::Symbol, columns, data; prefix)
    joint(source) = _brm_joint_levels([c => source(c) for c in columns]; id, prefix)
    frozen = _brm_frozen_replay()
    frozen === nothing && return joint(c -> data[c])
    if frozen.record !== nothing
        for column in columns
            key = (:levels, column)
            if column in frozen.resample || frozen.fits === nothing
                _brm_record_fit(frozen, key, _brm_fit_levels(_brm_fit_input_source(column, data[column])))
            elseif haskey(frozen.fits, key)
                _brm_record_fit(frozen, key, frozen.fits[key])
            end
        end
    end
    if any(in(frozen.resample), columns)
        kept = filter(c -> !(c in frozen.resample), columns)
        if !isempty(kept)
            fitted = _brm_frozen_fit(frozen, (:joint_levels, id)) do
                joint(c -> get(frozen.training, c, data[c]))
            end
            foreach(c -> _brm_apply_fitted_levels(fitted, data[c]; prefix), kept)
        end
        return _brm_record_fit(frozen, (:joint_levels, id), _brm_label_union(
            [c => _brm_fit_input_source(c, data[c]) for c in columns]; id, prefix))
    end
    _brm_frozen_fit(frozen, (:joint_levels, id)) do
        joint(c -> get(frozen.training, c, data[c]))
    end
end

# A fit the planner computes from a fit-role input (`_rk_fit_twin!`), which
# already holds the training values on a frozen replay: computed, recorded when
# exporting, or read from the exported fits on a data-free replay.
function _brm_fitted_value(compute, tag::Symbol, name::Symbol)
    frozen = _brm_frozen_replay()
    frozen === nothing && return compute()
    name in frozen.resample && return _brm_record_fit(frozen, (tag, name), compute())
    _brm_frozen_fit(compute, frozen, (tag, name))
end

# `fit` of the data expression `inner` (`values` on the fit's data), keyed by
# `tag` and the term `label` it belongs to.
function _brm_fitted_values(fit, tag::Symbol, label::Symbol, inner, values)
    frozen = _brm_frozen_replay()
    frozen === nothing && return fit(values)
    _brm_frozen_fit(frozen, (tag, label)) do
        fit(collect(Float64, _brm_replay_expression(inner, frozen.training)))
    end
end

function _brm_frozen_fit(compute, frozen::_BRMFrozenReplay, key; output=key)
    if frozen.fits !== nothing
        # An older state holds a renamed smooth term's fit under its older id.
        stored = _rk_older_fit_key(key)
        haskey(frozen.fits, stored) || _brm_fit_not_exported(key...)
        return _brm_record_fit(frozen, output, frozen.fits[stored])
    end
    _brm_record_fit(frozen, output, compute())
end
function _brm_record_fit(frozen, key, fit)
    frozen.record === nothing || (frozen.record[key] = fit)
    fit
end

_brm_fit_not_exported(tag, name) = error(
    "RK data-free replay: the fitted state holds no `$tag` fit of `$name`. " *
    "Either this model fits `$name` in a way a fitted state does not export " *
    "yet, or the state was exported from another model; replay it with " *
    "`reprocess(rk, new_data)` on the training fit instead")

# Fit/apply split for categorical level coding (factor / mo). `_brm_fit_levels`
# returns the ordered level set (the frozen constant); `_brm_apply_levels` maps a
# raw column to 1-based codes against a (possibly frozen) level set, erroring on
# an unseen level. On the same training column these reproduce
# `_brm_level_index`'s codes exactly: for a CategoricalVector the level position
# is `CA.levelcode`; for a plain vector `sort(unique)` gives the same ordering.
_brm_fit_levels(raw::CA.CategoricalVector) = CA.levels(raw)
_brm_apply_levels(levels, raw::AbstractVector) =
    _brm_apply_fitted_levels(levels, raw)
# Categorical -> (n_levels::Int, per-row level index::Vector{Int}).
_brm_level_index(raw::CA.CategoricalVector) =
    length(CA.levels(raw)), Int.(CA.levelcode.(raw))
_brm_level_index(raw::AbstractVector) = begin
    levels = _brm_fit_levels(raw)
    lookup = Dict(level => i for (i, level) in enumerate(levels))
    length(levels), Int[lookup[level] for level in raw]
end

# The levels of one shared `|ID|` block whose predictors group their rows by
# different columns (`(1 | k | g_a)` beside `(1 | k | g_b)`): the columns name
# levels of one factor, so the block has one level per distinct label among
# them, and every column is coded into that set by label. One column keeps its
# own levels (`_brm_fit_levels`), so a block over a single column is unchanged.
# Two columns that share no label cannot name one factor, and are refused.
function _brm_joint_levels(columns::AbstractVector{<:Pair}; id::Symbol, prefix)
    length(columns) == 1 && return _brm_fit_levels(last(only(columns)))
    labels = [Set{Any}(_brm_fit_levels(raw)) for (_, raw) in columns]
    for (i, (name, _)) in enumerate(columns)
        any(j -> j != i && !isdisjoint(labels[i], labels[j]), eachindex(columns)) && continue
        error("$prefix: `|$id|` joins the grouping columns ",
              join(("`$(first(c))`" for c in columns), ", "),
              " by label, but `$name` shares no label with any of the others, so ",
              "they cannot name levels of one factor. Give the blocks of different ",
              "grouping factors different IDs.")
    end
    _brm_label_union(columns; id, prefix)
end

# The distinct labels of several grouping columns of one `|ID|` block, sorted:
# the columns' common categorical levels when they all carry the same ones.
function _brm_label_union(columns::AbstractVector{<:Pair}; id::Symbol, prefix)
    length(columns) == 1 && return _brm_fit_levels(last(only(columns)))
    raws = [raw for (_, raw) in columns]
    if all(raw -> raw isa CA.CategoricalVector, raws) &&
       allequal(CA.levels(raw) for raw in raws)
        return CA.levels(first(raws))
    end
    values = reduce(vcat, (collect(raw isa CA.CategoricalVector ?
                                   CA.unwrap.(raw) : raw) for raw in raws))
    try
        sort(unique(values))
    catch err
        error("$prefix: `|$id|` joins the grouping columns ",
              join(("`$(first(c))`" for c in columns), ", "),
              " by label, but their labels do not sort together ",
              "($(sprint(showerror, err))). Store every column's labels with ",
              "one element type.")
    end
end

# ---- cell-mean coding of an intercept-free predictor (decision `0woa6hh`) ----
#
# brms / R `model.matrix` semantics: a predictor WITHOUT an intercept codes its
# FIRST categorical main-effect term by cell means -- one coefficient per level,
# each addressable for its own prior -- instead of K-1 treatment contrasts
# against a reference level pinned at zero. Later categorical terms stay
# treatment-coded (their full indicator sets would be collinear with the
# first's); an interaction follows its own rule (`_brm_code_products`). `0` is
# only a marker in BRM (`_brm_additive_terms` drops it) and there is no implicit
# intercept, so "no intercept" means "no `1` among the additive terms".
#
# Every backend asks this ONE predicate, so SBBRMI's direct `cat_*` block and the
# shared population design cannot disagree about which term is cell-mean coded.
_brm_is_categorical_data(raw) =
    raw isa CA.CategoricalVector ||
    (raw isa AbstractVector && eltype(raw) <: Integer) ||
    _brm_is_string_categorical_data(raw)

# Plain string vectors and string-leveled `CategoricalVector`s code exactly
# like integer levels: `sort(unique)` order with the reference first, the
# reference addressed by level value. (A bare `CategoricalVector` of any
# level type keeps its declared level order downstream, as before.) Ask the
# level TYPE: since CategoricalArrays 1.0, `levels(raw)` is itself a vector of
# `CategoricalValue`s, never of the underlying level values.
_brm_is_string_categorical_data(raw) =
    raw isa CA.CategoricalVector ?
        CA.leveltype(raw) <: AbstractString :
    raw isa AbstractVector ? eltype(raw) <: AbstractString : false

# The emitted block name of a categorical MAIN-EFFECT term, else `nothing`.
function _brm_categorical_term_block(term::NamedColumn)
    backing = parent(term)
    backing isa DataColumn && _brm_is_categorical_data(parent(backing)) ?
        name(term) : nothing
end
function _brm_categorical_term_block(term::ExprColumn{typeof(factor)})
    args = getargs(term)
    length(args) == 1 || return nothing
    inner = only(args)
    inner isa NamedColumn || return nothing
    backing = parent(inner)
    backing isa DataColumn && _brm_is_categorical_data(parent(backing)) ||
        return nothing
    ref = get(getkwargs(term), :ref, 1)
    if ref isa AbstractString
        # Mirror of the population-columns default: an explicit `ref` naming
        # the first sorted level keeps the source block name.
        fit = _brm_fitted_string_levels(name(inner), parent(backing))
        isempty(fit) && return name(inner)
        return ref == first(fit) ? name(inner) :
            Symbol(string(name(inner), "__ref_", ref))
    end
    ref isa Integer && haskey(getkwargs(term), :ref) || return name(inner)
    levels = _brm_integer_factor_levels(name(inner), parent(backing))
    !isempty(levels) && first(levels) isa Integer ?
        _brm_integer_factor_block(name(inner), ref, levels) : name(inner)
end
_brm_categorical_term_block(_term) = nothing

# `factor(x; ref=k)` on integer codes: `k` names a level by its value, as in R's
# `relevel`, never a position. The coding swaps `k` with the lowest code, so the
# reference sorts first: code 1, or the smallest level of a column whose codes
# start below 1. The block keeps `x`'s name when nothing is swapped.
_brm_integer_factor_levels(source::Symbol, raw) = _brm_predictor_levels(
    values -> _brm_fit_levels(_brm_factor_values(values)),
    raw isa CA.CategoricalVector ? :factor_levels : :levels, source, raw)
_brm_integer_factor_base(levels) = Int(min(1, first(levels)))
_brm_integer_factor_block(source::Symbol, ref::Integer, levels) =
    ref == _brm_integer_factor_base(levels) ? source :
    Symbol(source, :__ref_, ref < 0 ? "m$(-ref)" : ref)
_brm_relevel_code(value::Integer, ref::Integer, base::Integer=1) =
    value == ref ? oftype(value, base) : value == base ? oftype(value, ref) : value
_brm_check_integer_reference(levels, ref::Integer, source::Symbol; prefix) =
    ref in levels || error("$prefix: `factor($source; ref=$ref)` ref is not an " *
        "observed level (levels $(repr(collect(levels))))")

# The opt-out is brms' own switch (decision `1u6tdi3`): `factor(g; cmc=false)`
# -- "cell-mean coding" off -- keeps K-1 treatment contrasts in a predictor
# without an intercept. A `ref=` alone does not: as in R, a releveled factor
# under `0 +` is still cell-mean coded, in its releveled order.
function _brm_requests_treatment_coding(term::ExprColumn{typeof(factor)})
    cmc = get(getkwargs(term), :cmc, true)
    cmc isa Bool || error(
        "BRM: `factor(...; cmc=...)` expects `true` or `false`, got `$(repr(cmc))`")
    !cmc
end
_brm_requests_treatment_coding(_term) = false

"""
    _brm_cellmeans_block(terms; implicit_intercept=false)

The emitted block name of the categorical term that `terms` (one predictor's
additive terms) codes by cell means, or `nothing` when every categorical term is
treatment-coded. `implicit_intercept=true` marks a predictor whose location is
supplied elsewhere (an ordinal model's thresholds).
"""
function _brm_cellmeans_block(terms; implicit_intercept::Bool=false)
    implicit_intercept && return nothing
    any(term -> term isa Integer && term == 1, terms) && return nothing
    for term in terms
        block = _brm_categorical_term_block(term)
        isnothing(block) && continue
        _brm_requests_treatment_coding(term) && continue
        return block
    end
    nothing
end

# An ordinal response's estimated thresholds ARE its location predictor's
# intercept -- brms writes the same model `y ~ g`, thresholds standing in for the
# intercept and `g` treatment-coded. BRM only spells that predictor `eta ~ 0 +
# ...` because its intercept is explicit, so it keeps treatment coding; K cell
# means on top of K-1 free thresholds would leave the location to the priors.
_brm_threshold_location(::Type{<:Ordinal}, rhs) =
    length(getargs(rhs)) >= 3 ? getargs(rhs)[3] : nothing
_brm_threshold_location(::Type{<:OrderedLogistic}, rhs) =
    isempty(getargs(rhs)) ? nothing : first(getargs(rhs))
_brm_threshold_location(_family, _rhs) = nothing

Base.@nospecializeinfer function _brm_threshold_located_predictors(@nospecialize(brmi::BRMI))
    out = Set{Symbol}()
    for op_nc in _brm_operation_values(brmi)
        op = _named_op(op_nc)
        (isnothing(op) || getf(op) !== (~)) && continue
        rhs = last(getargs(op, 2))
        rhs isa ExprColumn || continue
        location = _brm_threshold_location(getf(rhs), rhs)
        location isa NamedColumn && push!(out, name(location))
    end
    out
end

"""
    _brm_predictor_cellmeans_block(brmi, lhs)

The emitted block name of the categorical term that linear predictor `lhs`
codes by cell means, or `nothing`. See [`_brm_cellmeans_block`](@ref).
"""
Base.@nospecializeinfer function _brm_predictor_cellmeans_block(@nospecialize(brmi::BRMI), lhs::Symbol)
    op = linear_predictor_op(brmi, lhs)
    isnothing(op) && return nothing
    _brm_cellmeans_block(_brm_additive_terms(last(getargs(op, 2)));
        implicit_intercept=lhs in _brm_threshold_located_predictors(brmi))
end

# The per-level address of a cell-mean coefficient: `<block>_lvl_<k>`, `k` the
# level's position in the frozen level order -- the spelling interaction columns
# (`int_x_x_g_lvl_2`) and the shared design's dummy labels already use.
_brm_cellmeans_level_address(block::Symbol, level::Integer) =
    Symbol(block, :_lvl_, level)

function _brm_categorical_population_columns(
        raw, source::Symbol, block::Symbol,
        effect_addresses::Tuple=(block,); ref::Union{Integer,AbstractString}=1,
        cellmeans::Bool=false, levels::Union{Nothing,AbstractVector}=nothing,
        fitted=_brm_unfitted, coded::Bool=true, reference=nothing)
    _brm_is_categorical_data(raw) || return nothing
    first_level = cellmeans ? 1 : 2
    # A replay re-emission codes the FITTED level set, read off the recorded
    # first indicator (the `_sb_ranef_factor_dummies!` rule), so a frame
    # carrying only some levels still emits every fitted column. `fitted`
    # needs `raw` in level values; a recoded caller passes `levels` instead.
    frozen = fitted(_brm_cellmeans_level_address(block, first_level),
                    :population_factor_dummy, source)
    if isnothing(frozen)
        if !isnothing(levels)
            # `levels` carries the fitted level values when `raw` is already
            # recoded (string `factor(...; ref=...)` recodes to integer codes
            # into `levels`), so the level set is `levels` itself, also when a
            # replay frame observes only some of them. An integer relevel holds
            # level values still (`coded=false`).
            n_levels = length(levels)
            indices = coded ? raw : _brm_apply_fitted_levels(levels, raw)
        elseif !_brm_fit_frozen(source; predictor=true)
            n_levels, indices = _brm_level_index(raw)
            levels = _brm_fit_levels(raw)
        else
            # A frozen replay codes the training level set.
            levels = _brm_predictor_levels(source, raw)
            n_levels = length(levels)
            indices = _brm_apply_fitted_levels(levels, raw)
        end
        # Treatment coding drops a single-level factor (its lone level is the
        # reference); cell means keep its one coefficient.
        n_levels >= first_level || return ()
    else
        levels, n_levels = frozen.levels, frozen.n_levels
        indices = _brm_apply_fitted_levels(levels, raw)
    end
    Tuple(begin
        label = _brm_cellmeans_level_address(block, level)
        values = Float64[index == level ? 1.0 : 0.0 for index in indices]
        preprocess = _BRMPopulationPreprocess(
            :population_factor_dummy,
            (; levels, level, n_levels, ref,
               (isnothing(reference) ? (;) : (; reference))...), source)
        # A cell mean is addressable on its own (`effect(lp, g_lvl_2)`) as well
        # as through its block; a treatment contrast only through its block.
        addresses = cellmeans ? (label, effect_addresses...) : effect_addresses
        (; label, effect_addresses=addresses, effect_block=block, source,
           values, preprocess)
    end for level in first_level:n_levels)
end

# The fitted level value one categorical population column codes, in the
# original (un-recoded) level space. `factor(...; ref=r)` recodes the reference
# to code 1 and the old code 1 to the reference's code; undo that swap so both
# backends' coefficients pair by the level a column actually indicates.
# `level` selects another position of the same factor (1 is the reference).
function _brm_population_level_value(column, level::Union{Nothing,Integer}=nothing)
    preprocess = column.preprocess
    (preprocess isa _BRMPopulationPreprocess &&
        preprocess.kind === :population_factor_dummy) || error(
        "BRM backend lowering: population column `$(column.label)` is not a " *
        "categorical level indicator")
    c = preprocess.const_
    _brm_factor_level_value(c, something(level, c.level))
end
function _brm_factor_level_value(c, level::Integer)
    if c.ref isa AbstractString
        ref_code = findfirst(isequal(c.ref), c.levels)
        code = level == 1 ? ref_code : level == ref_code ? 1 : level
        return c.levels[code]
    end
    value = c.levels[level]
    c.ref == 1 && return value
    value == 1 ? c.ref : value == c.ref ? 1 : value
end

# The sorted levels of the data column a level indicator's record codes, in the
# column's own values.
function _brm_dummy_source_levels(c)
    c.ref isa Integer && c.ref != 1 || return sort(map(_sb_level_value, collect(c.levels)))
    sort([_brm_relevel_code(level, c.ref) for level in c.levels])
end

# A matrix term has one public coefficient label per column, but the backend
# can pass the full matrix to the predictor in one piece.
struct _BRMMatrixColumn
    source::Symbol
    index::Int
    width::Int
end
_brm_matrix_label(c::_BRMMatrixColumn) = Symbol(c.source, "_col_", c.index)
_brm_numeric_matrix_term(term) = term isa NamedColumn && parent(term) isa DataColumn &&
    parent(parent(term)) isa AbstractMatrix{<:Real}

function _brm_check_matrix_width(raw, source, width)
    raw isa AbstractMatrix{<:Real} && size(raw, 2) == width || throw(ArgumentError(
        "matrix predictor `$source` expects a numeric matrix with $width columns; got " *
        (raw isa AbstractMatrix ? "$(size(raw, 2)) columns of $(eltype(raw))" : string(typeof(raw)))))
    raw
end

# A block prior's component arguments may read consecutive elements of a
# named data vector. Retain the vector when the run covers it exactly.
function _brm_prior_vector_argument(args, data)
    isempty(args) && return nothing
    ref = first(args)
    ref isa Expr || return nothing
    operands(x) = Meta.isexpr(x, :ref, 2) ? x.args :
        Meta.isexpr(x, :call, 3) && x.args[1] === getindex ? view(x.args, 2:3) : ()
    firstref = operands(ref)
    length(firstref) == 2 || return nothing
    source = first(firstref)
    source isa Symbol && haskey(data, source) || return nothing
    values = data[source]
    values isa AbstractVector && length(values) == length(args) || return nothing
    for (j, arg) in enumerate(args)
        ix = operands(arg)
        length(ix) == 2 && ix[1] === source && isequal(ix[2], j) || return nothing
    end
    source
end

function _brm_design_columns(term; cellmeans=false, fitted=_brm_unfitted)
    _brm_numeric_matrix_term(term) || return _brm_population_columns(term; cellmeans, fitted)
    raw, source = parent(parent(term)), name(term)
    width = _brm_fitted(matrix -> size(matrix, 2), :matrix_width, source, raw)
    _brm_check_matrix_width(raw, source, width)
    width > 0 || throw(ArgumentError("matrix predictor `$source` has no columns"))
    [begin
        ref = _BRMMatrixColumn(source, j, width)
        label = _brm_matrix_label(ref)
        preprocess = _BRMPopulationPreprocess(:matrix_column, ref, source)
        (; label, effect_addresses=(label, source), effect_block=source, source,
           values=view(raw, :, j), preprocess)
    end for j in 1:width]
end

# Reconstitute contiguous whole matrix terms after assigning a prior and a
# label to each column. Other terms remain in their original formula order.
function _brm_design_operands(columns)
    operands = Any[]
    i = 1
    while i <= length(columns)
        col = columns[i]
        if col isa _BRMMatrixColumn && col.index == 1 && i + col.width - 1 <= length(columns) &&
                all(j -> columns[i+j-1] == _BRMMatrixColumn(col.source, j, col.width), 1:col.width)
            push!(operands, col.source)
            i += col.width
        else
            push!(operands, col isa _BRMMatrixColumn ? :($(col.source)[:, $(col.index)]) : col)
            i += 1
        end
    end
    operands
end

function _brm_population_columns(term::NamedColumn; cellmeans::Bool=false,
                                 fitted=_brm_unfitted)
    backing = parent(term)
    categorical = backing isa DataColumn ?
        _brm_categorical_population_columns(
            parent(backing), name(term), name(term); cellmeans, fitted) : nothing
    !isnothing(categorical) && return categorical
    column = _brm_population_column(term)
    isnothing(column) ? nothing : (column,)
end

# The level values a `factor(...)` term codes over. A `CategoricalVector`
# contributes its unwrapped values -- its declared level order is ignored,
# as in the integer `factor(...)` path -- while a plain vector codes itself.
_brm_factor_values(raw::CA.CategoricalVector) = CA.unwrap.(raw)
_brm_factor_values(raw::AbstractVector) = raw

# String mirror of the integer `factor(...)` body below: `sort(unique)` level
# order with the reference first, the reference addressed by level value.
# Strings recode to integer codes (there is no string value that sorts
# first for every level set, as `1` does for 1-based integers), while the
# fitted string levels ride along for replay and prior addressing.
function _brm_string_factor_population_columns(term, inner, raw::AbstractVector;
                                               cellmeans::Bool=false)
    values = _brm_factor_values(raw)
    any(ismissing, values) && return nothing
    kwargs = getkwargs(term)
    all(k -> k === :ref || k === :cmc, keys(kwargs)) || return nothing
    # A frozen replay codes the training levels.
    fit_levels = _brm_predictor_levels(values -> _brm_fit_levels(_brm_factor_values(values)),
        :factor_levels, name(inner), raw)
    isempty(fit_levels) && return nothing
    ref_raw = get(kwargs, :ref, first(fit_levels))
    ref_raw isa AbstractString || return nothing
    ref_raw in fit_levels || error(
        "BRM backend lowering: `factor($(name(inner)); ref=$(repr(ref_raw)))` " *
        "ref is not an observed level (levels $(repr(collect(fit_levels))))")
    source = name(inner)
    block = ref_raw == first(fit_levels) ? source :
        Symbol(string(source, "__ref_", ref_raw))
    lookup = Dict(level => code for (code, level) in enumerate(fit_levels))
    codes = _brm_apply_fitted_levels(fit_levels, values)
    ref_code = lookup[ref_raw]
    recoded = Int[code == ref_code ? 1 : code == 1 ? ref_code : code
                  for code in codes]
    addresses = ref_raw == first(fit_levels) ? (source,) : (block, source)
    _brm_categorical_population_columns(
        recoded, source, block, addresses; ref=ref_raw, cellmeans,
        levels=fit_levels)
end

function _brm_population_columns(term::ExprColumn{typeof(factor)};
                                 cellmeans::Bool=false, fitted=_brm_unfitted)
    args = getargs(term)
    length(args) == 1 || return nothing
    inner = only(args)
    inner isa NamedColumn || return nothing
    backing = parent(inner)
    backing isa DataColumn || return nothing
    raw = parent(backing)
    raw isa AbstractVector || return nothing
    if _brm_is_string_categorical_data(raw)
        return _brm_string_factor_population_columns(
            term, inner, raw; cellmeans)
    end
    raw_values = if raw isa CA.CategoricalVector
        CA.leveltype(raw) <: Integer || return nothing
        levels = CA.unwrap.(CA.levels(raw))
        [levels[code] for code in Int.(CA.levelcode.(raw))]
    else
        eltype(raw) <: Integer || return nothing
        raw
    end
    kwargs = getkwargs(term)
    all(k -> k === :ref || k === :cmc, keys(kwargs)) || return nothing
    ref = get(kwargs, :ref, 1)
    ref isa Integer || return nothing
    source = name(inner)
    # The column's fitted level set: a frozen replay reads the training one, and
    # a frozen SBBRMI re-emission supplies it (`_SBFittedLevels`).
    fit_levels = _brm_integer_factor_levels(source, raw)
    if haskey(kwargs, :ref) && !isempty(fit_levels)
        _brm_check_integer_reference(fit_levels, ref, source; prefix="BRM backend lowering")
        base = _brm_integer_factor_base(fit_levels)
        if ref != base
            block = _brm_integer_factor_block(source, ref, fit_levels)
            relevel(values) = Int[_brm_relevel_code(value, ref, base) for value in values]
            levels = sort(relevel(fit_levels))
            # Codes from 1 on record the swapped codes and their `ref`. Where the
            # codes start below 1 the record holds the level values themselves,
            # reference first, which every reader takes as they are (`ref=1`).
            base == 1 && return _brm_categorical_population_columns(relevel(raw_values),
                source, block, (block, source); ref, cellmeans, fitted, levels, coded=false)
            return _brm_categorical_population_columns(raw_values, source, block,
                (block, source); ref=1, cellmeans, fitted, levels=relevel(levels),
                coded=false, reference=Int(ref))
        end
    end
    _brm_categorical_population_columns(
        raw_values, source, source, (source,); ref=1, cellmeans, fitted)
end
_brm_population_columns(term; cellmeans::Bool=false, fitted=_brm_unfitted) =
    let column = _brm_population_column(term, fitted)
        isnothing(column) ? nothing : (column,)
    end
# An offset of a model value or of scalars alone reaches the column hook instead
# of the fixed data terms. A backend that lowers it as graph math (RK) passes its
# own hook; the rest refuse it here, as before.
function _brm_population_columns(term::ExprColumn{typeof(offset)}; cellmeans::Bool=false,
                                 fitted=_brm_unfitted)
    args = getargs(term)
    length(args) == 1 && (_brm_reads_model_value(only(args)) ||
        _brm_materialize_data_expression(only(args)) isa Real) && _brm_data_offset_error()
    invoke(_brm_population_columns, Tuple{Any}, term; cellmeans, fitted)
end
_brm_data_offset_error() = error(
    "BRM backend lowering: direct-BRMI `offset(...)` currently requires a " *
    "pure expression over raw numeric data columns")

function _brm_random_categorical_column(column)
    _brm_population_column_is_categorical(column) || return column
    level = column.preprocess.const_.level
    label = Symbol(column.source, :_dummy_, level)
    _BRMPopulationColumn(
        label, (label,), column.effect_block, column.source, column.values,
        column.preprocess)
end

# A product has the population design's columns and labels in a group block too.
_brm_random_effect_columns(term::ExprColumn{typeof(&)}; cellmeans::Bool=false) =
    _brm_population_columns(term)
function _brm_random_effect_columns(term; cellmeans::Bool=false)
    columns = _brm_population_columns(term; cellmeans)
    isnothing(columns) && return nothing
    Tuple(_brm_random_categorical_column(column) for column in columns)
end

# A modeled column can carry unavailable numerical values while its declared
# row geometry is known. Concrete backends supply its executable value; this
# marker must never be mistaken for a materialized data design.
_brm_random_effect_geometry_column(column) =
    isnothing(column.source) || column.values isa AbstractVector{<:Real} ||
    (_brm_reads_model_column(column.preprocess) &&
        column.values isa AbstractVector{<:Union{Missing,Real}})

# Whether a column is a model value, a transform of a completed covariate, or an
# interaction with one of them.
_brm_reads_model_column(::Nothing) = false
_brm_reads_model_column(preprocess) = preprocess.kind === :model_value ||
    _sb_term_refs_mi(preprocess.raw_ref) ||
    any(column -> _brm_reads_model_column(column.preprocess), preprocess.dependencies)

_brm_population_column_is_categorical(column) =
    !isnothing(column.preprocess) &&
    column.preprocess.kind === :population_factor_dummy

function _brm_interaction_population_column(left, right)
    left_cat = _brm_population_column_is_categorical(left)
    right_cat = _brm_population_column_is_categorical(right)
    # StanBlocks names mixed interactions with the continuous operand first,
    # independent of surface order. Preserve that exact public effect address.
    if left_cat && !right_cat
        return _brm_interaction_population_column(right, left)
    end
    length(left.values) == length(right.values) || error(
        "BRM backend lowering: interaction `$(left.label) & $(right.label)` " *
        "mixes row axes of lengths $(length(left.values)) and " *
        "$(length(right.values))")

    label = Symbol(:int_, left.label, :_x_, right.label)
    values = left.values .* right.values
    dependencies = Tuple(c for c in (left, right)
                         if !isnothing(c.preprocess))
    preprocess = _BRMPopulationPreprocess(
        :interaction, nothing, (left.label, right.label), dependencies)
    # The whole-term address: a categorical dummy contributes its BLOCK
    # (the source column for a bare operand; the recoded `c__ref_k` block for
    # `factor(c; ref=k)`, so a recoded term never shares a bare term's key), a
    # continuous operand its label. Every column one `&` term emits shares
    # this block, so `effect(lp, a & b)` fans out over all of them through the
    # ordinary block machinery — and a direct `int_…` label claim refines it
    # via the usual level-address bonus.
    key = _brm_interaction_key(_brm_interaction_key_operand(left, left_cat),
                               _brm_interaction_key_operand(right, right_cat))
    (; label, effect_addresses=(label, key), effect_block=key,
       source=left.source, values, preprocess)
end

# The operand name an interaction column contributes to its term's `&` key:
# a categorical dummy's block, anything else's own label.
_brm_interaction_key_operand(column, is_categorical::Bool) =
    is_categorical ? column.effect_block : column.label

# The columns of `x & g`, with the coding the formula gives its factors
# (`_BRMProductCoding`, src/formula_products.jl). A product inside a product
# (`x & g & h` is `(x & g) & h`) has the coding of the whole term.
# `operand_columns(operand; cellmeans)` gives the columns of one operand.
function _brm_product_columns(term::ExprColumn{typeof(&)}, operand_columns;
                              coding=_brm_product_coding(term))
    args = getargs(term)
    length(args) == 2 || return nothing
    left, right = map(args) do operand
        _brm_is_product(operand) ? _brm_product_columns(operand, operand_columns; coding) :
            operand_columns(operand; cellmeans=_brm_codes_every_level(coding, operand))
    end
    (isnothing(left) || isnothing(right) ||
     any(c -> isnothing(c.source), left) ||
     any(c -> isnothing(c.source), right)) && return nothing
    Tuple(_brm_interaction_population_column(l, r)
          for l in left for r in right)
end
_brm_population_columns(term::ExprColumn{typeof(&)}; cellmeans::Bool=false,
                        fitted=_brm_unfitted) =
    _brm_product_columns(term, (operand; cellmeans) ->
        _brm_population_columns(operand; cellmeans, fitted))

"""
    _brm_simple_population_design(target, rhs, data, obs_name; required=false)

Materialise the backend-neutral population design for the first common surface:
an additive intercept, continuous raw-data columns, pure numeric data
expressions, fitted `zscale`/`standardize`/`center` columns, pairwise
continuous/categorical interactions (one slope per level without the continuous
main effect -- `_brm_code_products`), treatment contrasts for integer,
string, or `CategoricalVector` columns (cell means for the first such term of
a predictor without an intercept -- `_brm_cellmeans_block`), and pure
data-derived fixed `offset(...)` terms.
Plain grouped terms are separated into `_BRMRandomEffectPlan` values rather
than being mistaken for population columns.
Returns `nothing` for a term requiring richer lowering unless `required=true`,
in which case it fails loudly. SBBRMI and RKBRMI consume the shared
coefficient-bearing representation. Categorical columns reuse SBBRMI's established ordered
level-coding primitive.
"""
function _brm_simple_population_design(target::Symbol, rhs,
                                       data::AbstractDict,
                                       obs_name::Union{Nothing,Symbol};
                                       required::Bool=false,
                                       implicit_intercept::Bool=false)
    _brm_population_design(target, Tuple(_brm_additive_terms(rhs)), data,
                           obs_name; required, implicit_intercept)
end

# A backend may lower structured terms separately while sharing exactly the
# same fitted population columns. Taking the selected terms explicitly avoids
# treating a mixed formula as an unsupported population design.
# Which of `terms` the shared design codes by cell means. At most one term is,
# and only the FIRST coefficient-bearing term carrying `_brm_cellmeans_block`'s
# block name: a repeated categorical stays treatment-coded. A product holds its own
# coding (`_BRMProductCoding`). Grouped and fixed terms code no coefficients and
# never take it.
function _brm_cellmeans_term_flags(terms; implicit_intercept::Bool=false)
    block = _brm_cellmeans_block(terms; implicit_intercept)
    map(terms) do term
        (_brm_is_grouped_term(term) || !isnothing(_brm_population_fixed_term(term))) &&
            return false
        flag = !isnothing(block) && _brm_categorical_term_block(term) === block &&
            !_brm_requests_treatment_coding(term)
        flag && (block = nothing)
        flag
    end
end

function _brm_population_design(target::Symbol, terms::Tuple,
                                data::AbstractDict,
                                obs_name::Union{Nothing,Symbol};
                                required::Bool=false,
                                row_source::Union{Nothing,Symbol}=nothing,
                                membership_source::Union{Nothing,Symbol}=nothing,
                                fallback_row_source=nothing,
                                implicit_intercept::Bool=false,
                                population_columns=_brm_design_columns)
    raw_columns = Any[]
    fixed_terms = _BRMPopulationFixedTerm[]
    cellmeans_flags = _brm_cellmeans_term_flags(terms; implicit_intercept)
    for (term, cellmeans) in zip(terms, cellmeans_flags)
        # Grouped terms have their own backend-neutral geometry. They are not
        # coefficient-bearing population columns and are planned separately.
        _brm_is_grouped_term(term) && continue
        fixed = _brm_population_fixed_term(term)
        if !isnothing(fixed)
            push!(fixed_terms, fixed)
            continue
        end
        columns = population_columns(term; cellmeans)
        if isnothing(columns)
            required && error(
                "BRM backend lowering: predictor `$target` contains unsupported " *
                "population term `$(repr(term))`; the shared initial surface " *
                "supports `1`, continuous raw-data columns, pure numeric data " *
                "expressions and fixed data-derived `offset(...)` terms, plus " *
                "`zscale`, `standardize`, and `center` of one numeric column, " *
                "pairwise continuous/categorical interactions, and ordered " *
                "treatment contrasts for integer, string, or " *
                "`CategoricalVector` columns")
            return nothing
        end
        append!(raw_columns, columns)
    end
    isempty(raw_columns) && isnothing(row_source) && isnothing(membership_source) && begin
        required && error("BRM backend lowering: predictor `$target` has no terms")
        return nothing
    end

    concrete = filter(c -> !isnothing(c.source), raw_columns)
    row_sources = Symbol[c.source for c in concrete]
    append!(row_sources, (term.source for term in fixed_terms))
    row_source = if !isnothing(row_source)
        row_source
    elseif isempty(concrete)
        if !isempty(row_sources)
            first(row_sources)
        elseif !isnothing(membership_source)
            membership_source
        elseif !isnothing(obs_name)
            obs_name
        else
            # A coefficient-free summand on declared rows, such as an offset
            # of a row-aligned model value, sizes a predictor nothing else
            # does. The caller resolves it only when it is needed.
            fallback = isnothing(fallback_row_source) ? nothing : fallback_row_source()
            if isnothing(fallback)
                required && error(
                    "BRM backend lowering: intercept-only predictor `$target` has no " *
                    "observed response from which to determine its row axis")
                return nothing
            end
            fallback
        end
    else
        first(concrete).source
    end
    haskey(data, row_source) || begin
        required && error(
            "BRM backend lowering: row-axis source `$row_source` for predictor " *
            "`$target` is absent from materialized data")
        return nothing
    end
    row_value = data[row_source]
    n = row_value isa Integer && !(row_value isa Bool) ?
        Int(row_value) : _brm_data_rows(row_value)

    columns = map(raw_columns) do column
        values = isnothing(column.source) ? ones(Float64, n) : column.values
        length(values) == n || error(
            "BRM backend lowering: predictor `$target` mixes row axes of lengths " *
            "$n and $(length(values))")
        _BRMPopulationColumn(
            column.label, column.effect_addresses, column.effect_block,
            column.source, values, column.preprocess)
    end
    has_matrix = any(c -> c.preprocess !== nothing && c.preprocess.kind === :matrix_column, columns)
    if has_matrix
        labels = [c.label for c in columns]
        allunique(labels) || throw(ArgumentError("predictor `$target` has duplicate coefficient labels: $labels"))
    end
    matrix = isempty(columns) ? zeros(Float64, n, 0) :
        reduce(hcat, [c.values for c in columns])
    fixed = zeros(Float64, n)
    for term in fixed_terms
        length(term.values) == n || error(
            "BRM backend lowering: predictor `$target` mixes row axes of " *
            "lengths $n and $(length(term.values)) in fixed offset `$(term.label)`")
        fixed .+= term.values
    end
    # A matrix's width comes from data. Keep it out of the types compiled
    # by the predictor and prior planners.
    _BRMPopulationDesign(
        target, has_matrix ? columns : Tuple(columns), matrix, row_source, Tuple(fixed_terms), fixed)
end

# The population design of a predictor that carries a block of grouping
# `group`, for the planners that integrate that block's mean into it (exact
# totals, S2Z). An intercept-only predictor that no bound observation sizes,
# because its response is omitted or it is read only by index in `@plate for`
# cells, has no other row axis: the grouping column spans its rows, as in
# `_brm_prepare_predictor_geometry`.
function _brm_grouped_population_design(target::Symbol, terms::Tuple,
                                        context, group::Symbol)
    obs_name = get(context.target_obs, target, nothing)
    design = _brm_population_design(target, terms, context.data, obs_name)
    isnothing(design) || return design
    !isnothing(obs_name) && haskey(context.data, obs_name) && return nothing
    _brm_population_design(target, terms, context.data, obs_name; row_source=group)
end

struct _BRMPopulationPredictor{F,D<:_BRMPopulationDesign}
    name::Symbol
    link_lhs_fn::F
    emitted_name::Symbol
    design::D
end

# The name a linear predictor's population design is EMITTED under. A bare
# `loc ~ 1 + x` emits under `loc`; an LHS link transformation `log(Vc) ~ 1 + x`
# emits the LINKED scale under `log_Vc` and then binds `Vc = exp(log_Vc)`. So
# every emitted artefact of the design carries the LINKED spelling
# (`X_log_Vc`, `pop_log_Vc`, `pop_log_Vc_beta_pop`, `Z_log_Vc_<id>_<g>`) while
# the PUBLIC address stays the bare `Vc` that `linear_predictors` reports and
# `popcoefnames` / `effect(...)` / `ranefcoefnames` take.
#
# Mapping the emitted name back to the public one is not derivable by string
# surgery (`pop_log_Vc` is equally `pop_` + an inert LP literally named
# `log_Vc`), so it is derived FORWARDS from the formula through this function.
# `identity` is `linear_predictors`' marker for an UNWRAPPED LHS (`loc ~ 1 + x`),
# which emits under its own name. A literal `identity(loc) ~ 1 + x` reaches the
# link path instead and takes the same branch — harmless, because Stan has no
# `identity` function, so that spelling has never transpiled either way.
_brm_lp_emitted_name(name::Symbol, link_lhs_fn) =
    link_lhs_fn === identity ? name : Symbol(nameof(link_lhs_fn), :_, name)

Base.@nospecializeinfer function _brm_simple_population_predictor(@nospecialize(brmi::BRMI), target::Symbol,
                                          context::_BRMBackendContext;
                                          required::Bool=false)
    op = linear_predictor_op(brmi, target)
    if isnothing(op) || getf(op) !== (~)
        required && error(
            "BRM backend lowering: predictor `$target` has no population formula")
        return nothing
    end
    lhs, rhs = getargs(op, 2)
    peeled = _peel_lp_lhs(lhs)
    if isnothing(peeled) || last(peeled) !== target
        required && error(
            "BRM backend lowering: predictor `$target` has an unsupported LHS")
        return nothing
    end
    link_lhs_fn, name = peeled
    design = _brm_simple_population_design(
        name, rhs, context.data, get(context.target_obs, name, nothing);
        required,
        implicit_intercept=name in _brm_threshold_located_predictors(brmi))
    isnothing(design) && return nothing
    _BRMPopulationPredictor(
        name, link_lhs_fn, _brm_lp_emitted_name(name, link_lhs_fn), design)
end

# ---- shared population-effect prior semantics -----------------------------

# This is a representation test, not a Stan lowering decision. Keep it in the
# backend-neutral layer so a weak-dependency backend can validate distribution
# declarations without loading SBBRMI.
_as_distribution_type(::Type{T}) where {T<:Distribution} = T
_as_distribution_type(_) = nothing

_brm_effect_specificity(spec) =
    (spec.predictor === _EFFECT_COLON ? 0 : 1) +
    (spec.coefficient === _EFFECT_COLON ? 0 : 1)
_brm_effect_spelling(spec) =
    "effect($(spec.predictor), $(spec.coefficient))"

function _brm_validate_population_effect_spec(spec;
                                               prefix="BRM backend lowering")
    spec.expression isa ExprColumn || error(
        "$prefix: population `effect(...)` RHS must be a callable prior expression")
    _brm_is_elementwise(spec.expression) && spec.coefficient === _EFFECT_COLON && error(
        "$prefix: `$(_brm_effect_spelling(spec)) .~ …` reads its arguments per " *
        "coefficient of one addressed block, and `:` reaches several blocks with " *
        "no single coefficient order; name the block, as `effect(lp, g) .~ …`")
    nothing
end

# One precedence engine is shared by the simple direct-BRMI plan and SBBRMI's
# richer population/categorical resolver. A cell stores both the exact parsed
# RHS and the specificity that won it; formula order never decides a tie.
#
# `level_address=true` marks a claim that reached one cell-mean coefficient
# through its own `<block>_lvl_<k>` address. It outranks the same statement
# shape addressed at the whole block, so `effect(mu, g_lvl_2)` overrides
# `effect(mu, g)` instead of tying with it.
function _brm_claim_effect_prior!(get_cell, set_cell!, spec, what;
                                  prefix="BRM backend lowering",
                                  level_address::Bool=false)
    rank = _brm_effect_specificity(spec) + (level_address ? 0.5 : 0.0)
    spelling = _brm_effect_spelling(spec)
    held = get_cell()
    if isnothing(held) || rank > held.rank
        set_cell!((; expression=spec.expression, rank, spelling))
    elseif rank == held.rank
        error("$prefix: `$spelling` and `$(held.spelling)` are equally specific " *
              "and both set the prior for $what. Neither wins — make one of " *
              "them more specific, or drop it.")
    end
    nothing
end

_brm_is_array_value(::AbstractArray) = true
_brm_is_array_value(_) = false
function _brm_is_array_value(value::NamedColumn)
    backing = parent(value)
    backing isa DataColumn && return parent(backing) isa AbstractArray
    if backing isa ExprColumn{typeof(~)}
        shape = _brm_distribution_shape(last(getargs(backing)))
        return !isnothing(shape) && first(shape) !== Distributions.Univariate
    end
    false
end

# ---- elementwise coefficient priors ------------------------------------------
#
# `effect(lp, block) .~ Family.(args...)` (decision `1xaf4fx`) reaches the
# block's coefficients in coefficient-label order and gives the `k`-th
# `Family(args...)` with each array-valued argument read at `k`, which is what
# Julia's broadcast means. Arguments of a nested law are read the same way
# (`truncated.(Normal.(0.0, w), 0.0, Inf)`); keywords apply to every element,
# as a broadcast call passes them. Each resolver claims the coefficients of an
# address with `_brm_effect_elements`, so every consumer of a resolved cell
# sees one ordinary scalar law per coefficient.
_brm_is_elementwise(expression) = expression isa ExprColumn{typeof(_brm_elementwise)}

_brm_is_element_law(x) = x isa ExprColumn && _brm_prior_constructor(getf(x))
_brm_is_elementwise_array(x) =
    !_brm_is_element_law(x) && (_brm_is_array_value(x) || _brm_data_value(x) isa AbstractArray)

function _brm_elementwise_arrays!(arrays, law::ExprColumn)
    for arg in getargs(law)
        _brm_is_element_law(arg) ? _brm_elementwise_arrays!(arrays, arg) :
            _brm_is_elementwise_array(arg) && push!(arrays, arg)
    end
    arrays
end

function _brm_law_element(x, k::Int)
    if _brm_is_element_law(x)
        law = _brm_respelled(x, map(arg -> _brm_law_element(arg, k), getargs(x))...;
                             getkwargs(x)...)
        # Match an ordinary scalar `restricted` statement after selecting the
        # coefficient's arguments, so every backend receives declaration bounds.
        return getf(law) === restricted ? _brm_restricted_law(law) : law
    end
    _brm_is_elementwise_array(x) ? x[k] : x
end

"""
    _brm_effect_elements(spec, labels; prefix) -> Vector

One prior statement per coefficient of `labels`, the coefficients `spec`'s
address reaches in coefficient-label order: `spec` itself for each, or, for an
elementwise `effect(lp, block) .~ law`, `spec` with the coefficient's element
of `law`. An array argument must hold one entry per coefficient.
"""
function _brm_effect_elements(spec, labels; prefix="BRM backend lowering")
    _brm_is_elementwise(spec.expression) || return fill(spec, length(labels))
    law = only(getargs(spec.expression))
    spelling = "$(_brm_effect_spelling(spec)) .~ $(sprint(_brm_show_dotted, law))"
    for (key, value) in pairs(getkwargs(law))
        _brm_is_elementwise_array(value) && error(
            "$prefix: `$spelling` passes the array `$key` to every coefficient, " *
            "as a broadcast call passes its keywords; write one statement per " *
            "coefficient for per-coefficient `$key` values")
    end
    for arg in _brm_elementwise_arrays!(Any[], law)
        shown = sprint(_brm_show_operand, arg, 0)
        values = _brm_data_value(arg)
        values isa AbstractVector || error(
            "$prefix: `$spelling` reads `$shown` per coefficient, so it must be " *
            "a data vector; " * (isnothing(values) ?
                "a model vector has no length to check against the address" :
                "it is a $(ndims(values))-dimensional array"))
        length(values) == length(labels) || error(
            "$prefix: `$spelling` reads `$shown` per coefficient: the address " *
            "reaches $(length(labels)) (" * join(string.(labels), ", ") *
            "), but `$shown` has $(length(values)) entries")
    end
    [merge(spec, (; expression=_brm_law_element(law, k))) for k in eachindex(labels)]
end

function _brm_normal_effect_args(rhs::ExprColumn;
                                 prefix="BRM backend lowering")
    args = getargs(rhs)
    length(args) <= 2 || error(
        "$prefix: `effect(...) ~ Normal(...)` must lower to exactly location " *
        "and scale arguments, got $(length(args))")
    any(_brm_is_array_value, args) && error(
        "$prefix: each coefficient's Normal prior needs scalar location and scale; " *
        "index or reduce an array-valued argument explicitly, or read one value " *
        "per coefficient with `effect(lp, block) .~ Normal.(...)`")
    isempty(args) && return (0.0, 1.0)
    length(args) == 1 && return (only(args), 1.0)
    args
end

_brm_numeric_constant(x::Real) = Float64(x)
function _brm_numeric_constant(x::ExprColumn)
    isempty(getkwargs(x)) || return nothing
    values = map(_brm_numeric_constant, getargs(x))
    any(isnothing, values) && return nothing
    value = try
        getf(x)(values...)
    catch
        return nothing
    end
    value isa Real ? Float64(value) : nothing
end
_brm_numeric_constant(_x) = nothing

# A population-effect prior argument as a number: a numeric literal, or a
# scalar field of the data (including a resolved `name = constant(expr)`) at
# its value. A model value stays refused (`nothing`).
function _brm_effect_number(x)
    x isa NamedColumn && parent(x) isa DataColumn || return _brm_numeric_constant(x)
    value = parent(parent(x))
    value isa Real && !(value isa Bool) ? Float64(value) : nothing
end
# An element `v[k]` of a data vector, as an elementwise prior reads it.
function _brm_effect_number(x::ExprColumn{typeof(getindex)})
    value = _brm_data_value(x)
    value isa Real && !(value isa Bool) ? Float64(value) : nothing
end

# The scalar data field a prior argument names, or `nothing`.
_brm_data_scalar_name(_x) = nothing
_brm_data_scalar_name(x::NamedColumn) =
    parent(x) isa DataColumn && !isnothing(_brm_effect_number(x)) ? name(x) : nothing

# ---- shared random-effect prior resolution ---------------------------------

function _brm_ranef_sd_prior(spec, spelling::AbstractString;
                             prefix="BRM backend lowering")
    spec.expression isa ExprColumn || error(
        "$prefix: `$spelling` RHS must be a callable distribution expression")
    spec.family === _brm_known && return _BRMKnownScale(
        _brm_known_ranef_scale(spec, spelling; prefix))
    spec.expression
end

"""
    _BRMKnownScale(value)

A random-effect marginal scale held at a known value by `sd(...) = value`
(nlmixr2's `fix()` on an omega): a positive finite SD that the backends emit
as data, never as a sampled parameter. It occupies the margin's `sd_prior`
slot, so `sd` addresses keep one most-specific-wins resolution whether a margin
is sampled or known. `input` is the generated input that carries the value into
an RK program (`nothing` before RK planning mints one); Stan emits its own data.
"""
struct _BRMKnownScale
    value::Float64
    input::Union{Nothing,Symbol}
end
_BRMKnownScale(value) = _BRMKnownScale(value, nothing)

# The number or matrix a known-value statement names: a numeric formula
# constant (literal arithmetic is evaluated with Julia semantics, as for prior
# hyperparameters), a data field of the bound container, or a call over them.
_brm_known_value(x::Real) = Float64(x)
_brm_known_value(x::AbstractArray{<:Real}) = Float64.(x)
_brm_known_value(x::NamedColumn) = _brm_known_value(parent(x))
_brm_known_value(x::DataColumn) = _brm_known_value(parent(x))
function _brm_known_value(x::ExprColumn)
    isempty(getkwargs(x)) || return nothing
    values = map(_brm_known_value, getargs(x))
    any(isnothing, values) && return nothing
    value = try
        getf(x)(values...)
    catch
        return nothing
    end
    value isa Real || value isa AbstractArray{<:Real} ? _brm_known_value(value) : nothing
end
_brm_known_value(_x) = nothing

function _brm_known_spec_value(spec, spelling; prefix)
    raw = only(getargs(spec.expression))
    value = _brm_known_value(raw)
    isnothing(value) && error(
        "$prefix: `$spelling = $raw` needs a known value: a numeric formula " *
        "constant, a data field, or arithmetic over them. A sampled quantity " *
        "or a distribution is not a known value; write `$spelling ~ <prior>` " *
        "to estimate it.")
    value
end

function _brm_known_ranef_scale(spec, spelling; prefix)
    value = _brm_known_spec_value(spec, spelling; prefix)
    value isa Real || error(
        "$prefix: `$spelling = value` holds one standard deviation; got a " *
        "$(join(size(value), "×")) array. Address each margin with its own " *
        "`sd(<linear_predictor>, $(spec.id), <coefficient>) = value`.")
    isfinite(value) && value > 0 || error(
        "$prefix: `$spelling = $value` must be a finite, strictly positive " *
        "standard deviation. (A known variance `v` is the SD `sqrt(v)`; a zero " *
        "SD means dropping the random-effect term.)")
    value
end

function _brm_known_ranef_cor(spec, n_terms::Int; prefix,
                              spelling=_brm_ranef_spelling(spec),
                              block="`|$(spec.id)|`")
    n_terms >= 2 || error(
        "$prefix: `$spelling = R` fixes a correlation, but $block has " *
        "one margin and so no correlation to fix")
    value = _brm_known_spec_value(spec, spelling; prefix)
    value isa AbstractMatrix && size(value) == (n_terms, n_terms) || error(
        "$prefix: `$spelling = R` needs a $(n_terms)×$(n_terms) correlation " *
        "matrix in `ranefcoefnames(brmi, :$(spec.id))` order; got " *
        (value isa Real ? "the number $value" : "a $(join(size(value), "×")) array"))
    all(isfinite, value) || error("$prefix: `$spelling = R` has non-finite entries")
    tol = 1e-10
    all(i -> abs(value[i, i] - 1) <= tol, 1:n_terms) || error(
        "$prefix: `$spelling = R` must have a unit diagonal (it is a " *
        "correlation, not a covariance); got diagonal $(diag(value)). Convert " *
        "a covariance Σ with `sd = sqrt.(diag(Σ))` for the `sd(...)` statements " *
        "and `R = Σ ./ (sd * sd')`.")
    maximum(abs, value - value') <= tol || error(
        "$prefix: `$spelling = R` must be symmetric")
    R = Symmetric((value + value') / 2)
    isposdef(R) || error(
        "$prefix: `$spelling = R` must be positive definite")
    Matrix{Float64}(R)
end

_brm_is_known_scale(prior) = prior isa _BRMKnownScale

"""
    _brm_ranef_has_known(override) -> Bool

Whether a resolved shared-block override holds any margin's scale or the
block correlation at a known value. Those blocks take the backends' known-
value emission instead of the sampled-scale families.
"""
_brm_ranef_has_known(::Nothing) = false
_brm_ranef_has_known(override) =
    any(_brm_is_known_scale, override.sd_prior) || !isnothing(override.known_cor)

# Temporary compatibility metadata for consumers which have not migrated to
# `sd_prior`. Unknown families deliberately return `nothing`: semantic prior
# resolution must remain open, and a legacy backend may then diagnose its own
# missing lowering rather than constraining the common representation.
_brm_legacy_ranef_sd_prior(::_BRMKnownScale) = nothing
function _brm_legacy_ranef_sd_prior(prior::ExprColumn)
    T = _as_distribution_type(getf(prior))
    args = getargs(prior)
    if !isnothing(T) && T <: Exponential && length(args) in (0, 1)
        scale = isempty(args) ? 1.0 : _brm_numeric_constant(only(args))
        !isnothing(scale) && isfinite(scale) && scale > 0 &&
            return (1, 1.0 / scale)
    elseif !isnothing(T) && T <: Normal && length(args) <= 2
        location = isempty(args) ? 0.0 : _brm_numeric_constant(args[1])
        scale = length(args) < 2 ? 1.0 : _brm_numeric_constant(args[2])
        !isnothing(location) && !isnothing(scale) && location == 0 &&
            isfinite(scale) && scale > 0 && return (2, scale)
    end
    nothing
end

function _brm_ranef_lkj_eta(spec, n_terms::Int;
                            prefix="BRM backend lowering")
    T = _as_distribution_type(spec.family)
    (!isnothing(T) && T <: LKJCholesky) || error(
        "$prefix: `cor(:, ID)` expects `LKJCholesky(K, eta)`; got `$(spec.family)`")
    isempty(spec.keywords) || error(
        "$prefix: `cor(:, ID) ~ LKJCholesky(...)` does not accept keywords")
    length(spec.arguments) == 2 || error(
        "$prefix: `LKJCholesky` correlation priors require dimension K and eta")
    # K and eta are numbers the model reads: literals, or scalar data fields (a
    # resolved `name = constant(expr)` included) at their values, so one
    # declaration serves every value (user principle `0ikeidi`).
    k = _brm_effect_number(spec.arguments[1])
    eta = _brm_effect_number(spec.arguments[2])
    isnothing(k) && error(
        "$prefix: `LKJCholesky(K, eta)` dimension K must be an integer literal or " *
        "scalar data field")
    isinteger(k) || error(
        "$prefix: `LKJCholesky(K, eta)` dimension K must be an integer literal or " *
        "scalar data field; got $k")
    Int(k) == n_terms || error(
        "$prefix: `LKJCholesky($(Int(k)), ...)` does not match the addressed " *
        "random-effect block width $n_terms")
    isnothing(eta) && error(
        "$prefix: LKJ eta must be a numeric literal or scalar data field")
    isfinite(eta) && eta > 0 || error(
        "$prefix: LKJ eta must be finite and strictly positive, got $eta")
    eta
end

"""
    _BRMRanefStudentT(nu)

Resolved Student-t law of one random-effect block: a multivariate t with `nu`
degrees of freedom and the block's Gaussian scale matrix, i.e. the Gaussian
block with one inverse-gamma mixing weight per group level. `nu` is the raw
parsed argument -- a numeric formula constant or a model name -- and each
backend lowers it. A Gaussian block carries `nothing` instead.
"""
struct _BRMRanefStudentT{N}
    nu::N
end

# The standardized law of a block's effects. `Normal()` is the explicit form of
# the Gaussian default; `TDist(nu)` selects the Student-t scale mixture.
_brm_ranef_distribution(::Type{<:Normal}, spec; prefix) =
    isempty(spec.arguments) && isempty(spec.keywords) ? nothing : error(
        "$prefix: a random-effect block law is standardized -- its scale comes " *
        "from `sd(...)` and its correlation from `cor(...)` -- so write " *
        "`Normal()` without arguments")
function _brm_ranef_distribution(::Type{<:TDist}, spec; prefix)
    isempty(spec.keywords) && length(spec.arguments) == 1 || error(
        "$prefix: a Student-t random-effect block takes exactly one " *
        "degrees-of-freedom argument, `TDist(nu)`")
    nu = only(spec.arguments)
    value = _brm_numeric_constant(nu)
    isnothing(value) || (isfinite(value) && value > 0) || error(
        "$prefix: Student-t random-effect degrees of freedom must be finite " *
        "and strictly positive, got $value")
    _BRMRanefStudentT(isnothing(value) ? nu : Float64(value))
end
_brm_ranef_distribution(T, spec; prefix) = error(
    "$prefix: random-effect blocks support the standardized laws `Normal()` " *
    "and `TDist(nu)`; got `$(spec.expression)`")

# A random-effect statement's address as the formula spells it.
_brm_ranef_spelling(spec) =
    "$(spec.class)($(isnothing(spec.predictor) ? ":" : spec.predictor), $(spec.id)" *
    (isnothing(spec.coefficient) ? "" : ", $(spec.coefficient)") * ")"
_brm_ranef_sd_spelling(spec) = _brm_ranef_spelling(spec)

# The margins one `sd(...)` statement claims, with its SPECIFICITY: the number
# of concrete (non-`:`) slots beyond the block address, exactly as on the
# population surface, so a more specific statement overrides a broader one and
# an exact tie is an error rather than last-writer-wins. `nothing` is the
# block-wide `sd(:, ID)`, the base layer every unclaimed margin falls through
# to. A predictor-only `sd(lp, ID)` sets every margin `lp` contributes, as
# `sd(:, ID, coefficient)` sets that coefficient across every predictor.
function _brm_ranef_margin_claim(spec, margins;
                                 prefix="BRM backend lowering")
    spelling = _brm_ranef_sd_spelling(spec)
    if isnothing(spec.predictor) && isnothing(spec.coefficient)
        return nothing
    end
    hits = findall(margins) do m
        (isnothing(spec.predictor) || m.predictor === spec.predictor) &&
            (isnothing(spec.coefficient) || m.coefficient === spec.coefficient)
    end
    isempty(hits) && error(
        "$prefix: `$spelling` matches no random-effect margin. Its block's " *
        "margins are " *
        join(("($(m.predictor), $(m.coefficient))" for m in margins), ", ") *
        "; `ranefcoefnames(brmi, :$(spec.id))` lists an `|ID|` block's.")
    rank = isnothing(spec.predictor) || isnothing(spec.coefficient) ? 1 : 2
    rank == 2 && length(hits) > 1 && error(
        "$prefix: `$spelling` matches $(length(hits)) margins and is ambiguous")
    (hits, rank)
end

"""
    _brm_resolve_ranef_effect_overrides(specs, bucket_margins)

Resolve public `sd(...)` and `cor(...)` statements against backend-supplied
ordered `(predictor, coefficient)` margin axes. Both SBBRMI and RKBRMI
use this precedence and validation engine; only their executable distributions
differ.
"""
function _brm_resolve_ranef_effect_overrides(
        specs, bucket_margins; prefix="BRM backend lowering")
    isempty(specs) && return Dict{Any,NamedTuple}()
    states = Dict{Any,Dict{Symbol,Any}}()
    for spec in specs
        matches = Any[key for key in keys(bucket_margins)
                      if first(key) === spec.id]
        isempty(matches) && error(
            "$prefix: `$(_brm_ranef_spelling(spec))` matches no shared " *
            "`|$(spec.id)|` random-effect block. A random-effect address names " *
            "an `|ID|`, or the grouping column of a block written without one")
        spec.class === :cor && !isnothing(spec.predictor) && error(
            "$prefix: correlation priors are block-wide — one shared " *
            "`|$(spec.id)|` covariance block spans every linear predictor that " *
            "slices it, so there is no per-predictor correlation to address. " *
            "Write `cor(:, $(spec.id))`, not `$(_brm_ranef_spelling(spec))`. " *
            "(`cor(<linear_predictor>, g)` addresses the correlated block of " *
            "one predictor grouped by a column `g` that carries no `|ID|`.)")
        length(matches) == 1 || error(
            "$prefix: public `|$(spec.id)|` addresses $(length(matches)) blocks " *
            "with different grouping factors; use a unique ID")
        key = only(matches)
        margins = bucket_margins[key]
        state = get!(states, key) do
            Dict{Symbol,Any}(
                :margins => margins,
                :sd_default => nothing,
                :sd_overrides => Dict{Int,Tuple{Any,Int}}(),
                :lkj_eta => nothing,
                :lkj_eta_source => nothing,
                :known_cor => nothing,
                :dist => missing)
        end
        if spec.class === :ranef
            isnothing(spec.predictor) && isnothing(spec.coefficient) || error(
                "$prefix: a random-effect law is block-wide in this version -- " *
                "write `ranef(:, $(spec.id))`. Per-coefficient laws need one " *
                "mixing weight per coefficient and are not implemented yet")
            state[:dist] === missing || error(
                "$prefix: duplicate random-effect law for `ranef(:, $(spec.id))`")
            state[:dist] = _brm_ranef_distribution(
                _as_distribution_type(spec.family), spec; prefix)
            continue
        end
        if spec.class === :cor
            (state[:lkj_eta] === nothing && state[:known_cor] === nothing) || error(
                "$prefix: duplicate correlation statement for `cor(:, $(spec.id))`")
            if spec.family === _brm_known
                state[:known_cor] = _brm_known_ranef_cor(spec, length(margins); prefix)
            else
                state[:lkj_eta] = _brm_ranef_lkj_eta(spec, length(margins); prefix)
                state[:lkj_eta_source] = _brm_data_scalar_name(spec.arguments[2])
            end
            continue
        end
        prior = _brm_ranef_sd_prior(spec, _brm_ranef_sd_spelling(spec); prefix)
        claim = _brm_ranef_margin_claim(spec, margins; prefix)
        if isnothing(claim)
            state[:sd_default] === nothing || error(
                "$prefix: duplicate block SD prior for `sd(:, $(spec.id))`")
            state[:sd_default] = prior
            continue
        end
        indices, rank = claim
        for index in indices
            held = get(state[:sd_overrides], index, nothing)
            if isnothing(held) || rank > held[2]
                state[:sd_overrides][index] =
                    (prior, rank)
            elseif rank == held[2]
                error("$prefix: two SD prior statements are equally specific " *
                      "and both set margin $(margins[index]) of `|$(spec.id)|`")
            end
        end
    end
    out = Dict{Any,NamedTuple}()
    for (key, state) in states
        margins = state[:margins]
        default_prior = state[:sd_default]
        sd_prior = Any[default_prior for _ in margins]
        for (index, (prior, _)) in state[:sd_overrides]
            sd_prior[index] = prior
        end
        legacy = map(sd_prior) do prior
            isnothing(prior) ? (0, 1.0) : _brm_legacy_ranef_sd_prior(prior)
        end
        sd_family = Int[isnothing(x) ? -1 : first(x) for x in legacy]
        sd_rate = Float64[isnothing(x) ? NaN : last(x) for x in legacy]
        out[key] = (; sd_prior, sd_family, sd_rate,
                    has_sd=(!isnothing(default_prior) ||
                            !isempty(state[:sd_overrides])),
                    has_cor=!isnothing(state[:lkj_eta]) || !isnothing(state[:known_cor]),
                    lkj_eta=isnothing(state[:lkj_eta]) ? 1.0 : state[:lkj_eta],
                    lkj_eta_source=state[:lkj_eta_source],
                    known_cor=state[:known_cor],
                    dist=coalesce(state[:dist], nothing),
                    margins)
    end
    out
end

"""
    _brm_simple_population_effect_overrides(
        brmi, design; available_predictors=(design.target,))

Resolve formula-level `effect(...) ~ Normal(...)` statements against a narrow
shared population design. The output is aligned 1:1 with `design.columns` and
contains the winning parsed RHS (or `nothing` for the default Normal(0, 1)).
An `effect(lp, categorical_column)` address fans out over that column's K-1
treatment contrasts, matching SBBRMI's one-prior-per-contrast-block contract; on
a cell-mean coded column it fans out over all K cell means, each of which also
answers to its own more specific `<column>_lvl_<k>` address.
An `effect(lp, a & b)` address likewise fans out over every `beta_pop` column
the interaction term emits, refined per column by a direct `int_…` label address.
For a distributional likelihood, `available_predictors` names its complete
predictor set: a prior targeting a peer is ignored by this component, while a
prior targeting no member still fails loudly.
With `tolerant_default=true`, wildcard predictor addresses skip nonowners.
The complete-set caller passes `matched_defaults` and validates it with
`_brm_validate_population_effect_defaults` after preparing all predictors.
"""
Base.@nospecializeinfer function _brm_simple_population_effect_overrides(@nospecialize(brmi::BRMI),
                                                 design::_BRMPopulationDesign;
                                                 prefix="BRM backend lowering",
                                                 available_predictors=(design.target,),
                                                 tolerant_default::Bool=false,
                                                 matched_defaults=nothing,
                                                 prior_sources=nothing)
    specs = effect_priors(brmi)
    isempty(specs) && return nothing

    labels = Symbol[c.label for c in design.columns]
    address_blocks = Dict{Symbol,Set{Symbol}}()
    for column in design.columns, address in column.effect_addresses
        push!(get!(address_blocks, address, Set{Symbol}()), column.effect_block)
    end
    ambiguous = Dict(address => blocks for (address, blocks) in address_blocks
                     if length(blocks) > 1)
    available = Symbol[address for (address, blocks) in address_blocks
                       if length(blocks) == 1]
    cells = Any[nothing for _ in labels]
    for (spec_index, spec) in enumerate(specs)
        _brm_validate_population_effect_spec(spec; prefix)
        all_predictors = spec.predictor === _EFFECT_COLON
        if !all_predictors && spec.predictor !== design.target
            spec.predictor in available_predictors && continue
            error("$prefix: `$(_brm_effect_spelling(spec))` names no linear " *
                  "predictor in this backend plan. Available predictors: " *
                  "$(join(available_predictors, ", ")).")
        end

        indices = if spec.coefficient === _EFFECT_COLON
            eachindex(labels)
        else
            if haskey(ambiguous, spec.coefficient)
                blocks = sort!(collect(ambiguous[spec.coefficient]))
                error("$prefix: `$(spec.coefficient)` ambiguously names " *
                      "categorical contrast blocks $(join(blocks, ", ")). " *
                      "Address an emitted block name explicitly.")
            end
            idxs = findall(c -> spec.coefficient in c.effect_addresses,
                           design.columns)
            if isempty(idxs)
                # SB-mirror tolerant fan-out (opt-in per call): a `:`
                # predictor layer skips the predictors that lack the
                # coefficient instead of failing on them. The caller
                # must prove the statement matched somewhere (else a
                # typo silently vanishes); explicit addresses still
                # fail loudly here.
                all_predictors && tolerant_default && continue
                error(
                    "$prefix: `$(spec.coefficient)` is not a population " *
                    "coefficient of `$(design.target)`. Available labels: " *
                    "$(join(sort!(available), ", ")).")
            end
            idxs
        end
        if all_predictors && matched_defaults !== nothing && !isempty(indices)
            push!(matched_defaults, spec_index)
        end
        elements = _brm_effect_elements(spec, labels[indices]; prefix)
        for (idx, element) in zip(indices, elements)
            column = design.columns[idx]
            level_address = spec.coefficient === column.label &&
                            column.effect_block !== column.label
            _brm_claim_effect_prior!(
                () -> cells[idx], v -> (cells[idx] = v), element,
                "`$(design.target)`'s `$(labels[idx])` column";
                prefix, level_address)
        end
    end
    # Descriptions also need the winning selector's spelling and rank.
    isnothing(prior_sources) || append!(prior_sources, cells)
    Any[isnothing(cell) ? nothing : cell.expression for cell in cells]
end

# Tolerant wildcard fan-out is valid only when the address reaches at least
# one coefficient across the complete prepared predictor set. Keep this
# check separate from per-predictor claiming so nonowners can be skipped
# without suppressing misspelled addresses or changing precedence.
Base.@nospecializeinfer function _brm_validate_population_effect_defaults(@nospecialize(brmi::BRMI), matched_defaults;
                                                  prefix="BRM preparation")
    for (index, spec) in enumerate(effect_priors(brmi))
        spec.predictor === _EFFECT_COLON || continue
        index in matched_defaults && continue
        error("$prefix: `$(_brm_effect_spelling(spec))` matches no population " *
              "coefficient in any prepared linear predictor.")
    end
    nothing
end

function _brm_materialize_normal_effect_priors(overrides, n::Integer;
                                               prefix="BRM backend lowering")
    isnothing(overrides) && return (zeros(Float64, n), ones(Float64, n))
    length(overrides) == n || error(
        "$prefix: internal effect-prior alignment error: $(length(overrides)) " *
        "priors for $n population columns")
    location = zeros(Float64, n)
    scale = ones(Float64, n)
    for i in eachindex(overrides)
        isnothing(overrides[i]) && continue
        raw_location, raw_scale = _brm_normal_effect_args(overrides[i]; prefix)
        loc = _brm_effect_number(raw_location)
        sd = _brm_effect_number(raw_scale)
        isnothing(loc) && error(
            "$prefix: population-effect Normal location must be a numeric " *
            "constant or a scalar data field")
        isnothing(sd) && error(
            "$prefix: population-effect Normal scale must be a numeric " *
            "constant or a scalar data field")
        isfinite(loc) || error(
            "$prefix: population-effect Normal location must be finite")
        isfinite(sd) && sd > 0 || error(
            "$prefix: population-effect Normal scale must be finite and positive")
        location[i] = loc
        scale[i] = sd
    end
    location, scale
end

# Operation keys for the declarations consumed by the resolver above. These
# keys are model statements, not stray operations, and must be admitted by a
# strict direct-BRMI backend after their semantics have been validated.
Base.@nospecializeinfer function _brm_population_effect_operation_keys(@nospecialize(brmi::BRMI))
    out = Set{Symbol}()
    for (key, op_nc) in _brm_operation_entries(brmi)
        statement = _brm_effect_prior_statement(op_nc)
        isnothing(statement) && continue
        (; address, rhs) = statement
        isnothing(_as_expr_column(rhs)) && continue
        length(address) == 2 || continue
        first(address) in _NON_EFFECT_CLASSES && continue
        push!(out, key)
    end
    out
end

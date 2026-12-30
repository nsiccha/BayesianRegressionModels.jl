"""
    _rk_callable_source!(definitions, bindings, entry, f)
    _rk_callable_source!(definitions, bindings, entry, f, ::Val{N})
    _rk_callable_source!(definitions, bindings, entry, f, ::Val{N}, ::Val{K})

Source provider for an exact ordinary callable identity used by an emitted
expression, including calls nested inside an anonymous kernel. Return
`nothing` to keep the existing callable binding. To claim it, append an
ordinary Julia `function entry(...) ... end` or an explicit
`ReactiveKernels.@kernel entry(...) = begin ... end` compatible with the emitted
call's inputs, optionally append helper definitions and separately named
leaf bindings, and return a non-`nothing` value. The emitted entry replaces
the original binding; existing call sites retain their arguments. Graph
definitions may expose named plate/scan recipes; ordinary Julia functions do
not make their internal loops visible to RK. Domain source may choose a new
scientifically equivalent API rather than retain a historical argument count.
Provider graph definitions precede their emitted reader/cell graphs; place
helper graph definitions before entries that compose them.

BRM constructs ordinary helpers with `ReactiveKernels.compile_helper`.
Use one named function per helper, with positional arguments, optional or
required keywords, and simple type annotations. Nested lambdas and generators
may read captured variables. Macros, varargs, `where` clauses and assignment
to captured variables inside a closure are unsupported in these definitions.

`entry` is the callable's own name (`nameof`), made fresh with trailing
underscores only where the emitted program already reads that name or the
name has another fixed meaning in RK source: an export of Core, Base,
Distributions or LogExpFunctions, RKPPL's built-in vocabulary, or an import
of the emitted program. Closures, anonymous functions and callable objects
receive the generic `brm_value_function`.

The provider receives no values, lowered plan or derivative. Its definitions
see the program's local bindings and the imports listed by
`_rk_observation_source!`. Bind any other function it calls as a separately
named leaf. An entry cannot
also be bound, and rebinding the original callable as its own leaf is refused.
Providers sharing a helper may each append it: an equal definition (source
locations aside) under one name is emitted once, at its first position, while
different definitions under one name are refused.

BRM asks through the second form whenever the program calls the callable with
`N` positional arguments (`f(args...)` or `f.(args...)`, keywords not counted)
and reads it nowhere else. Its default forwards to the first form, so a callable
called with one argument count needs only that. An RK graph entry takes exactly
the ports a nested call passes, so a callable with several argument counts (Stan
overloads of one `@deffun` name) defines one `::Val{N}` method per count, each
emitting an entry with `N` ports. A program calling it with several counts asks
once per count, each time with its own fresh `entry`, and its call sites with
that count call that entry. A callable the program also reads as a value
(passed on as an argument) is asked through the first form only.

The third form answers calls with keyword arguments, `f(args...; k = v, ...)`
with `N` positional arguments and `K` the tuple of their keyword names in
sorted order (`Val((:pop,))`). A nested RK graph call takes positional
arguments only, so a provider claiming this form emits an entry with
`N + length(K)` ports: the positional arguments, then each keyword's value in
the order of `K`, and BRM rewrites every such call to pass them that way. Each
set of keyword names is its own signature and is asked with its own fresh
`entry`, as an argument count is (`renewal(g, R, past)` and
`renewal(g, R, past; pop = N)` read two entries). Its default claims nothing:
without a method of its own, such a call is asked through the second form
with its keywords kept, which an ordinary Julia `function` entry can take.
A broadcast call `f.(args...; k = v)` has no positional spelling and is refused
once the third form claims its signature.
Extend with `import BayesianRegressionModels: _rk_callable_source!`.
"""
_rk_callable_source!(definitions, bindings, entry, f) = nothing
_rk_callable_source!(definitions, bindings, entry, f, ::Val) =
    _rk_callable_source!(definitions, bindings, entry, f)
_rk_callable_source!(definitions, bindings, entry, f, ::Val, ::Val) = nothing

# The RK extension recognizes package-owned kernel graphs supplied as leaves.
_rk_record_provider_binding!(code, name, value, provider_args) = nothing

_rk_is_keyword_argument(arg) = Meta.isexpr(arg, (:parameters, :kw))
_rk_positional_count(args) = count(!_rk_is_keyword_argument, args)

# A call's keyword arguments as `name => value`, in the order written: from a
# `; …` block (`k = v`, or `k` for `k = k`) or written `f(a, k = v)`;
# `nothing` if one has no name of its own (a splat `; rest...`) or a name
# repeats.
function _rk_call_keywords(args)
    keywords = Pair{Symbol,Any}[]
    keyword(arg::Symbol) = arg => arg
    keyword(arg) = Meta.isexpr(arg, (:kw, :(=))) && arg.args[1] isa Symbol ?
        arg.args[1] => arg.args[2] : nothing
    for arg in args, item in (Meta.isexpr(arg, :parameters) ? arg.args :
                              Meta.isexpr(arg, :kw) ? (arg,) : ())
        named = keyword(item)
        (named === nothing || first(named) in first.(keywords)) && return nothing
        push!(keywords, named)
    end
    keywords
end

# A call's signature: its positional argument count and its keyword names,
# sorted, so `f(a; x, y)` and `f(a; y, x)` share one. Keywords without names
# of their own leave it to the argument count.
function _rk_call_signature(args)
    keywords = _rk_call_keywords(args)
    (_rk_positional_count(args), keywords === nothing ? () : Tuple(sort!(first.(keywords))))
end

# The arguments of `x` as a call of `name`, `name(args...)` or
# `name.(args...)`, or `nothing`.
_rk_called_arguments(x, name) = nothing
function _rk_called_arguments(x::Expr, name)
    args = x.args
    x.head === :call && first(args) === name && return args[2:end]
    x.head === :. && length(args) == 2 && first(args) === name &&
        Meta.isexpr(args[2], :tuple) && return args[2].args
    nothing
end

# The signatures with which `x` calls `name`; `nothing` once `x` also reads
# `name` as a value.
_rk_call_signatures!(signatures, name, x) = x === name ? nothing : signatures
function _rk_call_signatures!(signatures, name, x::Expr)
    called = _rk_called_arguments(x, name)
    called === nothing || push!(signatures, _rk_call_signature(called))
    for arg in something(called, x.args)
        _rk_call_signatures!(signatures, name, arg) === nothing && return nothing
    end
    signatures
end

# `x` with its calls of `name` calling `to` where `signature_of` maps their
# signature to `signature`.
_rk_rename_calls(x, name, signature, to, signature_of=identity) = x
function _rk_rename_calls(x::Expr, name, signature, to, signature_of=identity)
    args = Any[_rk_rename_calls(arg, name, signature, to, signature_of) for arg in x.args]
    renamed = Expr(x.head, args...)
    called = _rk_called_arguments(renamed, name)
    called !== nothing && signature_of(_rk_call_signature(called)) == signature &&
        (renamed.args[1] = to)
    renamed
end

# `x` with each call of `name` passing its keywords' values positionally,
# after its positional arguments and in the order of their sorted names: the
# ports of an entry a provider emitted for that signature.
_rk_positional_calls(x, name) = x
function _rk_positional_calls(x::Expr, name)
    args = Any[_rk_positional_calls(arg, name) for arg in x.args]
    x.head === :call && first(args) === name || return Expr(x.head, args...)
    keywords = sort!(something(_rk_call_keywords(args[2:end])); by=first)
    Expr(:call, name, filter(!_rk_is_keyword_argument, args[2:end])..., last.(keywords)...)
end
function _rk_refuse_broadcast_keywords(x::Expr, name, callable)
    called = _rk_called_arguments(x, name)
    x.head === :. && called !== nothing && any(_rk_is_keyword_argument, called) && error(
        "RK source: `$(something(_rk_callable_own_name(callable), name)).(…; …)` broadcasts " *
        "a call with keyword arguments, " *
        "which its provider's positional entry cannot take; call it without the dot")
    foreach(arg -> _rk_refuse_broadcast_keywords(arg, name, callable), x.args)
end
_rk_refuse_broadcast_keywords(x, name, callable) = nothing

# Whether `callable` has a provider method for `arity` arguments of its own,
# rather than the default that forwards to the first form.
_rk_callable_counts_arity(@nospecialize(callable), arity) =
    which(_rk_callable_source!, Tuple{Any,Any,Any,Core.Typeof(callable),Val{arity}}) !==
        which(_rk_callable_source!, Tuple{Any,Any,Any,Any,Val})
# Whether `callable` has a provider method for `arity` positional arguments
# and the keyword names `keywords`, rather than the default that claims nothing.
_rk_callable_counts_keywords(@nospecialize(callable), arity, keywords) =
    which(_rk_callable_source!,
        Tuple{Any,Any,Any,Core.Typeof(callable),Val{arity},Val{keywords}}) !==
        which(_rk_callable_source!, Tuple{Any,Any,Any,Any,Val,Val})
# The signature a call of `callable` is asked by: its keyword names count only
# where a provider method of its own answers them; otherwise the call is asked
# by its argument count, keywords kept, as before keyword signatures existed.
_rk_callable_signature(@nospecialize(callable), (arity, keywords)) =
    isempty(keywords) || _rk_callable_counts_keywords(callable, arity, keywords) ?
        (arity, keywords) : (arity, ())
# Whether a signature reaches a provider method of its own.
_rk_callable_counts(@nospecialize(callable), (arity, keywords)) = isempty(keywords) ?
    _rk_callable_counts_arity(callable, arity) :
    _rk_callable_counts_keywords(callable, arity, keywords)
# The signatures `callable` is asked by, given those the program calls it with.
# These two read the callable untyped, so that a model's every function shares
# one compiled copy of them.
function _rk_callable_signatures(@nospecialize(callable), found::Set{Tuple{Int,Tuple}})
    # Sorted as `Any`: copying part of a `Vector{Tuple{Int,Tuple}}` compiles
    # against `convert(Ptr{T}, x)`, so loading LLVM.jl, which adds a method to
    # it, would drop the cached code of every caller up to `RKBRMI`.
    signatures = Any[]
    for called in found
        push!(signatures, _rk_callable_signature(callable, called))
    end
    Tuple{Int,Tuple}[signature for signature in sort!(unique!(signatures))]
end
function _rk_any_signature_counts(@nospecialize(callable), signatures::Vector{Tuple{Int,Tuple}})
    for signature in signatures
        _rk_callable_counts(callable, signature) && return true
    end
    false
end

# A fresh entry name for one signature of a callable called with several.
_rk_signature_entry(entry, (arity, keywords)) =
    Symbol(join((entry, arity, keywords...), "_"))

# The provider's question for one entry: in the first form while the program
# calls it with several signatures and none has a method of its own, else by
# argument count and, where it has them, keyword names.
function _rk_callable_question(definitions, bindings, entry, callable, signature)
    signature === nothing && return (definitions, bindings, entry, callable)
    arity, keywords = signature
    isempty(keywords) ? (definitions, bindings, entry, callable, Val(arity)) :
        (definitions, bindings, entry, callable, Val(arity), Val(keywords))
end

# The provider arguments naming the method that answered, for the extension's
# reusable-code check: a first-form provider also answers a `::Val{N}` question.
_rk_callable_provider_args(args) = length(args) == 5 &&
    !_rk_callable_counts_arity(args[4], typeof(args[5]).parameters[1]) ? args[1:4] : args

function _rk_resolve_callable_sources(emitted::_RKEmittedProgram)
    definitions = copy(emitted.defs)
    main = emitted.main
    laws = emitted.laws
    pending = Tuple{Symbol,Any,Any}[(entry, callable, nothing)
        for (entry, callable) in emitted.bindings]
    bindings = Pair{Symbol,Any}[]
    claimed = IdDict{Any,Symbol}()
    reusable_code = copy(emitted.reusable_code)
    used = _rk_source_symbols!(Set{Symbol}(first.(emitted.bindings)), main)
    _rk_source_symbols!(used, definitions)
    while !isempty(pending)
        # `signature` is `nothing` until this entry's calls have been read.
        entry, callable, signature = popfirst!(pending)
        if signature === nothing
            haskey(claimed, callable) && error(
                "RK source: provider for `$(claimed[callable])` rebound its original callable as `$entry`")
            signature_of = s -> _rk_callable_signature(callable, s)
            found = Set{Tuple{Int,Tuple}}()
            for source in Any[main, definitions..., values(laws)...]
                found = _rk_call_signatures!(found, entry, source)
                found === nothing && break
            end
            signatures = found === nothing ? Tuple{Int,Tuple}[] :
                _rk_callable_signatures(callable, found)
            if length(signatures) > 1 && _rk_any_signature_counts(callable, signatures)
                # One entry per signature; that signature's calls read it.
                names = Symbol[entry]
                # Not `signatures[2:end]`: see `_rk_callable_signatures`.
                for s in Iterators.drop(signatures, 1)
                    name = _rk_signature_entry(entry, s)
                    while name in used
                        name = Symbol(name, "_")
                    end
                    push!(used, name)
                    push!(names, name)
                    main = _rk_rename_calls(main, entry, s, name, signature_of)
                    definitions = Expr[_rk_rename_calls(definition, entry, s, name, signature_of)
                        for definition in definitions]
                    laws = Dict{Symbol,Any}(key => _rk_rename_calls(law, entry, s, name, signature_of)
                        for (key, law) in laws)
                end
                prepend!(pending, [(name, callable, s) for (name, s) in zip(names, signatures)])
                continue
            end
            signature = length(signatures) == 1 ? only(signatures) : nothing
        end
        provider_definitions = Expr[]
        provider_bindings = Pair{Symbol,Any}[]
        question = _rk_callable_question(provider_definitions, provider_bindings, entry,
            callable, signature)
        # A model adds methods for its functions: see `_rk_emit_density_source!`.
        result = Base.invokelatest(_rk_callable_source!, question...)
        if result === nothing
            isempty(provider_definitions) && isempty(provider_bindings) || error(
                "RK source: unclaimed provider for `$entry` changed its source collections")
            push!(bindings, entry => callable)
            continue
        end
        names = Symbol[]
        for definition in provider_definitions
            source = _rk_source_definition(definition)
            source.kind in (:function, :kernel) || error(
                "RK source: callable provider for `$entry` needs ordinary Julia functions or explicit @kernel definitions")
            push!(names, source.name)
        end
        entry in names || error("RK source: callable provider did not define its entry `$entry`")
        if signature !== nothing && !isempty(last(signature))
            # Its calls pass their keywords' values as the entry's last ports.
            for source in (main, definitions..., values(laws)...)
                _rk_refuse_broadcast_keywords(source, entry, callable)
            end
            main = _rk_positional_calls(main, entry)
            definitions = Expr[_rk_positional_calls(definition, entry) for definition in definitions]
            laws = Dict{Symbol,Any}(key => _rk_positional_calls(law, entry) for (key, law) in laws)
        end
        if callable isa _RKConstantEvaluator && length(provider_definitions) == 1
            reusable_code[entry] = only(provider_definitions)
            for (name, value) in provider_bindings
                value isa Union{Module,Type} && (reusable_code[name] = value)
            end
        else
            provider_args = _rk_callable_provider_args(question)
            for (name, value) in provider_bindings
                _rk_record_provider_binding!(reusable_code, name, value, provider_args)
            end
        end
        claimed[callable] = entry
        prepend!(definitions, provider_definitions)
        _rk_source_symbols!(used, provider_definitions)
        union!(used, first.(provider_bindings))
        append!(pending, ((name, value, nothing) for (name, value) in provider_bindings))
    end
    resolved = _RKEmittedProgram(_rk_unique_source_definitions(definitions),
        main, bindings, reusable_code, laws)
    _rk_validate_source_definitions(resolved)
    resolved
end

# `taken` holds the emitter's reserved names, including data columns the
# source may never spell but the program binds by name.
function _rk_source_program(definitions, main, bindings, taken=(); reusable_code=Dict{Symbol,Any}(),
        laws=Dict{Symbol,Any}())
    names = taken isa AbstractSet{Symbol} ? taken : Set{Symbol}(taken)
    bind(x) = _rk_bind_unbound_callees(x, bindings, names)
    definitions = Expr[bind(definition) for definition in definitions]
    laws = Dict{Symbol,Any}(name => _rk_bind_unbound_callees(law, bindings, names)
        for (name, law) in laws)
    _rk_resolve_callable_sources(_rk_name_callable_bindings(
        _RKEmittedProgram(definitions, bind(main), bindings, reusable_code, laws), names))
end

# Each `_RKUnboundCallee` a lowered prior argument or bound left in a call's
# head becomes the name of the callable's binding, as a value-route call's does.
_rk_bind_unbound_callees(value, bindings, taken) = value
_rk_bind_unbound_callees(callee::_RKUnboundCallee, bindings, taken) =
    _rk_value_callee!(bindings, callee.callable, taken)
function _rk_bind_unbound_callees(value::Expr, bindings, taken)
    args = Any[_rk_bind_unbound_callees(arg, bindings, taken) for arg in value.args]
    all(i -> args[i] === value.args[i], eachindex(args)) ? value : Expr(value.head, args...)
end

# An opaque callable is bound under a placeholder while the program is
# emitted; `#` keeps it out of every authored and generated name.
const _RK_CALLABLE_PLACEHOLDER = "#brm_callable"
_rk_is_callable_placeholder(name::Symbol) =
    startswith(string(name), _RK_CALLABLE_PLACEHOLDER)

# Fixed imports in the RK source scope beside `using ReactiveKernelsPPL`.
# Emitted source spells these names directly. `levels` is `DataAPI.levels`
# (CategoricalArrays extends it), the level source RKPPL reads a `levels(g)`
# axis with: a value call (a stratified block's `indexin(levels(g), g)`, and
# RKPPL's own lowering of a row-by-level definition) names this function.
const _RK_SOURCE_IMPORTS = (
    ReactiveKernels=(Symbol("@kernel"), :plate),
    CategoricalArrays=(:levels,),
    BayesianRegressionModels=(:brm_tps_basis, :brm_t2_basis, :brm_hsgp_basis,
        :brm_hsgp_periodic_basis, :brm_hsgp_sqrt_spd, :brm_hsgp_periodic_sqrt_spd,
        :brm_hsgp_multigroup_weights, :brm_hsgp_multigroup_coordinate_weights,
        :brm_multigroup_coordinate_grid, :brm_multigroup_coordinate_prior,
        :brm_hsgp_multigroup_inducing_weights,
        :brm_gp_covariance, :brm_gp_latent, :brm_known_gp_latent,
        :brm_fit_levels, :brm_joint_fit_levels,
        :brm_level_indices, :brm_member_level_indices, :brm_member_weights,
        :brm_member_presence, :brm_member_total, :brm_dummy,
        :brm_hsgp_group_projection_fit,
        :brm_t2_fit, :brm_tps_fit, :brm_tps_apply,
        :brm_flatten_cells, :brm_invprobit, :brm_invcloglog,
        :brm_ragged_rows, :brm_ragged_rows_ordered, :brm_ragged_rows_shared,
        :brm_walk_rows, :brm_rw2_transform, :brm_rw2_basis_path,
        :brm_level_projection, :brm_level_share_index, :brm_level_share_weights,
        :brm_level_joint_projection, :brm_level_joint_share_weights, :brm_code_indicators,
        :brm_fixed_weight,
        :brm_centering_log_scale))

# RKPPL heads with a fixed model meaning, including response combinators
# that also name ordinary Distributions constructors. Value calls to those
# constructors need a fresh name so RKPPL resolves the Julia callable.
# RKPPL reads these heads by name whatever the model module binds
# (`rkppl-use` §2 and §9).
const _RK_SOURCE_VOCABULARY = Set{Symbol}([:ReactiveKernelsPPL,
    :normcdf, :probit, :cloglog, :treatment, :levels, :weighted, :restricted,
    :truncated, :censored, :interval_censored, :Ordered, :LogDensity, :Flat, :Ordinal, :Cumulative,
    :StoppingRatio, :LogitLink, :ProbitLink, :CloglogLink, :PoissonLog,
    :CategoricalLogit, :OrderedLogistic, :MvNormalCholesky, :NormalIDGLM,
    :ZeroInflatedPoisson, :ZeroInflatedBinomial])

# Named functions and distribution constructors keep their own names.
# Closures, anonymous functions and callable objects have none that source
# could read.
function _rk_callable_own_name(@nospecialize(callable))
    (callable isa Function && Base.issingletontype(typeof(callable))) ||
        callable isa Type{<:Distribution} || return nothing
    name = nameof(callable)
    Base.isidentifier(name) && !Base.isoperator(name) ? name : nothing
end

# An equivalent implementation can keep a saved program's spelling while
# package-image checks still look up the callable by its own Julia name.
_rk_callable_binding_name(@nospecialize(callable)) = _rk_callable_own_name(callable)

# A name with a fixed meaning in RK source names only that meaning:
# `logistic` names the inverse-logit link, never a caller's `logistic`.
function _rk_callable_name_free(name::Symbol, @nospecialize(callable))
    name in _RK_SOURCE_VOCABULARY && return false
    (name in keys(_RK_SOURCE_IMPORTS) ||
        any(names -> name in names, _RK_SOURCE_IMPORTS)) && return false
    for mod in (Core, Base, Distributions, LogExpFunctions)
        Base.isexported(mod, name) && return getfield(mod, name) === callable
    end
    true
end

# Each opaque callable takes its own name once the whole program exists, made
# fresh against every name the program reads or the emitter reserved; an
# anonymous callable takes a generic one. A source provider receives the
# chosen name as its entry.
function _rk_name_callable_bindings(emitted::_RKEmittedProgram, taken=())
    any(binding -> _rk_is_callable_placeholder(first(binding)), emitted.bindings) ||
        return emitted
    used = Set{Symbol}(first.(emitted.bindings))
    union!(used, taken)
    _rk_source_symbols!(used, emitted.main)
    _rk_source_symbols!(used, emitted.defs)
    renames = Dict{Symbol,Symbol}()
    for (placeholder, callable) in emitted.bindings
        _rk_is_callable_placeholder(placeholder) || continue
        name = something(_rk_callable_binding_name(callable), :brm_value_function)
        while name in used || !_rk_callable_name_free(name, callable)
            name = Symbol(name, "_")
        end
        push!(used, name)
        renames[placeholder] = name
    end
    _RKEmittedProgram(
        Expr[_rk_rename_symbols(definition, renames) for definition in emitted.defs],
        _rk_rename_symbols(emitted.main, renames),
        Pair{Symbol,Any}[get(renames, name, name) => callable
            for (name, callable) in emitted.bindings], emitted.reusable_code,
        _rk_rename_laws(emitted.laws, renames))
end

_rk_rename_symbols(value, renames) = value
_rk_rename_symbols(name::Symbol, renames) = get(renames, name, name)
function _rk_rename_symbols(value::Expr, renames)
    args = Any[_rk_rename_symbols(arg, renames) for arg in value.args]
    all(i -> args[i] === value.args[i], eachindex(args)) ? value : Expr(value.head, args...)
end

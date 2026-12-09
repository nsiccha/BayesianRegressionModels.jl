"""
    _rk_callable_source!(definitions, bindings, entry, f)
    _rk_callable_source!(definitions, bindings, entry, f, ::Val{N})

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

`entry` is the callable's own name (`nameof`), made fresh with trailing
underscores only where the emitted program already reads that name or the
name has another fixed meaning in RK source: an export of Core, Base,
Distributions or LogExpFunctions, RKPPL's built-in vocabulary, or an import
of the emission module. Closures, anonymous functions and callable objects
receive the generic `brm_value_function`.

The provider receives no values, lowered plan or derivative. It supplies its
own native mathematics, evaluated in the build's own module with only the
names `_rk_observation_source!` lists; bind any other function it calls as a
separately named leaf. An entry cannot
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
Extend with `import BayesianRegressionModels: _rk_callable_source!`.
"""
_rk_callable_source!(definitions, bindings, entry, f) = nothing
_rk_callable_source!(definitions, bindings, entry, f, ::Val) =
    _rk_callable_source!(definitions, bindings, entry, f)

# The RK extension recognizes package-owned kernel graphs supplied as leaves.
_rk_record_provider_binding!(code, name, value, provider_args) = nothing

_rk_positional_count(args) = count(arg -> !Meta.isexpr(arg, (:parameters, :kw)), args)

# The positional argument counts at which `x` calls `name`, as `name(args...)`
# or `name.(args...)`; `nothing` once `x` also reads `name` as a value.
_rk_call_arities!(arities, name, x) = x === name ? nothing : arities
function _rk_call_arities!(arities, name, x::Expr)
    args = x.args
    if x.head === :call && first(args) === name
        args = args[2:end]
        push!(arities, _rk_positional_count(args))
    elseif x.head === :. && length(args) == 2 && first(args) === name &&
            Meta.isexpr(args[2], :tuple)
        args = args[2].args
        push!(arities, _rk_positional_count(args))
    end
    for arg in args
        _rk_call_arities!(arities, name, arg) === nothing && return nothing
    end
    arities
end

# `x` with its calls of `name` with `arity` positional arguments calling `to`.
_rk_rename_calls(x, name, arity, to) = x
function _rk_rename_calls(x::Expr, name, arity, to)
    args = Any[_rk_rename_calls(arg, name, arity, to) for arg in x.args]
    if x.head === :call && first(args) === name
        _rk_positional_count(args[2:end]) == arity && (args[1] = to)
    elseif x.head === :. && length(args) == 2 && first(args) === name &&
            Meta.isexpr(args[2], :tuple)
        _rk_positional_count(args[2].args) == arity && (args[1] = to)
    end
    Expr(x.head, args...)
end

# Whether `callable` has a provider method for `arity` arguments of its own,
# rather than the default that forwards to the first form.
_rk_callable_counts_arity(callable, arity) =
    which(_rk_callable_source!, Tuple{Any,Any,Any,Core.Typeof(callable),Val{arity}}) !==
        which(_rk_callable_source!, Tuple{Any,Any,Any,Any,Val})

# The provider arguments naming the method that answered, for the extension's
# reusable-code check: a first-form provider also answers a `::Val{N}` question.
_rk_callable_provider_args(args) = length(args) == 5 &&
    !_rk_callable_counts_arity(args[4], typeof(args[5]).parameters[1]) ? args[1:4] : args

function _rk_resolve_callable_sources(emitted::_RKEmittedProgram)
    definitions = copy(emitted.defs)
    main = emitted.main
    laws = emitted.laws
    pending = Tuple{Symbol,Any,Union{Nothing,Int}}[(entry, callable, nothing)
        for (entry, callable) in emitted.bindings]
    bindings = Pair{Symbol,Any}[]
    claimed = IdDict{Any,Symbol}()
    reusable_code = copy(emitted.reusable_code)
    used = _rk_source_symbols!(Set{Symbol}(first.(emitted.bindings)), main)
    _rk_source_symbols!(used, definitions)
    while !isempty(pending)
        entry, callable, arity = popfirst!(pending)
        if arity === nothing
            haskey(claimed, callable) && error(
                "RK source: provider for `$(claimed[callable])` rebound its original callable as `$entry`")
            arities = Set{Int}()
            for source in (main, definitions..., values(laws)...)
                arities = _rk_call_arities!(arities, entry, source)
                arities === nothing && break
            end
            counts = arities === nothing ? Int[] : sort!(collect(arities))
            if length(counts) > 1 && any(count -> _rk_callable_counts_arity(callable, count), counts)
                # One entry per argument count; that count's calls read it.
                names = Symbol[entry]
                for count in counts[2:end]
                    name = Symbol(entry, "_", count)
                    while name in used
                        name = Symbol(name, "_")
                    end
                    push!(used, name)
                    push!(names, name)
                    main = _rk_rename_calls(main, entry, count, name)
                    definitions = Expr[_rk_rename_calls(definition, entry, count, name)
                        for definition in definitions]
                    laws = Dict{Symbol,Any}(key => _rk_rename_calls(law, entry, count, name)
                        for (key, law) in laws)
                end
                prepend!(pending, [(name, callable, count) for (name, count) in zip(names, counts)])
                continue
            end
            length(counts) == 1 && (arity = only(counts))
        end
        provider_definitions = Expr[]
        provider_bindings = Pair{Symbol,Any}[]
        question = arity === nothing ?
            (provider_definitions, provider_bindings, entry, callable) :
            (provider_definitions, provider_bindings, entry, callable, Val(arity))
        result = _rk_callable_source!(question...)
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
_rk_source_program(definitions, main, bindings, taken=(); reusable_code=Dict{Symbol,Any}(),
        laws=Dict{Symbol,Any}()) =
    _rk_resolve_callable_sources(_rk_name_callable_bindings(
        _RKEmittedProgram(definitions, main, bindings, reusable_code, laws), taken))

# An opaque callable is bound under a placeholder while the program is
# emitted; `#` keeps it out of every authored and generated name.
const _RK_CALLABLE_PLACEHOLDER = "#brm_callable"
_rk_is_callable_placeholder(name::Symbol) =
    startswith(string(name), _RK_CALLABLE_PLACEHOLDER)

# What the RK emission module imports beside `using ReactiveKernelsPPL`.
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
        :brm_gp_covariance, :brm_gp_latent, :brm_fit_levels, :brm_joint_fit_levels,
        :brm_level_indices, :brm_member_level_indices, :brm_member_weights,
        :brm_member_presence, :brm_member_total, :brm_dummy,
        :brm_hsgp_group_projection_fit,
        :brm_t2_fit, :brm_tps_fit, :brm_tps_apply,
        :brm_flatten_cells, :brm_invprobit, :brm_invcloglog,
        :brm_ragged_rows, :brm_ragged_rows_ordered, :brm_ragged_rows_shared,
        :brm_walk_rows, :brm_rw2_transform, :brm_rw2_basis_path,
        :brm_level_projection, :brm_level_share_index, :brm_level_share_weights,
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
        name = something(_rk_callable_own_name(callable), :brm_value_function)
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

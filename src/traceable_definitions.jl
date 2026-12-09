# Method definitions that ReactiveKernels' emitters translate from their
# source, loops and branches included. Kept in its own file, included before
# every user.
#
# `@_brm_traceable` (decision `1fg2s0z`, snag `jax-source-brm-r-f6503407`):
# BRM defines the method for Julia; BRM's ReactiveKernels extension defines
# the same expression once more under `ReactiveKernels.@traceable`, with
# untyped formals, and Julia keeps calling the typed method. `jax_source`
# reads that source. `cpp_source` does not: it refuses an `@traceable` source
# when the call selects another method, as it does here. Users: the
# ragged-row partition (`ragged_rows.jl`), the level codes
# (`rk_statistical.jl`) and the other data-preparation helpers.
#
# `@_brm_source`: BRM defines the method once and records its source, and
# BRM's ReactiveKernels extension hands that source to `jax_source` and
# `cpp_source` through a source provider (`ReactiveKernels.TraceableSource`,
# `register_source_provider!`) for a call whose argument types select this
# method. `cpp_source` asks providers from ReactiveKernels 0.1.601 on. No
# second method, so no typed formal is needed. Users: the censored-delay law
# and its daily masses (`censored_delays.jl`).

# The `@_brm_traceable` definitions, in definition order, for the RK extension.
const _BRM_TRACEABLE_DEFINITIONS = Expr[]

macro _brm_traceable(def)
    formals = _brm_traceable_formals(def)
    any(f -> Meta.isexpr(f, :(::)), formals) || throw(ArgumentError(
        "@_brm_traceable: `$(_brm_traceable_name(def))` needs a typed formal, so \
        that its Julia method stays more specific than the untyped one BRM's RK \
        extension defines from the same source"))
    esc(Expr(:block, def, :(push!(_BRM_TRACEABLE_DEFINITIONS, $(QuoteNode(def)))), nothing))
end

# The `@_brm_source` definitions, in definition order: each definition and its
# method's signature, which the RK extension's provider matches against the
# method a call selects.
const _BRM_SOURCE_DEFINITIONS = Pair{Expr,Any}[]

macro _brm_source(def)
    name = _brm_traceable_name(def)
    types = Any[f isa Symbol ? :Any : f.args[2] for f in _brm_traceable_formals(def)]
    esc(Expr(:block, def,
        :(push!(_BRM_SOURCE_DEFINITIONS, $(QuoteNode(def)) => Tuple{typeof($name),$(types...)})),
        nothing))
end

# The checks both macros share; their messages name `@_brm_traceable`, the
# stricter of the two.
function _brm_traceable_call(def)
    Meta.isexpr(def, (:function, :(=)), 2) || throw(ArgumentError(
        "@_brm_traceable expects a method definition; got `$def`"))
    signature = def.args[1]
    Meta.isexpr(signature, :where) && throw(ArgumentError(
        "@_brm_traceable: `$signature` has a `where` clause, which the untyped \
        definition cannot keep"))
    Meta.isexpr(signature, :call) && signature.args[1] isa Symbol || throw(ArgumentError(
        "@_brm_traceable expects `f(args...)`; got `$signature`"))
    signature
end
_brm_traceable_name(def) = _brm_traceable_call(def).args[1]
function _brm_traceable_formals(def)
    formals = _brm_traceable_call(def).args[2:end]
    for f in formals
        f isa Symbol || Meta.isexpr(f, :(::), 2) && f.args[1] isa Symbol || throw(ArgumentError(
            "@_brm_traceable: `$f` is not a plain positional formal"))
    end
    formals
end
# The definition with its formals untyped: the method BRM's RK extension
# defines under `ReactiveKernels.@traceable`.
_brm_untyped_definition(def) = Expr(def.head,
    Expr(:call, _brm_traceable_name(def),
        (f isa Symbol ? f : f.args[1] for f in _brm_traceable_formals(def))...),
    def.args[2])

# The BRM functions the `@_brm_traceable` bodies define and call (`_brm*`,
# `brm_*`), which the RK extension imports so that its `@traceable`
# definitions add methods to BRM's functions and the bodies read the same
# names there.
function _brm_traceable_callees()
    names = Set{Symbol}()
    walk(ex) = ex isa Symbol ? (isdefined(@__MODULE__, ex) &&
        (startswith(string(ex), "_brm") || startswith(string(ex), "brm_")) &&
        push!(names, ex)) : ex isa Expr ? foreach(walk, ex.args) : nothing
    foreach(walk, _BRM_TRACEABLE_DEFINITIONS)
    sort!(collect(names))
end

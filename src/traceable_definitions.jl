# Method definitions that ReactiveKernels' emitters translate from their
# source, loops and branches included. Kept in its own file, included before
# every user.
#
# `@_brm_traceable` (decision `1fg2s0z`, snag `jax-source-brm-r-f6503407`):
# BRM defines the method for Julia; BRM's ReactiveKernels extension defines
# the same expression once more under `ReactiveKernels.@traceable`, with
# untyped formals, and Julia keeps calling the typed method. `jax_source`
# reads that source. `cpp_source` does not: it refuses an `@traceable` source
# when the call selects another method, as it does here, so a definition RK's
# C++ must translate is an `@_brm_source` one (below). Users: the cell-total
# coordinates and cell Dirichlet densities (`cell_total_coordinates.jl`), a
# cell vector argument (`preparation_shapes.jl`), the centering cells
# (`rk_centering_cells.jl`), the `constant(...)` finiteness check
# (`rk_data_assignments.jl`) and the RW2 walk (`rw2_walk.jl`).
#
# `@_brm_source`: BRM defines the method once and records its source, and
# BRM's ReactiveKernels extension hands that source to `jax_source` and
# `cpp_source` through a source provider (`ReactiveKernels.TraceableSource`,
# `register_source_provider!`) for a call whose argument types select this
# method. `cpp_source` asks providers from ReactiveKernels 0.1.601 on, and
# binds a source's keyword formals from 0.1.605 on. No second method, so no
# typed formal is needed. A submodule writes `BRM.@_brm_source`; its source
# reads that submodule's globals. `@_brm_translation` records a source for an
# existing method without defining one. Users: the censored-delay law and its
# daily masses (`censored_delays.jl`), grouping levels and codes
# (`rk_statistical.jl`), the ragged-row partition (`ragged_rows.jl`; snag
# `translating-web-10c74a8e`), and the one-axis HSGP helpers
# (`preparation_hsgp.jl`, `StatisticalPreparation`).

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

# The `@_brm_source` definitions, in definition order: each definition, its
# method's signature, which the RK extension's provider matches against the
# method a call selects, and the module whose globals its body reads (BRM, or
# a submodule such as `StatisticalPreparation`, which writes
# `BRM.@_brm_source`).
const _BRM_SOURCE_DEFINITIONS = Tuple{Expr,Any,Module}[]

macro _brm_source(def)
    name = _brm_traceable_name(def)
    types = Any[f isa Symbol ? :Any : f.args[2] for f in first(_brm_source_formals(def))]
    # `@__doc__`: a docstring above the macro call documents the method.
    esc(Expr(:block, :(Core.@__doc__ $def),
        :(push!($(GlobalRef(@__MODULE__, :_BRM_SOURCE_DEFINITIONS)),
            ($(QuoteNode(def)), Tuple{typeof($name),$(types...)}, $__module__))),
        nothing))
end

# `@_brm_translation def`: records `def` as the source RK translates for the
# method that a call with `def`'s formal types selects, without defining a
# method. It serves a method whose own body RK cannot translate: an argument
# error that formats its values, or a keyword whose default is `nothing`,
# neither of which RK's C++ emits. The translation computes the same result
# from the same `@_brm_source` helpers. Write it after that method. A vararg
# method takes one translation per arity: the provider hands a source only to
# a call with as many arguments as it has formals.
macro _brm_translation(def)
    name = _brm_traceable_name(def)
    types = Any[f isa Symbol ? :Any : f.args[2] for f in first(_brm_source_formals(def))]
    esc(Expr(:block,
        :(push!($(GlobalRef(@__MODULE__, :_BRM_SOURCE_DEFINITIONS)),
            ($(QuoteNode(def)), which($name, Tuple{$(types...)}).sig, $__module__))),
        nothing))
end

# A `@_brm_source` definition's positional formals and its keyword formals, as
# Julia writes them after the `;` (`k`, `k::T`, `k = default`): the source
# declares the keywords to RK, whose keyword calls bind them (ReactiveKernels
# 0.1.605 and later). `@_brm_traceable` takes no keywords.
function _brm_source_formals(def)
    call = _brm_traceable_call(def)
    parameters = length(call.args) >= 2 && Meta.isexpr(call.args[2], :parameters)
    positional = call.args[(parameters ? 3 : 2):end]
    for f in positional
        f isa Symbol || Meta.isexpr(f, :(::), 2) && f.args[1] isa Symbol || throw(ArgumentError(
            "@_brm_source: `$f` is not a plain positional formal"))
    end
    (positional, parameters ? Tuple(call.args[2].args) : ())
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

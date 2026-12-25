# Method definitions that ReactiveKernels' emitters translate from their
# source, loops and branches included. Kept in its own file, included before
# every user.
#
# `@_brm_source`: BRM defines the method once and records its source, and
# BRM's ReactiveKernels extension hands that source to `jax_source` and
# `cpp_source` through a source provider (`ReactiveKernels.TraceableSource`,
# `register_source_provider!`) for a call whose argument types select this
# method. `cpp_source` asks providers from ReactiveKernels 0.1.601 on, and
# binds a source's keyword formals from 0.1.605 on. A submodule writes
# `BRM.@_brm_source`; its source reads that submodule's globals.
# `@_brm_translation` records a source for an existing method without
# defining one. Users: the censored-delay law and its daily masses
# (`censored_delays.jl`), grouping levels and codes (`rk_statistical.jl`),
# the ragged-row partition (`ragged_rows.jl`), the cell-total coordinates and
# cell Dirichlet densities (`cell_total_coordinates.jl`), a cell vector
# argument (`preparation_shapes.jl`), the centering cells
# (`rk_centering_cells.jl`), the `constant(...)` finiteness check
# (`rk_data_assignments.jl`), the RW2 walk (`rw2_walk.jl`), the one-axis
# HSGP helpers (`preparation_hsgp.jl`, `StatisticalPreparation`) and the log
# scale of an HSGP centering cell (`adaptive_centering_scales.jl`).
#
# Until snag `translating-web-10c74a8e`, the partition, cell vector,
# centering, finiteness and RW2 definitions (and until BRM 0.3.69 the
# cell-total ones) were `@_brm_traceable` ones (decision `1fg2s0z`), from
# before BRM could hand RK a source: the extension defined each once more,
# with untyped formals, under `ReactiveKernels.@traceable`. `jax_source` read
# that copy, but `cpp_source` refuses a `@traceable` source when the call
# selects another method, and the call selected BRM's typed one.

# The `@_brm_source` definitions, in definition order: each definition, its
# method's signature, which the RK extension's provider matches against the
# method a call selects, and the module whose globals its body reads (BRM, or
# a submodule such as `StatisticalPreparation`, which writes
# `BRM.@_brm_source`).
const _BRM_SOURCE_DEFINITIONS = Tuple{Expr,Any,Module}[]

macro _brm_source(def)
    name = _brm_definition_name(def)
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
    name = _brm_definition_name(def)
    types = Any[f isa Symbol ? :Any : f.args[2] for f in first(_brm_source_formals(def))]
    esc(Expr(:block,
        :(push!($(GlobalRef(@__MODULE__, :_BRM_SOURCE_DEFINITIONS)),
            ($(QuoteNode(def)), which($name, Tuple{$(types...)}).sig, $__module__))),
        nothing))
end

# A `@_brm_source` definition's positional formals and its keyword formals, as
# Julia writes them after the `;` (`k`, `k::T`, `k = default`): the source
# declares the keywords to RK, whose keyword calls bind them (ReactiveKernels
# 0.1.605 and later).
function _brm_source_formals(def)
    call = _brm_definition_call(def)
    parameters = length(call.args) >= 2 && Meta.isexpr(call.args[2], :parameters)
    positional = call.args[(parameters ? 3 : 2):end]
    for f in positional
        f isa Symbol || Meta.isexpr(f, :(::), 2) && f.args[1] isa Symbol || throw(ArgumentError(
            "@_brm_source: `$f` is not a plain positional formal"))
    end
    (positional, parameters ? Tuple(call.args[2].args) : ())
end

# The method definition's signature, checked: `f(args...) = …` or
# `function f(args...) … end`, with no `where` clause, since the recorded
# signature names each formal's type outside the method.
function _brm_definition_call(def)
    Meta.isexpr(def, (:function, :(=)), 2) || throw(ArgumentError(
        "@_brm_source expects a method definition; got `$def`"))
    signature = def.args[1]
    Meta.isexpr(signature, :where) && throw(ArgumentError(
        "@_brm_source: `$signature` has a `where` clause; the recorded signature \
        names each formal's type, so write the types without type variables"))
    Meta.isexpr(signature, :call) && signature.args[1] isa Symbol || throw(ArgumentError(
        "@_brm_source expects `f(args...)`; got `$signature`"))
    signature
end
_brm_definition_name(def) = _brm_definition_call(def).args[1]

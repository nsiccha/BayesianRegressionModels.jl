"""
    _rk_submodel_rhs!(definitions, statements, data, bindings, target, f, rhs)

Native source extension for `target ~ f(...)` deterministic or statistical
submodel bindings. Return non-`nothing` to claim the binding, or `nothing` to
retain ordinary population-formula preparation. The caller owns all four
mutable collections. `rhs` retains the original positional and keyword column
references; parameter-dependent values must remain named source references.

Append ordinary `@rkppl` submodel definitions and/or ordinary Julia function
definitions, then ordinary main statements producing `target`. A submodel is
an assignment definition, written bare (`name(args...) = begin ... end`) or
with its macro (`ReactiveKernelsPPL.@rkppl name(args...) = begin ... end`);
both spellings emit the bare assignment used to construct the submodel.
Explicit `ReactiveKernels.@kernel` graph definitions keep their macro. `data`
holds preparation-only inputs, and `bindings` holds exact callable identities.
All declarations, priors and observations must be visible
in this source; the extension never receives a lowered PPL plan or derivative.
An emitted entry owns its callable name: bind its existing leaf functions under
separate names, or bind an existing entry without defining it again. The
source sees the program's bindings and the imports listed by
`_rk_observation_source!`. An `@rkppl` body and main statements also read
RKPPL's vocabulary by name. BRM rejects a name that is both defined and
bound before constructing any of the definitions.
Hook calls sharing a helper may each append it: an equal definition (source
locations aside) under one name is emitted once, while different definitions
under one name are rejected.
Extend this method with `import BayesianRegressionModels: _rk_submodel_rhs!`.
Model-specific downstream mathematics stays in the downstream extension.
"""
_rk_submodel_rhs!(definitions, statements, data, bindings, target, f, rhs) = nothing

# The labels `brm_descriptor(::RKBRMI)` gives a component's own inputs, by the
# name the calling program binds each under (`_rk_component_input_labels`).
const _RKComponentLabels = Dict{Symbol,@NamedTuple{transform::Union{Nothing,Symbol}, derived::Bool}}

struct _RKPreparedSubmodelAssignment
    name::Symbol
    definitions::Vector{Expr}
    statements::Vector{Expr}
    columns::Dict{Symbol,Any}
    bindings::Vector{Pair{Symbol,Any}}
    globals::Vector{Symbol}
    fit_inputs::Dict{Symbol,Symbol}
    labels::_RKComponentLabels
    observed::Tuple{Vararg{Symbol}}
    component::Any
    # A component's helper definitions stated as their law, with its overlay
    # (`_rk_submodel_rhs!`); `nothing` when it states none.
    law::Any
end

function _rk_prepare_submodel_values(program; collection_cell=false)
    submodels = Any[]
    available = Set(op.name for op in program.operations)
    for operation in program.operations
        operation.role === :predictor || continue
        rhs = last(getargs(operation.expression))
        rhs isa ExprColumn || continue
        getf(rhs) === kernel && continue
        definitions, statements = Expr[], Expr[]
        columns, bindings = Dict{Symbol,Any}(), Pair{Symbol,Any}[]
        # A model adds a method for each function of its own: see
        # `_rk_emit_density_source!`.
        claimed = getf(rhs) isa BRMComponent ?
            Base.invokelatest(_rk_submodel_rhs!, definitions, statements, columns, bindings,
                operation.name, getf(rhs), rhs; reserved=available, collection_cell) :
            Base.invokelatest(_rk_submodel_rhs!, definitions, statements, columns, bindings,
                operation.name, getf(rhs), rhs)
        claimed === nothing && continue
        definitions = Expr[_rk_canonical_source_definition(d) for d in definitions]
        outputs = Set{Symbol}()
        foreach(statement -> _rk_source_outputs!(outputs, statement), statements)
        operation.name in outputs || error(
            "RK backend: native submodel `$(operation.name)` did not emit its result binding")
        referenced = Set{Symbol}()
        foreach(statement -> _rk_source_symbols!(referenced, statement), statements)
        globals = sort!(collect(intersect(
            setdiff(referenced, outputs, Set(keys(columns)), Set(first.(bindings))),
            available)))
        push!(submodels, _RKPreparedSubmodelAssignment(operation.name, definitions,
            statements, columns, bindings, globals,
            claimed isa NamedTuple ? get(claimed, :fit_inputs, Dict{Symbol,Symbol}()) :
                Dict{Symbol,Symbol}(),
            claimed isa NamedTuple ? get(claimed, :labels, _RKComponentLabels()) :
                _RKComponentLabels(),
            claimed isa NamedTuple ? get(claimed, :observed, ()) : (),
            claimed isa NamedTuple ? get(claimed, :component, nothing) : nothing,
            _rk_canonical_component_law(claimed isa NamedTuple ? get(claimed, :law, nothing) : nothing)))
    end
    Tuple(submodels)
end

_rk_canonical_component_law(law) = law === nothing ? nothing :
    merge(law, (; definitions=Expr[_rk_canonical_source_definition(d) for d in law.definitions]))

# A component stated as its law (law era 5) emits those helper definitions and
# records its overlay under its entry definition, which `_rk_law_overlay`
# re-paths to `<target>.<local>`; an earlier law era or a program without a
# law registry (`laws = nothing`) emits its non-centred helpers.
function _rk_emit_value_assignment!(defs, statements, bindings, taken,
        submodel::_RKPreparedSubmodelAssignment; laws=nothing)
    for (name, value) in submodel.bindings
        previous = findfirst(pair -> first(pair) === name, bindings)
        previous === nothing || last(bindings[previous]) === value || error(
            "RK backend: native submodel `$(submodel.name)` callable `$name` collides")
        previous === nothing && push!(bindings, name => value)
    end
    law = submodel.law
    if law !== nothing && _rk_states_law(laws, law.entry)
        append!(defs, law.definitions)
        _rk_record_law!(laws, law.entry, law.overlay)
    else
        append!(defs, submodel.definitions)
    end
    append!(statements, submodel.statements)
end

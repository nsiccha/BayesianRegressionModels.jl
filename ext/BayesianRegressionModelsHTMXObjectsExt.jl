module BayesianRegressionModelsHTMXObjectsExt

import BayesianRegressionModels as BRM
import Markdown
using HTMXObjects

_role(role) = replace(string(role), '_' => ' ')
_role(::Val{:response_data}) = "Data · response"
_role(::Val{:data}) = "Data"
_role(::Val{:parameter}) = "Parameter"
_role(::Val{:predictor}) = "Derived · formula predictor"
_role(::Val{:assignment}) = "Derived · assignment"
_role(::Val{:cell}) = "Derived · cell result"
_role(::Val{:component}) = "Derived · component result"
_role(::Val{:prior_modifier}) = "Prior specification"
_role(::Val{R}) where R = _role(R)

# The details tab set takes the view id as is. Nested tabs and documentation
# derive their own scopes from it. Without an id, keep HTMXObjects' defaults.
_tabset_id(::Nothing) = (;)
_tabset_id(id::AbstractString) = (; id)
_child_id(::Nothing, _) = nothing
_child_id(id::AbstractString, suffix) = string(id, "-", suffix)
_view_id(::Nothing) = nothing
# An HTML id is non-empty and contains no whitespace (HTML Living Standard,
# "the id attribute"). NUL cannot round-trip in HTML or a heading scope.
function _view_id(id::AbstractString)
    if isempty(id) || any(c -> isspace(c) || c == '\0', id)
        throw(ArgumentError("brm_model_view: `id` must be a non-empty HTML id " *
            "without whitespace or NUL, got $(repr(id))"))
    end
    String(id)
end
_view_id(id) = throw(ArgumentError(
    "brm_model_view: `id` must be a string or `nothing`, got a $(typeof(id))"))

_rank(::Nothing) = "Unknown"
_rank(n::Integer) = string(n)
_shape(::Nothing, ::Nothing) = "Not inferred"
_shape(::Nothing, rank::Integer) = _shape_name(rank) * " · dimensions not bound"
_shape(dims::Tuple, rank) = isempty(dims) ? "Scalar" :
    _shape_name(length(dims)) * " · " * join(dims, " × ")
_shape_name(n) = n == 0 ? "Scalar" : n == 1 ? "Vector" : n == 2 ? "Matrix" : "$n-dimensional array"

function _rows(records)
    notes = any(r -> !isempty(r.detail), records)
    map(records) do r
        row = (; quantity=_path_label(r.path), role=_role(Val(r.role)), rank=_rank(r.rank),
            shape=_shape(r.dims, r.rank))
        notes ? merge(row, (; note=r.detail)) : row
    end
end

function _inventory(title, records; empty="No quantities in this category.")
    SemanticSection(title, isempty(records) ? SemanticProse(empty) : SemanticTable(_rows(records)))
end

# A heading can recur in two docstrings even in a single view. Use the
# document's position within its group so arbitrary binding names and paths
# never become HTML ids. The renderer owns heading slugs and local links.
function _doc_prose(doc, id, group, index)
    isnothing(id) && return SemanticProse(doc)
    SemanticProse(doc; heading_scope=_child_id(id, "doc-$group-$index"))
end

# Query only documentation attached to the actual callable's binding. Do not
# call the function, infer a meaning from its spelling, or dump fallback help.
function _documentation(callables, id)
    entries = Pair{String,Any}[]
    for callable in callables
        callable isa Union{Function,Type} || continue
        callable isa BRM.BRMComponent && continue  # retained authored records own these docs
        mod, name = parentmodule(callable), nameof(callable)
        # Arithmetic syntax names a broad Base generic, whose docs include
        # unrelated string/regex overloads. Custom operators still have docs.
        mod in (Base, Core) && Base.isoperator(name) && continue
        isdefined(mod, name) && getfield(mod, name) === callable || continue
        binding = Base.Docs.Binding(mod, name)
        metadata = Base.Docs.meta(mod; autoinit=false)
        isnothing(metadata) && continue
        haskey(metadata, binding) || continue
        doc = Base.Docs.doc(binding)
        isnothing(doc) || push!(entries, string(mod, ".", name) => doc)
    end
    sort!(entries; by=first)
    isempty(entries) && return nothing
    SemanticSection("Callable documentation",
        [SemanticDisclosure(name, _doc_prose(doc, id, "callable", i))
            for (i, (name, doc)) in enumerate(entries)]...)
end

_path_label(path) = isempty(path) ? "Root" : join(
    [Base.isidentifier(string(part)) ? string(part) : repr(part) for part in path], " › ")

function _authored_documentation(records, id)
    isempty(records) && return nothing
    SemanticSection("Authored documentation", [
        SemanticSection(_path_label(doc.path),
            _doc_prose(Markdown.parse(doc.markdown), id, "authored", i),
            SemanticDisclosure("Declaration and provenance",
                SemanticCode(:julia, _source_text(doc.statement)),
                SemanticFields(; path=repr(doc.path), owner=string(doc.owner),
                    file=isnothing(doc.file) ? "Not recorded" : string(doc.file),
                    line=doc.line > 0 ? string(doc.line) : "Not recorded")))
        for (i, doc) in enumerate(records)]...)
end

function _documentation_panel(records, callables, id)
    authored = _authored_documentation(records, id)
    callable = _documentation(callables, id)
    isnothing(authored) && isnothing(callable) && return nothing
    HTMXObjects.h.div(authored, callable)
end

_source_text(expression) = sprint(BRM._brm_print_source, expression)

function _call_instance(call)
    SemanticSection(_path_label(call.path), SemanticFields(; path=repr(call.path)),
        isnothing(call.call) ? SemanticProse("Root definition") :
            SemanticCode(:julia, _source_text(call.call)))
end

function _component_definitions(records)
    definitions = NamedTuple[]
    indices = IdDict{Any,Int}()
    for record in records
        index = get!(indices, record.definition) do
            push!(definitions, (; definition=record.definition, source=record.source,
                scope=record.scope, instances=NamedTuple[]))
            length(definitions)
        end
        push!(definitions[index].instances, record)
    end
    definitions
end

function _source_panel(source, components; title, id=nothing, root_definition=nothing)
    isempty(components) && return SemanticCode(:julia, source)
    definitions = _component_definitions(components)
    names = [string(record.scope, ".", nameof(record.definition)) for record in definitions]
    counts = Dict{String,Int}()
    for name in names
        counts[name] = get(counts, name, 0) + 1
    end
    labels = [counts[name] == 1 ? name : string(name, " · definition ", i)
        for (i, name) in enumerate(names)]
    panels = Pair{String,Any}[]
    if isnothing(root_definition)
        instances = [SemanticSection(labels[i], _call_instance.(record.instances)...)
            for (i, record) in enumerate(definitions)]
        push!(panels, "Model" => HTMXObjects.h.div(SemanticCode(:julia, source),
            SemanticSection("Component instances", instances...)))
    end
    for (i, record) in enumerate(definitions)
        push!(panels, labels[i] => SemanticSection("Definition · " * labels[i],
            SemanticFields(; defining_module=string(record.scope),
                inputs=join(string.(BRM.brm_columns(record.definition)), ", ")),
            SemanticCode(:julia, _source_text(record.source)),
            SemanticSection("Call instances", _call_instance.(record.instances)...)))
    end
    HTMXObjects.h.div(
        SemanticProse("Each component definition is shown once, with its call-instance paths. " *
            "Paths identify authored call sites; plate iterations share that site."),
        tabset(panels...; url_param=nothing, label=string(title, " source"),
            _tabset_id(_child_id(id, "source"))...))
end

function _declaration(facts; title, id, note, extra=(), data_title="Data")
    panels = Pair{String,Any}[
        "Source" => _source_panel(facts.source, facts.components; title, id),
        "Roles and ranks" => HTMXObjects.h.div(
            _inventory(data_title, facts.inputs; empty="No bound data inputs."),
            _inventory("Model quantities", facts.quantities), extra...),
    ]
    documentation = _documentation_panel(facts.documentation, facts.callables, id)
    isnothing(documentation) || push!(panels, "Documentation" => documentation)
    SemanticSection(title,
        SemanticProse(note),
        tabset(panels...; url_param=nothing, label=string(title, " details"),
            _tabset_id(id)...))
end

function BRM.brm_model_view(model::BRM.BRMI; title="Model", id=nothing)
    _declaration(BRM._brm_view_facts(model); title, id=_view_id(id),
        note="Roles come from the bound declaration. Rank is the number of value axes: " *
             "0 scalar, 1 vector, 2 matrix. Unknown means inspection has no value-shape " *
             "metadata; it does not mean scalar. Supplied backend metadata can resolve " *
             "parameter dimensions. Helper and component results remain unknown unless " *
             "the supplied descriptor records their shape; inspection never evaluates them.")
end

function BRM.brm_model_view(builder::BRM.BRMBuilder; title="Model", id=nothing)
    id = _view_id(id)
    inputs = [BRM._brm_view_record(name, :input;
        detail="Potential data input; observation/parameter role depends on binding.")
        for name in BRM.brm_columns(builder)]
    panels = Pair{String,Any}[
        "Source" => SemanticCode(:julia, string(builder)),
        "Potential data inputs" => _inventory("Potential data inputs", inputs;
            empty="No potential data inputs."),
    ]
    documentation = _authored_documentation(BRM.brm_documentation(builder), id)
    isnothing(documentation) || push!(panels, "Documentation" => documentation)
    SemanticSection(title,
        SemanticProse("Unbound declaration. Bind data to determine observed versus latent " *
            "quantities; supply a prepared backend for inferred parameter dimensions."),
        tabset(panels...; url_param=nothing, label=string(title, " details"),
            _tabset_id(id)...))
end

function BRM.brm_model_view(component::BRM.BRMComponent; title="Model component", id=nothing)
    id = _view_id(id)
    inputs = [(; input=string(name),
        passing=name in component.keywords ? "Keyword" : "Positional",
        requirement=haskey(component.defaults, name) ? "Optional" : "Required",
        default=haskey(component.defaults, name) ? _source_text(component.defaults[name]) : "None")
        for name in BRM.brm_columns(component)]
    panels = Pair{String,Any}[
        "Source" => _source_panel(string(component), BRM.brm_components(component);
            title, id, root_definition=component),
        "Component inputs" => SemanticSection("Component inputs",
            SemanticProse("Default expressions are shown without evaluation. " *
                "An omitted optional input uses its authored default at the call site."),
            isempty(inputs) ? SemanticProse("No explicit component inputs.") : SemanticTable(inputs)),
    ]
    documentation = _authored_documentation(BRM.brm_documentation(component), id)
    isnothing(documentation) || push!(panels, "Documentation" => documentation)
    SemanticSection(title,
        SemanticProse("Reusable component definition. Each call owns its local declarations " *
            "and reads the explicit inputs below. Inspection does not bind data or prepare a backend."),
        tabset(panels...; url_param=nothing, label=string(title, " details"),
            _tabset_id(id)...))
end

_logical_role(output) = !(output.role in (:posterior_predictive, :pointwise_loglik, :membership))

# The descriptor carriers of one declared quantity. A model-scope name matches
# its logical outputs; a component-local name matches only the carriers its
# exact call owns (`brm_output(d, name; submodel=call)`). A declaration made once
# per plate iteration is never given a whole-model carrier's shape.
function _descriptor_candidates(d, logical, row)
    row.plate && return BRM.BRMOutput[]
    length(row.path) == 1 && return get(logical, row.name, BRM.BRMOutput[])
    call = row.path[1:end-1]
    entries = [s for s in d.submodels if BRM._brm_submodel_address(s) == call]
    length(entries) == 1 || return BRM.BRMOutput[]
    filter(_logical_role, BRM._brm_submodel_carriers(d, only(entries), row.name))
end

function BRM.brm_model_view(d::BRM.BRMDescriptor; title="Model", id=nothing)
    id = _view_id(id)
    facts = BRM._brm_view_facts(d.plan.parent)
    logical = Dict{Symbol,Vector{BRM.BRMOutput}}()
    for output in d.outputs
        isnothing(output.logical) && continue
        _logical_role(output) || continue
        push!(get!(logical, output.logical, BRM.BRMOutput[]), output)
    end
    quantities = map(facts.quantities) do row
        candidates = _descriptor_candidates(d, logical, row)
        length(candidates) == 1 && !isnothing(only(candidates).dims) || return row
        dims = only(candidates).dims
        merge(row, (; rank=length(dims), dims))
    end
    facts = merge(facts, (; quantities))
    # Value dimensions belong to the carrier itself. In particular, a predictive
    # draw is not a rank inference for its observation or for a linear predictor.
    outputs = [(
        quantity=isnothing(o.logical) ? "Internal carrier" : string(o.logical),
        role=_role(o.role), kind=_role(o.kind),
        rank=isnothing(o.dims) ? "Unknown" : string(length(o.dims)),
        shape=_shape(o.dims, isnothing(o.dims) ? nothing : length(o.dims)),
        carrier=string(o.name),
    ) for o in d.outputs]
    details = [SemanticDisclosure(string(o.name),
        SemanticFields(; logical=isnothing(o.logical) ? "Internal carrier" : string(o.logical),
            role=_role(o.role), kind=_role(o.kind), declared_type=string(o.type),
            declared_dimensions=string(o.size), constraints=string(o.constraints),
            labels=isnothing(o.labels) ? "None" : join(o.labels, ", "),
            segment_ends=isnothing(o.segments) ? "None" : join(o.segments, ", ")))
        for o in d.outputs]
    _declaration(facts; title, id,
        note="Prepared Stan descriptor. Carrier ranks and dimensions below describe constrained " *
             "values, not the number of free parameters. Logical quantities and their " *
             "generated carriers are listed separately.",
        extra=(
            SemanticSection("Prepared values", SemanticTable(outputs)),
            SemanticDisclosure("Carrier details", details...)))
end

function BRM.brm_model_view(rk::BRM.RKBRMI; title="Model", id=nothing)
    id = _view_id(id)
    parameters = BRM._brm_view_rk_parameters(rk)
    facts = BRM._brm_view_facts(BRM.brm_source(rk))
    if isnothing(parameters)
        return _declaration(facts; title, id, data_title="Declaration data",
            note="This RK replay shares an earlier build. The source and data below belong " *
                 "to the original declaration. Current parameter dimensions are unresolved: " *
                 "the retained layout describes a different binding. Viewing does not bind " *
                 "or evaluate the replay to infer a new layout.")
    end
    # Exact authored paths: a component-local `(:left, :b)` enriches only its own
    # row. A per-iteration declaration keeps its one-iteration rank.
    declared = Set(row.path for row in facts.quantities if row.role === :parameter && !row.plate)
    bypath = Dict(row.path => row for row in parameters)
    quantities = map(facts.quantities) do row
        metadata = get(bypath, row.path, nothing)
        row.path in declared && !isnothing(metadata) || return row
        merge(row, (; rank=metadata.rank, dims=metadata.shape))
    end
    facts = merge(facts, (; quantities))
    # Paths are shown as tuples to retain authored namespace boundaries:
    # (:child, :b) is different from (Symbol("child.b"),).
    rows = [(
        parameter_path=repr(p.path),
        role=p.path in declared ? "Declared parameter" : "Backend parameter",
        rank=_rank(p.rank), shape=_shape(p.shape, p.rank),
        free_coordinates=p.ncoordinates,
    ) for p in parameters]
    elements = [SemanticDisclosure("Element shapes · " * repr(p.path),
        SemanticTable([(; element=i, rank=length(shape),
            shape=_shape(shape, length(shape)))
            for (i, shape) in enumerate(p.element_shapes)]))
        for p in parameters if !isnothing(p.element_shapes)]
    _declaration(facts; title, id, data_title="Declaration data",
        note="Prepared RK model. Parameter ranks describe constrained values; free coordinates " *
             "are counted separately. Backend parameter paths include generated coefficient " *
             "carriers and cell latents; they are separate from the declaration's quantities. " *
             "The view reads this supplied model without fitting or evaluating it.",
        extra=(SemanticSection("Prepared RK parameters", SemanticTable(rows), elements...),))
end

end

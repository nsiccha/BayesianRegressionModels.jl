include("description_texts.jl")

"""A named value and its declared indexing axis, never guessed from its name."""
struct BRMDescriptionReference
    name::Symbol
    axis::Symbol
    logical::Union{Symbol,Tuple}
end
BRMDescriptionReference(name::Symbol,axis::Symbol)=BRMDescriptionReference(name,axis,name)

"""
    BRMPriorDescription

An effective prior, addressed by a logical tuple `id`. `distribution` preserves
the actual callable and arguments; `support` includes declared constraints.
`source` records the winning selector or the producer default. `anchor` is an
optional report-supplied URL. Numeric constants are snapshots of the selected
prepared model; symbolic hyperparameters remain named references.
"""
struct BRMPriorDescription
    id::Tuple
    distribution::Any
    support::NamedTuple
    source::Any
    anchor::Union{Nothing,String}
    provenance::NamedTuple
end

"""
    BRMDescriptionComponent

One semantic node. Its stable logical tuple `id` identifies this use of the
actual `callable`. `arguments` and `keywords` contain literals, references and
recursive component nodes. `children` is the inventory a custom hook must
inspect before claiming coverage. Axes, named outputs, effective priors and
fitted constants come from the selected descriptor. `provenance` ties the node
to the authored declaration and executable model identity. Inputs are read-only.
"""
struct BRMDescriptionComponent
    id::Tuple
    kind::Symbol
    callable::Any
    arguments::Tuple
    keywords::NamedTuple
    axes::Tuple
    outputs::Tuple
    priors::Tuple
    fitted_constants::Tuple
    children::Tuple
    provenance::NamedTuple
    notation::Tuple
    bindings::Tuple
end

"""The read-only semantic component supplied to a description hook."""
const BRMDescriptionContext = BRMDescriptionComponent

"""
    BRMDescriptionFragment(; prose=(), equations=(), covers=(), notation=())

A hook's scientific explanation. Equations are LaTeX without display delimiters.
`covers` lists exact component IDs; covering a parent never covers its children.
`notation` contains records with `name`, `meaning`, and optional `symbol`,
`axis`, `unit`. Hooks are responsible for the accuracy of their scientific math.
"""
struct BRMDescriptionFragment
    prose::Tuple
    equations::Tuple
    covers::Tuple
    notation::Tuple
end
BRMDescriptionFragment(; prose=(), equations=(), covers=(), notation=()) =
    BRMDescriptionFragment(Tuple(prose), Tuple(equations), Tuple(covers), Tuple(notation))

struct BRMDescriptionCoverage
    id::Tuple
    status::Symbol
    reason::String
    provenance::NamedTuple
end

"""
    BRMDescription

Deterministic description of an existing prepared model. `complete` is true
only when every inventoried semantic component is covered. It certifies inventory
coverage, not the independent scientific correctness of handwritten hooks.
`model_id` is the unchanged inference identity; labels, prose and `texts` do not
alter it. `texts` holds the language the description was written in and its
number of digits; a description constructed without it is English.

`prose` and `equations` hold every sentence and every equation in inventory
order. `sections` holds the same sentences and equations per described
component, `(; id, prose, equations)` in that order, so a reader sees each
part's equations right after its sentences; the Markdown is written from them.
A parameter's prior section omits any explanation already given in its
declaration.
A shared record-component section also has `members`, the collection/key pairs
to which the explanation applies. Its `id` identifies the first use.
A description constructed without sections has one section holding all of
`prose`, then all of `equations`.
`documentation` retains authored declaration Markdown and provenance; it
does not change scientific coverage or numerical identity.
"""
struct BRMDescription
    model_id::String
    components::Tuple
    prose::Tuple
    equations::Tuple
    notation::Tuple
    priors::Tuple
    coverage::Tuple
    diagnostics::Tuple
    complete::Bool
    texts::BRMDescriptionTexts
    sections::Tuple
    documentation::Tuple{Vararg{BRMDocumentation}}
end
BRMDescription(model_id,components,prose,equations,notation,priors,coverage,diagnostics,complete,texts,sections) =
    BRMDescription(model_id,components,prose,equations,notation,priors,coverage,diagnostics,complete,texts,sections,())
# Without texts, a description is in the default English, as in brm_description.
BRMDescription(model_id,components,prose,equations,notation,priors,coverage,diagnostics,complete) =
    BRMDescription(model_id,components,prose,equations,notation,priors,coverage,diagnostics,complete,_BRMD_EN_TEXTS)
BRMDescription(model_id,components,prose,equations,notation,priors,coverage,diagnostics,complete,texts) =
    BRMDescription(model_id,components,prose,equations,notation,priors,coverage,diagnostics,complete,texts,
        ((;id=(),prose=Tuple(prose),equations=Tuple(equations)),))

"""
    brm_description_texts(description_or_context)

The [`BRMDescriptionTexts`](@ref) a description was written with. A hook reads
it from its context to write its own prose in the same language, e.g. by
dispatching on `brm_description_texts(context).locale`.
"""
brm_description_texts(d::BRMDescription) = d.texts
_brm_documentation(d::BRMDescription) = d.documentation
_brm_documentation(d::BRMDescriptor) = _brm_documentation(d.plan.parent)
_brm_documentation(d::GenerativePlan) = _brm_documentation(d.parent)
function brm_description_texts(c::BRMDescriptionComponent)
    haskey(c.provenance,:description_texts) || throw(ArgumentError(
        "description component $(c.id) carries no description texts; build it with brm_description"))
    c.provenance.description_texts
end
brm_description_texts(p::BRMPriorDescription) = p.provenance.description_texts
_brmd_text(c::Union{BRMDescription,BRMDescriptionComponent},name::Symbol;values...) =
    _brmd_text(brm_description_texts(c),name;values...)
# A number as the context's description writes it.
function _brmd_number(c::BRMDescriptionComponent,x)
    texts=get(c.provenance,:description_texts,nothing)
    _brmd_number(isnothing(texts) ? nothing : texts.digits,x)
end
_brmd_rounds(digits,c::BRMDescriptionComponent) = _brmd_rounds(digits,c.arguments) || _brmd_rounds(digits,c.keywords) ||
    any(b->_brmd_rounds(digits,b.value),c.bindings) || any(k->_brmd_rounds(digits,k.value),c.fitted_constants)

"""
    brm_describe_component(callable, context::BRMDescriptionContext)

Extend by dispatch on the actual callable or its type. Return a
`BRMDescriptionFragment`, or `nothing` when no scientific description is known.
Ordinary calls nested in assignments and kernel cells use this same hook.
Per-request `hooks=(callable => context -> fragment, ...)` override dispatch.
No model fitting, sampling or callable execution occurs during description.
"""
brm_describe_component(_callable, _context::BRMDescriptionContext) = nothing

"""
    brm_description_binding(context, name::Symbol)

Resolve an authored component-local name without parsing generated carriers.
Returns `(name, role, value, prior_ids)`; aliases point at public arguments,
parameters link to exact logical prior IDs. Missing/ambiguous names fail loudly.
"""
function brm_description_binding(c::BRMDescriptionContext,name::Symbol)
    hits=filter(b -> b.name===name,c.bindings)
    length(hits)==1 || throw(ArgumentError("description binding `$name` has $(length(hits)) matches in $(c.id)"))
    only(hits)
end
function brm_description_binding(c::BRMDescriptionContext,path::Tuple)
    hits=filter(b->get(b,:path,(b.name,))==path,c.bindings)
    length(hits)==1 || throw(ArgumentError("description binding path $path has $(length(hits)) matches in $(c.id)"))
    only(hits)
end

"""
    brm_description_record(context, argument)

Return the named public fields of a statically declared record argument.
References resolve through authoritative local bindings; field values retain
their parameter/data references and expression components. No code is executed.
An unresolved, cyclic or non-record argument raises an ArgumentError.
"""
function brm_description_record(c::BRMDescriptionContext,x)
    value=_brmd_resolve_alias(x,c.bindings)
    value isa NamedTuple || throw(ArgumentError("description argument is not a statically bound named record in $(c.id)"))
    value
end

"""Resolve the exact logical prior ID returned by a component binding."""
function brm_description_prior(c::BRMDescriptionContext,id::Tuple)
    hits=filter(p -> p.id==id,c.priors)
    length(hits)==1 || throw(ArgumentError("description prior $id has $(length(hits)) matches"))
    only(hits)
end

"""
    brm_description_prior_anchor(description_or_context, id::Tuple; prefix=nothing)

Stable HTML target ID for an exact logical prior, scoped to the model identity:
`brm-prior-` and the first 16 hexadecimal digits of the SHA-256 digest of the
scope and the logical ID. Supply a unique `prefix` when mounting repeated
instances of one model artifact. The Markdown renderer creates this target in
its complete effective-prior table.
"""
_brmd_prior_anchor(prefix::AbstractString,id::Tuple) =
    "brm-prior-"*bytes2hex(sha256(prefix*"\0"*repr(id)))[1:16]
brm_description_prior_anchor(d::BRMDescription,id::Tuple;prefix=nothing) =
    _brmd_prior_anchor(isnothing(prefix) ? d.model_id : String(prefix),id)
brm_description_prior_anchor(c::BRMDescriptionContext,id::Tuple;prefix=nothing) =
    _brmd_prior_anchor(isnothing(prefix) ? c.provenance.model_id : String(prefix),id)
brm_description_prior_anchor(p::BRMPriorDescription;prefix=nothing) =
    _brmd_prior_anchor(isnothing(prefix) ? p.provenance.model_id : String(prefix),p.id)

"""
    brm_description_prior_references(context)

Ordered logical prior IDs bound to this component, its quantities and descendants.
Resolve them with `brm_description_prior`; link their default rendered targets with
`brm_description_prior_anchor`. This does not parse generated parameter names.
"""
function brm_description_prior_references(c::BRMDescriptionContext)
    ids=Set{Tuple}()
    _brmd_prior_references!(ids,c)
    Tuple(p.id for p in c.priors if p.id in ids)
end
_brmd_local_id(x)=get(x.provenance,:local_id,x.id)

function _brmd_prior_references!(ids,c::BRMDescriptionComponent)
    union!(ids,get(c.provenance,:member_prior_ids,()))
    factor=get(c.provenance,:covariance_factor,nothing)
    isnothing(factor) || union!(ids,(factor.scales,factor.correlation))
    for b in c.bindings
        union!(ids,b.prior_ids)
    end
    for p in c.priors
        if c.kind in (:random_effect,:total_effect) && length(p.id)>=length(c.id) && p.id[1:length(c.id)]==c.id ||
           first(_brmd_local_id(p))===:population && _brmd_local_id(p)[2]===c.provenance.owner
            push!(ids,p.id)
        end
    end
    foreach(x->_brmd_prior_references!(ids,c,x),(c.arguments...,values(c.keywords)...))
    foreach(x->_brmd_prior_references!(ids,x),c.children)
end
_brmd_prior_references!(_ids,_c,_x)=nothing
_brmd_prior_references!(_ids,_c,_x::BRMDescriptionComponent)=nothing
_brmd_prior_references!(ids,c,x::Union{Tuple,NamedTuple})=foreach(v->_brmd_prior_references!(ids,c,v),x)
function _brmd_prior_references!(ids,c,x::BRMDescriptionReference)
    resolved=_brmd_resolve_alias(x,c.bindings)
    resolved isa BRMDescriptionReference || return
    for p in c.priors
        if p.id==resolved.logical || get(p.source,:binding_id,nothing)==resolved.logical ||
           p.id==(:parameter,resolved.logical) ||
           first(_brmd_local_id(p))===:population && _brmd_local_id(p)[2]===resolved.logical
            push!(ids,p.id)
        end
    end
end

# In preorder each subtree is a contiguous range. The renderer records its
# last index to validate hook coverage without walking every subtree again.
function _brmd_inventory!(nodes, ends, c::BRMDescriptionComponent)
    push!(nodes, c)
    index = length(nodes)
    isnothing(ends) || push!(ends, index)
    for child in c.children
        _brmd_inventory!(nodes, ends, child)
    end
    isnothing(ends) || (ends[index] = length(nodes))
    nodes
end

_brmd_inventory(component::BRMDescriptionComponent) =
    _brmd_inventory!(BRMDescriptionComponent[], nothing, component)

function _brmd_inventory(roots, ends=nothing)
    nodes = BRMDescriptionComponent[]
    for root in roots
        _brmd_inventory!(nodes, ends, root)
    end
    nodes
end

"""Return the complete, ordered recursive semantic inventory."""
brm_description_components(component::BRMDescriptionComponent) = Tuple(_brmd_inventory(component))
brm_description_components(description::BRMDescription) = Tuple(_brmd_inventory(description.components))

include("description_semantics.jl")
include("description_priors.jl")
include("description_members.jl")
include("description_render.jl")
include("description_plates.jl")
include("description_allocations.jl")

# Moved from src/description_priors.jl: the definitions that use StanBlocks.

_brmd_support(f::StanBlocks.ValueFamily) = _brmd_snapshot(f.support)

for (name,support) in ((:exponential,(;lower=0.0)),(:gamma,(;lower=0.0)),(:inv_gamma,(;lower=0.0)),
        (:lognormal,(;lower=0.0)),(:beta,(;lower=0.0,upper=1.0)),
        (:dirichlet,(;domain=:simplex)),(:lkj_corr_cholesky,(;domain=:cholesky_correlation)))
    if isdefined(StanBlocks.stan.builtin,name)
        f=getfield(StanBlocks.stan.builtin,name)
        @eval _brmd_support(::$(typeof(f))) = $support
    end
end

_brmd_support(::typeof(StanBlocks.stan.builtin.vcat),blocks,mod) = _brmd_shared_bounds(
    merge(_brmd_support(_brmd_binding(first(b.args),mod)),last(_sb_plan_call_parts(b)))
    for b in blocks)

function _brmd_submodel_priors!(priors,d,model,values,path,anchors,notation,texts,stack=())
    model isa StanBlocks.SlicModel || return
    model in stack && error("description: recursive SLIC submodel at $path")
    declarations = GenerativeDeclaration[]
    _sb_plan_collect!(declarations,model.model,Dict{Symbol,Symbol}(k=>k for k in keys(values)),(),Set{Symbol}(),Set{Symbol}(),Set())
    _brmd_flat_priors!(priors,d,model,values,path,declarations,anchors,notation,texts)
    _brmd_known_priors!(priors,d,model,values,path,anchors,notation,texts)
    bindings=Tuple((;name=p.target,role=:parameter,path=(p.context...,p.target),
        value=BRMDescriptionReference(p.target,:scalar,(path...,p.context...,p.target)),prior_ids=())
        for p in declarations if p.role===:prior && p.family!==:plate)
    for p in declarations
        p.role === :prior || continue
        p.family===:plate && continue
        f = _brmd_binding(p.family,model.mod)
        args = map(x -> _brmd_substitute(x,values),p.arguments)
        kwargs = map(x -> _brmd_substitute(x,values),p.keywords)
        nested_values = Dict{Symbol,Any}(pairs(kwargs))
        f isa StanBlocks.SlicModel && merge!(nested_values,Dict(pairs(f.data)))
        binding_id = (path...,p.context...,p.target)
        lhs=p.expression.args[2]
        lhs isa Expr && lhs.head===:(::) && (lhs=first(lhs.args))
        indices=lhs isa Expr && lhs.head===:ref ? Tuple(_brmd_snapshot(a) for a in lhs.args[2:end]) : ()
        logical=isempty(indices) ? binding_id : (binding_id...,:index,indices...)
        if f isa StanBlocks.SlicModel
            _brmd_submodel_priors!(priors,d,f,nested_values,logical,anchors,notation,texts,(stack...,model))
        else
            raw = ExprColumn(f,args...;kwargs...)
            support = merge(_brmd_support(f,args,model.mod),map(x -> _brmd_substitute(x,values),p.constraints))
            push!(priors,_brmd_prior(d,logical,raw,support,
                (; kind=:generated, family=f, dimension=_brmd_snapshot(map(a->_brmd_substitute(a,values),p.dimension)),binding_id),
                anchors,notation,texts;bindings))
        end
    end
end

function _brmd_priors(d, anchors, notation, texts;groups=_brmd_ranef_metadata(d), collections=())
    priors = BRMPriorDescription[]
    _brmd_population_priors!(priors,d,anchors,notation,texts)
    _brmd_ranef_priors!(priors,d,groups,anchors,notation,texts)
    _brmd_total_priors!(priors,d,groups,anchors,notation,texts)
    categories=Set(cat.emitted for entry in _brm_population_effect_entries(d.plan.parent)
        for cat in _brm_categorical_effect_entries(d.plan,entry.logical,entry.link))
    # Carriers inventoried semantically above: exact totals, and a known-value
    # block's sampled scales, its `(…, :sd, i)` priors; the vector its emission
    # declares for them is not a second parameter.
    inventoried=Set{Symbol}()
    for t in _brmd_total_bindings(d)
        push!(inventoried,t.name,t.binding.scale)
        isnothing(t.binding.total.mixture_name) || push!(inventoried,t.binding.total.mixture_name)
    end
    for group in groups
        record=get(d.plan.bindings,group.block.binding,NamedTuple())
        haskey(record,:known_scales) || continue
        carrier=_sb_known_scale_carrier(group.block.binding,record.known_scales)
        isnothing(carrier) || push!(inventoried,carrier)
    end
    kernels=nothing
    for declaration in d.plan.declarations
        # A repeated component contributes the priors of its selected members.
        (declaration.context..., declaration.target) in collections && continue
        role = _brm_declaration_role(declaration,d.plan.bindings)
        role in (:population_effect,:random_effect) && continue
        declaration.target in categories && continue
        isempty(declaration.context) && declaration.target in inventoried && continue
        # A plate declares a grouped computation, not a distribution on its
        # returned value. Its cell priors are already separate declarations.
        declaration.family === :plate && continue
        f = _brmd_binding(declaration.family,d.plan.model.mod)
        logical = isempty(declaration.context) ? (:parameter,declaration.target) :
            (:kernel,declaration.context...,declaration.target)
        if f isa StanBlocks.SlicModel
            values = Dict{Symbol,Any}(k => _brmd_substitute(v,d.plan.data)
                                     for (k,v) in pairs(declaration.keywords))
            _brmd_submodel_priors!(priors,d,f,values,logical,anchors,notation,texts)
        else
            sampled=any(o->o.role===:parameter && !isnothing(o.declaration) &&
                o.declaration.target===declaration.target &&
                o.declaration.context==declaration.context,d.outputs)
            declaration.role === :prior || sampled || continue
            cell=nothing
            if length(declaration.context)==1
                kernels=something(kernels,_brmd_kernel_columns(d))
                owner=only(declaration.context)
                haskey(kernels,owner) && (cell=(;owner,column=kernels[owner]))
            end
            push!(priors,_brmd_declared_prior(d,logical,declaration,anchors,notation,texts;cell))
        end
    end
    Tuple(priors), groups
end

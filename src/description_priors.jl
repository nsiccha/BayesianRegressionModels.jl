# Effective priors share the emitter's selector resolver. Never reinterpret
# selector precedence in a reporting consumer.
function _brmd_prior(d, id, expression, support, source, anchors, notation, texts;bindings=(),cell=nothing,
        emitted=expression,shape_probe=Ref{Any}(nothing))
    env = _brmd_environment(d, id, :prior, (), _brmd_constants(d.plan), notation, texts;shape_probe)
    isempty(bindings) || (env=merge(env,(;bindings)))
    # A cell latent's prior reads in the cell's names, as its statement does.
    # `emitted` is its law with the names of the data `expression` writes out.
    if !isnothing(cell)
        env=last(_brmd_cell_environment(cell.column,env,(:prior,id...,:cell);owner=cell.owner))
        _brmd_cell_products!(env.products,emitted,expression,env.factors)
    end
    value = _brmd_distribution(expression, env, (:prior, id...))
    expression isa ExprColumn && (support=_brmd_written_support(getf(expression),expression,value,support))
    if value isa BRMDescriptionComponent && _brmd_law(value.callable)===:uniform
        a=value.arguments
        support=merge((;lower=isempty(a) ? 0.0 : first(a),upper=isempty(a) ? 1.0 : a[2]),support)
    end
    anchor = get(anchors,id,nothing)
    BRMPriorDescription(id, value, support, source,
        isnothing(anchor) ? nothing : String(anchor), env.provenance)
end

# The support with the bounds the law is written with: a family's keywords, and
# those of a truncation by keyword or by position. An open side bounds nothing.
_brmd_written_support(_f,expression,_value,support) =
    merge(support,(; (k=>_brmd_snapshot(v) for (k,v) in pairs(getkwargs(expression))
        if k in (:lower,:upper))...))
function _brmd_written_support(::typeof(truncated),_expression,value,support)
    bounds=value isa BRMDescriptionComponent ? _brmd_bounds(value) : nothing
    isnothing(bounds) && return support
    for (side,narrower) in ((:lower,max),(:upper,min))
        bound,known=bounds[side],get(support,side,nothing)
        (isnothing(bound) || bound isa Real && isinf(bound)) && continue
        bound isa Real && known isa Real && (bound=narrower(known,bound))
        support=merge(support,NamedTuple{(side,)}((bound,)))
    end
    support
end

_brmd_default_normal() = ExprColumn(Normal,0.0,1.0)
_brmd_support(_f) = NamedTuple()

_brmd_support(::Type{<:Exponential}) = (; lower=0.0)
_brmd_support(::Type{<:LogNormal}) = (; lower=0.0)
_brmd_support(::Type{<:Gamma}) = (; lower=0.0)
_brmd_support(::Type{<:InverseGamma}) = (; lower=0.0)
_brmd_support(::Type{<:Beta}) = (; lower=0.0, upper=1.0)
_brmd_support(::Type{<:Dirichlet}) = (; domain=:simplex)

# The bounds every coordinate shares, per side. A side that coordinates bound
# differently, or leave unbounded, is not part of the shared support.
function _brmd_shared_bounds(bounds)
    shared=Pair{Symbol,Any}[]
    for side in (:lower,:upper)
        values=Any[get(b,side,nothing) for b in bounds]
        !isempty(values) && !isnothing(first(values)) && allequal(values) &&
            push!(shared,side=>first(values))
    end
    (; shared...)
end
# A family's support given its emitted arguments. A `vcat` prior's is what its
# blocks share: each block's explicit bounds over its family's own support.
_brmd_support(f,_arguments,_mod) = _brmd_support(f)

function _brmd_population_priors!(priors,d,anchors,notation,texts)
    totals = Dict(t.binding.logical => t for t in _brmd_total_bindings(d))
    # The source formula retains data-only assignments. Use the fitted design
    # to address priors without evaluating those assignments again. A binding
    # with a population_columns subset only describes its part of a split
    # design. Exact totals record the complete order separately.
    design_labels = Dict(b.logical => Symbol[c.label for c in b.design_columns]
        for b in values(d.plan.bindings) if b.role === :population_effect &&
            haskey(b, :design_columns) && !haskey(b, :population_columns))
    for (lp, total) in totals
        design_labels[lp] = collect(Symbol, total.binding.design_labels)
    end
    overrides = _sb_effect_prior_overrides(d.plan.parent; frozen_preproc=d.plan.preproc,
        provenance=true, design_labels)
    for entry in _brm_population_effect_entries(d.plan.parent)
        total = get(totals,entry.logical,nothing)
        # Selector settings follow the complete design order. An exact-total
        # predictor emits only its remaining columns, so its labels come from
        # the emitter's recorded design rather than the population output.
        labels = if isnothing(total)
            Tuple(unique(Tuple(label for output in d.outputs
                if output.declaration !== nothing && output.declaration.target === entry.block
                && output.labels !== nothing for label in output.labels)))
        else
            total.binding.design_labels
        end
        settings = _sb_pop_effect_overrides(overrides,entry.logical)
        binding=get(d.plan.bindings,entry.block,nothing)
        scheme=isnothing(binding) ? (;kind=:ordinary) : get(binding,:prior_scheme,(;kind=:ordinary))
        if scheme.kind===:horseshoe
            site=only(filter(p->p.target===entry.block && isempty(p.context),d.plan.declarations))
            model=_brmd_binding(site.family,d.plan.model.mod)
            values=Dict(k=>_brmd_substitute(v,d.plan.data) for (k,v) in pairs(site.keywords))
            _brmd_submodel_priors!(priors,d,model,values,
                (:population_internal,entry.logical),anchors,notation,texts)
        end
        for (i,label) in enumerate(labels)
            configured = isnothing(settings) ? nothing : settings[i]
            expression = isnothing(configured) ? _brmd_default_normal() : configured.expression
            source = isnothing(configured) ? (; kind=:default) :
                     (; kind=:selector,selector=configured.spelling,specificity=configured.rank)
            if scheme.kind in (:r2d2,:r2d2m2) && scheme.spec.share_idx[i]>0
                expression=ExprColumn(Normal,0.0,BRMDescriptionReference(:allocated_sd,:scalar,
                    (:allocation,entry.logical,:population_scale,label)))
                source=(;kind=:conditional,allocation=(:allocation,entry.logical),share=scheme.spec.share_idx[i])
            end
            # The declared prior still defines an absorbed coefficient; the
            # exact-total density integrates it instead of sampling it.
            !isnothing(total) && i in total.binding.absorbed &&
                (source=merge(source,(;integrated=(:total_effect,entry.logical))))
            push!(priors,_brmd_prior(d,(:population,entry.logical,label),expression,
                _brmd_support(getf(expression)),source,anchors,notation,texts))
        end
        cats = _sb_cat_effect_overrides(overrides,entry.logical)
        for cat in _brm_categorical_effect_entries(d.plan,entry.logical,entry.link)
            cfg = get(cats,cat.emitted,nothing)
            for (i,level) in enumerate(cat.nonreference_levels)
                configured = cfg isa AbstractVector ? cfg[i] : cfg
                expression = isnothing(configured) ? _brmd_default_normal() : configured.expression
                source = (; kind=isnothing(configured) ? :default : :selector,
                    selector=isnothing(configured) ? nothing : configured.spelling,
                    specificity=isnothing(configured) ? nothing : configured.rank,
                    predictor=cat.predictor, level=_brmd_snapshot(level),
                    reference=_brmd_snapshot(cat.reference_level), coding=cat.coding)
                allocated=scheme.kind===:r2d2m2 ? get(scheme.spec.cat_lookup,cat.emitted,nothing) : nothing
                if !isnothing(allocated)
                    expression=ExprColumn(Normal,0.0,BRMDescriptionReference(:allocated_sd,:scalar,
                        (:allocation,entry.logical,:categorical_scale,cat.address,i)))
                    source=merge(source,(;kind=:conditional,allocation=(:allocation,entry.logical),
                        share=allocated.phi_start+i-1))
                end
                push!(priors,_brmd_prior(d,(:population,entry.logical,cat.address,:level,i),
                    expression,_brmd_support(getf(expression)),source,anchors,notation,texts))
            end
        end
    end
end

function _brmd_ranef_metadata(d)
    buckets = _sb_collect_id_buckets(d.plan.parent)
    overrides = _sb_ranef_effect_overrides(d.plan.parent,buckets; frozen_preproc=d.plan.preproc)
    result = NamedTuple[]
    for (index,block) in enumerate(_ranef_blocks(d.plan,d.stan))
        # A marginalized `|ID|` block (src/sb_marginal_ranef.jl) samples its
        # active margins in a carrier and completes the rest in the bucket's
        # own block; that block states the complete generative prior.
        hasproperty(get(d.plan.bindings,block.binding,NamedTuple()),:marginal_of) && continue
        key = (:random_effect, isnothing(block.id) ? (:independent,index) : block.id, block.group)
        declarations = filter(x -> x.target === block.binding,d.plan.declarations)
        declaration = only(declarations)
        binding=get(d.plan.bindings,block.binding,NamedTuple())
        margins = if isnothing(block.id)
            haskey(binding,:columns) ? Tuple(_sb_ranef_margin(binding.predictor,label,d.plan.preproc)
                for label in binding.columns) : Tuple(_sb_ranef_margin(x.logical,label,d.plan.preproc)
                  for x in d.outputs if x.declaration !== nothing &&
                      x.declaration.target === block.binding && x.labels !== nothing
                  for label in x.labels)
        else
            Tuple(_sb_ranefcoefnames(buckets,block.id; frozen_preproc=d.plan.preproc))
        end
        # Independent || blocks are actually emitted as separate one-column
        # blocks. Dimension and membership follow the prepared executable plan.
        cfg = nothing
        if !isnothing(block.id)
            hits = [v for (k,v) in overrides if first(k) === block.id]
            isempty(hits) || (cfg=only(hits))
        end
        # Shared: one `|ID|` block across several predictors. A one-predictor
        # `|ID|` block, the generated one of a `||` term or an addressed block
        # among them, is as independent of the other blocks as an ID-less one.
        push!(result,(; key,block,margins,configuration=cfg,declaration,
            correlated=block.n_terms > 1,correlation=_brmd_block_correlation(block.n_terms,cfg),
            shared=!isnothing(block.id) && length(unique(m.predictor for m in margins)) > 1))
    end
    # Exact totals replace one independent block per column. Each column keeps
    # the logical identity of the conventional block it replaces: its declared
    # `|ID|`, otherwise its position in emission order.
    index = length(result)
    for t in _brmd_total_bindings(d)
        b = t.binding.total
        levels = d.plan.preproc[b.group_index].const_.levels
        for (k,label) in enumerate(b.columns)
            index += 1
            id = t.binding.column_ids[k]
            key = (:random_effect, isnothing(id) ? (:independent,index) : id, b.group)
            block = (; binding=t.name, family=:brm_total, group=b.group, id, by=nothing,
                levels, n_terms=1, n_groups=d.plan.data[b.group_count], noncentered=false)
            push!(result,(; key,block,margins=(_sb_ranef_margin(b.predictor,label,d.plan.preproc),),
                configuration=nothing,declaration=t.declaration,correlated=false,correlation=:none,
                # An absorbed `|ID|` has exactly one margin, so it is never shared.
                shared=false,total=(;binding=t.binding,column=k)))
        end
    end
    Tuple(result)
end

# How a block's margins correlate: a one-margin block has no correlation; a
# `cor(:, ID) = R` holds it at the known `R`, which at the identity leaves the
# margins independent; otherwise it is estimated.
function _brmd_block_correlation(n_terms,cfg)
    n_terms > 1 || return :none
    isnothing(cfg) || isnothing(cfg.known_cor) ? :estimated :
        isdiag(cfg.known_cor) ? :identity : :known
end

"""Exact-total bindings in emission order, with their generative declaration."""
function _brmd_total_bindings(d)
    result = NamedTuple[]
    for declaration in d.plan.declarations
        isempty(declaration.context) || continue
        binding = get(d.plan.bindings,declaration.target,nothing)
        (isnothing(binding) || binding.role !== :total_effect) && continue
        haskey(binding,:scale_priors) || error("description: exact-total binding `$(declaration.target)` lacks its emitted scale priors; rebuild the SBBRMI")
        push!(result,(; name=declaration.target,binding,declaration))
    end
    Tuple(result)
end

# The degrees of freedom of a Student-t random-effect group, or `nothing` for a
# Gaussian one: a numeric constant or the parsed model name.
_brmd_ranef_student_t_nu(group) =
    isnothing(group.configuration) || isnothing(group.configuration.dist) ? nothing :
        _sb_effect_prior_arg(group.configuration.dist.nu)

function _brmd_ranef_priors!(priors,d,groups,anchors,notation,texts)
    for group in groups
        if group.block.family === :brm_total
            # The sampled SD is the emitted scale prior itself; deviations are
            # not sampled (the exact-total density is inventoried separately).
            k = group.total.column
            expression = something(group.total.binding.scale_priors[k],_brmd_default_normal())
            push!(priors,_brmd_prior(d,(group.key...,:sd,1),expression,
                merge(_brmd_support(getf(expression)),(; lower=0.0)),
                (; kind=group.total.binding.scale_configured[k] ? :selector : :default,
                   margin=only(group.margins),representation=:exact_total),anchors,notation,texts))
            continue
        end
        cfg = group.configuration
        if !isnothing(group.block.by)
            site=group.declaration
            model=_brmd_binding(site.family,d.plan.model.mod)
            values=Dict(k=>_brmd_substitute(v,d.plan.data) for (k,v) in pairs(site.keywords))
            _brmd_submodel_priors!(priors,d,model,values,group.key,anchors,notation,texts)
            continue
        end
        # R2D2 derives these scales. Its emitted hyperpriors are inventoried
        # below; never substitute an independent half-normal prior for them.
        kind = _ranef_scale_kind(group.block.family)
        if kind === :log_scale
            push!(priors,_brmd_prior(d,(group.key...,:log_scale),_brmd_default_normal(),NamedTuple(),
                (;kind=:default,transformed_quantity=:sd,transform=:exp),anchors,notation,texts))
            push!(priors,_brmd_prior(d,(group.key...,:sd,1),ExprColumn(LogNormal,0.0,1.0),
                (;lower=0.0),(;kind=:induced,from=(group.key...,:log_scale)),anchors,notation,texts))
        elseif !(kind in (:r2d2, :stratified))
            for i in 1:group.block.n_terms
                expression = isnothing(cfg) ? nothing : cfg.sd_prior[i]
                margin = i <= length(group.margins) ? group.margins[i] : (; index=i)
                # A known scale (`sd(...) = value`) is not sampled: its law is
                # the point mass at that value.
                if expression isa _BRMKnownScale
                    push!(priors,_brmd_prior(d,(group.key...,:sd,i),
                        ExprColumn(Dirac,expression.value),(; lower=0.0),
                        (; kind=:known, margin),anchors,notation,texts))
                    continue
                end
                expression = something(expression,_brmd_default_normal())
                configured = !isnothing(cfg) && (!haskey(cfg,:sd_configured) || cfg.sd_configured[i])
                push!(priors,_brmd_prior(d,(group.key...,:sd,i),expression,
                    merge(_brmd_support(getf(expression)),(; lower=0.0)),
                    (; kind=configured ? :selector : :default, margin),anchors,notation,texts))
            end
        end
        nu = _brmd_ranef_student_t_nu(group)
        # A Student-t block scales each level's Gaussian deviations by the
        # square root of one inverse-gamma weight per level.
        mixing = isnothing(nu) ? nothing : _brmd_prior(d,(group.key...,:mixing_weights),
            nu isa Real ? ExprColumn(InverseGamma,nu/2,nu/2) :
                ExprColumn(InverseGamma,ExprColumn(/,group.configuration.dist.nu,2),
                                        ExprColumn(/,group.configuration.dist.nu,2)),(; lower=0.0),
            (;kind=:generated,dimension=(group.block.n_groups,)),anchors,notation,texts)
        if group.block.noncentered
            push!(priors,_brmd_prior(d,(group.key...,:standardized_deviations),
                ExprColumn(Normal,0.0,1.0),NamedTuple(),
                (;kind=:generated,dimension=(group.block.n_terms,group.block.n_groups)),anchors,notation,texts))
            isnothing(mixing) || push!(priors,mixing)
        else
            # Centered: the deviations are sampled, given a Student-t level's
            # weight with the factor scaled by its square root.
            isnothing(mixing) || push!(priors,mixing)
            C = BRMDescriptionReference(:C,:covariance,(group.key...,:cholesky_scale))
            scale = isnothing(nu) ? C : ExprColumn(*,ExprColumn(sqrt,
                BRMDescriptionReference(:w,:scalar,(group.key...,:mixing_weights))),C)
            push!(priors,_brmd_prior(d,(group.key...,:deviations),
                ExprColumn(MvNormalCholesky,zeros(group.block.n_terms),scale),NamedTuple(),
                (;kind=:conditional,dimension=(group.block.n_groups,group.block.n_terms),covariance=group.key),anchors,notation,texts))
        end
        if group.correlated && !isnothing(cfg) && !isnothing(cfg.known_cor)
            # `cor(:, ID) = R`: the correlation is the point mass at `R`.
            push!(priors,_brmd_prior(d,(group.key...,:correlation),
                ExprColumn(Dirac,_brmd_snapshot(cfg.known_cor)),(; domain=:correlation),
                (; kind=:known),anchors,notation,texts))
        elseif group.correlated
            eta = isnothing(cfg) ? 1.0 : cfg.lkj_eta
            configured = !isnothing(cfg) && get(cfg,:correlation_configured,true)
            push!(priors,_brmd_prior(d,(group.key...,:correlation),
                ExprColumn(LKJCholesky,group.block.n_terms,eta),
                (; domain=:cholesky_correlation),
                (; kind=configured ? :selector : :default),anchors,notation,texts))
        end
    end
end

# Expand BRM-owned SLIC submodels from their authored source. This is neither
# a new model build nor a scan of emitted Stan. It makes generated latent
# priors and hyperpriors visible. Unknown scientific submodels remain opaque
# semantic calls for the public description hook.
_brmd_substitute(x, _values) = x
_brmd_substitute(x::Symbol, values) = get(values,x,x)
# A keyword's name is the callee's, not a value: `n` in `f(; n = k)` stays `n`
# beside a data column `n`.
_brmd_substitute(x::Expr, values) = Meta.isexpr(x,:kw,2) ?
    Expr(:kw,first(x.args),_brmd_substitute(last(x.args),values)) :
    Expr(x.head,(_brmd_substitute(a,values) for a in x.args)...)
struct _BRMDFlatPrior end
const _brmd_flat_prior = _BRMDFlatPrior()
struct _BRMDStandardNormalPrior end
const _brmd_standard_normal_prior = _BRMDStandardNormalPrior()
function _brmd_flat_priors!(priors,d,model,values,path,declarations,anchors,notation,texts)
    sampled=Set(p.target for p in declarations)
    model.model isa Expr && model.model.head===:block || return
    for stmt in model.model.args
        stmt isa Expr && stmt.head===:(::) && first(stmt.args) isa Symbol || continue
        target=first(stmt.args)
        target in sampled && continue
        annotation=last(stmt.args)
        push!(priors,_brmd_prior(d,(path...,target),ExprColumn(_brmd_flat_prior),NamedTuple(),
            (;kind=:flat,proper=false,annotation=_brmd_snapshot(annotation)),anchors,notation,texts))
    end
end
# A term parameter held at a known value (`length_scale(lp, hsgp(x)) = value`)
# is assigned from its submodel input (`_sb_known_input`), bound to the term's
# static datum: its law is the point mass at that value, as a known
# random-effect scale's is. Known smoothing scales scattered beside sampled
# ones (`brm_scatter_margins`) are listed as the known part of `sd_pen`.
function _brmd_known_priors!(priors,d,model,values,path,anchors,notation,texts)
    model.model isa Expr && model.model.head===:block || return
    for stmt in model.model.args
        Meta.isexpr(stmt,:(=),2) || continue
        lhs,rhs=stmt.args
        Meta.isexpr(lhs,:(::)) && (lhs=first(lhs.args))
        if _sb_is_known_input(rhs)
            input,id=rhs,(path...,lhs)
        elseif Meta.isexpr(rhs,:call) && first(rhs.args)===:brm_scatter_margins &&
               _sb_is_known_input(rhs.args[3])
            input,id=rhs.args[3],(path...,lhs,:known)
        else
            continue
        end
        key=get(values,input,nothing)
        value=key isa Symbol ? get(d.plan.data,key,nothing) : key
        value isa Union{Real,AbstractVector{<:Real}} || error(
            "description: the known value `$input` of `$(join(path, "."))` has no data value")
        push!(priors,_brmd_prior(d,id,ExprColumn(Dirac,value),NamedTuple(),
            (;kind=:known),anchors,notation,texts))
    end
end

# The joint density of sampled exact totals: their columns' SDs, the design
# map A and each absorbed coefficient's prior location and precision.
function _brmd_total_priors!(priors,d,groups,anchors,notation,texts)
    for t in _brmd_total_bindings(d)
        b = t.binding.total
        sds = Tuple(BRMDescriptionReference(:sd,:scalar,(g.key...,:sd,1)) for g in groups
            if get(g,:total,nothing) !== nothing && g.block.binding === t.name)
        keywords = isempty(b.mixture) ? NamedTuple() :
            (; scale_mixture=BRMDescriptionReference(:scale_mixture,:scalar,(:total_effect,b.predictor,:scale_mixture)),
               mixture_coefficients=Tuple(b.mixture))
        # Group-level predictors make each group's mean its own; the law reads this.
        isempty(b.group_columns) || (keywords = merge(keywords,(; group_columns=Tuple(String.(b.group_columns)))))
        density = ExprColumn(brm_total,sds,b.A,b.location,b.precision;keywords...)
        push!(priors,_brmd_prior(d,(:total_effect,b.predictor,:totals),density,NamedTuple(),
            (; kind=:conditional,representation=:exact_total,dimension=(d.plan.data[b.group_count],length(b.columns)),
               integrated=Tuple((:population,b.predictor,label) for label in b.population_columns)),anchors,notation,texts))
        isnothing(b.mixture_name) && continue
        mixture = only(x for x in d.plan.declarations if x.target === b.mixture_name && isempty(x.context))
        push!(priors,_brmd_declared_prior(d,(:total_effect,b.predictor,:scale_mixture),mixture,anchors,notation,texts))
    end
end

# A top-level declaration's own family and keywords, with data substituted.
function _brmd_declared_prior(d,logical,declaration,anchors,notation,texts;cell=nothing)
    law = _brmd_authored_law(d,declaration)
    _brmd_has_family_by(law) && return _brmd_prior(d,logical,law,declaration.constraints,
        (; kind=:declaration, family=family_by),anchors,notation,texts;cell)
    f = _brmd_binding(declaration.family,d.plan.model.mod)
    support,source = merge(_brmd_support(f),declaration.constraints),(; kind=:declaration, family=f)
    shapes = (; descriptor=d,shape_probe=Ref{Any}(nothing))
    _brmd_has_entrywise_product(law,shapes) && return _brmd_prior(d,logical,law,support,source,
        anchors,notation,texts;shapes.shape_probe)
    emitted = Expr(:call,declaration.family,Expr(:parameters,
        (Expr(:kw,k,v) for (k,v) in pairs(declaration.keywords))...),declaration.arguments...)
    raw = _brmd_substitute(emitted,d.plan.data)
    _brmd_prior(d,logical,raw,support,source,anchors,notation,texts;cell,emitted)
end

# The law a declared parameter was written with, outside a cell. A declared
# vector's or matrix's is its entries' law with array arguments, as it is
# emitted (`_brm_vector_prior(n, law)` is BRM's marker).
#
# Two kinds of prior are described by it. A `family_by` prior is, with its
# bounds: what a backend emits for it (one slice of the vector per law, a
# generated family for a scalar) is its lowering, not the model. So is one that
# multiplies two arrays entry by entry: the emitted law has no shapes to tell
# that product by.
function _brmd_authored_law(d,declaration)
    isempty(declaration.context) || return nothing
    brmi,target = d.plan.parent,declaration.target
    target isa Symbol && _brm_has_operation(brmi,target) || return nothing
    op = _named_op(_brm_operation(brmi,target))
    op isa ExprColumn{typeof(~)} || return nothing
    law = last(getargs(op,2))
    law isa ExprColumn && getf(law) in (_brm_vector_prior,_brm_matrix_prior) &&
        (law = last(getargs(law)))
    law
end
_brmd_has_family_by(x::ExprColumn) = getf(x) === family_by || any(_brmd_has_family_by,getargs(x))
_brmd_has_family_by(_) = false
_brmd_has_entrywise_product(x::ExprColumn,env) = _brmd_entrywise_product(x,env) ||
    any(a->_brmd_has_entrywise_product(a,env),(getargs(x)...,values(getkwargs(x))...))
_brmd_has_entrywise_product(_,_env) = false

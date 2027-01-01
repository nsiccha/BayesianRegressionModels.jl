# Moved from src/description_semantics.jl: the definitions that use StanBlocks.

_brmd_snapshot(x::Union{StanBlocks.ValueUDF,StanBlocks.ValueFamily,StanBlocks.SlicModel}) = x

_brmd_family_arguments(::typeof(StanBlocks.stan.builtin.censored))=2

_brmd_family_arguments(::typeof(StanBlocks.stan.builtin.truncated))=2

_brmd_family_arguments(::typeof(StanBlocks.stan.builtin.weighted))=3

_brmd_family_arguments(::typeof(StanBlocks.stan.builtin.interval_censored))=4

function _brmd_call_component(env, id, callable, args, kwargs)
    start=_brmd_family_arguments(callable)
    token=!isnothing(start) && length(args)>=start-1 &&
        first(args) isa Union{Function,StanBlocks.ValueFamily}
    token || return _brmd_component(env, id, :call, callable, args, kwargs)
    # A combinator token in the family position takes the keywords: the bounds
    # of `weighted(censored, w, normal, mu, sigma; lower=lo)` are those of
    # `censored(normal, mu, sigma; lower=lo)`, as in the call form
    # `weighted(censored(normal(mu, sigma); lower=lo), w)`.
    family=isnothing(_brmd_family_arguments(first(args))) ?
        _brmd_component(env, (id..., :family), :call, first(args), args[start:end]) :
        _brmd_call_component(env, (id..., :family), first(args), args[start:end], kwargs)
    _brmd_component(env, id, :call, callable, args, kwargs; argument_nodes=(family, args[2:start-1]...))
end

_brmd_callable(::Union{StanBlocks.ValueUDF,StanBlocks.ValueFamily,StanBlocks.SlicModel}) = true

function _brmd_inclusions(d,env,id)
    included=()
    sites=_brmd_sites(d,env.provenance.owner)
    if length(sites)==1
        site=only(sites)
        f=_brmd_binding(site.family,env.mod)
        if f isa StanBlocks.SlicModel && f.mod !== @__MODULE__
            included=(_brmd_included_model(env,f,site.keywords,(id...,:included),(:parameter,site.target)),)
            env=_brmd_with(env;bindings=only(included).bindings)
        end
    end
    env,included
end

function _brmd_vector_prior_coordinates(env,::typeof(StanBlocks.stan.builtin.vcat),args,id)
    blocks=map(args) do block
        block isa BRMDescriptionComponent && block.kind===:call || return nothing
        family, arguments = block.callable, block.arguments
        # Native bounded blocks keep the scalar family's unnormalized kernel
        # inside restricted(...). Its bounds belong to every block coordinate.
        if family === StanBlocks.restricted
            isempty(arguments) && return nothing
            family, arguments = first(arguments), Base.tail(arguments)
        end
        coordinates=_brmd_coordinate_arguments(family,arguments,get(block.keywords,:n,1))
        bounds=(; (k=>block.keywords[k] for k in (:lower,:upper) if haskey(block.keywords,k))...)
        isnothing(coordinates) ? nothing : (;family,coordinates,bounds)
    end
    any(isnothing,blocks) && return ()
    Tuple(_brmd_component(env,(id...,:coordinate,i),:call,c.family,c.arguments,c.bounds)
        for (i,c) in enumerate((;family=b.family,arguments=a,bounds=b.bounds)
            for b in blocks for a in b.coordinates))
end

function _brmd_vector_prior_coordinates(env,f::StanBlocks.ValueFamily,args,id)
    records=_sb_vector_prior_coordinates(f)
    isnothing(records) && return ()
    sum(r->r.arguments,records)==length(args) ||
        error("description: vector prior $(f.label) has $(length(args)) arguments for coordinates needing $(sum(r->r.arguments,records))")
    offset=0
    Tuple(begin
        coordinate=args[offset+1:offset+r.arguments]
        offset+=r.arguments
        bounds=(; (k=>v for (k,v) in pairs((;lower=r.lower,upper=r.upper)) if !isnothing(v))...)
        _brmd_component(env,(id...,:coordinate,i),:call,r.family,coordinate,bounds)
    end for (i,r) in enumerate(records))
end

function _brmd_binding(x::Symbol, mod)
    # SLIC resolves its closed builtin token vocabulary before module names.
    isdefined(StanBlocks.stan.builtin,x) && return getfield(StanBlocks.stan.builtin,x)
    for scope in (mod, @__MODULE__, StanBlocks, Base)
        isdefined(scope, x) && return getfield(scope, x)
    end
    mod!==Main && isdefined(Main,x) && return getfield(Main,x)
    x
end

# The callable a call evaluates, from its authored head and arguments. SLIC's
# own calls resolve its builtin vocabulary first (`_brmd_binding`). A Julia
# cell lowers a deterministic call by the callable the cell's module binds
# wherever that has a Stan spelling of its own (`_sb_cell_value`,
# `_sb_cell_broadcast_call`): `logistic(eta)` is LogExpFunctions' sigmoid,
# emitted as `inv_logit`, never Stan's two-parameter logistic distribution, and
# `ode_rk45`/`ode_bdf` with Julia times is BRM's solver. A call with keywords
# keeps its authored spelling, and a family on the right of `~` stays SLIC's
# (`_sb_cell_family`).
function _brmd_call_binding(env, head, args, distribution; broadcast=false)
    callable=_brmd_binding(head,env.mod)
    (distribution || isnothing(get(env.provenance,:cell_owner,nothing))) && return callable
    bound=_sb_cell_binding(env.mod,head)
    if !broadcast
        bound isa _BRMCellODE && return _brm_ode_stan_times(args) ? callable : bound
        any(_sb_cell_keyword_argument,args) && return callable
    end
    isnothing(first(_sb_julia_stan_builtin(bound,args))) ? callable : bound
end

# An emitted model reads arrays through helpers of its own, which follow Julia where
# Stan does not (`_sb_index_read`, `_sb_plate_output_read`). The prior definitions
# are taken from it, and a page writes the read that the model wrote. The functions
# are named, to be the ones that the same call in the model is described as.
_brmd_written_read(x::Expr) = x.head===:call ? _brmd_written_read(x.args...) : nothing
_brmd_written_read(_f,_args...) = nothing
_brmd_written_read(::Union{typeof(brm_linear_read),typeof(brm_plate_cell),typeof(brm_unsure_cells)},x,i) = _brmd_written_ref(x,i)
_brmd_written_read(::Union{typeof(brm_linear_read),typeof(brm_plate_scalars)},x) = Expr(:ref,x,:(:))
_brmd_written_read(::typeof(brm_linear_last),x) = Expr(:ref,x,:end)
_brmd_written_read(::typeof(brm_linear_count),x) = Expr(:call,:length,x)
_brmd_written_read(::typeof(brm_axis_index),_x,i,_d) = i
_brmd_written_read(::Union{typeof(brm_mask),typeof(brm_mask_numbers),typeof(brm_one_position)},x) = x
# Dotted calls on cells, and reads of what a component returned (`_sb_cell_call`,
# `_sb_returned_reduction_of`). A product has the cells first.
_brmd_written_read(::typeof(brm_returned_cells),x,i) = _brmd_written_ref(x,i)
_brmd_written_read(::Union{typeof(brm_plate_flat),typeof(brm_returned_flat)},x) = Expr(:call,:reduce,:vcat,x)
_brmd_written_read(::typeof(brm_plate_flat),x,i) = Expr(:call,:reduce,:vcat,_brmd_written_ref(x,i))
_brmd_written_read(::Union{typeof(brm_plate_stored),typeof(brm_plate_entries),typeof(brm_cell_numbers),
    typeof(brm_selected)},x) = x
_brmd_written_read(::typeof(brm_plate_shaped),call,_cells...) = call
_brmd_written_read(::typeof(brm_plate_groups),x,_fewest) = x
_brmd_written_read(::typeof(brm_plate_times),x,w) = Expr(:call,:.*,x,w)
_brmd_written_read(::typeof(brm_plate_over),x,w) = Expr(:call,:./,x,w)
for (helper,f) in (brm_plate_totals=>:sum,brm_plate_lengths=>:length,
        brm_plate_running=>:cumsum,brm_plate_vectors=>:vec)
    @eval _brmd_written_read(::$(typeof(helper)),x) = Expr(:.,$(QuoteNode(f)),Expr(:tuple,x))
end
for (helper,f) in (brm_plate_sum=>:sum,brm_plate_count=>:length,brm_plate_mean=>:mean,
        brm_returned_sum=>:sum,brm_returned_count=>:length,brm_returned_mean=>:mean)
    @eval _brmd_written_read(::$(typeof(helper)),x) = Expr(:call,$(QuoteNode(f)),x)
    @eval _brmd_written_read(::$(typeof(helper)),x,i) = Expr(:call,$(QuoteNode(f)),_brmd_written_ref(x,i))
end
# `x[[1, 3]]`, whose list Stan joins from integer arrays (`_sb_index_expr`).
_brmd_written_ref(x,i) = (list=_brmd_written_list(i); Expr(:ref,x,isnothing(list) ? i : Expr(:vect,list...)))
_brmd_written_list(_x) = nothing
function _brmd_written_list(x::Expr)
    Meta.isexpr(x,:call,2) && x.args[1]===brm_position_entry && return Any[x.args[2]]
    Meta.isexpr(x,:call,3) || return nothing
    f,a,b=x.args
    f===:rep_array && a isa Integer && return b===1 ? Any[a] : b===0 ? Any[] : nothing
    f===:append_array || return nothing
    head,tail=_brmd_written_list(a),_brmd_written_list(b)
    isnothing(head) || isnothing(tail) ? nothing : [head;tail]
end

function _brmd_value(x::Expr, env, id)
    written=_brmd_written_read(x)
    isnothing(written) || return _brmd_value(written,env,id)
    if x.head === :brm_plate_index
        # A local subscript or an arithmetic expression uses the ordinal
        # directly. It shares the index of the plate's input reads.
        plate = get(env.provenance, :cell_plate, nothing)
        isnothing(plate) || return BRMDescriptionReference(plate.index, :plate_index,
            (:plate_index, env.provenance.cell_owner, plate.index))
    end
    declaration=_brmd_documented(x)
    declaration===x || return _brmd_value(declaration,env,(id...,:documented))
    # Only this expression is in distribution position, never its arguments.
    distribution=env.distribution
    distribution && (env=_brmd_with(env;distribution=false))
    if x.head===:tuple && length(x.args)==1 &&
       only(x.args) isa Expr && only(x.args).head===:parameters
        fields=only(x.args).args
        names=Tuple(a isa Symbol ? a :
            a isa Expr && a.head in (:kw,:(=)) && first(a.args) isa Symbol ?
            first(a.args) : nothing for a in fields)
        if all(n->n isa Symbol,names) && length(unique(names))==length(names)
            values_=Tuple(_brmd_value(a isa Symbol ? a : last(a.args),env,(id...,:field,n))
                for (n,a) in zip(names,fields))
            return NamedTuple{names}(values_)
        end
    end
    if x.head===Symbol("'") && length(x.args)==1
        args=(_brmd_value(only(x.args),env,(id...,:argument,1)),)
        return _brmd_component(env,id,:call,adjoint,args)
    end
    if x.head===:(=) && first(x.args) isa Symbol
        lhs=first(x.args)
        out=(;name=lhs,logical=lhs,role=:deterministic,kind=:cell_assignment,segments=nothing)
        env=_brmd_with(env;outputs=(out,))
    end
    if x.head === :. && length(x.args)==2 && x.args[2] isa Expr && x.args[2].head === :tuple
        args = Tuple(_brmd_value(a,env,(id...,:argument,i))
                     for (i,a) in enumerate(x.args[2].args))
        callable=_brmd_call_binding(env,x.args[1],x.args[2].args,distribution;broadcast=true)
        return _brmd_component(env,id,:call,callable,args,(; broadcast=true))
    end
    if x.head === :call
        rawargs = Any[]
        rawkeys = Pair{Symbol,Any}[]
        for a in x.args[2:end]
            if a isa Expr && a.head === :parameters
                for kw in a.args
                    kw isa Expr && kw.head === :kw || error("description: unsupported keyword syntax")
                    push!(rawkeys, kw.args[1] => kw.args[2])
                end
            else
                push!(rawargs, a)
            end
        end
        head=first(x.args)
        # The right side of `~` is in distribution position.
        argument(i,a,env)=head===:~ && i==2 ? _brmd_distribution(a,env,(id...,:argument,i)) :
            _brmd_value(a,env,(id...,:argument,i))
        args = Tuple(argument(i,a,env) for (i,a) in enumerate(rawargs))
        kwargs = (; (k => _brmd_value(v, env, (id..., :keyword, k)) for (k,v) in rawkeys)...)
        if head===:~ && length(args)==2
            lhs=first(rawargs)
            aliases=filter(b->b.name===lhs && b.role===:alias,env.bindings)
            sources=isempty(aliases) ? () : _brmd_response_sources(only(aliases).value,env.bindings)
            attribution=_brmd_response_provenance(env.descriptor,lhs,sources,env.observed,env.heldout)
            role=attribution.observation_role!==:unconditioned || !isempty(aliases) ? :observation : :parameter
            localenv=_brmd_with(env;provenance=merge(env.provenance,(;owner=lhs,
                attribution...)))
            if role===:observation
                # A bound or held-out response's twins carry its data source as
                # their logical name. An omitted response has no twin: its
                # forward-simulated carrier is claimed under the cell-local
                # declaration itself, so match that declaration's identity too.
                cell=get(env.provenance,:cell_owner,nothing)
                outputs=Tuple((;name=o.name,logical=o.logical,role=o.role,kind=o.kind,
                    segments=_brmd_snapshot(o.segments)) for o in env.descriptor.outputs
                    if o.logical in sources || !isnothing(cell) && !isnothing(o.declaration) &&
                        o.declaration.target===lhs && o.declaration.context==(cell,))
                localenv=_brmd_with(localenv;outputs)
                # Likelihood hooks and their observation parent share the
                # actual response outputs, including held-out predictive twins.
                args=Tuple(argument(i,a,localenv) for (i,a) in enumerate(rawargs))
            end
            included=()
            rhs=last(rawargs)
            f=rhs isa Expr && rhs.head===:call ? _brmd_binding(first(rhs.args),env.mod) : nothing
            if f isa StanBlocks.SlicModel
                _,kws=_sb_plan_call_parts(rhs)
                path=(something(env.included_path,(:parameter,env.provenance.owner))...,lhs)
                included=(_brmd_included_model(localenv,f,kws,(id...,:included),path),)
            end
            return _brmd_component(localenv,id,role,nothing,args,kwargs;extra_children=included)
        end
        # Julia's dotted operator syntax is an elementwise use of the same
        # actual arithmetic callable, including in authored SLIC priors.
        if head isa Symbol && startswith(string(head),".") && length(string(head))>1
            base=Symbol(string(head)[2:end])
            bound=_brmd_binding(base,env.mod)
            if bound isa Function
                kwargs=merge(kwargs,(;broadcast=true))
                # Only a cell knows which of its products are of two arrays:
                # the values of an included SLIC model have no shapes here.
                products=env.products
                bound===(*) && !isnothing(products) && get(products,x,false) &&
                    (kwargs=merge(kwargs,(;entrywise=true)))
                return _brmd_component(env,id,:call,bound,args,kwargs)
            end
        end
        callable=_brmd_call_binding(env, head, x.args[2:end], distribution)
        callable===vcat && !distribution &&
            (env=_brmd_with(env;provenance=merge(env.provenance,(;concatenation=true))))
        callable,kwargs=_brmd_called(callable,kwargs)
        return _brmd_call_component(env, id, callable, args, kwargs)
    end
    args = Tuple(_brmd_value(a, env, (id..., x.head, i))
                 for (i,a) in enumerate(x.args) if !(a isa LineNumberNode))
    _brmd_component(env, id, :syntax, x.head, args)
end

function _brmd_covariance_factor_binding(d,owner)
    d.plan.model.model isa Expr && d.plan.model.model.head===:block || return nothing
    for stmt in d.plan.model.model.args
        stmt isa Expr && stmt.head===:(=) && first(stmt.args)===owner || continue
        rhs=last(stmt.args)
        rhs isa Expr && rhs.head===:call && length(rhs.args)==3 || continue
        _brmd_binding(first(rhs.args),d.plan.model.mod)===StanBlocks.stan.builtin.diag_pre_multiply || continue
        scales,correlation=rhs.args[2:3]
        scales isa Symbol && correlation isa Symbol || continue
        return (;scales=(:parameter,scales),correlation=(:parameter,correlation))
    end
    nothing
end

function _brmd_role(d,op,key)
    sites=_brmd_sites(d,key)
    is_observation = any(p -> p.role === :observation,sites)
    role = is_observation ? :observation : op.role
    if length(sites)==1
        f=_brmd_binding(only(sites).family,d.plan.model.mod)
        f isa StanBlocks.SlicModel && f.mod !== (@__MODULE__) && (role=:submodel_output)
    end
    role
end

# A descriptor's type contains the entire formula. Read its fields once and
# traverse the same types of inputs and outputs regardless of the model size.
# The RK backend supplies its own _RKDescription with the same interface.
struct _BRMDStanDescription
    id::String
    plan::GenerativePlan
    stan::Any
    columns::Tuple
    inputs::Union{Vector{BRMInput},Vector{NamedTuple}}
    outputs::Vector{BRMOutput}
    submodels::Tuple
    by_target::Dict{Symbol,Vector{GenerativeDeclaration}}
end

Base.@nospecializeinfer function _brmd_vector(::Type{T}, @nospecialize(xs::Tuple)) where T
    result = Vector{T}(undef, nfields(xs))
    for i in eachindex(result)
        result[i] = getfield(xs, i)
    end
    result
end

Base.@nospecializeinfer function _BRMDStanDescription(@nospecialize(d::BRMDescriptor))
    plan = _brmd_julia_plan(d.plan)
    _BRMDStanDescription(d.id, plan, d.stan, d.columns,
        _brmd_vector(BRMInput, d.inputs), _brmd_vector(BRMOutput, d.outputs), d.submodels,
        _brmd_by_target(plan))
end
# The plan with its whole-array calls named. SBBRMI keeps the model as written as
# its parent, where the `exp(M)` of a cell does not say that it is the matrix
# exponential (`_brm_julia_values`). The backend took the model already, perhaps as
# the replay of an older fit, so nothing is refused as in a new one.
function _brmd_julia_plan(plan::GenerativePlan)
    parent = _brm_with_stan_replay(() -> _brm_julia_values(plan.parent; final=true))
    parent === plan.parent ? plan : GenerativePlan(parent, plan.model, plan.data, plan.preproc,
        plan.declarations, plan.builder, plan.cv_groups, plan.held_out, plan.bindings)
end

# A target can have several sites, including declarations in nested cells.
# Keep the original order and let each reader choose its scope.
Base.@nospecializeinfer function _brmd_by_target(@nospecialize(plan))
    result = Dict{Symbol,Vector{GenerativeDeclaration}}()
    for site in plan.declarations
        push!(get!(Vector{GenerativeDeclaration}, result, site.target), site)
    end
    result
end
_brmd_declarations(d::_BRMDStanDescription, target) = get(d.by_target, target, ())
_brmd_sites(d, target) = filter(site -> isempty(site.context), _brmd_declarations(d, target))
# Random-effect metadata is also read directly by the draw and start methods.
_brmd_declarations(d, target) = filter(site -> site.target === target, d.plan.declarations)

# The recursive expression walk and its closures must not specialize on the
# descriptor, the number of priors or the fitted values in each scope.
struct _BRMDEnvironment
    descriptor::Any
    mod::Union{Module,Nothing}
    references::Dict{Symbol,Symbol}
    axes::Tuple
    priors::Tuple
    constants::Tuple
    provenance::NamedTuple
    notation::Tuple
    bindings::Tuple
    outputs::Tuple
    shape_probe::Base.RefValue{Any}
    observed::Set{Symbol}
    heldout::Set{Symbol}
    included_path::Union{Nothing,Tuple}
    factors::Union{Nothing,Dict{Any,Bool}}
    products::Union{Nothing,IdDict{Any,Bool}}
    distribution::Bool
end

# Nested calls inherit the outer scope. Only the shape probe is filled lazily
# across scopes. A cell makes its own reference and product tables.
function _brmd_with(env::_BRMDEnvironment; mod=env.mod, references=env.references,
        priors=env.priors, constants=env.constants, provenance=env.provenance,
        notation=env.notation, bindings=env.bindings, outputs=env.outputs,
        included_path=env.included_path, factors=env.factors, products=env.products,
        distribution=env.distribution)
    _BRMDEnvironment(env.descriptor, mod, references, env.axes, priors, constants,
        provenance, notation, bindings, outputs, env.shape_probe, env.observed,
        env.heldout, included_path, factors, products, distribution)
end

# Snapshots expose semantic facts without leaking the mutable compiler carriers.
_brmd_snapshot(x) = isbitstype(typeof(x)) ? x :
    (; (key => _brmd_snapshot(getfield(x,key)) for key in fieldnames(typeof(x)))...)
_brmd_snapshot(x::Union{Function,Type,Module,Symbol,Nothing,AbstractString}) = x
# GlobalRef holds an internal Core.Binding which can point back at the ref.
# Retain this static identity; never reflect through Julia's binding machinery.
_brmd_snapshot(x::GlobalRef) = x
_brmd_snapshot(x::CA.CategoricalValue) = _brmd_snapshot(CA.unwrap(x))

_brmd_snapshot(x::Tuple) = map(_brmd_snapshot,x)
_brmd_snapshot(x::NamedColumn) = BRMDescriptionReference(name(x), :observation)
function _brmd_snapshot(x::ExprColumn)
    callable,keywords=_brmd_column_call(x,map(_brmd_snapshot,getkwargs(x)))
    (; callable, arguments=map(_brmd_snapshot,getargs(x)), keywords)
end
# The function a model-scope call applies, and its keywords. A dotted call
# `f.(args...)` applies `f` to each entry, so it is described, and hooked, as
# `f` with `broadcast=true`: the component a `@plate` cell's `f.(args...)` has.
_brmd_called(f,keywords) = f,keywords
_brmd_called(call::_BRMBroadcastCall,keywords) = call.f,merge(keywords,(;broadcast=true))
# Julia's whole-array call of a function whose plain node is its entrywise call
# (`M ^ 2`, `exp(M)`) is that function's with `whole_array=true`.
_brmd_called(call::_BRMJuliaCall,keywords) = call.f,merge(keywords,(;whole_array=true))
# The call of a column, where `M .* B` of two arrays has `entrywise=true`: its
# formula has a sign of its own, as `M * B` is another model. A product with a
# number is the same either way.
function _brmd_column_call(x::ExprColumn,keywords,env=nothing)
    callable,keywords=_brmd_called(getf(x),keywords)
    callable,(_brmd_entrywise_product(x,env) ? merge(keywords,(;entrywise=true)) : keywords)
end
_brmd_dotted_product(f,dotted) = dotted && f===(*)
_brmd_dotted_product(::Union{typeof(_brm_dotted_product),_BRMRowScale},_dotted) = true
_brmd_dotted_product(call::_BRMBroadcastCall,_dotted) = call.f===(*)
_brmd_entrywise_product(x::ExprColumn,env) =
    _brmd_dotted_product(getf(x),_brm_is_dotted(x)) &&
    !any(arg->_brmd_number_operand(arg,env),getargs(x))
# Whether an operand is one number. One whose shape nothing states is evaluated
# once, with each model value a placeholder of its shape; one that stays unknown
# is no number, and the product is still one of each entry.
function _brmd_number_operand(arg,env)
    shape=_brm_quiet_operand_shape(arg)
    shape isa Tuple || (shape=_brm_quiet_probed_shape(arg,_brmd_shape_probe(env)))
    shape===()
end
# One probe for the whole description, made for the first product that asks: it
# keeps each value it evaluated, such as the cells of a `@plate`.
_brmd_shape_probe(::Nothing) = _BRMShapeProbe()
function _brmd_shape_probe(env)
    isnothing(env.shape_probe[]) && (env.shape_probe[]=
        _brm_model_shape_probe(_brm_operation_entries(env.descriptor.plan.parent)))
    env.shape_probe[]
end
# The same for a cell: each factor of its `.*` products, as written, with whether
# it is an array. The first cell is read as Julia reads it (`julia_cells.jl`); a
# statement that reading does not reach is left out.
function _brmd_cell_factors(x::ExprColumn{typeof(kernel)},env,owner)
    body=_brm_julia_body(first(getargs(x)))
    body isa _BRMInlineBody || return Dict{Any,Bool}()
    reader=_BRMCellReader(owner,body)
    cell=ExprColumn(~,NamedColumn(owner,MissingColumn()),
        ExprColumn(kernel,body,Base.tail(getargs(x))...;getkwargs(x)...))
    try
        task_local_storage(_BRM_BINDING_SYNTAX,false) do
            task_local_storage(_BRM_CELL_READER,reader) do
                Base.invokelatest(_brm_plate_cell_values,cell,_brmd_shape_probe(env);limit=1)
            end
        end
    catch err
        err isa InterruptException && rethrow()
    end
    Dict{Any,Bool}(reader.factors)
end
# Whether a factor of a cell's expression is one number: as the cell's reading
# found it, or a call of numbers alone (`exp(a)` for the cell's `exp.(a)`). An
# unknown one is no number.
_brmd_cell_number(x::Number,_factors)=true
_brmd_cell_number(x,factors)=!get(factors,x,true)
function _brmd_cell_number(x::Expr,factors)
    haskey(factors,x) && return !factors[x]
    x.head===:. && length(x.args)==2 && Meta.isexpr(x.args[2],:tuple) &&
        return _brmd_cell_numbers(x.args[2].args,factors)
    x.head===:call && _brmd_cell_numbers(@view(x.args[2:end]),factors)
end
_brmd_cell_numbers(args,factors)=!isempty(args) && all(a->_brmd_cell_number(a,factors),args)
_brmd_cell_dotted_product(x)=Meta.isexpr(x,:call,3) && x.args[1]===:.*
# Mark the products of two arrays in a cell's expression `x`. `value` is `x`, or
# `x` with the data in place of their names: a column read per cell is a number
# in `x` and the whole column in `value`.
_brmd_cell_products!(products,_x,_value,_factors)=products
function _brmd_cell_products!(products,x::Expr,value::Expr,factors)
    _brmd_cell_dotted_product(x) &&
        (products[value]=!any(a->_brmd_cell_number(a,factors),@view(x.args[2:end])))
    for (a,v) in zip(x.args,value.args)
        _brmd_cell_products!(products,a,v,factors)
    end
    products
end
# A transform fitted on a field's axis reads it at the row positions: `x[i]`.
_brmd_snapshot(x::_BRMIndexedSource) = (; callable=getindex,
    arguments=map(_brmd_snapshot,(x.value,x.index)), keywords=(;))
_brmd_snapshot(x::AbstractArray{T,N}) where {T,N} = N==1 ?
    Tuple(_brmd_snapshot(v) for v in x) : (;size=size(x),values=Tuple(_brmd_snapshot(v) for v in x))
_brmd_snapshot(x::NamedTuple) = map(_brmd_snapshot, x)
_brmd_snapshot(x::AbstractDict) = Tuple(
    key => _brmd_snapshot(x[key]) for key in sort!(collect(keys(x)); by=string))
_brmd_snapshot(x::Expr) = (; syntax=x.head, arguments=Tuple(
    _brmd_snapshot(a) for a in x.args if !(a isa LineNumberNode)))

# Describe the fitted support and prior, not the numerical factorization.
# Reflecting through `state.mesh` would snapshot the sparse stiffness matrix
# as a dense array, making descriptions quadratic in the vertex count.
function _brmd_snapshot(term::_BRMPreparedTerm{typeof(gmrf)})
    s = term.state
    state = get(s, :multiresolution, nothing) !== nothing ?
        (; s.target, s.multiresolution, s.times, s.channels, s.correlation,
            s.sigma_prior, s.spatial_prior, s.temporal_prior) : s.neighbors === nothing ?
        (; s.target, s.vertices_source, s.cells_source, s.vertices, s.cells,
            s.nvertices, s.layout, s.correlation,
            s.sigma_prior, s.spatial_prior, s.temporal_prior) :
        (; s.target, s.neighbors, s.times, s.channels, s.correlation,
            s.sigma_prior, s.spatial_prior, s.temporal_prior)
    (; callable=term.callable, source=_brmd_snapshot(term.source),
       state=_brmd_snapshot(state), dependencies=_brmd_snapshot(term.dependencies))
end

function _brmd_children(x)
    nodes = BRMDescriptionComponent[]
    _brmd_children!(nodes, x)
    Tuple(nodes)
end
_brmd_children!(nodes, x::BRMDescriptionComponent) = push!(nodes, x)
_brmd_children!(_nodes, _x) = nothing
_brmd_children!(nodes, xs::Tuple) = foreach(x -> _brmd_children!(nodes, x), xs)
_brmd_children!(nodes, xs::NamedTuple) = _brmd_children!(nodes, values(xs))

# `argument_children=false` is for a node whose extra children already own
# every argument subtree (a coordinatewise vector prior), avoiding duplicates.
# `argument_nodes` regroups the argument subtrees under other nodes (a
# combinator's token family) while `args` stays the authored argument list.
function _brmd_component(env, id, kind, callable, args, kwargs=NamedTuple(); outputs=env.outputs,extra_children=(),argument_children=true,argument_nodes=args)
    BRMDescriptionComponent(id, kind, callable, args, kwargs, env.axes,
        outputs, env.priors, env.constants,
        (_brmd_children(argument_children ? (argument_nodes, values(kwargs)) : values(kwargs))...,extra_children...),
        merge(env.provenance, (; path=id)), env.notation, env.bindings)
end

# StanBlocks' distribution combinators also take a family token followed by its
# arguments: `censored(normal, mu, sigma; lower=lo)`. That base family is then
# its own `:family` child over those arguments, as the call form
# `censored(Normal(mu, sigma); lower=lo)` makes it an argument child, so either
# spelling's family is covered, or left a gap, by its actual callable. The
# value is the index of the token's first argument (StanBlocks `lpxf_builtin.jl`).
_brmd_family_arguments(_f)=nothing

# The right side of `~` and a prior are in distribution position. There `vcat`
# is SLIC's block-wise prior family `vcat(prior₁, prior₂, …)`; anywhere else in
# an authored expression it concatenates values, as Stan's `append_row`.
_brmd_distribution(x,env,id)=_brmd_value(x,env,id)
_brmd_distribution(x::Expr,env,id)=_brmd_value(x,_brmd_with(env;distribution=true),id)

_brmd_callable(x) = x isa Union{Function,Type}

function _brmd_value(x::Symbol, env, _id)
    parameters=filter(b->b.name===x && b.role===:parameter &&
        length(get(b,:path,(x,)))==1,env.bindings)
    length(parameters)==1 && return only(parameters).value
    if x in keys(env.references)
        axis=env.references[x]
        logical=axis===:cell ? (:cell,env.provenance.cell_owner,x) : x
        return BRMDescriptionReference(x,axis,logical)
    end
    any(b->b.name===x,env.bindings) && return BRMDescriptionReference(x,:local)
    bound=_brmd_binding(x,env.mod)
    _brmd_callable(bound) && return bound
    BRMDescriptionReference(x, get(env.references, x, :local))
end

function _brmd_value(x::ExprColumn, env, id)
    args = Tuple(_brmd_value(x, env, (id..., :argument, i))
                 for (i,x) in enumerate(_brm_semantic_args(x)))
    kwargs = _brmd_call_keywords(x, env, (id..., :keyword))
    env,included=last(id)===:expression ? _brmd_inclusions(env.descriptor,env,id) : (env,())
    coordinates=_brmd_vector_prior_coordinates(env,getf(x),args,id)
    callable,kwargs=_brmd_column_call(x,kwargs,env)
    _brmd_component(_brmd_term_environment(x,env), id, :call, callable, args, kwargs;
        extra_children=(included...,coordinates...),argument_children=isempty(coordinates))
end
# The spelling that names an `hsgp` term's fitted basis (`_brmd_record_term_key`).
_brmd_term_environment(_x,env) = env
_brmd_term_environment(x::ExprColumn{typeof(hsgp)},env) =
    _brmd_with(env;provenance=merge(env.provenance,(;term_key=_brm_term_full_key(x))))

_brmd_value(x::Number, _env, _id) = x
_brmd_value(x::AbstractString, _env, _id) = String(x)
_brmd_value(x::QuoteNode, _env, _id) = _brmd_snapshot(x.value)
_brmd_value(x::LineNumberNode, _env, _id) = nothing
_brmd_value(x::BRMDescriptionReference,_env,_id)=x

# Julia parses a string immediately before a declaration as Core.@doc.
# Documentation does not change the declared value or introduce a model call.
_brmd_documented(x)=x isa Expr && x.head===:macrocall &&
    first(x.args)==GlobalRef(Core,Symbol("@doc")) ? last(x.args) : x
function _brmd_value(x::GlobalRef,env,id)
    bound=_brmd_binding(x,env.mod)
    bound===x ? _brmd_snapshot(x) : _brmd_value(bound,env,id)
end

_brmd_value(x::NamedColumn, env, _id) =
    BRMDescriptionReference(name(x), get(env.references, name(x), :observation))
# `name = constant(expr)` is described by the Julia expression it was computed
# from; the closure and the columns bound to evaluate it are not model notation.
_brmd_snapshot(x::_BRMConstantSpec) = string(x.expression)
_brmd_snapshot(x::_BRMConstantSource) = string(x)
_brmd_value(x::ExprColumn{typeof(constant)}, env, id) =
    _brmd_component(env, id, :call, constant, (_brmd_snapshot(first(getargs(x))),))
_brmd_value(x, _env, _id) = _brmd_snapshot(x)
function _brmd_value(x::MultiMembershipTerm,env,id)
    args=_brmd_value(x.groups,env,(id...,:memberships))
    kwargs=(;weights=_brmd_value(x.weights,env,(id...,:weights)),normalize=x.normalize)
    _brmd_component(env,id,:call,mm,args,kwargs)
end
_brmd_value(xs::Union{Tuple,AbstractArray}, env, id) =
    Tuple(_brmd_value(x, env, (id..., i)) for (i,x) in enumerate(xs))
_brmd_value(xs::NamedTuple, env, id) = NamedTuple{keys(xs)}(
    Tuple(_brmd_value(x, env, (id..., k)) for (k,x) in pairs(xs)))

_brmd_call_keywords(x::ExprColumn, env, id) = _brmd_value(getkwargs(x), env, id)
function _brmd_call_keywords(x::ExprColumn{typeof(hsgp)}, env, id)
    raw = getkwargs(x)
    # A symbol is a literal choice (`cov=:matern32`, `extrapolate=:clamp`),
    # also where a data column or a function has that name; `periodic=` alone
    # names an axis. `orthogonal_to=` takes grouping factors as NamedColumns
    # beside such symbols.
    literal = (; (k => _brmd_snapshot(v) for (k, v) in pairs(raw)
                  if k === :orthogonal_to || v isa Symbol && k !== :periodic)...)
    merge(_brmd_value(raw, env, id), literal)
end
_brmd_value(x::JointResponseColumn,env,id) =
    (;columns=_brmd_value(joint_response_columns(x),env,(id...,:columns)),impute=x.impute)


# A BRM-generated vector prior is a product of per-coordinate scalar priors.
# Each coordinate is its own child, bound to its actual family callable, so a
# custom family stays an explicit gap instead of being covered by its vector.
#
# So is a univariate builtin called with vector-literal arguments: Stan
# vectorises it over its variate and hyperparameters, so
# `x ~ exponential([1.5, 3.0]')` is `x[1] ~ exponential(1.5)` and
# `x[2] ~ exponential(3.0)`. BRM emits that spelling for same-family vector
# priors (`_sb_native_vector_prior`). A scalar argument applies to every
# coordinate; multivariate laws take whole-vector arguments and stay one call,
# as does a call whose shared argument is a component (one id, one owner).
_brmd_vector_literal(x)=x isa BRMDescriptionComponent && x.kind===:syntax && x.callable===:vect
_brmd_coordinatewise_law(law)=law in (:normal_sd,:standard_normal,:exponential_rate,
    :lognormal_sd,:gamma_rate,:beta,:cauchy,:student_t_location_scale,:weibull,
    :uniform,:inverse_gamma)
#
# Several such blocks laid end to end with StanBlocks' `vcat` prior family
# (BRM's spelling for margins of differing builtin families) are the
# concatenation of their blocks' coordinates, each keeping its block's bounds.
# A block's length is its vector arguments' length, else its `n`, else one.
# Any block that does not decompose leaves the whole `vcat` an explicit gap.
#
# Per-coordinate argument tuples of `f(args...)`, or `nothing` when the call
# does not decompose; `n` is the length when no argument is a vector literal.
function _brmd_coordinate_arguments(f,args,n)
    f isa Function && _brmd_coordinatewise_law(_brmd_law(f)) || return nothing
    lengths=unique(length(a.arguments) for a in args if _brmd_vector_literal(a))
    isempty(lengths) && !(n isa Integer) && return nothing
    any(a->a isa BRMDescriptionComponent && !_brmd_vector_literal(a),args) && return nothing
    length(lengths)<=1 ||
        error("description: vectorised $(nameof(f)) prior has vector arguments of lengths $(Tuple(lengths))")
    Tuple(Tuple(_brmd_vector_literal(a) ? a.arguments[i] : a for a in args)
        for i in 1:(isempty(lengths) ? n : only(lengths)))
end
function _brmd_vector_prior_coordinates(env,f,args,id)
    coordinates=_brmd_coordinate_arguments(f,args,nothing)
    isnothing(coordinates) && return ()
    Tuple(_brmd_component(env,(id...,:coordinate,i),:call,f,a) for (i,a) in enumerate(coordinates))
end

function _brmd_included_model(env,model,kwargs,id,path)
    bindings=NamedTuple[]
    for (name,value) in sort!(collect(pairs(merge(model.data,Dict(pairs(kwargs)))));by=p->string(first(p)))
        public=_brmd_included_input(value,env,(id...,:binding,name))
        public=_brmd_resolve_alias(public,env.bindings)
        push!(bindings,(;name,role=:alias,value=public,prior_ids=(),path=(name,)))
    end
    parameters=Dict{Tuple,Vector{Tuple}}()
    for p in env.priors
        logical=get(p.source,:binding_id,p.id)
        length(logical)>length(path) && logical[1:length(path)]==path || continue
        push!(get!(parameters,logical,Tuple[]),p.id)
    end
    for (logical,ids) in sort!(collect(parameters);by=p->string(first(p)))
        localpath=logical[length(path)+1:end]
        push!(bindings,(;name=last(logical),role=:parameter,
            value=BRMDescriptionReference(last(logical),:scalar,logical),prior_ids=Tuple(ids),path=localpath))
    end
    subenv=_brmd_with(env;mod=model.mod,bindings=Tuple(bindings),included_path=path)
    body=model.model
    if body isa Expr && body.head===:block
        supplied=Set(b.name for b in bindings if b.role===:alias)
        # Fixed declarations are defaults when the included call supplies
        # that name. Sampling statements still contribute their conditioned
        # density and must remain in the semantic body.
        statements=filter(body.args) do authored
            stmt=_brmd_documented(authored)
            !(stmt isa Expr && stmt.head===:(=) &&
                first(stmt.args) isa Symbol && first(stmt.args) in supplied)
        end
        body=Expr(:block,statements...)
    end
    # Preserve authored fixed/deterministic bindings without evaluating code.
    # Literal assignments expose their value; composed RHSs expose the same
    # public semantic representation used by ordinary arguments.
    if body isa Expr && body.head===:block
        for authored in body.args
            stmt=_brmd_documented(authored)
            stmt isa Expr && stmt.head===:(=) && first(stmt.args) isa Symbol || continue
            name,rhs=stmt.args
            value=_brmd_value(rhs,subenv,(id...,:binding,name))
            push!(bindings,(;name,role=rhs isa Union{Number,AbstractString,QuoteNode} ? :constant : :deterministic,
                value,prior_ids=(),path=(name,)))
            subenv=_brmd_with(subenv;bindings=Tuple(bindings))
        end
    end
    publicbody=_brmd_value(body,subenv,(id...,:body))
    _brmd_component(subenv,id,:submodel,model,(publicbody,))
end

function _brmd_included_input(value,env,id)
    data=env.descriptor.plan.data
    key=value isa Symbol && haskey(data,value) ? value : nothing
    if isnothing(key) && value isa AbstractArray
        matches=sort!([k for (k,v) in pairs(data) if v===value];by=string)
        isempty(matches) || (key=first(matches))
    end
    if !isnothing(key)
        prepared=data[key]
        if prepared isa AbstractArray
            axis=get(env.references,key,eltype(prepared)<:AbstractArray ? :ragged : :observation)
            logical=key in env.descriptor.columns ? key : (:prepared_data,key)
            return BRMDescriptionReference(key,axis,logical)
        end
        return _brmd_snapshot(prepared)
    end
    _brmd_value(value,env,id)
end

_brmd_resolve_alias(x,_bindings,_seen=())=x
function _brmd_resolve_alias(x::BRMDescriptionReference,bindings,seen=())
    x.logical isa Tuple && return x
    x.name in seen && return x
    matches=filter(b->b.name===x.name && b.role in (:alias,:constant,:deterministic),bindings)
    length(matches)==1 || return x
    value=only(matches).value
    value isa BRMDescriptionComponent && return x
    _brmd_resolve_alias(value,bindings,(seen...,x.name))
end

# The scope of a kernel cell `owner`: its formals bound to its arguments, its
# `=` locals, and the authored `@plate` it was written as (`_brmd_plate`).
function _brmd_cell_environment(x::ExprColumn{typeof(kernel)},env,id;owner=env.provenance.owner)
    raw=getargs(x)
    lambda=_brm_inline_expr(_brm_julia_body(first(raw)))
    outer=Tuple(_brmd_value(a,env,(id...,:argument,i)) for (i,a) in enumerate(raw[2:end]))
    params=lambda.args[1] isa Expr && lambda.args[1].head===:tuple ? lambda.args[1].args : (lambda.args[1],)
    length(params)==length(outer) || error("description: kernel argument binding mismatch")
    aliases=Tuple((; name=p,role=:alias,value=v,prior_ids=()) for (p,v) in zip(params,outer))
    names=Symbol[]
    _brmd_cell_assignments!(names,lambda.args[2])
    refs=copy(env.references)
    foreach(n->refs[n]=:cell,names)
    factors=_brmd_cell_factors(x,env,owner)
    localenv=_brmd_with(env; references=refs,bindings=(env.bindings...,aliases...),factors,
        products=_brmd_cell_products!(IdDict{Any,Bool}(),lambda,lambda,factors),
        provenance=merge(env.provenance,(;cell_owner=owner,cell_names=Tuple(unique(names)),
            cell_plate=_brmd_plate(first(raw),params,outer))))
    lambda,outer,localenv
end
function _brmd_value(x::ExprColumn{typeof(kernel)},env,id)
    lambda,outer,localenv=_brmd_cell_environment(x,env,id)
    body=_brmd_value(lambda,localenv,(id...,:cell))
    _brmd_component(localenv,id,:call,kernel,(body,outer...),_brmd_value(getkwargs(x),localenv,(id...,:keyword)))
end
# Each kernel cell's column, by owner: a cell latent's prior reads its scope.
function _brmd_kernel_columns(d)
    columns=Dict{Symbol,Any}()
    for op in _brm_prepare_program(d.plan.parent).operations
        op.expression isa ExprColumn || continue
        args=getargs(op.expression)
        length(args)==2 && last(args) isa ExprColumn{typeof(kernel)} || continue
        columns[something(_brm_lp_logical_name(d.plan.parent,op.name),op.name)]=last(args)
    end
    columns
end
_brmd_cell_assignments!(_names,_x)=nothing
function _brmd_cell_assignments!(names,x::Expr)
    x.head===:(=) && first(x.args) isa Symbol && push!(names,first(x.args))
    foreach(a->_brmd_cell_assignments!(names,a),x.args)
end

# Resolve only static bindings, never eval an expression or invoke user code.
_brmd_binding(x::GlobalRef, _mod) = isdefined(x.mod, x.name) ? getfield(x.mod, x.name) : x
_brmd_binding(x::QuoteNode, mod) = _brmd_binding(x.value,mod)
_brmd_binding(x, _mod) = x

function _brmd_binding(x::Expr, mod)
    if x.head === :. && length(x.args) == 2
        scope = _brmd_binding(x.args[1], mod)
        key = x.args[2] isa QuoteNode ? x.args[2].value : x.args[2]
        scope isa Module && key isa Symbol && isdefined(scope, key) && return getfield(scope, key)
    end
    deepcopy(x)
end


function _brmd_response_sources(value,bindings,seen=())
    if value isa BRMDescriptionReference
        value.name in seen && return (value.name,)
        aliases=filter(b->b.name===value.name && b.role===:alias,bindings)
        isempty(aliases) && return (value.name,)
        return _brmd_response_sources(only(aliases).value,bindings,(seen...,value.name))
    elseif value isa BRMDescriptionComponent && value.callable===ragged
        # The second argument identifies groups, not observed responses.
        return _brmd_response_sources(first(value.arguments),bindings,seen)
    end
    ()
end

function _brmd_observation_sets(d)
    observed=Set{Symbol}(); heldout=Set{Symbol}(d.plan.held_out)
    for input in d.inputs
        sources=Symbol[input.name]
        isnothing(input.column) || push!(sources,input.column)
        entry=get(d.plan.preproc,input.name,nothing)
        if entry isa PreprocEntry
            if entry.kind in (:joint_response,:joint_missing_response)
                append!(sources,entry.raw_ref)
            elseif entry.kind===:kernel_ragged
                source=first(entry.raw_ref)
                source isa Symbol && push!(sources,source)
            elseif entry.kind===:missing_response
                push!(sources,entry.raw_ref)
            end
        end
        input.held_out && union!(heldout,sources)
        input.observed && !input.held_out && union!(observed,sources)
    end
    observed,heldout
end

function _brmd_response_provenance(d,owner,sources,observed,heldout)
    for entry in values(d.plan.preproc)
        entry isa PreprocEntry && entry.kind===:fresh_covariate || continue
        members=Tuple(entry.raw_ref)
        (owner in members || owner===_joint_response_operation_key(members)) || continue
        return (;observation_role=:covariate_draw,observation_sources=members,
            observed_entries=0,missing_entries=0,
            generated_entries=entry.const_.rows*length(members),joint_width=length(members))
    end
    for (key,entry) in d.plan.preproc
        entry isa PreprocEntry || continue
        joint=entry.kind in (:joint_response,:joint_missing_response)
        scalar=entry.kind===:missing_response
        joint || scalar || continue
        members=joint ? Tuple(entry.raw_ref) : (entry.raw_ref,)
        matches=owner===key || scalar && owner===entry.raw_ref ||
            joint && (owner===get(entry.const_,:completion_key,nothing) ||
                      owner===_joint_response_operation_key(members))
        matches || continue
        missing=length(get(entry.const_,:missing_indices,()))
        total=joint ? length(members)*get(entry.const_,:nobs,length(d.plan.data[key])) :
            missing+length(entry.const_.observed_indices)
        fixed=total-missing
        held=key in heldout || any(s->s in heldout,members)
        bound=key in observed || any(s->s in observed,members)
        role=held ? :held_out : !bound || fixed==0 ? :unconditioned :
            missing>0 ? :partially_observed : :conditioned
        return (;observation_role=role,observation_sources=members,
            observed_entries=fixed,missing_entries=missing,joint_width=joint ? length(members) : 1)
    end
    isempty(sources) && owner isa Symbol && (sources=(owner,))
    role=any(s->s in heldout,sources) ? :held_out :
        any(s->s in observed,sources) ? :conditioned : :unconditioned
    role===:unconditioned && any(o->o.role===:parameter && o.logical===owner,d.outputs) &&
        (role=:latent_parameter)
    (;observation_role=role,observation_sources=sources)
end


# A consumer term's replay record (`:submodel_hook`) names a hook call to repeat,
# not a fitted constant.
Base.@nospecializeinfer function _brmd_constants(@nospecialize(plan))
    Tuple((; input=key, kind=entry.kind, source=_brmd_snapshot(entry.raw_ref),
             value=_brmd_snapshot(entry.const_), dimension_coupled=entry.dim_coupled,
             term_key=_brmd_record_term_key(plan,key,entry))
          for (key,entry) in sort!(collect(plan.preproc); by=p -> string(first(p)))
          if !(entry.kind in (:submodel_hook, :collection_cells, :component_cell,
                              :declared_extent, :prior_constant, :family_by_code,
                              :latent_rows)))
end

# The spelling (`_brm_term_full_key`) of the `hsgp` term a fitted basis belongs
# to. Its description finds the basis by it, so two terms over the same axes
# keep their own. The emitter records it beside the term's carrier.
_brmd_record_term_key(_plan,_key,entry) = get(entry,:term_key,nothing)
function _brmd_record_term_key(plan,key,entry::PreprocEntry)
    prefix=entry.kind===:hsgp ? "PHI_" : entry.kind===:space_periodic_hsgp ? "PHI_space_" : nothing
    isnothing(prefix) && return nothing
    carrier=get(plan.bindings,Symbol(chopprefix(string(key),prefix)),nothing)
    isnothing(carrier) ? nothing : get(carrier,:term_key,nothing)
end

_brmd_module(d) = d.plan.model.mod

# Take the shared snapshots once, before expanding any priors. Each component
# needs immutable tuples, but a prior must not refer back to the prior list.
function _brmd_base_environment(d, notation, texts)
    refs = Dict{Symbol,Symbol}(key => get(d.plan.data,key,nothing) isa Number ? :scalar : :observation for key in d.columns)
    for i in d.inputs
        isnothing(i.column) && continue
        i.transform===:kernel_ragged && (refs[i.column]=:ragged)
    end
    for o in d.outputs
        isnothing(o.logical) || (refs[o.logical] = o.role === :parameter ? :scalar : :observation)
    end
    axes = Tuple((; kind=entry.kind, source=_brmd_snapshot(entry.raw_ref),
                   fitted=_brmd_snapshot(entry.const_)) for (_,entry) in
                   sort!(collect(d.plan.preproc);by=p->string(first(p)))
                  if entry.kind in (:group_index,:kernel_ragged,:multi_membership,:kernel_subject_count))
    observed,heldout=_brmd_observation_sets(d)
    _BRMDEnvironment(d, _brmd_module(d), refs, axes, (), _brmd_constants(d.plan),
        (; description_texts=texts), Tuple(notation), (), (), Ref{Any}(nothing),
        observed, heldout, nothing, nothing, nothing, false)
end

function _brmd_environment(base, owner, kind; groups=(), shape_probe=base.shape_probe)
    d = base.descriptor
    outputs = [o for o in d.outputs if o.logical === owner]
    public_outputs=Tuple((;name=o.name,logical=o.logical,role=o.role,kind=o.kind,
                           segments=_brmd_snapshot(o.segments)) for o in outputs)
    axes = (base.axes..., ((; kind=:output, owner, size=o.size, segments=_brmd_snapshot(o.segments))
                       for o in outputs)...)
    attribution=_brmd_response_provenance(d,owner,(),base.observed,base.heldout)
    population=filter(b->b.role===:population_effect && b.logical===owner,collect(values(d.plan.bindings)))
    design_columns=length(population)==1 ? get(only(population),:design_columns,nothing) : nothing
    provenance = (; model_id=d.id, owner, declaration=kind, attribution...,
        covariance_factor=_brmd_covariance_factor_binding(d,owner),
        design_columns=isnothing(design_columns) ? nothing : map(c->_brmd_design_column(d,c),design_columns),
        random_effects=Tuple((;id=g.key,group=g.block.group,shared_id=g.block.id,margins=g.margins) for g in groups),
        description_texts=base.provenance.description_texts)
    bindings=NamedTuple[]
    for p in base.priors
        last(p.id) isa Symbol && owner in p.id && first(p.id) in (:parameter,:kernel) || continue
        push!(bindings,(;name=last(p.id),role=:parameter,
            value=BRMDescriptionReference(last(p.id),:scalar,p.id),prior_ids=(p.id,)))
    end
    _BRMDEnvironment(d, base.mod, base.references, axes, base.priors, base.constants, provenance,
        base.notation, Tuple(bindings), public_outputs, shape_probe, base.observed, base.heldout,
        nothing, nothing, nothing, false)
end

function _brmd_design_column(d,c)
    p=c.preprocess
    prepared=get(d.plan.preproc,c.label,nothing)
    preprocess=if isnothing(p) && !isnothing(prepared)
        (;kind=prepared.kind,const_=_brmd_snapshot(prepared.const_),
          raw_ref=_brmd_snapshot(prepared.raw_ref),dependencies=())
    elseif isnothing(p)
        nothing
    else
        (;kind=isnothing(prepared) ? p.kind : prepared.kind,
          const_=_brmd_snapshot(isnothing(prepared) ? p.const_ : prepared.const_),
          raw_ref=_brmd_snapshot(isnothing(prepared) ? p.raw_ref : prepared.raw_ref),
          dependencies=Tuple(_brmd_design_column(d,dep) for dep in p.dependencies))
    end
    (;label=c.label,source=c.source,effect_addresses=c.effect_addresses,
      effect_block=c.effect_block,preprocess,term=_brmd_snapshot(hasproperty(c,:term) ? c.term : nothing))
end


Base.@nospecializeinfer function _brm_lp_logical_name(@nospecialize(brmi), key)
    op = _named_op(_brm_operation(brmi,key))
    isnothing(op) && return nothing
    lhs = first(getargs(op))
    peeled = _peel_lp_lhs(lhs)
    isnothing(peeled) ? nothing : last(peeled)
end

function _brmd_components(base; groups=(), collections=(), members=Dict())
    d = base.descriptor
    program = _brm_prepare_program(d.plan.parent)
    byname = Dict(op.name => op for op in program.operations)
    result = BRMDescriptionComponent[]
    for key in program.order
        if haskey(members, key)
            append!(result, members[key])
            continue
        end
        any(axis -> key in axis.returns, collections) && continue
        op = byname[key]
        op.role === :prior_modifier && continue
        op.expression isa ExprColumn || continue
        args = getargs(op.expression)
        length(args) == 2 || continue
        lhs, rhs = args
        # Prior selectors are resolved in the effective inventory, not rendered
        # as spurious linear predictors.
        lhs isa ExprColumn && getf(lhs) === effect && continue
        owner = something(_brm_lp_logical_name(d.plan.parent, key), key)
        role = _brmd_role(d,op,key)
        env = _brmd_environment(base, owner, role;groups)
        expr = _brmd_value(rhs, env, (role, owner, :expression))
        push!(result, _brmd_component(env, (role, owner), role, nothing,
              (_brmd_value(lhs, env, (role, owner, :lhs)), expr)))
    end
    result
end

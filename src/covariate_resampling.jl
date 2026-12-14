# Selected continuous declarations redraw inside the original dependency graph.
# The ordinary cohort path has no selection and retains its fitted completions.
const _SB_FRESH_COVARIATES_KEY = :__brm_fresh_covariates__

function _brm_covariate_members(lhs::JointResponseColumn)
    joint_response_names(lhs)
end
function _brm_covariate_members(lhs)
    source = _brm_observation_name(lhs)
    isnothing(source) ? () : (source,)
end

function _brm_covariate_inventory(brmi::BRMI)
    program = _brm_prepare_program(brmi)
    refs = Set{Symbol}()
    for operation in program.operations
        expression = operation.expression
        expression isa ExprColumn || continue
        args = getargs(expression)
        length(args) == 2 || continue
        rhs = last(args)
        # Joint member projections are the declaration's own aliases.
        rhs isa ExprColumn && getf(rhs) === brm_joint_column && continue
        _brm_operation_references!(refs, rhs)
    end
    byname = Dict(operation.name => operation for operation in program.operations)
    records = NamedTuple[]
    for key in program.order
        operation = byname[key]
        operation.role === :observation || continue
        lhs, rhs = getargs(operation.expression, 2)
        rhs isa ExprColumn || continue
        members = _brm_covariate_members(lhs)
        any(in(refs), members) || continue
        family = getf(rhs)
        supported = family in (Normal, LogNormal, MvNormalCholesky)
        raw = lhs isa JointResponseColumn ?
            map(c -> parent(parent(c)), joint_response_columns(lhs)) :
            (_sb_materialize_vec(lhs isa ExprColumn && getf(lhs)===mi ? only(getargs(lhs)) : lhs),)
        lengths = map(length, raw)
        all(==(first(lengths)), lengths) || error(
            "BRM modeled covariates: declaration $(members) has inconsistent member rows")
        dependencies = operation.dependencies
        push!(records, (; key, members, family, supported, rows=first(lengths),
            missing=map(c -> count(ismissing,c), raw), dependencies))
    end
    Tuple(records)
end

"""
    modeled_covariates(model)

Ordered modeled continuous declarations used by later model operations. Each
record exposes logical `members`, `family`, `supported`, `rows`, per-member
`missing` counts, `dependencies`, `resampled` and `value_role`. Select a scalar member with
`reprocess(...; resample_covariates=[:x])`; selecting a joint member redraws its
whole ordered block. This inventory never requires generated Stan names.
"""
function modeled_covariates(brmi::BRMI)
    map(_brm_covariate_inventory(brmi)) do record
        (; record.members, record.family, record.supported, record.rows,
           record.missing, record.dependencies, resampled=false,value_role=nothing)
    end
end
function modeled_covariates(model::Union{SBBRMI,GenerativePlan})
    selected = _sb_existing_covariates(model.preproc)
    map(modeled_covariates(model.parent)) do record
        active=any(in(selected),record.members)
        merge(record, (; resampled=active,value_role=active ? :covariate_draw : nothing))
    end
end

Base.@nospecializeinfer function _sb_covariate_selection(@nospecialize(brmi), request)
    values = request === nothing ? () : request isa Symbol ? (request,) : request
    (values isa Tuple || values isa AbstractVector || values isa AbstractSet) &&
        all(v -> v isa Symbol,values) || throw(ArgumentError(
            "BRM resample_covariates expects a Symbol or collection of Symbols"))
    names = Set{Symbol}(values)
    isempty(names) && return names
    inventory = _brm_covariate_inventory(brmi)
    selected = Set{Symbol}()
    for name in names
        hits = filter(record -> name in record.members, inventory)
        length(hits) == 1 || throw(ArgumentError(
            "BRM resample_covariates: `$name` must name one modeled covariate member"))
        record = only(hits)
        record.supported || throw(ArgumentError(
            "BRM resample_covariates: $(record.members) requires Normal, LogNormal or MvNormalCholesky"))
        union!(selected, record.members)
    end
    program = _brm_prepare_program(brmi)
    dependencies = Dict(operation.name=>operation.dependencies for operation in program.operations)
    selected_bindings = union(selected,Set(record.key for record in inventory
        if any(in(selected),record.members)))
    depends_on_fresh(key,seen=Set{Symbol}()) = key in selected_bindings ||
        (!(key in seen) && (push!(seen,key);any(dep->depends_on_fresh(dep,seen),get(dependencies,key,()))))
    for record in inventory
        any(in(selected),record.members) && continue
        any(depends_on_fresh,record.dependencies) && throw(ArgumentError(
            "BRM resample_covariates: include dependent modeled declaration $(record.members); retaining its fitted missing cells while refreshing its conditioning covariates is unsupported"))
    end
    selected
end

# Promote a complete observed scalar to the same runtime-value classification
# as an mi() declaration. Its original observed values still fit the anchors.
# `pass.rebuilt` holds each definition rebuilt so far, which its reads share.
_sb_covariate_value(x, _pass) = x
_sb_covariate_value(x::Tuple, pass) = map(v -> _sb_covariate_value(v,pass),x)
_sb_covariate_value(x::AbstractArray, pass) = map(v -> _sb_covariate_value(v,pass),x)
function _sb_covariate_value(x::NamedColumn, pass)
    if name(x) in pass.selected && parent(x) isa DataColumn
        raw = parent(parent(x))
        if raw isa AbstractVector{<:Real} && !(Missing <: eltype(raw))
            return NamedColumn(name(x),DataColumn(Union{Missing,eltype(raw)}[raw...]))
        end
    end
    get!(() -> NamedColumn(name(x),_sb_covariate_value(parent(x),pass)), pass.rebuilt, x)
end
function _sb_covariate_value(x::ExprColumn, pass)
    args = map(v -> _sb_covariate_value(v,pass),getargs(x))
    if getf(x) === (~)
        lhs, rhs = args
        if lhs isa NamedColumn && name(lhs) in pass.selected && parent(lhs) isa DataColumn
            args = (ExprColumn(mi,lhs;_brm_population_value=Val(:fresh_covariate)),rhs)
        elseif lhs isa ExprColumn && getf(lhs)===mi && name(only(getargs(lhs))) in pass.selected
            # The law given its group sums has no closed-form draw (todo filed
            # with snag `mi-completion-wi-54222432`).
            any(in(keys(getkwargs(lhs))), _BRM_MI_TOTAL_KEYS) && throw(ArgumentError(
                "BRM resample_covariates: `mi($(name(only(getargs(lhs)))))::shares(total, rows)` " *
                "has no fresh draw: its law given the group sums is not built"))
            args = (ExprColumn(mi,only(getargs(lhs));_brm_population_value=Val(:fresh_covariate)),rhs)
        end
    end
    kwargs = getkwargs(x)
    converted = NamedTuple{keys(kwargs)}(
        map(v -> _sb_covariate_value(v,pass),values(kwargs)))
    _brm_respelled(x,args...;converted...)
end
function _sb_covariate_value(x::JointResponseColumn, pass)
    JointResponseColumn(map(c -> _sb_covariate_value(c,pass),joint_response_columns(x)),
        x.impute || any(in(pass.selected),joint_response_names(x)))
end
function _sb_covariate_brmi(brmi, selected)
    operations = brmi.operations
    pass = (; selected, rebuilt=_BRMRebuiltDeclarations())
    BRMI(NamedTuple{keys(operations)}(
        map(v -> _sb_covariate_value(v,pass),values(operations))), brmi.documentation)
end


function _sb_emit_fresh_scalar!(stmts,data,key,plan,rhs)
    translated = Any[]
    _sb_likelihood!(translated,key,rhs,data)
    call = only(translated).args[3]
    Meta.isexpr(call,:call) || error("BRM resample_covariates: expected an elementwise law")
    nkey,keep = _sb_fresh_covariate_inputs!(data,key,(plan.source,),getf(rhs),length(plan.values))
    # This zero-density observation retains source posterior carriers through
    # the unconditioned reachability pass, even for unused joint members.
    push!(stmts,Expr(:call,:~,keep,Expr(:call,:dummy,call.args[2:end]...)))
    fresh = Expr(:call,call.args[1],Expr(:parameters,Expr(:kw,:n,nkey)),call.args[2:end]...)
    push!(stmts,Expr(:call,:~,plan.source,fresh))
    nothing
end

function _sb_emit_fresh_joint!(stmts,data,key,lhs,rhs)
    members = joint_response_names(lhs);K=length(members)
    means,factor = getargs(rhs,2)
    length(means)==K || error("BRM resample_covariates: joint mean/member dimensions differ")
    rows = length(parent(parent(first(joint_response_columns(lhs)))))
    factor_name = _sb_joint_factor_reference(key,factor,K)
    mean_specs = map(eachindex(members)) do i
        _sb_joint_mean_reference(key,members[i],means[i],data,rows)
    end
    mean_exprs = map(spec -> spec.expression,mean_specs)
    nkey,keep = _sb_fresh_covariate_inputs!(data,key,members,MvNormalCholesky,rows)
    push!(stmts,Expr(:call,:~,keep,Expr(:call,:dummy,mean_exprs...,factor_name)))
    cells = [Symbol(key,:_fresh_mean_,i) for i in 1:K]
    value = Symbol(key,:_fresh_value)
    result = Symbol(key,:_fresh_rows)
    sampling = Expr(:call,:~,Expr(:(::),value,Expr(:ref,:vector,K)),
        Expr(:call,:multi_normal_cholesky,Expr(:vect,cells...),factor_name))
    body = Expr(:block,sampling,value)
    platecall = Expr(:call,:plate,Expr(:parameters,Expr(:kw,:outer,Expr(:tuple,nkey))),mean_exprs...)
    draw = Expr(:do,platecall,Expr(:->,Expr(:tuple,cells...),body))
    push!(stmts,Expr(:call,:~,result,draw))
    push!(stmts,Expr(:(=),key,Expr(:call,:to_vector,result)))
    delete!(data,_joint_response_data_key(lhs))
    nothing
end

function _sb_existing_covariates(preproc)
    selected = Set{Symbol}()
    for entry in values(preproc)
        entry.kind === :fresh_covariate && union!(selected,entry.const_.members)
    end
    selected
end

function _sb_covariate_resample_groups(preproc)
    groups = Set{Symbol}()
    for entry in values(preproc)
        entry.kind === :fresh_covariate || continue
        union!(groups,get(entry.const_,:groups,()))
    end
    groups
end

function _sb_record_covariate_groups(sb,groups)
    preproc = Dict(sb.preproc)
    for (key,entry) in preproc
        entry.kind === :fresh_covariate || continue
        preproc[key] = PreprocEntry(entry.kind,
            merge(entry.const_,(; groups=Tuple(sort!(collect(groups))))),entry.raw_ref,entry.dim_coupled)
    end
    SBBRMI(sb.parent,sb.model,sb.data,preproc,copy(sb.held_out),sb.bindings,sb.source)
end

# Moved from src/total_effects_plan.jl: the definitions that use StanBlocks.

const _brm_total_scales = _sb_slic(quote
    tau ~ std_normal(n=n,lower=0.)
    return tau
end, (;), @__MODULE__)

function _sb_emit_total!(stmts,data,target,plan;mod::Module=@__MODULE__)
    suffix = plan.target
    total, tau = Symbol(:total_,suffix), Symbol(:total_scale_,suffix)
    beta, deviations = Symbol(:population_,suffix), Symbol(:deviation_,suffix)
    idx, ng = Symbol(:total_group_,suffix), Symbol(:total_ng_,suffix)
    nk, np = Symbol(:total_nk_,suffix), Symbol(:total_np_,suffix)
    an, loc, prec = _sb_total_basis_name(suffix), Symbol(:total_location_,suffix), Symbol(:total_precision_,suffix)
    wn = _sb_total_group_design_name(suffix)
    j,k,p = length(plan.levels),length(plan.columns),length(plan.absorbed)
    for (key,value) in (ng=>j,nk=>k,np=>p,an=>plan.A,
                       loc=>Float64[v.location for v in plan.prior_info],
                       prec=>Float64[v.precision for v in plan.prior_info])
        data[key] = value
        key === ng || _sb_record_static!(data,key)
    end
    data[idx] = plan.indices
    _sb_record_preproc!(data,an,PreprocEntry(:total_basis,copy(plan.A),plan.target,true))
    # W is fitted per group level: a replay keeps it and checks its rows against
    # it, a rebuild for new groups keeps every fitted group's value.
    data[wn] = plan.W
    _sb_record_preproc!(data,wn,PreprocEntry(:total_group_design,
        (; levels=plan.levels,W=copy(plan.W),group=plan.group,columns=plan.group_records),
        plan.target,true))
    # The group-index entry owns the count on replay (including changed
    # vocabulary size); a second static entry would overwrite that update.
    _sb_record_preproc!(data,idx,PreprocEntry(:group_index,
        (;levels=plan.levels,n_groups_key=ng),plan.group,true))
    # Vector scale prior is assembled through the existing prior translator,
    # retaining its normalization and support rules.
    prior = _sb_vector_positive_priors(_brm_total_scales,:tau,plan.scale_priors)
    push!(stmts,Expr(:call,:~,tau,_sb_configured_prior_call(prior,:n => nk)))
    mixture_indices = findall(v -> !isnothing(v.nu),plan.prior_info)
    mixture = isempty(mixture_indices) ? nothing : Symbol(:total_mixture_,suffix)
    cp = prec
    if !isempty(mixture_indices)
        nlambda = Symbol(:total_nm_,suffix)
        data[nlambda] = length(mixture_indices); _sb_record_static!(data,nlambda)
        shape = Symbol(:total_mixture_shape_,suffix)
        data[shape] = [plan.prior_info[c].nu/2 for c in mixture_indices]
        _sb_record_static!(data,shape)
        push!(stmts,:($mixture::vector[$nlambda] ~ gamma($shape,$shape;lower=0.)))
        cp = Symbol(:total_conditional_precision_,suffix)
        entries = Any[]
        for c in 1:p
            m = findfirst(==(c),mixture_indices)
            push!(entries,isnothing(m) ? :($prec[$c]) : :($prec[$c]*$mixture[$m]))
        end
        push!(stmts,:($cp = $(Expr(:vect,entries...))))
    end
    push!(stmts,:($total::matrix[$ng,$nk] ~ brm_total($tau,$an,$wn,$loc,$cp)))
    push!(stmts,:($beta = brm_total_recover_rng($total,$tau,$an,$wn,$loc,$cp)))
    push!(stmts,:($deviations = brm_total_deviations($total,brm_total_location($wn,$an,$beta))))
    zcols = Any[isnothing(c.source) ? :(rep_vector(1.,num_elements($idx))) :
                    _sb_shared_population_column!(data,c) for c in plan.columns]
    zn = _sb_total_design_name(suffix)
    push!(stmts,:($zn = $(Expr(:call,:hcat,zcols...))))
    summands = Any[_sb_total_location(total,idx,zn)]
    if !isempty(plan.remaining)
        remaining_cols = Any[isnothing(plan.design.columns[c].source) ? :(rep_vector(1.,num_elements($idx))) :
            _sb_shared_population_column!(data,plan.design.columns[c]) for c in plan.remaining]
        xn,pop = Symbol(:X_,target),Symbol(:pop_,target)
        push!(stmts,:($xn = $(Expr(:call,:hcat,remaining_cols...))))
        prior = _sb_population_prior_rhs(plan.remaining_priors;mod)
        kwargs = Expr(:parameters,Expr(:kw,:X,xn),
            (Expr(:kw,key,value) for (key,value) in pairs(prior.kwargs))...)
        push!(stmts,Expr(:call,:~,pop,Expr(:call,prior.model,kwargs)))
        data[_SB_BINDINGS_KEY][pop] = (;role=:population_effect,logical=plan.target,family=nothing,
            population_columns=Tuple(plan.design.columns[c].label for c in plan.remaining),
            design_columns=Tuple(_sb_design_column_record(plan.design.columns[c]) for c in plan.remaining))
        push!(summands,pop)
    end
    for t in plan.passthrough
        _sb_emit_direct_expr!(stmts,data,target,getf(t),t,summands;mod)
    end
    push!(stmts,:($target = $(length(summands) == 1 ? only(summands) : Expr(:call,:+,summands...))))
    block = TotalEffectBlock(plan.target,plan.group,total,Symbol(tau,:_tau),beta,deviations,idx,ng,
        Tuple(c.label for c in plan.columns),Tuple(plan.design.columns[c].label for c in plan.absorbed),
        Tuple(r.column.label for r in plan.group_records),
        plan.A,copy(plan.W),copy(data[loc]),copy(data[prec]),mixture_indices,mixture)
    # The description reads the emitted scale priors, column identities and
    # design order from this record; it never reparses the generated families.
    data[_SB_BINDINGS_KEY][total] = (;role=:total_effect,logical=plan.target,family=:brm_total,total=block,
        scale=tau,scale_priors=Tuple(plan.scale_priors),scale_configured=Tuple(plan.scale_configured),
        column_ids=Tuple(plan.column_ids),design_labels=Tuple(c.label for c in plan.design.columns),
        absorbed=Tuple(plan.absorbed))
    _sb_record_binding!(data,beta,:population_effect,plan.target)
    _sb_record_binding!(data,tau,:parameter,plan.target)
    nothing
end

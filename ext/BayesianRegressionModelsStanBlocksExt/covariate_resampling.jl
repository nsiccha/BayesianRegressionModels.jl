# Moved from src/covariate_resampling.jl: the definitions that use StanBlocks.

function _sb_fresh_covariate_inputs!(data, key, members, family, rows)
    nkey, keep = Symbol(:brm_fresh_,key,:_n), Symbol(:brm_fresh_,key,:_keep)
    any(haskey(data,k) for k in (nkey,keep)) && error(
        "BRM resample_covariates: reserved prediction input for $(members) collides with data")
    data[nkey] = StanBlocks.stan.maybecv(nkey,rows)
    data[keep] = 0.0
    _sb_record_preproc!(data,nkey,PreprocEntry(:fresh_covariate,
        (; members, family, rows, keep),members,true))
    nkey,keep
end

function _sb_reprocess_covariates(sb,new_df,selected,groups,freeze,held_out)
    freeze || throw(ArgumentError(
        "BRM covariate population prediction requires frozen observed training anchors"))
    isempty(total_effect_blocks(sb)) || throw(ArgumentError(
        "BRM covariate resampling currently requires total_groups=() in the fitted artifact"))
    isempty(s2z_effect_blocks(sb)) || throw(ArgumentError(
        "BRM covariate resampling does not support S2Z coordinate transport"))
    previous = _sb_existing_covariates(sb.preproc)
    old_groups = _sb_covariate_resample_groups(sb.preproc)
    baseline = SBBRMI(sb.parent;mod=sb.model.mod,total_groups=(),held_out=sb.held_out,
        cv_groups=old_groups,resample_covariates=previous,_frozen_preproc=sb.preproc)
    isempty(old_groups) || (baseline=_sb_mark_resample_groups(baseline,old_groups))
    stan_code(baseline) == stan_code(sb) || throw(ArgumentError(
        "BRM covariate resampling requires the fitted non-centered, non-CV geometry; constructor-only geometry cannot be inferred"))
    # Complete observed covariates acquire runtime transforms only in this
    # prediction mode. Fit those transforms on the original training values.
    training = SBBRMI(_sb_covariate_brmi(sb.parent,selected);
        mod=sb.model.mod,total_groups=(),held_out=sb.held_out,_frozen_preproc=sb.preproc)
    frozen = merge(Dict(sb.preproc),training.preproc)
    # The replay's own `held_out` replaces the fit's.
    rebound = _brm_rebind_brmi(sb.parent,new_df)
    target = _sb_apply_held_out(
        SBBRMI(rebound;mod=sb.model.mod,total_groups=(),cv_groups=groups,
               held_out=(),resample_covariates=selected,_frozen_preproc=frozen),
        held_out;cover_all=true,prefix="sbimpl: reprocess")
    for (key,entry) in sb.preproc
        entry.kind in (:missing_response,:joint_missing_response) || continue
        sources = entry.raw_ref isa Symbol ? (entry.raw_ref,) : Tuple(entry.raw_ref)
        any(in(selected),sources) && continue
        fresh = get(target.preproc,key,nothing)
        isnothing(fresh) && error("BRM covariate replay lost fitted missing-response provenance `$key`")
        entry.const_ == fresh.const_ || error(
            "BRM covariate replay requires the same fitted missing-row positions for unselected $(sources)")
    end
    isempty(groups) || (_sb_assert_cv_reemission(target,groups);target=_sb_mark_resample_groups(target,groups))
    _sb_record_covariate_groups(target,groups)
end

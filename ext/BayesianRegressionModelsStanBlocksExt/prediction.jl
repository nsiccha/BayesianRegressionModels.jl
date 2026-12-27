# Moved from src/prediction.jl: the definitions that use StanBlocks.

function _ranef_raw_group(group::Symbol, brmi, idx_val, recorded_levels)
    value = String(group)
    parsed = match(_RANEF_NOCOR_RE, value)
    isnothing(parsed) && return group
    base = Symbol(only(parsed.captures))
    rec = collect(recorded_levels)
    base_col = column_data(brmi, base)
    literal_col = column_data(brmi, group)
    # A resampled Stan-expression index records the labels fitted from its
    # replay column, so exact ordered equality identifies that column; a
    # concrete index's column carries some or all of its recorded labels.
    concrete = !(idx_val isa StanBlocks.StanExpr)
    carries(col) = concrete ? _ranef_labels_recorded(col, rec) :
        col isa AbstractVector && _ranef_levels_equal(_brm_fit_levels(col), rec)
    base_ok = carries(base_col)
    literal_ok = carries(literal_col)
    # Initialized up front so no branch-analysis slip can leave the
    # fail-closed error below referencing an unbound reason.
    reason = "no raw data column carries its recorded level labels"
    if base_ok && !literal_ok
        return base
    elseif literal_ok && !base_ok
        return group
    elseif base_ok && literal_ok
        # A resampled Stan-expression index carries no coding to verify, so it
        # joins the identical-values tie: the formula text decides, exactly as
        # at fit time (replay preserves the formula by construction).
        base_repro = concrete && _ranef_matches_index(base_col, idx_val, rec)
        literal_repro = concrete && _ranef_matches_index(literal_col, idx_val, rec)
        if base_repro && !literal_repro
            return base
        elseif literal_repro && !base_repro
            return group
        elseif (base_repro && literal_repro) || !concrete
            # Elementwise-identical columns (or an unverifiable resample
            # index): identical values at training time do not make distinct
            # group names interchangeable for named targeting or new-data
            # replay. The formula text is the only remaining origin evidence.
            plain, piped = _ranef_formula_group_roles(brmi)
            in_plain = group in plain
            from_pipe = base in piped
            in_plain && !from_pipe && return group
            from_pipe && !in_plain && return base
            reason = "identical values leave the origin unrecoverable from the formula"
        else
            # A frozen replay keeps the training columns while its index codes
            # the replay rows, so no column can reproduce it: the column whose
            # labels are exactly the recorded ones is the coded one.
            base_eq = _ranef_levels_equal(_brm_fit_levels(base_col), rec)
            literal_eq = _ranef_levels_equal(_brm_fit_levels(literal_col), rec)
            base_eq && !literal_eq && return base
            literal_eq && !base_eq && return group
            reason = "neither candidate's coding reproduces the emitted index"
        end
    end
    error("BRM prediction: grouping index `$group` is ambiguous ($reason). ",
          "The recorded emission labels are $rec; refusing to guess between ",
          "`$base` and literal `$group` — rename one of the coexisting columns ",
          "so the grouping origin is unique.")
end

ranef_blocks(d::BRMDescriptor{<:Any,<:StanBlocks.ModelDescriptor}) =
    _ranef_blocks(d.plan, d.stan)

_prediction_metadata(d::BRMDescriptor{<:Any,<:StanBlocks.ModelDescriptor}) =
    (d.plan, _PredictionMetadata(d.stan, _output_kinds(d.stan), d))

function _ranef_output_kinds(plan, metadata::_PredictionMetadata)
    if isnothing(metadata.kinds)
        metadata.stan = Base.invokelatest(StanBlocks.stan_descriptor, plan.model)
        metadata.kinds = _output_kinds(metadata.stan)
    end
    metadata.kinds
end

# `stan` is `plan`'s traced program (StanBlocks' descriptor), or `nothing` to
# trace it when the first block needs its carrier placement.
function _ranef_blocks(plan, stan)
    brmi = plan.parent
    data = plan.data
    out = RanefBlock[]
    seen = Set{Symbol}()
    output_kinds = nothing
    # A structured term's group block `b_<suffix>` is never an `|ID|` bucket.
    group_blocks = Set{Symbol}(Symbol(:b_, gb.suffix)
        for gb in _sb_group_block_plan(_sb_collect_group_block_terms(brmi; names_only=true)))
    for d in plan.declarations
        d.role === :prior || continue
        fam = _ranef_declared_family(d, plan.bindings)
        fam isa Symbol || continue
        spec = get(_RANEF_FAMILIES, fam, nothing)
        if isnothing(spec)
            startswith(String(fam), "ranef_") && error(
                "BRM prediction: declaration `$(d.target) ~ $(fam)(…)` is a ",
                "random-effect submodel with no entry in `_RANEF_FAMILIES`. Its ",
                "parameterization is unknown here, so population-level and ",
                "transported prediction cannot be derived for it. Add it to the ",
                "table in src/prediction.jl (with its measured coordinate layout ",
                "and its `noncentered` flag) in the same change that emits it.")
            continue
        end
        d.target in seen && continue
        haskey(d.keywords, :group_idx) || error(
            "BRM prediction: `$(d.target) ~ $(fam)(…)` carries no `group_idx=` ",
            "keyword; the grouping factor cannot be identified.")
        idx_key = d.keywords.group_idx
        idx_key isa Symbol || error(
            "BRM prediction: `$(d.target) ~ $(fam)(…)` has a non-symbolic ",
            "`group_idx=$(idx_key)`; expected a data key.")
        mm_entry = get(plan.preproc, idx_key, nothing)
        if mm_entry isa PreprocEntry && mm_entry.kind === :multi_membership
            group = Tuple(mm_entry.raw_ref.groups)
            # Multi-membership members are user-written column names straight
            # from the `mm(...)` call — origin metadata, never synthesis — so
            # they are used verbatim: no `__nocor__` resolution applies, not
            # even to a literally suffix-bearing member. The binding must still
            # be explicit: without this the block below reads an undefined (or
            # stale) `raw_group` from the ordinary branch.
            raw_group = group
            by = nothing
            levels = collect(mm_entry.const_.levels)
            n_groups = _ranef_data_int(data, mm_entry.const_.n_groups_key,
                                       d.target, fam)
        else
            parsed = _ranef_group_of_idx(idx_key)
            isnothing(parsed) && error(
                "BRM prediction: cannot read a grouping factor out of group index ",
                "key `$(idx_key)` for `$(d.target)`.")
            group, by = parsed
            idx_val = _ranef_data_vec(data, idx_key, d.target, fam)
            # The `:group_index` record holds the level labels the index was
            # coded through, in order: fitted from the column at fit time, and
            # on a frozen replay the fitted set even when the replay rows carry
            # only some of them (a `resample_groups` factor records labels
            # fitted from its new rows). Stratified `gr(g, by=b)` indices carry
            # no record and re-derive their labels from the column.
            gi_entry = get(plan.preproc, idx_key, nothing)
            recorded = gi_entry isa PreprocEntry && gi_entry.kind === :group_index ?
                gi_entry.const_ : nothing
            # Origin recovery from that record is needed for synthetic
            # `__nocor__` names (any index) and for resampled Stan-expression
            # indices (any name — the coding is Stan-side). Every other shape —
            # plain, bucket, and stratified concrete indices — keeps the
            # historical direct answer.
            raw_group = if isnothing(match(_RANEF_NOCOR_RE, String(group))) &&
                    !(idx_val isa StanBlocks.StanExpr)
                group
            else
                isnothing(recorded) && error(
                    "BRM prediction: `$(d.target) ~ $(fam)(…)` group index `$(idx_key)` has no ",
                    "`:group_index` preprocessing record; its grouping origin cannot be recovered.")
                _ranef_raw_group(group, brmi, idx_val, recorded.levels)
            end
            raw = column_data(brmi, raw_group)
            isnothing(raw) && error(
                "BRM prediction: grouping factor `$raw_group` (from `$(idx_key)`) is ",
                "neither a data column nor a data-only assignment of this model.")
            levels = collect(isnothing(recorded) ? _brm_fit_levels(raw) : recorded.levels)
            if idx_val isa StanBlocks.StanExpr
                # RESAMPLE target: `resample_groups` marked this factor's index
                # with `maybecv(...)`, so it is a Stan-side expression (not a data
                # vector) and the block's standardised draws were flipped to
                # generated quantities. Its group count is NOT recoverable by
                # iterating the expression — read it off the `:group_index`
                # preprocessing record required above. Actual sampled/generated
                # activity is read from the traced carrier below.
                n_groups = _ranef_data_int(data, recorded.n_groups_key,
                                           d.target, fam)
            else
                # CONTROL. `levels` are the labels the index was coded through;
                # the emitted `n_groups` is the count the Stan program was built
                # with. If those disagree, the group name derived from `idx_key`
                # is wrong (or the level coding drifted).
                sized_by_index =
                    !(haskey(d.keywords, :n_groups) && d.keywords.n_groups isa Symbol) ||
                    d.keywords.n_groups === Symbol(d.target, :_n_g) ||
                    endswith(String(d.keywords.n_groups), "_n_g")
                n_groups = if sized_by_index
                    # cv-contagious sizing uses a Stan-side local, not a data
                    # key: the block holds one column per code up to the largest
                    # its rows carry, so it addresses that prefix of the
                    # recorded labels (a replay may carry only some levels).
                    n = maximum(idx_val)
                    !isnothing(recorded) && n <= length(levels) &&
                        (levels = levels[1:n])
                    n
                else
                    _ranef_data_int(data, d.keywords.n_groups, d.target, fam)
                end
            end
        end
        length(levels) == n_groups || error(
            "BRM prediction: grouping factor `$raw_group` has $(length(levels)) ",
            "training levels but block `$(d.target)` was emitted with ",
            "n_groups = $n_groups. The block cannot be addressed by level.")
        n_terms = if haskey(d.keywords, :n_terms) && d.keywords.n_terms isa Symbol
            _ranef_data_int(data, d.keywords.n_terms, d.target, fam)
        else
            1
        end
        z = Symbol(d.target, :_, spec.z)
        if isnothing(output_kinds)
            output_kinds = _ranef_output_kinds(plan, stan)
        end
        kind = get(output_kinds, z, nothing)
        kind in (:parameter, :generated_quantity) || error(
            "BRM prediction: effect carrier `$z` for block `$(d.target)` has ",
            "descriptor kind `$kind`; expected a sampled parameter or generated ",
            "quantity. The random-effect emission table and traced model disagree.")
        push!(seen, d.target)
        binding = get(plan.bindings, d.target, nothing)
        population = !isnothing(binding) && get(binding, :population, false) === true
        # An `|ID|` `mm(...)` block's binding names its ID; an ID-less one,
        # `b_<predictor>_<suffix>`, has none to parse.
        id = d.target in group_blocks ? nothing :
            raw_group isa Tuple ? (isnothing(binding) ? nothing : get(binding, :id, nothing)) :
            _ranef_id_of_binding(d.target, raw_group, by)
        push!(out, RanefBlock(d.target, fam, raw_group, id, by,
                              levels, n_terms, n_groups,
                              z, spec.noncentered, kind === :generated_quantity,
                              population))
    end
    out
end

_traced_output_kinds(model) =
    _output_kinds(Base.invokelatest(StanBlocks.stan_descriptor, model.model))

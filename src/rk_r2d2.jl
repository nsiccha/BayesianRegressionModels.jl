# Random-effect R2D2M2 emission consumes the same resolved allocation as Stan.
# Only the target-language emission differs: every budget, reference, empirical
# variance and derived scale is an explicit ordinary RKPPL graph quantity.
function _rk_ast_r2d2m2_scale!(definitions, taken, reference, phi, r2, share,
        variance=1.0)
    _rk_ast_statistical_call!(definitions, taken, :brm_r2d2m2_scale,
        reference, phi, r2, share, variance; kernel=true)
end

# The column variances read the columns' fit-role twins, as a flat budget's do
# (`_rk_ast_fitted_variance!`), so a frozen replay keeps the fit's.
function _rk_ast_r2d2m2_population!(definitions, statements, taken, predictors, joint,
        references, phi, r2, population_priors, fitted, fit_sources)
    column_variance(stem, term, position) = let source = _rk_fit_of(fit_sources, only(term.columns))
        column = position === nothing ? source :
            _rk_ast_fitted_input!(fitted, _rk_ast_factor_indicator!(definitions, statements,
                taken, stem, term, position; column=source), source)
        _rk_ast_fitted_variance!(definitions, statements, taken, fitted, column)
    end
    for (target, allocation) in joint.predictors
        predictor = only(p for p in predictors if p.name === target)
        reference = references[allocation.ref_index]
        design_scales = Dict{Symbol,Vector{Union{Nothing,Symbol}}}()
        for (index, label) in enumerate(allocation.labels)
            share = allocation.share_idx[index]
            share == 0 && continue
            term = only(t for t in predictor.terms if _rk_r2d2_label(t) === label ||
                (haskey(t.options, :labels) && label in t.options.labels))
            position = term.kind === :factor ?
                only(findall(==(label), term.options.labels)) : nothing
            stem = string(target, "_", label, "_r2d2")
            # The monotonic component divides by its own contrast's SD
            # after it draws the increments. Pass the allocated scale here.
            variance = term.kind === :monotonic ? 1.0 : column_variance(stem, term, position)
            scale = _rk_ast_fresh_name(string(target, "_", label, "_r2d2_scale"), taken)
            push!(statements, Expr(:(=), scale,
                _rk_ast_r2d2m2_scale!(definitions, taken, reference, phi, r2, share, variance)))
            if position === nothing
                population_priors[(target, term.addressee)] = (:Normal, (0.0, scale))
            else
                scales = get!(design_scales, term.addressee) do
                    Union{Nothing,Symbol}[nothing for _ in term.options.labels]
                end
                scales[position] = scale
            end
        end
        for (address, scales) in design_scales
            any(isnothing, scales) && error(
                "RK backend: R2D2 allocation omits a factor design column")
            population_priors[(target, address)] = (:Normal, (0.0, Expr(:vect, scales...)))
        end
        for contrast in allocation.cats
            contrast.n_contrasts == 0 && continue
            term = only(t for t in predictor.terms if t.kind === :factor &&
                _rk_r2d2_contrast_label(contrast) in t.options.labels)
            length(term.options.labels) == contrast.n_contrasts || error(
                "RK backend: R2D2 contrast order differs from the shared allocation")
            scales = Symbol[]
            for index in eachindex(term.options.labels)
                stem = string(target, "_", contrast.address, "_r2d2_", index)
                variance = column_variance(stem, term, index)
                scale = _rk_ast_fresh_name(string(stem, "_scale"), taken)
                push!(statements, Expr(:(=), scale,
                    _rk_ast_r2d2m2_scale!(definitions, taken, reference, phi, r2,
                        contrast.phi_start + index, variance)))
                push!(scales, scale)
            end
            population_priors[(target, term.addressee)] =
                (:Normal, (0.0, Expr(:vect, scales...)))
        end
    end
end

# A whole-predictor allocation leaves exactly one residual scale per
# predictor. Match SBBRMI's all-or-nothing rule for shared blocks and
# never discard an explicitly stated group law in favour of that scale.
function _rk_check_residual_buckets(buckets, priors)
    allocated = Set(p.predictor for p in priors)
    for bucket in buckets
        targets = [m.predictor for m in bucket.margins]
        any(in(allocated), targets) || continue
        owner = "RK backend: group `$(bucket.group)` under whole-predictor `r2d2`"
        all(in(allocated), targets) || error(
            "$owner requires all-or-nothing allocation. Give each predictor " *
            "in the shared block its own `effect(..., :) ~ r2d2(...)` or none.")
        allunique(targets) && (bucket.id !== nothing ||
            only(bucket.margins).coefficient === :Intercept) || error(
            "$owner requires a single residual margin per predictor " *
            "(an intercept for a plain group). Splitting the residual " *
            "variance across slopes needs another allocation.")
        any(!isnothing, bucket.sd_priors) && error(
            "$owner derives its scales. Drop the direct `sd(...)` statement.")
        isnothing(bucket.dist) && isnothing(bucket.known_cor) &&
            isnothing(bucket.level_cor) && isnothing(bucket.completes) || error(
            "$owner requires a Gaussian block with independent levels and " *
            "no fixed correlation or completion.")
    end
end

function _rk_ast_residual_scales!(statements, bucket, tau, r2d2s)
    specs = map(bucket.margins) do margin
        p = r2d2s[margin.predictor]
        (; reference=p.tau, r2=p.r2)
    end
    scales = [:($(s.reference) * sqrt(1.0 - $(s.r2))) for s in specs]
    push!(statements, Expr(:(=), tau, Expr(:vect, scales...)))
    Tuple(specs)
end

# Budget names follow SBBRMI's `<draws>_r2d2_<group>_R2` / `_phi` spelling;
# `tau` names the derived scale vector the group component receives. Returns
# each margin's scale as adaptive centring and the coordinate transport read it:
# `(; reference, r2, phi, entry, n, sampled_reference)` for
# `reference * sqrt(phi[entry] * r2 / (1 - r2))` over an `n`-entry share simplex,
# with `sampled_reference` when this block samples the reference itself, or
# `(; free)` for a margin's own sampled scale.
function _rk_ast_ranef_r2d2!(definitions, statements, bucket, tau, bindings, taken,
        predictors, population_priors, fitted, fit_sources; stem_base=tau)
    decomposition = bucket.decomposition
    scales = Any[nothing for _ in bucket.margins]
    specs = Any[nothing for _ in bucket.margins]
    for (index, group) in enumerate(decomposition.groups)
        stem = string(stem_base, "_r2d2_", index)
        r2 = _rk_ast_fresh_name(string(stem, "_R2"), taken)
        phi = _rk_ast_fresh_name(string(stem, "_phi"), taken)
        prior = _rk_ast_declared_prior(group.r2_prior, bindings, taken)
        push!(statements, Expr(:call, :~, r2,
            Expr(:call, :restricted, prior, 0.0, 1.0)))
        n = length(group.indices) + group.n_extra
        push!(statements, Expr(:call, :~, phi,
            Expr(:call, :Dirichlet, Expr(:vect, fill(group.alpha, n)...))))
        references = Dict{Int,Any}()
        for (local_index, margin) in enumerate(group.indices)
            reference = group.references[local_index]
            sampled_reference = reference === nothing
            if sampled_reference
                reference = _rk_ast_fresh_name(string(stem, "_ref_", margin), taken)
                push!(statements, Expr(:call, :~, reference,
                    _rk_ast_positive_prior(nothing, bindings, taken)))
            end
            references[margin] = reference
            scale = _rk_ast_fresh_name(string(stem, "_sd_", margin), taken)
            push!(statements, Expr(:(=), scale,
                _rk_ast_r2d2m2_scale!(definitions, taken, reference, phi, r2, local_index)))
            scales[margin] = scale
            specs[margin] = (; reference, r2, phi, entry=local_index, n,
                sampled_reference)
        end
        decomposition.joint === nothing ||
            _rk_ast_r2d2m2_population!(definitions, statements, taken, predictors,
                decomposition.joint, references, phi, r2, population_priors, fitted,
                fit_sources)
    end
    # Partial ICC allocations retain a sampled Normal kernel on each
    # unclaimed positive scale; no unused SD parameters are introduced.
    for margin in eachindex(scales)
        scales[margin] === nothing || continue
        free = _rk_ast_fresh_name(string(stem_base, "_r2d2_free_tau_", margin), taken)
        push!(statements, Expr(:call, :~, free,
            _rk_ast_positive_prior(nothing, bindings, taken)))
        scales[margin] = free
        specs[margin] = (; free)
    end
    push!(statements, Expr(:(=), tau, Expr(:vect, scales...)))
    Tuple(specs)
end

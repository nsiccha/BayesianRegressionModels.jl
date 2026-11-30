# Conditioned draw of the selected intercept's standardized coordinate. A Normal
# reading has a closed-form Gaussian conditional; a count reading draws from its
# exact log-concave conditional by rejection (`brm_count_conditional_rng`).
function _sb_condition_statement(stmt, site, response)
    # Use the actual configured family, preserving its fitted scale prior,
    # name, constraint and any inputs. Only its standardized draw changes.
    call = stmt.args[3]
    base = site.simple ? ranef_intercept : call.args[1]
    z, scale = site.simple ? (:xi, :(exp(log_scale))) : (:z_flat, :(tau[1]))
    stmts = Any[]
    drew = false
    for s in base.model.args
        if Meta.isexpr(s, :call, 3) && s.args[1] === :~ && s.args[2] === z
            drew = true
            if site.kind === :normal
                push!(stmts, :(conditional_moments = $brm_intercept_posterior(
                    measurement_residual, measurement_noise, group_idx, $scale, n_groups)))
                push!(stmts, :($z ~ normal(conditional_moments[:, 1], conditional_moments[:, 2]; n=n_groups)))
            else
                push!(stmts, :($z = $brm_count_conditional_rng(measurement_count,
                    measurement_offset, measurement_log_shape, group_idx, $scale, n_groups,
                    measurement_family)))
            end
        else
            push!(stmts, s)
        end
    end
    drew || error("conditional replay: expected standardized draw `$z` in the selected intercept")
    model = _sb_slic(Expr(:block, stmts...), base.data, base.mod, base.observations)
    kwargs = only(call.args[2:end])
    rows = :(rep_vector(0., num_elements($response)))
    extra = if site.kind === :normal
        (Expr(:kw, :measurement_residual, :($response .- $(site.profile))),
         Expr(:kw, :measurement_noise, :($(site.noise) .+ $rows)))
    else
        log_shape = isnothing(site.shape) ? rows : :(log($(site.shape)) .+ $rows)
        (Expr(:kw, :measurement_count, response),
         Expr(:kw, :measurement_offset, :($(site.profile) .+ $rows)),
         Expr(:kw, :measurement_log_shape, log_shape),
         Expr(:kw, :measurement_family, site.code))
    end
    args = Expr(:parameters, kwargs.args..., extra...)
    Expr(:call, :~, stmt.args[2], Expr(:call, model, args))
end

function _sb_condition_groups(sb, conditions, redraw)
    body = copy(sb.model.model.args)
    bindings = copy(sb.bindings)
    producers = Dict{Symbol,Int}()
    for (i, stmt) in enumerate(body)
        lhs = Meta.isexpr(stmt, :(=), 2) ? stmt.args[1] :
              Meta.isexpr(stmt, :call, 3) && stmt.args[1] === :~ ? stmt.args[2] : nothing
        target = _sb_bound_name(lhs)
        isnothing(target) || haskey(sb.data, target) || (producers[target] = i)
    end
    declarations = _sb_plan_declarations(sb.model.model, sb.data, sb.parent, sb.model.mod)
    changed = BitSet()
    for (group, response) in pairs(conditions)
        site = _sb_condition_site(sb, body, producers, declarations, group, response)
        key = site.block.target
        i = producers[key]
        body[i] = _sb_condition_statement(body[i], site, response)
        push!(changed, i)
        bindings[key] = merge(bindings[key], (; family=site.family, condition_response=response,
                                               condition_reading=site.kind,
                                               redraw_groups=Tuple(redraw)))
    end
    # Statements drawing a redrawn grouping's levels from their prior.
    redrawn = Dict{Int,Symbol}()
    for d in declarations
        entry = get(sb.preproc, get(d.keywords, :group_idx, nothing), nothing)
        d.role === :prior && entry isa PreprocEntry && entry.raw_ref in redraw &&
            haskey(producers, d.target) && (redrawn[producers[d.target]] = entry.raw_ref)
    end
    ordered = _sb_condition_order(body, producers, changed, redrawn)
    model = _sb_slic(ordered, sb.data, sb.model.mod, sb.model.observations)
    SBBRMI(sb.parent, model, sb.data, sb.preproc, copy(sb.held_out), bindings, sb.source)
end

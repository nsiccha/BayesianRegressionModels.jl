# Moved from src/condition_groups.jl: the definitions that use StanBlocks.

# Exact replay of an independent Gaussian intercept observed additively through
# a Normal response. Work in the standardized coordinate used by draw transport.
StanBlocks.@deffun begin
    brm_intercept_posterior(residual::vector[n], noise::vector[n], index::int[n],
                            scale::real, groups::int)::matrix[groups, 2] = begin
        moments = rep_matrix(0., groups, 2)
        for g in 1:groups
            moments[g, 2] = 1.
        end
        for i in 1:n
            if !(noise[i] > 0.)
                reject("condition_groups requires a positive Normal measurement SD")
            end
            g = index[i]
            sd = moments[g, 2]
            marginal_sd = hypot(scale * sd, noise[i])
            gain = sd * (scale * sd / marginal_sd)
            moments[g, 1] += gain * ((residual[i] - scale * moments[g, 1]) / marginal_sd)
            moments[g, 2] = sd * (noise[i] / marginal_sd)
        end
        moments
    end
end

function _sb_condition_statement(stmt, simple, response, profile, noise)
    # Use the actual configured family, preserving its fitted scale prior,
    # name, constraint and any inputs. Only its standardized draw changes.
    call = stmt.args[3]
    base = simple ? ranef_intercept : call.args[1]
    z, scale = simple ? (:xi, :(exp(log_scale))) : (:z_flat, :(tau[1]))
    stmts = Any[]
    drew = false
    for s in base.model.args
        if Meta.isexpr(s, :call, 3) && s.args[1] === :~ && s.args[2] === z
            drew = true
            push!(stmts, :(conditional_moments = $brm_intercept_posterior(
                measurement_residual, measurement_noise, group_idx, $scale, n_groups)))
            push!(stmts, :($z ~ normal(conditional_moments[:, 1], conditional_moments[:, 2]; n=n_groups)))
        else
            push!(stmts, s)
        end
    end
    drew || error("conditional replay: expected standardized draw `$z` in the selected intercept")
    model = _sb_slic(Expr(:block, stmts...), base.data, base.mod, base.observations)
    kwargs = only(call.args[2:end])
    args = Expr(:parameters, kwargs.args...,
                Expr(:kw, :measurement_residual, :($response .- $profile)),
                Expr(:kw, :measurement_noise, :($noise .+ rep_vector(0., num_elements($response)))))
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
        body[i] = _sb_condition_statement(body[i], site.simple, response, site.profile, site.noise)
        push!(changed, i)
        bindings[key] = merge(bindings[key], (; family=site.family, condition_response=response, redraw_groups=Tuple(redraw)))
    end
    ordered = _sb_condition_order(body, producers, changed)
    model = _sb_slic(ordered, sb.data, sb.model.mod, sb.model.observations)
    SBBRMI(sb.parent, model, sb.data, sb.preproc, copy(sb.held_out), bindings, sb.source)
end

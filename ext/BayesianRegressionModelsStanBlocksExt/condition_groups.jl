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

# Exact replay of an intercept observed through a count with a log link. The
# conditional of its standardized coordinate is log-concave but not Gaussian.
StanBlocks.@deffun begin
    # The level-dependent part of one reading's log likelihood at log mean `eta`,
    # with its first two derivatives in `eta` (constants in eta dropped).
    brm_count_reading_terms(y::int, eta::real, logphi::real, family::int)::vector[3] = begin
        out::vector[3]
        if family == 1
            mu = exp(eta)
            out[1] = y * eta - mu
            out[2] = y - mu
            out[3] = -mu
        else
            phi = exp(logphi)
            p = inv_logit(eta - logphi)
            out[1] = y * eta - (y + phi) * log_sum_exp(logphi, eta)
            out[2] = y - (y + phi) * p
            out[3] = -(y + phi) * p * (1. - p)
        end
        out
    end
    # Log density (up to a constant), slope and curvature of every level's
    # conditional at the standardized points `x`.
    brm_count_conditional_state(x::vector[groups], y::int[n], shift::vector[n],
                                logphi::vector[n], index::int[n], scale::real,
                                family::int)::matrix[groups, 3] = begin
        out = rep_matrix(0., groups, 3)
        for g in 1:groups
            out[g, 1] = -0.5 * x[g] * x[g]
            out[g, 2] = -x[g]
            out[g, 3] = -1.
        end
        for i in 1:n
            g = index[i]
            t = brm_count_reading_terms(y[i], shift[i] + scale * x[g], logphi[i], family)
            out[g, 1] += t[1]
            out[g, 2] += scale * t[2]
            out[g, 3] += scale * scale * t[3]
        end
        out
    end
end

StanBlocks.@deffun begin
    # One exact draw per level from its log-concave conditional: Newton mode,
    # tangents where the log density has dropped by about 1 on either side and
    # at the mode, then rejection from the piecewise-exponential hull. The hull
    # bounds the density for any tangent points of a concave log density, so the
    # draw is exact however accurately the points were located.
    brm_count_conditional_rng(y::int[n], shift::vector[n], logphi::vector[n], index::int[n],
                              scale::real, groups::int, family::int)::vector[groups] = begin
        m = rep_vector(0., groups)
        s = brm_count_conditional_state(m, y, shift, logphi, index, scale, family)
        for it in 1:200
            delta = -s[:, 2] ./ s[:, 3]
            if max(abs(delta)) < 1e-10
                break
            end
            trial = m + delta
            st = brm_count_conditional_state(trial, y, shift, logphi, index, scale, family)
            for k in 1:60
                worse = 0
                for g in 1:groups
                    if !(st[g, 1] >= s[g, 1] - 1e-12 * (1. + abs(s[g, 1])))
                        delta[g] = 0.5 * delta[g]
                        trial[g] = m[g] + delta[g]
                        worse = 1
                    end
                end
                if worse == 0
                    break
                end
                st = brm_count_conditional_state(trial, y, shift, logphi, index, scale, family)
            end
            m = trial
            s = st
        end
        width = 1. ./ sqrt(-s[:, 3])
        lo = m - 1.5 * width
        hi = m + 1.5 * width
        for it in 1:12
            sl = brm_count_conditional_state(lo, y, shift, logphi, index, scale, family)
            sh = brm_count_conditional_state(hi, y, shift, logphi, index, scale, family)
            for g in 1:groups
                if sl[g, 2] > 0.
                    lo[g] = fmax(lo[g] - (sl[g, 1] - s[g, 1] + 1.) / sl[g, 2], lo[g] - 4. * width[g])
                else
                    lo[g] = lo[g] - width[g]
                end
                if sh[g, 2] < 0.
                    hi[g] = fmin(hi[g] - (sh[g, 1] - s[g, 1] + 1.) / sh[g, 2], hi[g] + 4. * width[g])
                else
                    hi[g] = hi[g] + width[g]
                end
            end
        end
        sl = brm_count_conditional_state(lo, y, shift, logphi, index, scale, family)
        sh = brm_count_conditional_state(hi, y, shift, logphi, index, scale, family)
        z1::vector[groups]
        z2::vector[groups]
        u1::vector[groups]
        u2::vector[groups]
        w::matrix[groups, 3]
        for g in 1:groups
            if !(sl[g, 2] > 0. && sh[g, 2] < 0. && is_inf(sl[g, 1]) == 0 && is_inf(sh[g, 1]) == 0)
                reject("condition_groups: could not bracket the conditional mode of level ", g)
            end
            z1[g] = (s[g, 1] - s[g, 2] * m[g] - sl[g, 1] + sl[g, 2] * lo[g]) / (sl[g, 2] - s[g, 2])
            z2[g] = (sh[g, 1] - sh[g, 2] * hi[g] - s[g, 1] + s[g, 2] * m[g]) / (s[g, 2] - sh[g, 2])
            u1[g] = s[g, 1] + s[g, 2] * (z1[g] - m[g])
            u2[g] = s[g, 1] + s[g, 2] * (z2[g] - m[g])
            c = fmax(u1[g], u2[g])
            w[g, 1] = exp(u1[g] - c) / sl[g, 2]
            if abs(s[g, 2] * (z2[g] - z1[g])) < 1e-8
                w[g, 2] = exp(u1[g] - c) * (z2[g] - z1[g])
            else
                w[g, 2] = (exp(u2[g] - c) - exp(u1[g] - c)) / s[g, 2]
            end
            w[g, 3] = exp(u2[g] - c) / (-sh[g, 2])
        end
        out = m
        done = rep_array(0, groups)
        remaining = groups
        rounds = 0
        while remaining > 0
            rounds += 1
            if rounds > 1000
                reject("condition_groups: no draw accepted after 1000 proposals")
            end
            prop = out
            for g in 1:groups
                if done[g] == 0
                    v = uniform_rng(0., 1.) * (w[g, 1] + w[g, 2] + w[g, 3])
                    if v < w[g, 1]
                        prop[g] = z1[g] + log(uniform_rng(0., 1.)) / sl[g, 2]
                    elseif v < w[g, 1] + w[g, 2]
                        d = z2[g] - z1[g]
                        if abs(s[g, 2] * d) < 1e-8
                            prop[g] = z1[g] + uniform_rng(0., 1.) * d
                        else
                            prop[g] = z1[g] + log1p(uniform_rng(0., 1.) * expm1(s[g, 2] * d)) / s[g, 2]
                        end
                    else
                        prop[g] = z2[g] + log(uniform_rng(0., 1.)) / sh[g, 2]
                    end
                end
            end
            sp = brm_count_conditional_state(prop, y, shift, logphi, index, scale, family)
            for g in 1:groups
                if done[g] == 0
                    x = prop[g]
                    hull = fmin(fmin(sl[g, 1] + sl[g, 2] * (x - lo[g]), s[g, 1] + s[g, 2] * (x - m[g])),
                                sh[g, 1] + sh[g, 2] * (x - hi[g]))
                    if log(uniform_rng(0., 1.)) <= sp[g, 1] - hull
                        out[g] = x
                        done[g] = 1
                        remaining -= 1
                    end
                end
            end
        end
        out
    end
end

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
                    measurement_shift, measurement_log_shape, group_idx, $scale, n_groups,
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
         Expr(:kw, :measurement_shift, :($(site.profile) .+ $rows)),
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

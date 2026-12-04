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
# These are the Stan port of src/conditional_levels.jl, which defines the
# arguments and is the reference the tests compare with.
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
    # The entries of `index` (levels `1:groups`) grouped by level, a counting
    # sort: level `g`'s entries are `brm_level_rows(...)[starts[g]:stops[g]]`.
    brm_level_starts(index::int[n], groups::int)::int[groups] = begin
        counts = rep_array(0, groups)
        for i in 1:n
            counts[index[i]] += 1
        end
        starts = rep_array(1, groups)
        for g in 2:groups
            starts[g] = starts[g - 1] + counts[g - 1]
        end
        starts
    end
    brm_level_stops(index::int[n], groups::int)::int[groups] = begin
        starts = brm_level_starts(index, groups)
        stops = rep_array(n, groups)
        for g in 1:(groups - 1)
            stops[g] = starts[g + 1] - 1
        end
        stops
    end
    brm_level_rows(index::int[n], groups::int)::int[n] = begin
        fill_at = brm_level_starts(index, groups)
        level_rows = rep_array(0, n)
        for i in 1:n
            level_rows[fill_at[index[i]]] = i
            fill_at[index[i]] += 1
        end
        level_rows
    end
    # The summed reading terms of level_rows `level_rows[lo:hi]` at log means `shift + r`.
    brm_count_rows(lo::int, hi::int, level_rows::int[n], y::int[n], shift::vector[n],
                   logphi::vector[n], family::int, r::real)::vector[3] = begin
        out = rep_vector(0., 3)
        for q in lo:hi
            i = level_rows[q]
            out += brm_count_reading_terms(y[i], shift[i] + r, logphi[i], family)
        end
        out
    end
    # Log density (up to a constant), slope and curvature of one level's
    # conditional at its standardized point `x`, its level_rows shifted further by `r`.
    brm_count_level_state(x::real, lo::int, hi::int, level_rows::int[n], y::int[n], shift::vector[n],
                          logphi::vector[n], scale::real, family::int, r::real)::vector[3] = begin
        t = brm_count_rows(lo, hi, level_rows, y, shift, logphi, family, r + scale * x)
        out::vector[3]
        out[1] = t[1] - 0.5 * x * x
        out[2] = scale * t[2] - x
        out[3] = scale * scale * t[3] - 1.
        out
    end
    # That conditional's mode by Newton steps, halved until the log density does
    # not fall: the mode, then its state.
    brm_count_level_mode(lo::int, hi::int, level_rows::int[n], y::int[n], shift::vector[n],
                         logphi::vector[n], scale::real, family::int, r::real)::vector[4] = begin
        m = 0.
        s = brm_count_level_state(m, lo, hi, level_rows, y, shift, logphi, scale, family, r)
        for it in 1:200
            delta = -s[2] / s[3]
            if abs(delta) < 1e-12
                break
            end
            trial = m + delta
            st = brm_count_level_state(trial, lo, hi, level_rows, y, shift, logphi, scale, family, r)
            for k in 1:60
                if st[1] >= s[1] - 1e-12 * (1. + abs(s[1]))
                    break
                end
                delta = 0.5 * delta
                trial = m + delta
                st = brm_count_level_state(trial, lo, hi, level_rows, y, shift, logphi, scale, family, r)
            end
            m = trial
            s = st
        end
        append_row(m, s)
    end
    # Gauss–Hermite nodes and log weights for the integral of `exp(-t^2) f(t)`
    # (Golub–Welsch).
    brm_gauss_hermite(q::int)::matrix[q, 2] = begin
        J = rep_matrix(0., q, q)
        for k in 1:(q - 1)
            J[k, k + 1] = sqrt(0.5 * k)
            J[k + 1, k] = sqrt(0.5 * k)
        end
        V = eigenvectors_sym(J)
        out::matrix[q, 2]
        out[:, 1] = eigenvalues_sym(J)
        for j in 1:q
            out[j, 2] = 0.5 * log(pi) + 2. * log(abs(V[1, j]))
        end
        out
    end
    # Log of one level's likelihood integrated over its standardized intercept,
    # with its first two derivatives in the shift `r`, by Gauss–Hermite
    # quadrature about the integrand's mode (`_brm_count_integrated`).
    brm_count_integrated(r::real, lo::int, hi::int, level_rows::int[n], y::int[n], shift::vector[n],
                         logphi::vector[n], scale::real, family::int,
                         gh::matrix[q, 2])::vector[3] = begin
        ms = brm_count_level_mode(lo, hi, level_rows, y, shift, logphi, scale, family, r)
        width = sqrt(2. / -ms[4])
        terms::vector[q]
        score::vector[q]
        curvature::vector[q]
        for j in 1:q
            x = ms[1] + width * gh[j, 1]
            t = brm_count_rows(lo, hi, level_rows, y, shift, logphi, family, r + scale * x)
            terms[j] = gh[j, 2] + gh[j, 1] * gh[j, 1] - 0.5 * x * x + t[1]
            score[j] = t[2]
            curvature[j] = t[3]
        end
        total = log_sum_exp(terms)
        w = exp(terms - total)
        mean_score = dot_product(w, score)
        out::vector[3]
        out[1] = total + log(width) - 0.5 * log(2. * pi)
        out[2] = mean_score
        out[3] = dot_product(w, curvature) + dot_product(w, score .* score) - mean_score * mean_score
        out
    end
    # Log density, slope and curvature at `z` of one redrawn level's marginal:
    # its prior times each conditioned level in it (`members[lo:hi]`)
    # integrated over its own intercept.
    brm_joint_outer_state(z::real, lo::int, hi::int, members::int[groups], starts::int[groups],
                          stops::int[groups], level_rows::int[n], y::int[n], shift::vector[n],
                          logphi::vector[n], scale::real, family::int, outer_scale::real,
                          gh::matrix[q, 2])::vector[3] = begin
        out::vector[3]
        out[1] = -0.5 * z * z
        out[2] = -z
        out[3] = -1.
        for k in lo:hi
            j = members[k]
            if stops[j] >= starts[j]
                l = brm_count_integrated(outer_scale * z, starts[j], stops[j], level_rows, y, shift,
                                         logphi, scale, family, gh)
                out[1] += l[1]
                out[2] += outer_scale * l[2]
                out[3] += outer_scale * outer_scale * l[3]
            end
        end
        out
    end
    # `kind` 0: one conditioned level's conditional (level_rows `level_rows[lo:hi]`);
    # `kind` 1: one redrawn level's marginal (conditioned levels `members[lo:hi]`).
    brm_condition_state(kind::int, x::real, lo::int, hi::int, members::int[groups],
                        starts::int[groups], stops::int[groups], level_rows::int[n], y::int[n],
                        shift::vector[n], logphi::vector[n], scale::real, family::int,
                        outer_scale::real, gh::matrix[q, 2])::vector[3] = begin
        out::vector[3]
        if kind == 0
            out = brm_count_level_state(x, lo, hi, level_rows, y, shift, logphi, scale, family, 0.)
        else
            out = brm_joint_outer_state(x, lo, hi, members, starts, stops, level_rows, y, shift,
                                        logphi, scale, family, outer_scale, gh)
        end
        out
    end
end

StanBlocks.@deffun begin
    # One exact draw from the log-concave density `brm_condition_state` gives:
    # Newton mode, tangents where the log density has dropped by about 1 on
    # either side and at the mode, then rejection from the piecewise-exponential
    # hull. The hull bounds the density for any tangent points of a concave log
    # density, so the draw is exact however accurately the points were located.
    brm_log_concave_rng(kind::int, label::int, lo::int, hi::int, members::int[groups],
                        starts::int[groups], stops::int[groups], level_rows::int[n], y::int[n],
                        shift::vector[n], logphi::vector[n], scale::real, family::int,
                        outer_scale::real, gh::matrix[q, 2])::real = begin
        m = 0.
        s = brm_condition_state(kind, m, lo, hi, members, starts, stops, level_rows, y, shift, logphi,
                                scale, family, outer_scale, gh)
        for it in 1:200
            delta = -s[2] / s[3]
            if abs(delta) < 1e-10
                break
            end
            trial = m + delta
            st = brm_condition_state(kind, trial, lo, hi, members, starts, stops, level_rows, y, shift,
                                     logphi, scale, family, outer_scale, gh)
            for k in 1:60
                if st[1] >= s[1] - 1e-12 * (1. + abs(s[1]))
                    break
                end
                delta = 0.5 * delta
                trial = m + delta
                st = brm_condition_state(kind, trial, lo, hi, members, starts, stops, level_rows, y,
                                         shift, logphi, scale, family, outer_scale, gh)
            end
            m = trial
            s = st
        end
        width = 1. / sqrt(-s[3])
        left = m - 1.5 * width
        right = m + 1.5 * width
        for it in 1:12
            sl = brm_condition_state(kind, left, lo, hi, members, starts, stops, level_rows, y, shift,
                                     logphi, scale, family, outer_scale, gh)
            sh = brm_condition_state(kind, right, lo, hi, members, starts, stops, level_rows, y, shift,
                                     logphi, scale, family, outer_scale, gh)
            if sl[2] > 0.
                left = fmax(left - (sl[1] - s[1] + 1.) / sl[2], left - 4. * width)
            else
                left = left - width
            end
            if sh[2] < 0.
                right = fmin(right - (sh[1] - s[1] + 1.) / sh[2], right + 4. * width)
            else
                right = right + width
            end
        end
        sl = brm_condition_state(kind, left, lo, hi, members, starts, stops, level_rows, y, shift,
                                 logphi, scale, family, outer_scale, gh)
        sh = brm_condition_state(kind, right, lo, hi, members, starts, stops, level_rows, y, shift,
                                 logphi, scale, family, outer_scale, gh)
        if !(sl[2] > 0. && sh[2] < 0. && is_inf(sl[1]) == 0 && is_inf(sh[1]) == 0)
            reject("condition_groups: could not bracket the conditional mode of level ", label)
        end
        z1 = (s[1] - s[2] * m - sl[1] + sl[2] * left) / (sl[2] - s[2])
        z2 = (sh[1] - sh[2] * right - s[1] + s[2] * m) / (s[2] - sh[2])
        u1 = s[1] + s[2] * (z1 - m)
        u2 = s[1] + s[2] * (z2 - m)
        c = fmax(u1, u2)
        d = z2 - z1
        flat = 0
        if abs(s[2] * d) < 1e-8
            flat = 1
        end
        w1 = exp(u1 - c) / sl[2]
        w2 = 0.
        if flat == 1
            w2 = exp(u1 - c) * d
        else
            w2 = (exp(u2 - c) - exp(u1 - c)) / s[2]
        end
        w3 = exp(u2 - c) / (-sh[2])
        out = m
        accepted = 0
        for attempt in 1:1000
            v = uniform_rng(0., 1.) * (w1 + w2 + w3)
            x = 0.
            if v < w1
                x = z1 + log(uniform_rng(0., 1.)) / sl[2]
            elseif v < w1 + w2
                if flat == 1
                    x = z1 + uniform_rng(0., 1.) * d
                else
                    x = z1 + log1p(uniform_rng(0., 1.) * expm1(s[2] * d)) / s[2]
                end
            else
                x = z2 + log(uniform_rng(0., 1.)) / sh[2]
            end
            hull = fmin(fmin(sl[1] + sl[2] * (x - left), s[1] + s[2] * (x - m)),
                        sh[1] + sh[2] * (x - right))
            sp = brm_condition_state(kind, x, lo, hi, members, starts, stops, level_rows, y, shift,
                                     logphi, scale, family, outer_scale, gh)
            if log(uniform_rng(0., 1.)) <= sp[1] - hull
                out = x
                accepted = 1
                break
            end
        end
        if accepted == 0
            reject("condition_groups: no draw of level ", label, " accepted after 1000 proposals")
        end
        out
    end
    # One exact draw per level from its log-concave conditional given its count
    # readings (`_brm_conditional_levels`).
    brm_count_conditional_rng(y::int[n], shift::vector[n], logphi::vector[n], index::int[n],
                              scale::real, groups::int, family::int)::vector[groups] = begin
        starts = brm_level_starts(index, groups)
        stops = brm_level_stops(index, groups)
        level_rows = brm_level_rows(index, groups)
        gh = rep_matrix(0., 1, 2)
        out::vector[groups]
        for g in 1:groups
            out[g] = brm_log_concave_rng(0, g, starts[g], stops[g], starts, starts, stops, level_rows,
                                         y, shift, logphi, scale, family, 1., gh)
        end
        out
    end
    # Which level of the redrawn grouping holds each conditioned level: the one
    # its level_rows read, the same for all of them (a level without level_rows: the first).
    brm_condition_nesting(index::int[n], outer_index::int[n], groups::int)::int[groups] = begin
        nest = rep_array(0, groups)
        for i in 1:n
            if nest[index[i]] == 0
                nest[index[i]] = outer_index[i]
            elseif nest[index[i]] != outer_index[i]
                reject("condition_groups: conditioned level ", index[i], " has readings in ",
                       "levels ", nest[index[i]], " and ", outer_index[i], " of the redrawn ",
                       "grouping, which must nest it")
            end
        end
        for g in 1:groups
            if nest[g] == 0
                nest[g] = 1
            end
        end
        nest
    end
    # A redrawn grouping's new levels drawn jointly with the conditioned levels
    # inside them, given their count readings: each from its marginal
    # (`_brm_joint_conditional_levels`). The conditioned levels are drawn given
    # these by `brm_count_conditional_rng`, in their own statement.
    brm_joint_outer_rng(y::int[n], shift::vector[n], logphi::vector[n], index::int[n],
                        scale::real, groups::int, outer_index::int[n], outer_scale::real,
                        outer_groups::int, family::int)::vector[outer_groups] = begin
        nest = brm_condition_nesting(index, outer_index, groups)
        starts = brm_level_starts(index, groups)
        stops = brm_level_stops(index, groups)
        level_rows = brm_level_rows(index, groups)
        member_starts = brm_level_starts(nest, outer_groups)
        member_stops = brm_level_stops(nest, outer_groups)
        members = brm_level_rows(nest, outer_groups)
        gh = brm_gauss_hermite(24)
        out::vector[outer_groups]
        for k in 1:outer_groups
            out[k] = brm_log_concave_rng(1, k, member_starts[k], member_stops[k], members, starts,
                                         stops, level_rows, y, shift, logphi, scale, family,
                                         outer_scale, gh)
        end
        out
    end
end

# The same joint draw given Normal readings: each redrawn level's marginal is
# Gaussian, its moments in closed form (`_brm_joint_conditional_levels`).
StanBlocks.@deffun begin
    brm_joint_outer_posterior(residual::vector[n], noise::vector[n], index::int[n], scale::real,
                              groups::int, outer_index::int[n], outer_scale::real,
                              outer_groups::int)::matrix[outer_groups, 2] = begin
        nest = brm_condition_nesting(index, outer_index, groups)
        # Each conditioned level's readings, as one Gaussian measurement.
        P = rep_vector(0., groups)
        Y = rep_vector(0., groups)
        for i in 1:n
            if !(noise[i] > 0.)
                reject("condition_groups requires a positive Normal measurement SD")
            end
            P[index[i]] += 1. / (noise[i] * noise[i])
            Y[index[i]] += residual[i] / (noise[i] * noise[i])
        end
        precision = rep_vector(1., outer_groups)
        num = rep_vector(0., outer_groups)
        for j in 1:groups
            if P[j] > 0.
                v = 1. / P[j] + scale * scale
                precision[nest[j]] += outer_scale * outer_scale / v
                num[nest[j]] += outer_scale * (Y[j] / P[j]) / v
            end
        end
        moments::matrix[outer_groups, 2]
        for k in 1:outer_groups
            moments[k, 1] = num[k] / precision[k]
            moments[k, 2] = 1. / sqrt(precision[k])
        end
        moments
    end
end

# The block statement `stmt` with its standardized draw replaced by the
# statements `draw(z, scale)` returns, and the keywords `extra` added to its
# call. `intercept` is the block (`_sb_condition_intercept`): its configured
# family, fitted scale prior, name, constraint and other inputs stay.
function _sb_condition_rewrite(stmt, intercept, draw, extra)
    call = stmt.args[3]
    base = intercept.simple ? ranef_intercept : call.args[1]
    z, scale = intercept.simple ? (:xi, :(exp(log_scale))) : (:z_flat, :(tau[1]))
    stmts = Any[]
    drew = false
    for s in base.model.args
        if Meta.isexpr(s, :call, 3) && s.args[1] === :~ && s.args[2] === z
            drew = true
            append!(stmts, draw(z, scale))
        else
            push!(stmts, s)
        end
    end
    drew || error("conditional replay: expected standardized draw `$z` in `$(stmt.args[2])`")
    model = _sb_slic(Expr(:block, stmts...), base.data, base.mod, base.observations)
    kwargs = only(call.args[2:end])
    Expr(:call, :~, stmt.args[2], Expr(:call, model, Expr(:parameters, kwargs.args..., extra...)))
end

# The block's fitted scale, read by a statement outside the block: its
# flattened parameter, which an earlier statement may read (StanBlocks 0.2.83).
function _sb_condition_scale_outside(intercept)
    target = intercept.block.target
    intercept.simple ? :(exp($(Symbol(target, :_log_scale)))) : :($(Symbol(target, :_tau))[1])
end

# The reading's keywords, its location shifted from `location`.
function _sb_condition_measurement(site, location)
    response = site.response
    rows = :(rep_vector(0., num_elements($response)))
    site.kind === :normal && return (
        Expr(:kw, :measurement_residual, :($response .- $location)),
        Expr(:kw, :measurement_noise, :($(site.noise) .+ $rows)))
    log_shape = isnothing(site.shape) ? rows : :(log($(site.shape)) .+ $rows)
    (Expr(:kw, :measurement_count, response),
     Expr(:kw, :measurement_shift, :($location .+ $rows)),
     Expr(:kw, :measurement_log_shape, log_shape),
     Expr(:kw, :measurement_family, site.code))
end

# Conditioned draw of the selected intercept's standardized coordinate. A Normal
# reading has a closed-form Gaussian conditional; a count reading draws from its
# exact log-concave conditional by rejection (`brm_count_conditional_rng`).
function _sb_condition_statement(stmt, site)
    draw = (z, scale) -> site.kind === :normal ? Any[
        :(conditional_moments = $brm_intercept_posterior(
            measurement_residual, measurement_noise, group_idx, $scale, n_groups)),
        :($z ~ normal(conditional_moments[:, 1], conditional_moments[:, 2]; n=n_groups))] :
        Any[:($z = $brm_count_conditional_rng(measurement_count, measurement_shift,
            measurement_log_shape, group_idx, $scale, n_groups, measurement_family))]
    _sb_condition_rewrite(stmt, site, draw, _sb_condition_measurement(site, site.profile))
end

# The redrawn intercept a conditioned one's reading also reads: its new levels
# drawn from their marginal given the readings, jointly with the conditioned
# levels inside them, whose own statement (`inner`, as emitted before
# conditioning) then draws them given these, its profile reading them.
function _sb_condition_outer_statement(stmt, site, inner)
    keywords = only(inner.args[3].args[2:end]).args
    keyword(name) = only(k.args[2] for k in keywords if Meta.isexpr(k, :kw) && k.args[1] === name)
    joint = (Expr(:kw, :inner_idx, keyword(:group_idx)),
             Expr(:kw, :inner_groups, keyword(:n_groups)),
             Expr(:kw, :inner_scale, _sb_condition_scale_outside(site)))
    draw = (z, scale) -> site.kind === :normal ? Any[
        :(conditional_moments = $brm_joint_outer_posterior(measurement_residual,
            measurement_noise, inner_idx, inner_scale, inner_groups, group_idx, $scale, n_groups)),
        :($z ~ normal(conditional_moments[:, 1], conditional_moments[:, 2]; n=n_groups))] :
        Any[:($z = $brm_joint_outer_rng(measurement_count, measurement_shift,
            measurement_log_shape, inner_idx, inner_scale, inner_groups, group_idx, $scale,
            n_groups, measurement_family))]
    _sb_condition_rewrite(stmt, site.outer, draw,
        (_sb_condition_measurement(site, site.outer.rest)..., joint...))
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
    # The blocks drawing a redrawn grouping's levels from their prior.
    redrawn = Dict{Symbol,Symbol}()
    for d in declarations
        entry = get(sb.preproc, get(d.keywords, :group_idx, nothing), nothing)
        d.role === :prior && entry isa PreprocEntry && entry.raw_ref in redraw &&
            haskey(producers, d.target) && (redrawn[d.target] = entry.raw_ref)
    end
    sites = _brm_condition_check_joint([_sb_condition_site(sb, body, producers, declarations,
        group, response, redrawn) for (group, response) in pairs(conditions)])
    original = copy(body)
    changed = BitSet()
    joint = BitSet()
    for site in sites
        key = site.block.target
        i = producers[key]
        body[i] = _sb_condition_statement(original[i], site)
        push!(changed, i)
        bindings[key] = merge(bindings[key], (; family=site.family,
            condition_response=site.response, condition_reading=site.kind,
            redraw_groups=Tuple(redraw)))
        site.outer === nothing && continue
        outer = site.outer.block.target
        j = producers[outer]
        body[j] = _sb_condition_outer_statement(original[j], site, original[i])
        push!(joint, j)
        # Its Normal moments are a carrier as the conditioned block's are.
        bindings[outer] = merge(bindings[outer], (; family=site.outer.family,
            condition_reading=site.kind))
    end
    ordered = _sb_condition_order(body, producers, changed,
        Dict(producers[k] => g for (k, g) in redrawn), joint)
    model = _sb_slic(ordered, sb.data, sb.model.mod, sb.model.observations)
    SBBRMI(sb.parent, model, sb.data, sb.preproc, copy(sb.held_out), bindings, sb.source)
end

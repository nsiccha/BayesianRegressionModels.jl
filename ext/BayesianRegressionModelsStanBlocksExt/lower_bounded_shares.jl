# Moved from src/lower_bounded_shares.jl: the definitions that use StanBlocks.

StanBlocks.@deffun begin
    @lpxf brm_lower_lpdf(x::real, family, normalized::int, lo::real, args...)::real = begin
        if is_inf(lo) || is_nan(lo) || x < lo
            return negative_infinity()
        end
        if normalized == 1
            return density(family, x, args...) - logccdf(family, lo, args...)
        end
        density(family, x, args...)
    end
    brm_lower_lpdf(x::anything[n], family, normalized::int, lo, args...)::real =
        sum(brm_lower_lpdfs(x, family, normalized, lo, args...))
    brm_lower_lpdfs(x::real, family, normalized::int, lo, args...)::real =
        brm_lower_lpdf(x, family, normalized, lo, args...)
    brm_lower_lpdfs(x::anything[n], family, normalized::int, lo, args...)::vector[n] =
        jbroadcasted(brm_lower_lpdf, x, family, normalized, lo, args...)
    brm_lower_rng(family, normalized::int, lo::real, args...)::real =
        lower_conditioning_rng(family, lo, args...)
    brm_lower_draw_rng(dummy, family, normalized::int, lo, args...)::real =
        brm_lower_rng(family, normalized, lo, args...)
    brm_lower_rng(vector[n], family, normalized::int, lo, args...)::vector[n] =
        jbroadcasted(brm_lower_draw_rng, rep_vector(0., n), family, normalized, lo, args...)

    brm_lower_vector(lo::real, n::int)::vector[n] = rep_vector(lo, n)
    brm_lower_vector(lo::vector[n], size::int)::vector[n] = begin
        @stan_assert n == size "lower bounds must have one entry per shares value"
        lo
    end
    brm_lower_shares_values(y::vector[m], total::real, lo::vector[n])::vector[n] = begin
        if n == 1
            return rep_vector(total, 1)
        end
        slack = total - sum(lo)
        if is_inf(slack) || is_nan(slack)
            return rep_vector(0., n)
        end
        if slack <= 0
            return lo
        end
        lo + brm_shares_values(y, slack)
    end
    brm_lower_shares_logjac(y::vector[m], total::real, lo::vector[n])::real = begin
        slack = total - sum(lo)
        if is_inf(slack) || is_nan(slack) || slack < 0 || (n > 1 && slack == 0)
            return negative_infinity()
        end
        if n == 1
            return 0.
        end
        sum(brm_shares_log_values(y, slack)) - log(slack)
    end
    brm_lower_grouped_values(y::vector[m], ends::int[G], r::vector[G], lo::vector[N])::vector[N] = begin
        x = rep_vector(0., N)
        start = 1
        coordinate = 1
        for k in 1:G
            K = ends[k] - start + 1
            if K == 1
                x[start] = r[k]
            else
                x[start:ends[k]] = brm_lower_shares_values(segment(y, coordinate, K-1),
                    r[k], segment(lo, start, K))
            end
            start = ends[k] + 1
            coordinate += K - 1
        end
        x
    end
    brm_lower_cell_values(y::vector[m], total::real, lo)::vector[m+1] =
        brm_lower_shares_values(y, total, brm_lower_vector(lo, m+1))
    brm_lower_cell_from_excess(excess::vector[n], total::real, lo::vector[n])::vector[n] = begin
        if n == 1
            return rep_vector(total, 1)
        end
        lo + excess
    end
    @lpxf brm_lower_cell_lpdf(y::vector[m], family, normalized::int, total::real, lo, args...)::real = begin
        lower_values = brm_lower_vector(lo, m+1)
        slack = total - sum(lower_values)
        if is_inf(slack) || is_nan(slack) || slack < 0 || (m > 0 && slack == 0)
            return negative_infinity()
        end
        x = brm_lower_shares_values(y, total, lower_values)
        brm_lower_lpdf(x, family, normalized, lower_values, args...) +
            brm_lower_shares_logjac(y, total, lower_values)
    end
    brm_lower_cell_lpdfs(y::vector[m], family, args...)::vector[m] =
        rep_vector(brm_lower_cell_lpdf(y, family, args...) / max(m, 1), m)
    @lpxf brm_lower_cell_total_lpdf(residual::real, total::real, y::vector[m], family,
            normalized::int, lo, args...)::real =
        brm_lower_cell_lpdf(y, family, normalized, total + residual, lo, args...)
    brm_lower_cell_total_lpdfs(residual::real, total::real, y::vector[m], family,
            normalized::int, lo, args...)::real =
        brm_lower_cell_total_lpdf(residual, total, y, family, normalized, lo, args...)
    brm_lower_cell_total_rng(total::real, y::vector[m], family, normalized::int, lo, args...)::real =
        sum(brm_lower_rng(vector[m + 1], family, normalized, lo, args...)) - total
    brm_lower_cell_rng(family, normalized::int, total::real, lo::vector[n], args...)::vector[n-1] = begin
        @stan_assert false "shares: a conditional cell draw is not available"
        rep_vector(0., n-1)
    end
    brm_lower_cell_rng(family, normalized::int, total::real, lo::real, a::vector[n], args...)::vector[n-1] = begin
        @stan_assert false "shares: a conditional cell draw is not available"
        rep_vector(0., n-1)
    end
    brm_lower_cell_rng(family, normalized::int, total::real, lo::real, a::real, b::vector[n], args...)::vector[n-1] = begin
        @stan_assert false "shares: a conditional cell draw is not available"
        rep_vector(0., n-1)
    end
    @lpxf brm_lower_residuals_lpdf(r::vector[G], y::vector[m], family, normalized::int,
            ends::int[G], lo::vector[N], args...)::real =
        sum(brm_lower_residuals_lpdfs(r, y, family, normalized, ends, lo, args...))
    brm_lower_residuals_lpdfs(r::vector[G], y::vector[m], family, normalized::int,
            ends::int[G], lo::vector[N], args...)::vector[G] = begin
        x = brm_lower_grouped_values(y, ends, r, lo)
        lp = brm_lower_lpdfs(x, family, normalized, lo, args...)
        out = rep_vector(0., G)
        start = 1
        coordinate = 1
        for k in 1:G
            K = ends[k] - start + 1
            slack = r[k] - sum(segment(lo, start, K))
            if is_inf(slack) || is_nan(slack) || slack < 0 || (K > 1 && slack == 0)
                out[k] = negative_infinity()
            else
                out[k] = sum(segment(lp, start, K))
                if K > 1
                    out[k] += brm_lower_shares_logjac(
                        segment(y, coordinate, K-1), r[k], segment(lo, start, K))
                end
            end
            start = ends[k] + 1
            coordinate += K - 1
        end
        out
    end
    brm_lower_residuals_rng(vector[G], y::vector[m], family, normalized::int,
            ends::int[G], lo::vector[N], args...)::vector[G] = begin
        x = brm_lower_rng(vector[N], family, normalized, lo, args...)
        out = rep_vector(0., G)
        start = 1
        for k in 1:G
            out[k] = sum(segment(x, start, ends[k] - start + 1))
            start = ends[k] + 1
        end
        out
    end
end

_sb_mi_lower_shares_response = StanBlocks.@slic begin
    n_free = num_elements(Jfree)
    n_shares = num_elements(Jgrp) - num_elements(residuals)
    y_free::vector[n_free] ~ dummy()
    y_shares::vector[n_shares] ~ flat()
    residuals ~ dummy()
    y_obs ~ dummy()
    y_mis = append_row(y_free, brm_lower_grouped_values(y_shares, ends, residuals, shares_lower))
    return mi_merge(y_obs, y_mis, Jobs, Jmis, num_elements(Jobs) + num_elements(Jmis))
end

function _sb_emit_lower_mi!(stmts, data, plan, spec)
    source = plan.source
    base = _as_expr_column(spec.base)
    base === nothing && error("sbimpl: a bounded completion needs a base distribution call")
    floor = _brm_lower_floor(getf(base))
    raw_lower = _brm_materialize_data_expression(spec.lower)
    raw_lower === nothing || _brm_validate_lower_completion(plan,
        _brm_effective_lower(raw_lower, floor))
    translated = Any[]
    _sb_likelihood!(translated, :y_obs, base, data)
    length(translated) == 1 || error("sbimpl: a bounded completion needs one elementwise base law")
    call = only(translated).args[3]
    family = _sb_stan_family(first(call.args))
    lower = _sb_scalar_expr(spec.lower, data)
    floor == -Inf || (lower = Expr(:call, :fmax, floor, lower))
    lowered = (lower, call.args[2:end]...)
    names = ntuple(i -> Symbol(:mi_arg_, i), length(lowered))
    at(rows) = [Expr(:call, :maybe_index, arg, rows) for arg in names]
    observed(rows) = Expr(:call, brm_lower, family, Int(spec.normalized), at(rows)...)
    # Native wrappers own independent draws and their activity analysis. In
    # particular, an unread restricted entry still carries its support mass
    # about the law's sampled parents; an unread normalized entry integrates out.
    sampled(rows) = Expr(:call, spec.normalized ? :truncated : :restricted,
        Expr(:parameters, Expr(:kw, :lower, first(at(rows)))),
        Expr(:call, first(call.args), at(rows)[2:end]...))
    grouped = _brm_mi_grouped(plan.totals)
    submodel = if grouped
        Base.merge(_sb_mi_lower_shares_response,
            Expr(:(=), :shares_lower, Expr(:call, brm_lower_vector,
                first(at(:Jgrp)), Expr(:call, :num_elements, :Jgrp))),
            Expr(:call, :~, :y_free, sampled(:Jfree)),
            Expr(:call, :~, :residuals, Expr(:call, brm_lower_residuals,
                :y_shares, family, Int(spec.normalized), :ends, :shares_lower, at(:Jgrp)[2:end]...)),
            Expr(:call, :~, :y_obs, observed(:Jobs)))
    else
        Base.merge(_sb_mi_response,
            Expr(:call, :~, :y_mis, sampled(:Jmis)),
            Expr(:call, :~, :y_obs, observed(:Jobs)))
    end
    obs, jobs, jmis = Symbol(source, :_obs), Symbol(:Jobs_, source), Symbol(:Jmis_, source)
    data[obs], data[jobs], data[jmis] = plan.observed_values, plan.observed_indices, plan.missing_indices
    totals = grouped ? _sb_bind_mi_totals!(data, source, plan) : nothing
    entry = _sb_missing_preproc(plan, jobs, jmis)
    entry = PreprocEntry(entry.kind, merge(entry.const_, (; lower_bounded=true)), entry.raw_ref, true)
    if raw_lower !== nothing
        entry = PreprocEntry(entry.kind, merge(entry.const_,
            (; lower_bound=spec.lower, lower_floor=floor)), entry.raw_ref, true)
    end
    _sb_record_preproc!(data, obs, entry)
    kwargs = Expr(:parameters, Expr(:kw, :y_obs, obs), Expr(:kw, :Jobs, jobs), Expr(:kw, :Jmis, jmis),
        (grouped ? (Expr(:kw, :Jfree, totals.free), Expr(:kw, :Jgrp, totals.grouped),
            Expr(:kw, :ends, totals.ends), Expr(:kw, :residuals, totals.residuals)) : ())...,
        (Expr(:kw, arg, value) for (arg, value) in zip(names, lowered))...)
    push!(stmts, Expr(:call, :~, source, Expr(:call, submodel, kwargs)))
end

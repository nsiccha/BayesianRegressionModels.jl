
function _sb_censored_delay_likelihood!(stmts, target, f, args, kwargs::NamedTuple, data)
    plan = _brm_censored_delay_plan(f, args, kwargs; prefix="sbimpl")
    y = get(data, target, nothing)
    if !isnothing(y)
        values(x) = x isa Real ? x : _sb_bound_data(x, data)
        _brm_censored_delay_check(plan, target, _sb_composed_values(y), values; prefix="sbimpl")
    end
    bound(x, default) = isnothing(x) ? default : _sb_scalar_expr(x, data)
    rhs = Expr(:call, brm_censored_delay, plan.family,
        _sb_scalar_expr(plan.primary_lo, data), _sb_scalar_expr(plan.primary_hi, data),
        bound(plan.lower, :(negative_infinity())), bound(plan.upper, :(positive_infinity())),
        bound(plan.interval, 0.0),
        _sb_scalar_expr(plan.a, data), _sb_scalar_expr(plan.b, data))
    push!(stmts, Expr(:call, :~, target, rhs))
    nothing
end
_sb_lik_family!(stmts, target, f::typeof(primary_censored), args, kwargs::NamedTuple, data) =
    _sb_censored_delay_likelihood!(stmts, target, f, args, kwargs, data)
_sb_lik_family!(stmts, target, f::typeof(double_interval_censored), args,
                kwargs::NamedTuple, data) =
    _sb_censored_delay_likelihood!(stmts, target, f, args, kwargs, data)

# RKBRMI: the observation law of `brm_censored_delay`, the Julia methods of
# `censored_delays.jl` bound as one numerical leaf.
function _rk_observation_source!(definitions, bindings, entry, ::typeof(brm_censored_delay))
    law = Symbol(entry, :_law)
    push!(bindings, law => _brm_censored_delay_logpdf)
    push!(definitions, :(ReactiveKernels.@kernel function $entry(value, fam, p_lo, p_hi,
            lower, upper, interval, a, b)
        return $law(value, fam, p_lo, p_hi, lower, upper, interval, a, b)
    end))
    :done
end

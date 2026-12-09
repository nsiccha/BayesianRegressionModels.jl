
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

# SBBRMI: `censored_pmf(...)` in an assignment is the Stan function
# `brm_censored_pmf` on the same closed forms (StanBlocks extension).
# Prepared for the RK backend (and every other reader of the prepared model),
# `censored_pmf(LogNormal(mu, sigma); D = …)` is the family's positional daily
# masses, `_cd_pmf_lognormal(D, w, drop_zero, normalise, shift, mu, sigma)`: the call
# Julia makes, written as one whose source BRM hands to RK's JAX and C++
# emitters (neither translates a keyword call or a distribution constructed in
# the program). `D` passes unchanged, so a literal or a data integer stays a
# static length in a JAX module; so does `shift`.
function _brm_prepare_call_expr(::typeof(censored_pmf), expression, axes)
    plan = _brm_censored_pmf_plan(expression; prefix="BRM backend lowering")
    prepare(x) = _brm_prepare_expr(x, axes)
    w = plan.primary_window isa Real ? float(plan.primary_window) : prepare(plan.primary_window)
    pmf = (_cd_pmf_lognormal, _cd_pmf_gamma, _cd_pmf_weibull)[plan.family]
    _BRMPreparedExpr(pmf, (prepare(plan.D), w, plan.first_lag == 1, plan.normalise,
                           prepare(plan.shift), prepare(plan.a), prepare(plan.b)), (;))
end

function _sb_scalar_expr(x::ExprColumn{typeof(censored_pmf)}, data)
    plan = _brm_censored_pmf_plan(x; prefix="sbimpl")
    n = plan.D isa Integer ? plan.D - plan.first_lag :
        Expr(:call, -, _sb_scalar_expr(plan.D, data), plan.first_lag)
    Expr(:call, brm_censored_pmf, plan.family, _sb_scalar_expr(plan.a, data),
        _sb_scalar_expr(plan.b, data), n, plan.first_lag,
        _sb_scalar_expr(plan.primary_window, data), Int(plan.normalise),
        _sb_scalar_expr(plan.shift, data))
end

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

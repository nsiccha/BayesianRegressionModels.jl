
function _sb_censored_delay_likelihood!(stmts, target, f, args, kwargs::NamedTuple, data)
    plan = _brm_censored_delay_plan(f, args, kwargs; prefix="sbimpl")
    _sb_real_response!(data, target)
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
# emitters (hand-written `@rkppl` models pass RK's own `KernelObjectValue` laws
# directly to the keyword methods in `BayesianRegressionModelsReactiveKernelsExt`).
# `D` passes unchanged, so a literal or a data integer stays a static length in
# a JAX module (arithmetic like `delay_max + 1` stays static from RK 0.1.604);
# so does `shift`.
#
# A family chosen by integer data, `censored_pmf(family_by(code, D1, …, DK); …)`,
# prepares `_brm_censored_pmf_select(code, branch1, …, branchK)`, which RKBRMI
# lowers to a lazy conditional over only those K `_cd_pmf_<family>` calls
# (`src/rk_values.jl`), so `jax_source` and `cpp_source` emit only the authored
# families and evaluate only the selected branch. SBBRMI calls
# `brm_censored_pmf_by(code, fams, as, bs, …)`, one Stan function for any K >= 1
# that indexes only `(fams[code], as[code], bs[code])`.
function _brm_prepare_call_expr(::typeof(censored_pmf), expression, axes)
    plan = _brm_censored_pmf_plan(expression; prefix="BRM backend lowering")
    prepare(x) = _brm_prepare_expr(x, axes)
    w = plan.primary_window isa Real ? plan.primary_window : prepare(plan.primary_window)
    keywords = (prepare(plan.D), w, plan.first_lag == 1, plan.normalise, prepare(plan.shift))
    branch(law) = _BRMPreparedExpr(
        (_cd_pmf_lognormal, _cd_pmf_gamma, _cd_pmf_weibull)[law.family],
        (keywords..., prepare(law.a), prepare(law.b)), (;))
    plan.code === nothing && return branch(only(plan.laws))
    _BRMPreparedExpr(_brm_censored_pmf_select,
        (prepare(plan.code), map(branch, plan.laws)...), (;))
end
function _brm_eval_prepared_expr(x::_BRMPreparedExpr{typeof(_brm_censored_pmf_select)},
                                 values, row=nothing)
    code = _brm_eval_prepared_expr(first(x.args), values, row)
    _brm_eval_prepared_expr(x.args[code + 1], values, row)
end

function _sb_scalar_expr(x::ExprColumn{typeof(censored_pmf)}, data)
    plan = _brm_censored_pmf_plan(x; prefix="sbimpl")
    n = plan.D isa Integer ? plan.D - plan.first_lag :
        Expr(:call, -, _sb_scalar_expr(plan.D, data), plan.first_lag)
    if plan.code === nothing
        law = only(plan.laws)
        return Expr(:call, brm_censored_pmf, law.family, _sb_scalar_expr(law.a, data),
            _sb_scalar_expr(law.b, data), n, plan.first_lag,
            _sb_scalar_expr(plan.primary_window, data), Int(plan.normalise),
            _sb_scalar_expr(plan.shift, data))
    end
    real_arg(v) = (e = _sb_scalar_expr(v, data); e isa Integer ? float(e) : e)
    Expr(:call, brm_censored_pmf_by, _sb_scalar_expr(plan.code, data),
        Expr(:vect, (float(law.family) for law in plan.laws)...),
        Expr(:vect, (real_arg(law.a) for law in plan.laws)...),
        Expr(:vect, (real_arg(law.b) for law in plan.laws)...),
        n, plan.first_lag, _sb_scalar_expr(plan.primary_window, data),
        Int(plan.normalise), _sb_scalar_expr(plan.shift, data))
end

# Type-stable selection over any K >= 1 delay laws in plain Julia, so Enzyme
# differentiates only the selected branch.
@generated function _cd_pmf_select(code, laws::Tuple, D, w, drop_zero, normalise, shift)
    K = length(laws.parameters)
    call(k) = :(_cd_pmf(_cd_parts(laws[$k]), D, w, drop_zero, normalise, shift,
                        _cd_params(laws[$k])...))
    expr = call(K)
    for k in K-1:-1:1
        expr = :(code == $k ? $(call(k)) : $expr)
    end
    expr
end

# Natively, the masses of the law a `FamilyBy` selects. Here rather than in
# `censored_delays.jl`, which is included before `family_by.jl`.
function censored_pmf(dist::FamilyBy; D, primary_window=1, drop_zero=false,
                      normalise=true, shift=0)
    laws = dist.components
    all(law -> law isa Union{Distributions.LogNormal,Distributions.Gamma,
                             Distributions.Weibull}, laws) || throw(ArgumentError(
        "censored_pmf: every law of `family_by` must be a LogNormal, Gamma or Weibull " *
        "delay (the closed-form primary censoring); got " *
        join(map(law -> string(typeof(law)), laws), ", ")))
    _cd_pmf_check(D, primary_window, drop_zero, shift)
    _cd_pmf_select(dist.code, laws, D, primary_window, drop_zero, normalise, shift)
end

# RKBRMI: the observation law of `brm_censored_delay`, the Julia methods of
# `censored_delays.jl` bound as one numerical leaf.
function _rk_observation_source!(definitions, bindings, entry, ::typeof(brm_censored_delay))
    law = Symbol(entry, :_law)
    push!(bindings, law => _brm_censored_delay_logpdf)
    doc = @_rk_definition_doc """
        Log density of one censored delay report, observed at `value`.

        The primary event is uniform on `[p_lo, p_hi]`. The delay from it to the secondary
        event has parameters `a` and `b` in family `fam`: 1 lognormal (log mean, log sd),
        2 gamma (shape, scale), 3 Weibull (shape, scale). The secondary event is known to
        lie in `[value, value + interval]`, or at `value` when `interval` is 0, given that
        it lies in `[lower, upper]`."""
    push!(definitions, _rk_documented_definition(
        :(ReactiveKernels.@kernel function $entry(value, fam, p_lo, p_hi,
                lower, upper, interval, a, b)
            return $law(value, fam, p_lo, p_hi, lower, upper, interval, a, b)
        end), doc))
    :done
end

module BayesianRegressionModelsReactiveKernelsStanBlocksExt

# Stan's builtin spellings in an RK `@plate` cell (`inv_logit`, `to_vector`,
# `to_array_1d` and the `ode_rk45`/`ode_bdf` solvers), mapped to their Julia
# equivalents (see the comment in BayesianRegressionModelsReactiveKernelsExt).
# These names exist only with StanBlocks, a weak dependency of BRM (snag
# `stanblocks-and-b-0e9cf921`), so the mapping loads with both packages.
#
# A cell's `inv_logit` that its module leaves unbound is translated in
# `_rk_kernel_bind_calls`, which needs no StanBlocks. One its module binds to
# StanBlocks' own builtin (`using StanBlocks: inv_logit`, or a qualified
# `StanBlocks.inv_logit`) is the same Stan function and reaches this table:
# StanBlocks' builtin has no Julia method, so passing it through built an RK
# program that threw at its first evaluation (snag `rkbrmi-inv-logit-31402e6e`).

using BayesianRegressionModels
using ReactiveKernels
import StanBlocks

const BRM = BayesianRegressionModels

const _STAN_BUILTIN = StanBlocks.builtin
BRM._rk_kernel_stan_builtin(::typeof(_STAN_BUILTIN.inv_logit)) = BRM._rk_kernel_inv_logit
BRM._rk_kernel_stan_builtin(::typeof(_STAN_BUILTIN.to_vector)) = vec
BRM._rk_kernel_stan_builtin(::typeof(_STAN_BUILTIN.to_array_1d)) = vec
BRM._rk_kernel_stan_builtin(::typeof(_STAN_BUILTIN.ode_rk45_tol)) =
    ReactiveKernels.rk_ode_rk45_tol
BRM._rk_kernel_stan_builtin(::typeof(_STAN_BUILTIN.ode_bdf_tol)) =
    ReactiveKernels.rk_ode_bdf_tol
BRM._rk_kernel_stan_builtin(::typeof(_STAN_BUILTIN.ode_rk45)) = _rk_ode_rk45
BRM._rk_kernel_stan_builtin(::typeof(_STAN_BUILTIN.ode_bdf)) = _rk_ode_bdf
BRM._rk_kernel_function_arguments(::Union{typeof(_STAN_BUILTIN.ode_rk45),
    typeof(_STAN_BUILTIN.ode_rk45_tol), typeof(_STAN_BUILTIN.ode_bdf),
    typeof(_STAN_BUILTIN.ode_bdf_tol)}) = (1,)
_rk_ode_rk45(f::F, y0, t0, ts, args::Vararg{Any,N}) where {F,N} =
    BRM.ode_rk45(f, y0, t0, ts, args...)
_rk_ode_bdf(f::F, y0, t0, ts, args::Vararg{Any,N}) where {F,N} =
    BRM.ode_bdf(f, y0, t0, ts, args...)

end

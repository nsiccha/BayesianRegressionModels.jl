module BayesianRegressionModelsReactiveKernelsStanBlocksExt

# Stan's builtin spellings in an RK `@plate` cell (`to_vector`, `to_array_1d`
# and the `ode_rk45`/`ode_bdf` solvers), mapped to their Julia equivalents
# (see the comment in BayesianRegressionModelsReactiveKernelsExt). These
# names exist only with StanBlocks, a weak dependency of BRM (snag
# `stanblocks-and-b-0e9cf921`), so the mapping loads with both packages.

using BayesianRegressionModels
using ReactiveKernels
import StanBlocks

const BRM = BayesianRegressionModels

const _STAN_BUILTIN = StanBlocks.builtin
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

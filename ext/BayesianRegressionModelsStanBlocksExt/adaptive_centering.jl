# Moved from src/adaptive_centering.jl: the definitions that use StanBlocks.

_adaptive_stan_expr_value(x::StanBlocks.StanExpr) =
    _adaptive_stan_expr_value(x.expr)

_brm_stan_view(plan::GenerativePlan) =
    Base.invokelatest(StanBlocks.stan_descriptor, plan.model)

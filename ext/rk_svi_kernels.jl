# Use exactly the equations compiled for BRM's native iteration.
using LinearAlgebra: I, Diagonal, LowerTriangular, Symmetric, diag, diagm, dot, eigen, eigvals, norm, qr
import ReactiveKernels: rk_cholesky_lower as _svi_lower_cholesky
import ReactiveKernelsPPL: lkj_chol_constrain as _svi_lkj_constrain
using BayesianRegressionModels: besselk0, besselk1

BRM._svi_lkj_constrain(segment, n) = _svi_lkj_constrain(segment, n)

for definition in BRM._BRM_VECCHIA_HELPERS
    Core.eval(@__MODULE__, Expr(:macrocall, GlobalRef(ReactiveKernels, Symbol("@traceable")),
        LineNumberNode(0), deepcopy(definition)))
end

const _SVI_GRAPHS = map(BRM._BRM_SVI_KERNEL_DEFINITIONS) do definition
    Core.eval(@__MODULE__, Expr(:macrocall, GlobalRef(ReactiveKernels, Symbol("@kernel")),
        LineNumberNode(0), deepcopy(definition)))
end

# Automatic differentiation of these two would not reproduce the native fit, so
# their slopes are written here once for every target. A kernel that calls the
# table's entry keeps the slope.

# The slope of a control is written by its value. A saved logit of ±Inf fixes a
# cell at a boundary. A target that evaluates both branches of the logistic gets
# NaN from the derivative of the branch it does not take, and c (1 - c) is 0.
ReactiveKernels.@kernel function _svi_control_rule_graph(x::Float64)
    control::Float64 = _svi_centering_control(x)
    slope::Float64 = control * (1 - control)
    return control, slope
end
const _svi_control_rule = ReactiveKernels.scalar_derivative_rule(_svi_control_rule_graph;
    primal=:control, partials=(; x=:slope), name=:brm_svi_centering_control)
ReactiveKernels.@kernel function _svi_control_with_slope(x)
    result = _svi_control_rule(x)
    return result
end

# The slopes of the carried prior are the gradients the native fit adds. The
# derivative of its quadratic form agrees with them only up to rounding.
ReactiveKernels.@kernel function _svi_carried_rule_graph(point, coupled, prior, density_bar)
    term = _svi_carried_term(point, coupled, prior)
    density = term[1]
    point_slope = term[2]
    coupled_slope = term[3]
    point_bar = density_bar .* point_slope
    coupled_bar = isnothing(coupled_slope) ? nothing : density_bar .* coupled_slope
    return density, point_bar, coupled_bar
end
const _svi_carried_rule = ReactiveKernels.derivative_rule(_svi_carried_rule_graph;
    primal=:density, covector=:density_bar,
    cotangents=(point=:point_bar, coupled=:coupled_bar, prior=nothing),
    name=:brm_svi_carried_density)
ReactiveKernels.@kernel function _svi_carried_with_slopes(point, coupled, prior)
    result = _svi_carried_rule(point, coupled, prior)
    return result
end

const _SVI_KERNELS = merge(_SVI_GRAPHS, (; centering_control=_svi_control_with_slope,
    carried_density=_svi_carried_with_slopes))

BRM._rk_svi_kernels() = _SVI_KERNELS

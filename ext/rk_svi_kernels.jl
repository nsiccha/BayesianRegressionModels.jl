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

const _SVI_KERNELS = map(BRM._BRM_SVI_KERNEL_DEFINITIONS) do definition
    Core.eval(@__MODULE__, Expr(:macrocall, GlobalRef(ReactiveKernels, Symbol("@kernel")),
        LineNumberNode(0), deepcopy(definition)))
end

BRM._rk_svi_kernels() = _SVI_KERNELS

# Leave-one-out scores shared by the comparison scripts (`model_comparison.jl`,
# `modelcomp_loo.jl`, `kulprit.jl`), from BRM's pointwise log likelihoods and
# PSIS.jl. `psis_loo_check.jl` checks it.
using Statistics
using LogExpFunctions: logsumexp
using PSIS: psis

"""
    psis_loo(ll)

PSIS-LOO scores of a draws × observations matrix of pointwise log likelihoods.

Every observation has its own importance weights, so each column is smoothed and
normalized alone. PSIS.jl reads a matrix as draws × chains of ONE quantity and
would smooth and normalize all observations together. The observations therefore
go into the third dimension: draws × 1 chain × observations.
"""
function psis_loo(ll::AbstractMatrix)
    ll3 = reshape(ll, size(ll, 1), 1, size(ll, 2))
    res = psis(-ll3; normalize=true, warn=false)
    pointwise = vec(logsumexp(ll3 .+ res.log_weights; dims=(1, 2)))
    lpd = vec(logsumexp(ll3; dims=(1, 2))) .- log(size(ll, 1))
    elpd = sum(pointwise)
    Dict("elpd" => elpd, "se" => sqrt(length(pointwise) * var(pointwise)),
        "p_loo" => sum(lpd) - elpd, "kmax" => maximum(res.pareto_shape),
        "kbad" => count(>(0.7), res.pareto_shape), "pointwise" => pointwise)
end

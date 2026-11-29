# test/stan_pushforward.jl — the Jacobian of Stan's constraining map, for a test
# that checks a compiled Stan density against the model's law whatever frame
# StanBlocks samples a parameter in (snag `matrix-parameter-27e7d911`: StanBlocks
# 0.2.58+ samples a simplex whose Dirichlet concentration is sampled in its
# log-space stick frame, `stanblocks-use` §4, so its free coordinates are not
# Stan's own simplex's and `jacobian = false` keeps the frame's Jacobian).
import LinearAlgebra

"""
    log_jacobian(x, u; h=1e-5)

`log|det ∂x/∂u|` at the unconstrained point `u`, by central differences. `x(u)`
returns one constrained value per unconstrained coordinate (a simplex without
its last entry), read through `BridgeStan.param_constrain`. Stan's
`jacobian = true` density at `u` is then the model's law at `x(u)` plus this.
"""
function log_jacobian(x, u; h=1e-5)
    nudge(j) = (e = zeros(length(u)); e[j] = h; e)
    J = reduce(hcat, [(x(u .+ nudge(j)) .- x(u .- nudge(j))) ./ 2h for j in eachindex(u)])
    first(LinearAlgebra.logabsdet(J))
end

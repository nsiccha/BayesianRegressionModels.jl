# Shared graph-evaluation and density helpers for frozen replay
# (`test/rk_reprocess.jl`) and data-free fitted-state replay
# (`test/rk_fitted_state.jl`).

# An authored value of `rk`'s graph on its own bound data.
# `ReactiveKernels.prepare` returns a `PreparedKernel` without defining a new
# method in a later world age, so first use calls `query(u)` directly.
function graph_value(rk, want, u)
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=(want,), bound)
    value = query(u)
    value isa Tuple ? only(value) : value
end

point(rk) = collect(range(-0.6, 0.8; length=rk.model.layout.total))
include(joinpath(@__DIR__, "rk_density.jl"))
const density = rk_density

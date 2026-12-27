# Shared graph-evaluation and density helpers for frozen replay
# (`test/rk_reprocess.jl`) and data-free fitted-state replay
# (`test/rk_fitted_state.jl`).

include(joinpath(@__DIR__, "rk_graph_value.jl"))

point(rk) = collect(range(-0.6, 0.8; length=rk.model.layout.total))
include(joinpath(@__DIR__, "rk_density.jl"))
const density = rk_density

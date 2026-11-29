# Moved from src/conditional_effects.jl: the definitions that use StanBlocks.

function _brm_constrain_grid_lps(prob, unc_draws::AbstractMatrix,
                                 selections; include_gq::Bool=false,
                                 seed::Integer=1)
    names = BridgeStan.param_names(prob.model; include_tp=true,
                                   include_gq=include_gq)
    # `param_constrain` requires an RNG whenever `include_gq=true`; a fused
    # Gaussian LP carrier is a deterministic GQ assignment, so the seed does
    # not affect the extracted values — see the note above this function.
    rng = include_gq ? BridgeStan.StanRNG(prob.model, seed) : nothing
    resolved = map(selections) do ((name, _), coordinates_fn)
        coordinates = coordinates_fn(names)
        name => coordinates
    end
    n_draws = size(unc_draws, 1)
    out = Dict{Symbol,Matrix{Float64}}()
    for (name, coordinates) in resolved
        out[name] = Matrix{Float64}(undef, n_draws, length(coordinates))
    end
    for (i, row) in enumerate(eachrow(unc_draws))
        constrained = BridgeStan.param_constrain(
            prob.model, collect(Float64, row); include_tp=true,
            include_gq=include_gq, rng=rng)
        for (name, coordinates) in resolved
            out[name][i, :] .= @view constrained[coordinates]
        end
    end
    out
end

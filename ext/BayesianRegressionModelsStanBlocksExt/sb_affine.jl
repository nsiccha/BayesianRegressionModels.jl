# Moved from src/sb_affine.jl: the definitions that use StanBlocks.

# Generic affine distribution composition. The transformed density, CDFs and
# RNG all use the same retained base call; no location/scale argument positions
# are guessed from a base family's arity.
StanBlocks.@deffun begin
    @lpxf brm_affine_lpdf(value::real, family, location, scale, args...)::real =
        density(family, (value - location) / scale, args...) - log(scale)
    brm_affine_lpdf(value::anything[n], family, location, scale, args...)::real =
        sum(brm_affine_lpdfs(value, family, location, scale, args...))
    brm_affine_lpdfs(value::real, family, location, scale, args...)::real =
        brm_affine_lpdf(value, family, location, scale, args...)
    brm_affine_lpdfs(value::anything[n], family, location, scale, args...)::vector[n] =
        jbroadcasted(brm_affine_lpdf, value, family, location, scale, args...)
    brm_affine_lcdf(value::real, family, location, scale, args...)::real =
        logcdf(family, (value - location) / scale, args...)
    brm_affine_lccdf(value::real, family, location, scale, args...)::real =
        logccdf(family, (value - location) / scale, args...)
    brm_affine_rng(family, location, scale, args...)::real =
        location + scale * predictive(family, args...)
    brm_affine_cell_rng(dummy, family, location, scale, args...)::real =
        brm_affine_rng(family, location, scale, args...)
    brm_affine_rng(vector[n], family, location, scale, args...)::vector[n] =
        jbroadcasted(brm_affine_cell_rng, rep_vector(0., n), family, location, scale, args...)
end

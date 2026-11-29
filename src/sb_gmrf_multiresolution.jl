
function _sb_gmrf_multiresolution_data(prepared)
    s, g = prepared.state, prepared.state.support
    spatial = _brm_gmrf_footprint_data(g.spatial.conditionals)
    plan = _brm_multiresolution_read_plan(g)
    (; n_field=g.ncoordinates, C=g.nchannels, n_read=g.nchannels * length(g.reads.state_time),
       times=g.times, path_ptr=g.paths.state_ptr, path_time=Int.(g.paths.state_time),
       spatial.east, spatial.north, spatial.origin, spatial.item_ptr, spatial.item_position,
       spatial.item_lag, spatial.neighbor_ptr, spatial.neighbor, spatial.state_pattern, spatial.M,
       minimum_distance=isfinite(g.spatial.minimum_distance) ? g.spatial.minimum_distance : floatmax(Float64),
       basis_ptr=g.spatial.basis_ptr, basis_node=Int.(g.spatial.basis_node),
       read_ptr=g.reads.state_ptr, mapid=Int.(plan.mapid), run_ptr=plan.ptr,
       run_start=Int.(plan.starts), run_stop=Int.(plan.stops), run_delta=Int.(plan.delta), index=s.index)
end

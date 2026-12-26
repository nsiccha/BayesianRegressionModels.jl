# The normalized log density of an RKBRMI at packed coordinates `u`, for a check
# that reads no gradient: `ad_backend=nothing` prepares the density alone.
# Preparing a gradient compiles and runs it once, most of what a small model's
# check costs. Given several points, the model is prepared once.
using LogDensityProblems: LogDensityProblems
rk_density(rk, u::AbstractVector{<:Real}) = only(rk_density(rk, [u]))
function rk_density(rk, us::AbstractVector{<:AbstractVector})
    problem = rk_logdensity_problem(rk; ad_backend=nothing, u0=first(us))
    [LogDensityProblems.logdensity(problem, u) for u in us]
end

# The log density and its reverse gradient, for a check that compares both.
rk_density_and_gradient(rk, u) = LogDensityProblems.logdensity_and_gradient(
    rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse), u0=u), u)

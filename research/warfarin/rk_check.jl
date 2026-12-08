# RKBRMI against the compiled Stan program for the three warfarin models: the
# log density and its gradient at random unconstrained points.
#
#   julia --startup-file=no --project=<env> research/warfarin/rk_check.jl
#
# <env> is the environment of saem.jl (docs/src/warfarin.md, "Reproduce"): the
# test environment plus the ODE solver packages.
#
# The PK model is closed form, so the two backends agree to rounding. The PD and
# joint models solve the turnover ODE with the same Dormand-Prince method at the
# same tolerances (relative 1e-5, absolute 1e-3) in two implementations whose
# step controllers differ, so they agree to the solver tolerance instead.

using BayesianRegressionModels, StanBlocks, ReactiveKernels, ReactiveKernelsPPL
using OrdinaryDiffEqLowOrderRK, SciMLBase, SciMLSensitivity
using Enzyme, LogDensityProblems, Random, Test
using DifferentiationInterface: AutoEnzyme
import BridgeStan

include(joinpath(@__DIR__, "joint_reproduce.jl"))   # reproduce.jl, data.jl, the three models

"""
The largest deviations between RKBRMI and compiled Stan over `n_points` points
drawn uniformly from `[-radius, radius]` in RK's unconstrained coordinates:
absolute in the log density, relative to the largest entry in the gradient.
"""
function rk_stan_deviation(brmi, tag; n_points=5, radius=0.5, seed=20261208)
    backend = RKBRMI(brmi)
    problem = rk_logdensity_problem(backend; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(mktempdir(), "$tag.stan"))
    transport = brm_coordinate_transport(backend, sb, BridgeStan.param_unc_names(stan.model))
    rng = Random.Xoshiro(seed)
    value_deviation = gradient_deviation = 0.0
    for _ in 1:n_points
        u = radius .* (2 .* rand(rng, length(transport.rk_names)) .- 1)
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        stan_u = brm_rk_point_to_stan(transport, u)
        stan_gradient = similar(stan_u)
        stan_value, _ = BridgeStan.log_density_gradient!(stan.model, stan_u, stan_gradient;
                                                         propto=false, jacobian=true)
        expected = brm_stan_gradient_to_rk(transport, u, stan_gradient)
        value_deviation = max(value_deviation,
                              abs(value - stan_value - transport.logdensity_offset))
        gradient_deviation = max(gradient_deviation,
                                 maximum(abs, gradient - expected) / maximum(abs, expected))
    end
    println("RK_STAN_DEVIATION ", tag, " parameters=", length(transport.rk_names),
            " points=", n_points, " logdensity=", value_deviation,
            " gradient_relative=", gradient_deviation)
    return (; value=value_deviation, gradient=gradient_deviation)
end

if abspath(PROGRAM_FILE) == @__FILE__
    @testset "warfarin: RKBRMI against compiled Stan" begin
        data = warfarin_data()
        pk = rk_stan_deviation(warfarin_pk_brmi(data), "warfarin_pk")
        @test pk.value < 1e-8
        @test pk.gradient < 1e-8
        pd = rk_stan_deviation(warfarin_pd_brmi(warfarin_pd_data(data)), "warfarin_pd")
        @test pd.value < 1e-1
        @test pd.gradient < 1e-2
        joint = rk_stan_deviation(warfarin_joint_brmi(data), "warfarin_joint")
        @test joint.value < 1e-1
        @test joint.gradient < 1e-2
    end
end

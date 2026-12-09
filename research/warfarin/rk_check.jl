# RKBRMI against the compiled Stan program for the three warfarin models: the
# log density and its gradient at random unconstrained points.
#
#   julia --startup-file=no --project=<env> research/warfarin/rk_check.jl
#
# <env> is the environment of saem.jl (README.md, "Run"): the test environment
# plus the ODE solver packages. It writes results/rk_check/deviations.tsv and
# receipt.tsv.
#
# The PK model is closed form, so the two backends agree to rounding. The PD and
# joint models solve the turnover ODE with the same Dormand-Prince method at the
# same tolerances (relative 1e-5, absolute 1e-3) in two implementations whose
# step controllers differ, so there they agree to about the solver's error. To
# show that this is all that separates them, the PD model's ODE prediction is
# then redefined on both backends with both tolerances at 1e-6, 1e-7 and 1e-8:
# the deviation has to fall below each tolerance.
#
# The comparison stops there. With both tolerances at 1e-9 the PD deviation is
# not finite. The joint model, where the PK parameters are parameters of the ODE
# and not data, has its compiled Stan gradient refused already at 1e-6
# (`gamma_lpdf: Shape parameter is -nan`). The closed-form concentration that
# drives the ODE loses its digits just after the lag time: within 1e-7 h its
# two exponentials cancel, and at 1e-8 h it returns a zero concentration.

using BayesianRegressionModels, StanBlocks, ReactiveKernels, ReactiveKernelsPPL
using OrdinaryDiffEqLowOrderRK, SciMLBase, SciMLSensitivity
using Enzyme, LogDensityProblems, Printf, Random, Test
using DifferentiationInterface: AutoEnzyme
import BridgeStan

include(joinpath(@__DIR__, "..", "mcmc_harness.jl"))    # write_tsv, provenance_rows
include(joinpath(@__DIR__, "joint_reproduce.jl"))       # reproduce.jl, data.jl, the three models

const RK_CHECK_RESULTS = joinpath(@__DIR__, "results", "rk_check")
const RK_CHECK_POINTS = (; n_points=5, radius=0.5, seed=20261208)
const DECLARED_TOLERANCES = "relative 1e-5, absolute 1e-3"

"""
The largest deviations between RKBRMI and compiled Stan over `n_points` points
drawn uniformly from `[-radius, radius]` in RK's unconstrained coordinates: in
the log density (`value`, and `value_relative` to the log density itself) and in
the gradient, relative to its largest entry.
"""
function rk_stan_deviation(brmi, tag; n_points=RK_CHECK_POINTS.n_points,
                           radius=RK_CHECK_POINTS.radius, seed=RK_CHECK_POINTS.seed)
    backend = RKBRMI(brmi)
    problem = rk_logdensity_problem(backend; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    solver = match(r"ode_rk45_tol\([^;]*;", StanBlocks.stan_code(sb))
    isnothing(solver) || println("RK_STAN_SOLVER ", tag, " ", replace(solver.match, r"\s+" => " "))
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(mktempdir(), "$tag.stan"))
    transport = brm_coordinate_transport(backend, sb, BridgeStan.param_unc_names(stan.model))
    rng = Random.Xoshiro(seed)
    value_deviation = relative_deviation = gradient_deviation = 0.0
    for _ in 1:n_points
        u = radius .* (2 .* rand(rng, length(transport.rk_names)) .- 1)
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        stan_u = brm_rk_point_to_stan(transport, u)
        stan_gradient = similar(stan_u)
        stan_value, _ = BridgeStan.log_density_gradient!(stan.model, stan_u, stan_gradient;
                                                         propto=false, jacobian=true)
        expected = brm_stan_gradient_to_rk(transport, u, stan_gradient)
        difference = abs(value - stan_value - transport.logdensity_offset)
        value_deviation = max(value_deviation, difference)
        relative_deviation = max(relative_deviation, difference / abs(value))
        gradient_deviation = max(gradient_deviation,
                                 maximum(abs, gradient - expected) / maximum(abs, expected))
    end
    println("RK_STAN_DEVIATION ", tag, " parameters=", length(transport.rk_names),
            " points=", n_points, " logdensity=", value_deviation,
            " logdensity_relative=", relative_deviation,
            " gradient_relative=", gradient_deviation)
    return (; parameters=length(transport.rk_names), points=n_points, value=value_deviation,
            value_relative=relative_deviation, gradient=gradient_deviation)
end

"""
Redefine `warfarin_turnover_prediction` on both backends with the relative and
the absolute tolerance at `tolerance` (and a step limit that allows it). Models
built afterwards, in a later world age, solve the ODE that tightly.
"""
function tighten_ode_tolerances(tolerance)
    @eval begin
        StanBlocks.@deffun begin
            @stanonly begin
                warfarin_turnover_prediction(
                    times::vector[n], log_dose::real, log_ka::real, log_cl::real,
                    log_v::real, log_tlag::real, log_r0::real,
                    log_inv_kout::real, log_ec50::real,
                )::vector[n] = begin
                    initial_state = rep_vector(exp(log_r0), 1)
                    trajectory = ode_rk45_tol(
                        warfarin_turnover_rhs, initial_state, -1e-4,
                        to_array_1d(times), $tolerance, $tolerance, 1000000,
                        log_dose, log_ka, log_cl, log_v, log_tlag,
                        log_r0, log_inv_kout, log_ec50,
                    )
                    return to_vector(trajectory[:, 1])
                end
            end
        end
        warfarin_turnover_prediction(
            times::AbstractVector, log_dose::Real, log_ka::Real, log_cl::Real,
            log_v::Real, log_tlag::Real, log_r0::Real, log_inv_kout::Real, log_ec50::Real,
        ) = ode_rk45(
            warfarin_turnover_rhs, [exp(log_r0)], -1e-4, times,
            log_dose, log_ka, log_cl, log_v, log_tlag, log_r0, log_inv_kout, log_ec50;
            reltol=$tolerance, abstol=$tolerance, maxsteps=1_000_000,
        )[:, 1]
    end
    return nothing
end

# The deviation of the model `build` returns once the ODE prediction is
# redefined at `tolerance`. The redefinition is a later world age than the
# caller's, hence `invokelatest`.
function tight_deviation(build, tag, tolerance)
    tighten_ode_tolerances(tolerance)
    return Base.invokelatest(rk_stan_deviation, Base.invokelatest(build), "$(tag)_$(tolerance)")
end

"Two significant digits: 1.4e-4 for 0.00014, 1.3 for 1.32."
function scientific(x)
    0.1 <= abs(x) < 1000 && return string(round(x; sigdigits=2))
    return replace(@sprintf("%.1e", x), r"e([+-])0*(\d)" => s"e\1\2")
end

deviation_row(model, tolerances, d) = (model, tolerances, d.parameters, d.points,
    scientific(d.value), scientific(d.value_relative), scientific(d.gradient))

"""
Run every comparison, recording one row of the table per comparison in `rows`
as it finishes.
"""
function check_models!(rows, data = warfarin_data())
    pd_model() = warfarin_pd_brmi(warfarin_pd_data(data))
    joint_model() = warfarin_joint_brmi(data)
    @testset "warfarin: RKBRMI against compiled Stan" begin
        @testset "the declared ODE tolerances" begin
            pk = rk_stan_deviation(warfarin_pk_brmi(data), "warfarin_pk")
            push!(rows, deviation_row("PK", "no ODE", pk))
            @test pk.value < 1e-8
            @test pk.gradient < 1e-8
            pd = rk_stan_deviation(pd_model(), "warfarin_pd")
            push!(rows, deviation_row("PD", DECLARED_TOLERANCES, pd))
            @test pd.value_relative < 5e-3
            @test pd.gradient < 5e-3
            joint = rk_stan_deviation(joint_model(), "warfarin_joint")
            push!(rows, deviation_row("joint", DECLARED_TOLERANCES, joint))
            @test joint.value_relative < 5e-3
            @test joint.gradient < 5e-3
        end
        for tolerance in (1e-6, 1e-7, 1e-8)
            @testset "PD, both ODE tolerances $tolerance" begin
                d = tight_deviation(pd_model, "warfarin_pd", tolerance)
                push!(rows, deviation_row("PD", "both 1e-$(round(Int, -log10(tolerance)))", d))
                @test d.value_relative < tolerance
                @test d.gradient < tolerance
            end
        end
    end
end

"""
Write the table of deviations and its receipt into `dir`. `provenance` are the
receipt's opening rows, read when the run started.
"""
function write_rk_check(dir, provenance, rows)
    mkpath(dir)
    write_tsv(joinpath(dir, "receipt.tsv"), ["key", "value"], vcat(provenance, [
        ("StanBlocks", string(pkgversion(StanBlocks))),
        ("ReactiveKernels", string(pkgversion(ReactiveKernels))),
        ("BridgeStan", string(pkgversion(BridgeStan))),
        ("models", "research/warfarin/reproduce.jl and joint_reproduce.jl"),
        ("data", "research/warfarin/data/warfarin_data.txt (32 subjects) through data.jl"),
        ("points", "$(RK_CHECK_POINTS.n_points) per model, uniform in " *
                   "[-$(RK_CHECK_POINTS.radius), $(RK_CHECK_POINTS.radius)] in RKBRMI's " *
                   "unconstrained coordinates"),
        ("seed", string(RK_CHECK_POINTS.seed)),
    ]))
    write_tsv(joinpath(dir, "deviations.tsv"),
              ["model", "ode_tolerances", "parameters", "points", "logdensity",
               "logdensity_relative", "gradient_relative"], rows)
end

if abspath(PROGRAM_FILE) == @__FILE__
    rows = Tuple[]
    provenance = provenance_rows()
    try
        check_models!(rows)
    finally
        write_rk_check(RK_CHECK_RESULTS, provenance, rows)    # the comparisons that finished
    end
end

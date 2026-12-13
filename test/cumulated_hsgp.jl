# test/cumulated_hsgp.jl — a GP on a series' changes, cumulated: EpiNow2's
# non-stationary GP as a composition of `@brm` statements on SBBRMI and RKBRMI.
# Snag nonstationary-gp-5645a380.
#
# EpiNow2 (`inst/stan/functions/rt.stan`, `gaussian_process.stan`) puts an HSGP on
# the n - 1 daily changes of log Rt, cumulates them from 0
# (`append_row(0, cumulative_sum(noise))`), holds the last level over the forecast
# horizon (`hold_forward`) and subtracts the path's mean over the first `n_centre`
# days. In `@brm` that is an `hsgp` predictor on the changes' axis and three
# model-scope assignments.
#
# Covered: three spellings (subtract the window mean after the hold gather, before
# it, and with the hold and window built in the model from a day column) emit and
# give RKBRMI the density and gradient of SBBRMI at transported coordinates; the
# changes are EpiNow2's `PHI * (diagSPD_EQ .* eta)` with its rescaled length scale
# (the `hsgp` length scale is in days), and the path is EpiNow2's recipe on them,
# on both backends. Subtracting a reduction (`sum(...) / n_centre`) from a value
# on data rows needed RKBRMI to read the reduction as a scalar (BRM 0.2.518); a
# reduction of a value with no declared rows is checked to be scalar in the graph.
#
# RUN: julia --project=test test/cumulated_hsgp.jl [testset-filter...]

include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
using LinearAlgebra, LogDensityProblems, Random, StanBlocks

const BS = StanBlocks.BridgeStan
const CUMGP_CACHE = joinpath(tempdir(), "brm-cumulated-hsgp")

# 30 observed days, a 7-day horizon: 29 changes, the level held from day 30 on.
const CUMGP_N_OBS = 30
const CUMGP_NT = CUMGP_N_OBS + 7
const CUMGP_NGP = CUMGP_N_OBS - 1
const CUMGP_NCENTRE = 7
const CUMGP_K = 8
const CUMGP_C = 1.5
const CUMGP_DATA = let rng = Xoshiro(20261209), nt = CUMGP_NT, ngp = CUMGP_NGP
    (; step=collect(1.0:ngp), day=collect(1:nt), n_gp=ngp, n_centre=CUMGP_NCENTRE,
       hold_pos=min.(1:nt, ngp + 1), centre_pos=collect(1:CUMGP_NCENTRE),
       y=0.3 .* sin.((1:nt) ./ 5) .+ 0.1 .* randn(rng, nt))
end

const CUMGP_BUILDERS = [
    "the window mean subtracted after the hold" => @brm(begin
        gp_step ~ 0 + hsgp(step; k = 8, c = 1.5)
        gp_level = vcat(0.0, cumsum(gp_step))
        gp_path = gp_level[hold_pos]
        gp_rt = gp_path .- sum(gp_path[centre_pos]) / n_centre
        sigma ~ Exponential(1)
        mu ~ 1 + offset(gp_rt)
        y .~ Normal.(mu, sigma)
    end),
    "the window mean subtracted before the hold" => @brm(begin
        gp_step ~ 0 + hsgp(step; k = 8, c = 1.5)
        gp_level = vcat(0.0, cumsum(gp_step))
        gp_centred = gp_level .- sum(gp_level[centre_pos]) / n_centre
        gp_rt = gp_centred[hold_pos]
        sigma ~ Exponential(1)
        mu ~ 1 + offset(gp_rt)
        y .~ Normal.(mu, sigma)
    end),
    "the hold and the window built from the days" => @brm(begin
        gp_step ~ 0 + hsgp(step; k = 8, c = 1.5)
        gp_level = vcat(0.0, cumsum(gp_step))
        gp_path = gp_level[min.(day, n_gp + 1)]
        window = (day .<= n_centre) / n_centre
        gp_rt = gp_path .- sum(window .* gp_path)
        sigma ~ Exponential(1)
        mu ~ 1 + offset(gp_rt)
        y .~ Normal.(mu, sigma)
    end),
]

function cumgp_instantiate(sb)
    code = StanBlocks.stan_code(sb.model)
    mkpath(CUMGP_CACHE)
    StanBlocks.stan_instantiate(sb.model; path=joinpath(CUMGP_CACHE, string(hash(code)) * ".stan"))
end

# EpiNow2's `setup_gp` basis and `diagSPD_EQ` weights over `dimension` changes, its
# length scale `rho` in days rescaled as `rescale_gp_lengthscale` does.
function epinow2_gp_noise(alpha, rho, eta; L=CUMGP_C, dimension=CUMGP_NGP)
    M = length(eta)
    x = collect(1.0:dimension)
    x = 2 .* (x .- sum(x) / dimension) ./ (maximum(x) - 1)
    PHI = [sin(pi / (2L) * (x[t] + L) * j) / sqrt(L) for t in 1:dimension, j in 1:M]
    rho_s = 2rho / max(dimension - 1, 1)
    spd = alpha * sqrt(sqrt(2pi) * rho_s) .* exp.(-0.25 * (rho_s * pi / 2 / L)^2 .* (1:M) .^ 2)
    PHI * (spd .* eta)
end

# EpiNow2's `gp_log_path` (non-stationary) minus the window mean of
# `centred_log_intercept`.
function epinow2_log_path(noise; t=CUMGP_NT, n_centre=CUMGP_NCENTRE)
    level = vcat(0.0, cumsum(noise))
    path = level[min.(1:t, length(level))]
    path .- sum(path[1:n_centre]) / n_centre
end

pickvec(names, values, prefix) =
    [v for (n, v) in zip(names, values) if n == prefix || startswith(n, prefix * ".")]

@stestset "RKBRMI gives the density and gradient of SBBRMI for every spelling" begin
    for (label, builder) in CUMGP_BUILDERS
        @testset "$label" begin
            brmi = builder(CUMGP_DATA)
            rk = RKBRMI(brmi)
            problem = rk_logdensity_problem(rk; ad_backend=NLME_AD)
            sb = SBBRMI(brmi; mod=@__MODULE__)
            stan_problem = cumgp_instantiate(sb)
            stan_names = BS.param_unc_names(stan_problem.model)
            transport = brm_coordinate_transport(rk, sb, stan_names)
            # The term's length scale, amplitude and eight weights, the residual
            # scale and the intercept.
            @test length(transport) == length(stan_names) == CUMGP_K + 4
            for u in (zeros(length(transport)),
                      collect(range(-0.43, 0.51; length=length(transport))))
                stan_u = brm_rk_point_to_stan(transport, u)
                value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
                stan_value, stan_gradient = BS.log_density_gradient!(stan_problem.model,
                    stan_u, zeros(length(stan_u)); propto=false, jacobian=true)
                @test value ≈ stan_value + transport.logdensity_offset atol=1e-9 rtol=1e-12
                @test gradient ≈ brm_stan_gradient_to_rk(transport, u, stan_gradient) atol=1e-8 rtol=1e-10
            end
        end
    end
end

@stestset "the changes and the path are EpiNow2's non-stationary GP" begin
    for (label, builder) in CUMGP_BUILDERS
        @testset "$label" begin
            brmi = builder(CUMGP_DATA)
            sb = SBBRMI(brmi; mod=@__MODULE__)
            stan_problem = cumgp_instantiate(sb)
            sm = stan_problem.model
            names = String.(BS.param_names(sm; include_tp=true, include_gq=true))
            rk = RKBRMI(brmi)
            transport = brm_coordinate_transport(rk, sb, BS.param_unc_names(sm))
            u = collect(range(-0.43, 0.51; length=length(transport)))
            values = BS.param_constrain(sm, brm_rk_point_to_stan(transport, u);
                include_tp=true, include_gq=true, rng=BS.StanRNG(sm, 1))
            alpha = only(pickvec(names, values, "hsgp_step_sigma"))
            rho = only(pickvec(names, values, "hsgp_step_rho_iso"))
            eta = pickvec(names, values, "hsgp_step_beta_raw")
            noise = epinow2_gp_noise(alpha, rho, eta)
            @test pickvec(names, values, "gp_step") ≈ noise rtol=1e-12 atol=1e-12
            expected = epinow2_log_path(noise)
            @test pickvec(names, values, "gp_rt") ≈ expected rtol=1e-12 atol=1e-12
            read = BayesianRegressionModels._rk_value_reader(rk, (:gp_step, :gp_rt))(u)
            @test read.gp_step ≈ noise rtol=1e-12 atol=1e-12
            @test read.gp_rt ≈ expected rtol=1e-12 atol=1e-12
            # Centred over the window, held after the last change.
            @test abs(sum(read.gp_rt[1:CUMGP_NCENTRE])) < 1e-12
            @test allequal(read.gp_rt[CUMGP_N_OBS:end])
        end
    end
end

# The vector built by vcat has no declared rows, but its sum is scalar.
@stestset "RKBRMI checks the scalar reduction of a whole cumulated path" begin
    unplaced = @brm(begin
        gp_step ~ 0 + hsgp(step; k = 8, c = 1.5)
        gp_level = vcat(0.0, cumsum(gp_step))
        gp_rt = gp_level[hold_pos] .- sum(gp_level) / (n_gp + 1)
        sigma ~ Exponential(1)
        mu ~ 1 + offset(gp_rt)
        y .~ Normal.(mu, sigma)
    end)(CUMGP_DATA)
    rk = RKBRMI(unplaced)
    problem = rk_logdensity_problem(rk; ad_backend=NLME_AD)
    sb = SBBRMI(unplaced; mod=@__MODULE__)
    stan_problem = cumgp_instantiate(sb)
    transport = brm_coordinate_transport(rk, sb, BS.param_unc_names(stan_problem.model))
    u = collect(range(-0.43, 0.51; length=length(transport)))
    value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
    stan_u = brm_rk_point_to_stan(transport, u)
    stan_value, stan_gradient = BS.log_density_gradient!(stan_problem.model,
        stan_u, zeros(length(stan_u)); propto=false, jacobian=true)
    @test value ≈ stan_value + transport.logdensity_offset atol=1e-9 rtol=1e-12
    @test gradient ≈ brm_stan_gradient_to_rk(transport, u, stan_gradient) atol=1e-8 rtol=1e-10
    values = BayesianRegressionModels._rk_value_reader(rk, (:gp_level, :gp_rt))(u)
    @test values.gp_rt ≈ values.gp_level[CUMGP_DATA.hold_pos] .-
        sum(values.gp_level) / length(values.gp_level)
end

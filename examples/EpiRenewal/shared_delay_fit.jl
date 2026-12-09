# Fit `epirenewal_shared_delay_model` to `shared_delay.jl`'s simulation on RKBRMI
# (WarmupHMC, Enzyme reverse mode) and check it recovers the delay and every
# zone's reproduction number. From the repository root, with BRM's test
# environment:
#
#     julia --project=test examples/EpiRenewal/shared_delay_fit.jl
#
# Writes `examples/EpiRenewal/results/shared_delay.json`.
using JSON, Printf, LogDensityProblems, WarmupHMC, MCMCDiagnosticTools
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, ADTypes
using DifferentiationInterface: AutoEnzyme
using Random, Statistics, Distributions, BayesianRegressionModels
include(joinpath(@__DIR__, "src", "EpiRenewal.jl"))
using .EpiRenewal
include(joinpath(@__DIR__, "models.jl"))
include(joinpath(@__DIR__, "shared_delay.jl"))

sim = simulate_shared_delay()
data = shared_delay_data(sim)
rk = RKBRMI(epirenewal_shared_delay_model(data))
problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
built, plan = rk.model, rk_bound_plan(rk)
values = prepare_query(built, plan, (:mu_delay, :sigma_delay, :log_R))
dim = LogDensityProblems.dimension(problem)
inits = [0.1 .* randn(Xoshiro(70 + c), dim) for c in 1:4]
run_fit(seed) = completion_warmup_mcmc([Xoshiro(seed + c) for c in 1:4], problem;
                                       init=inits, min_completed=4, n_draws=1000)
first_secs = @elapsed run_fit(2000)
secs = @elapsed out = run_fit(1000)
chains = [r.posterior_position for r in out.results]
arr = permutedims(cat([permutedims(c) for c in chains]...; dims=3), (1, 3, 2))
ess, rhat = MCMCDiagnosticTools.ess(arr), MCMCDiagnosticTools.rhat(arr)
draws = reduce(hcat, chains)
vals = [Base.invokelatest(values, draws[:, j]) for j in axes(draws, 2)]
mu = [v[1] for v in vals]; sigma = [v[2] for v in vals]
# log R per row, ordered by zone then day: T × P per draw
logR = cat([reshape(collect(v[3]), sim.T, sim.P) for v in vals]...; dims=3)
band(x) = Dict("mean" => mean(x), "q05" => quantile(x, 0.05), "q95" => quantile(x, 0.95))
covered(x, truth) = quantile(x, 0.05) <= truth <= quantile(x, 0.95)
truth = sim.truth
R_rows = [merge(Dict("zone" => sim.zones[g], "day" => t, "truth" => sim.R[t, g]), band(exp.(logR[t, g, :])))
          for g in 1:sim.P for t in 1:sim.T]
R_coverage = mean(covered(exp.(logR[t, g, :]), sim.R[t, g]) for g in 1:sim.P for t in 1:sim.T)
R_abs_error = mean(abs(median(exp.(logR[t, g, :])) - sim.R[t, g]) for g in 1:sim.P for t in 1:sim.T)
result = Dict(
    "truth" => Dict(pairs(truth)),
    "mu_delay" => band(mu), "sigma_delay" => band(sigma),
    "mu_delay_covered" => covered(mu, truth.mu_delay),
    "sigma_delay_covered" => covered(sigma, truth.sigma_delay),
    "R_90_coverage" => R_coverage, "R_mean_abs_error_of_median" => R_abs_error,
    "R" => R_rows, "linelist_cases" => length(sim.linelist), "linelist_rows" => length(data.report_delay),
    "count_rows" => length(data.cases), "dimension" => dim,
    "min_ess" => minimum(ess), "max_rhat" => maximum(rhat),
    "wall_s" => secs, "first_wall_s" => first_secs, "threads" => Threads.nthreads())
mkpath(joinpath(@__DIR__, "results"))
open(io -> JSON.print(io, result, 2), joinpath(@__DIR__, "results", "shared_delay.json"), "w")
@printf "delay: mu %.3f [%.3f, %.3f] (truth %.2f), sigma %.3f [%.3f, %.3f] (truth %.2f)\n" mean(mu) quantile(mu, 0.05) quantile(mu, 0.95) truth.mu_delay mean(sigma) quantile(sigma, 0.05) quantile(sigma, 0.95) truth.sigma_delay
@printf "R(t, zone): 90%% bands cover the truth on %.1f%% of %d zone-days; mean |median - truth| %.3f\n" 100R_coverage sim.T * sim.P R_abs_error
@printf "fit: %.1f s (first %.1f s), dimension %d, min ESS %.0f, max R-hat %.3f\n" secs first_secs dim minimum(ess) maximum(rhat)

# Delays that vary by zone: BRM's censored-delay family with group-level terms
# against epidist's own program and fit.
#
#   julia --project=test research/epidist/epidist_zones.jl <dir> [fit]
#
# <dir> holds what `epidist_zones_reference.R` wrote: `zones_meta.json`,
# `epidist_zones.stan`, `epidist_zones.data.json` and `epidist_fit.json`.
#
# 1. Likelihood parity. epidist's program has brms's `prior_only` switch, so
#    its log likelihood at a point is its full log density minus its
#    prior-only log density. BRM's RKBRMI answers its likelihood query at the
#    point whose per-row `mu` and `sigma` are epidist's (checked to 1e-12
#    before comparing), on epidist's own aggregated rows. Where the two differ
#    by more than 1e-10 relative, both are compared with a 256-bit quadrature
#    of the law (the oracle of `test/censored_delays.jl`).
# 2. With `fit`: WarmupHMC fits of the BRM model (RKBRMI, epidist's priors) next
#    to epidist's own brms fit, and both against the simulation's truth.
#
# Writes `<dir>/zones_parity.json` and, with `fit`, `<dir>/zones_fits.json`.
using JSON, Random, Statistics, Printf, SpecialFunctions
using LogDensityProblems, BridgeStan, WarmupHMC, MCMCDiagnosticTools
using BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, ADTypes
using DifferentiationInterface: AutoEnzyme

const DIR = abspath(ARGS[1])
const FIT = length(ARGS) >= 2 && ARGS[2] == "fit"

num(x::Number) = Float64(x)
num(x::AbstractString) = x == "Inf" ? Inf : x == "-Inf" ? -Inf : parse(Float64, x)
meta = JSON.parsefile(joinpath(DIR, "zones_meta.json"))
standata = JSON.parsefile(joinpath(DIR, "epidist_zones.data.json"))
const ZONES = String.(meta["zones"])          # brms's level order: sorted labels
J1, J2 = Int.(standata["J_1"]), Int.(standata["J_2"])
J1 == J2 || error("epidist's mu and sigma zone indices differ")
all(==(1), num.(standata["Z_1_1"])) && all(==(1), num.(standata["Z_2_sigma_1"])) ||
    error("expected intercept-only group terms")
# `marginal_lognormal_lpmf(Y | mu, sigma, relative_obs_time, pwindow, swindow,
# delay_upr, delay_min, ...)`: the argument order of epidist's generated program.
delay = num.(standata["Y"])
obs_time, pwindow, swindow = num.(standata["vreal1"]), num.(standata["vreal2"]), num.(standata["vreal3"])
num.(standata["vreal4"]) == delay .+ swindow || error("delay_upr is not delay_lwr + swindow")
all(iszero, num.(standata["vreal5"])) || error("delay_min ≠ 0 is not covered by this script")
const DF = (; delay, obs_time, pwindow, swindow, n=round.(Int, num.(standata["weights"])),
              zone=ZONES[J1])
N = length(delay)
@info "epidist zone data" N linelist = meta["n_linelist"] zones = ZONES

# ---------------------------------------------------------------- epidist's program
# Its own `prior_only = 1` data switch leaves out the likelihood.
stan_file = joinpath(DIR, "epidist_zones.stan")
prior_json = joinpath(mktempdir(), "prior_only.data.json")
open(io -> JSON.print(io, merge(standata, Dict("prior_only" => 1))), prior_json, "w")
epi = BridgeStan.StanModel(stan_file, joinpath(DIR, "epidist_zones.data.json"))
epi_prior = BridgeStan.StanModel(stan_file, prior_json)
epi_names = BridgeStan.param_unc_names(epi)
@info "epidist coordinates" epi_names
epi_loglik(u) = BridgeStan.log_density(epi, u; propto=false) - BridgeStan.log_density(epi_prior, u; propto=false)
idx(name) = findfirst(==(name), epi_names)
# brms's per-row mu and sigma at its unconstrained point u.
function epi_rows(u)
    sd1, sd2 = exp(u[idx("sd_1.1")]), exp(u[idx("sd_2.1")])
    z1 = [u[idx("z_1.1.$k")] for k in eachindex(ZONES)]
    z2 = [u[idx("z_2.1.$k")] for k in eachindex(ZONES)]
    mu = u[idx("Intercept")] .+ sd1 .* z1[J1]
    sigma = exp.(u[idx("Intercept_sigma")] .+ sd2 .* z2[J2])
    mu, sigma
end

# ---------------------------------------------------------------- BRM's model
# epidist's defaults: normal(1, 1) and normal(-0.7, 0.4) on the intercepts,
# half student_t(3, 0, 3) on both zone scales (read from its program).
const ZONES_BRM = @brm begin
    mu ~ 1 + (1 | zone)
    log(sigma) ~ 1 + (1 | zone)
    effect(mu, Intercept) ~ Normal(1.0, 1.0)
    effect(sigma, Intercept) ~ Normal(-0.7, 0.4)
    sd(mu, zone) ~ truncated(LocationScale(0.0, 3.0, TDist(3.0)); lower=0.0)
    sd(sigma, zone) ~ truncated(LocationScale(0.0, 3.0, TDist(3.0)); lower=0.0)
    delay ~ weighted(double_interval_censored(LogNormal(mu, sigma);
        primary_event=Uniform(0, pwindow), upper=obs_time, interval=swindow), fweights(n))
end
const AD = AutoEnzyme(; mode=Enzyme.Reverse)
brmi = ZONES_BRM(DF)
rk = RKBRMI(brmi)
problem = rk_logdensity_problem(rk; ad_backend=AD)
built, plan = rk.model, rk_bound_plan(rk)
rk_names = string.(coordinate_names(built.layout))
@info "BRM coordinates" rk_names
likelihood = prepare_query(built, plan, :likelihood)
rows = prepare_query(built, plan, (:mu, :sigma))
rk_rows(u) = map(x -> x .+ zero(DF.delay), Base.invokelatest(rows, u))

# The RK point with epidist's per-row values: intercepts and log scales by name;
# each zone's standardized effect at the coordinate that moves that zone's rows,
# found by probing. Checked to 1e-12 before use.
rk_index(pattern) = (i = findall(n -> occursin(pattern, n), rk_names); length(i) == 1 ||
    error("$(length(i)) RK coordinates match $pattern: $rk_names"); only(i))
function zone_coordinates(target)
    found = Dict{Int,Int}()
    base = rk_rows(zeros(length(rk_names)))[target]
    for (i, name) in enumerate(rk_names)
        occursin(".z", name) || continue
        u = zeros(length(rk_names)); u[i] = 1.0
        moved = findall(abs.(rk_rows(u)[target] .- base) .> 1e-9)
        isempty(moved) && continue
        zs = unique(DF.zone[moved])
        length(zs) == 1 && length(moved) == count(==(only(zs)), DF.zone) || continue
        found[findfirst(==(only(zs)), ZONES)] = i
    end
    length(found) == length(ZONES) || error("found zone coordinates $found for output $target")
    [found[k] for k in eachindex(ZONES)]
end
# Candidate names for intercepts and scales; the 1e-12 row check below guards them.
const RK_MU_Z, RK_SIGMA_Z = zone_coordinates(1), zone_coordinates(2)
@info "zone coordinates" mu = rk_names[RK_MU_Z] sigma = rk_names[RK_SIGMA_Z]
function to_rk(u)
    v = zeros(length(rk_names))
    v[rk_index("mu_Intercept")] = u[idx("Intercept")]
    v[rk_index("sigma_Intercept")] = u[idx("Intercept_sigma")]
    scale_mu = only(filter(i -> startswith(rk_names[i], "b_mu__") && occursin(".tau", rk_names[i]), eachindex(rk_names)))
    scale_sigma = only(filter(i -> startswith(rk_names[i], "b_sigma__") && occursin(".tau", rk_names[i]), eachindex(rk_names)))
    v[scale_mu] = u[idx("sd_1.1")]
    v[scale_sigma] = u[idx("sd_2.1")]
    v[RK_MU_Z] = [u[idx("z_1.1.$k")] for k in eachindex(ZONES)]
    v[RK_SIGMA_Z] = [u[idx("z_2.1.$k")] for k in eachindex(ZONES)]
    v
end

# ---------------------------------------------------------------- likelihood parity
rng = Xoshiro(20261209)
points = map(1:100) do _
    u = zeros(length(epi_names))
    u[idx("Intercept")] = 1.8 + 0.3 * randn(rng)
    u[idx("Intercept_sigma")] = log(0.5) + 0.3 * randn(rng)
    u[idx("sd_1.1")] = log(0.3) + 0.5 * randn(rng)
    u[idx("sd_2.1")] = log(0.2) + 0.5 * randn(rng)
    for k in eachindex(ZONES)
        u[idx("z_1.1.$k")] = randn(rng)
        u[idx("z_2.1.$k")] = randn(rng)
    end
    u
end
row_errors, diffs, finite = Float64[], Float64[], 0
for u in points
    mu, sigma = epi_rows(u)
    v = to_rk(u)
    rmu, rsigma = rk_rows(v)
    push!(row_errors, max(maximum(abs, rmu .- mu), maximum(abs, rsigma .- sigma) / minimum(sigma)))
    a, b = epi_loglik(u), Base.invokelatest(likelihood, v)
    if isfinite(a) && isfinite(b)
        global finite += 1
        push!(diffs, abs(a - b) / max(1.0, abs(a)))
    end
end
maximum(row_errors) < 1e-12 || error("the RK point does not reproduce epidist's rows: $(maximum(row_errors))")
@printf "likelihood parity at %d points (%d finite): max rel |Δ| = %.3e, median %.3e; row values within %.1e\n" length(points) finite maximum(diffs) median(diffs) maximum(row_errors)

# Where they differ: each against a 256-bit tanh-sinh quadrature of the law.
function tanh_sinh(f, a, b; h=1 / 128, smax=4.5)
    T = typeof(float(a)); h, half = T(h), (b - a); total = zero(T)
    for s in -smax:Float64(h):smax
        v = T(pi) / 2 * sinh(T(s)); e = exp(-2v); t = a + half / (1 + e)
        weight = T(pi) / 2 * cosh(T(s)) / cosh(v)^2
        (t <= a || t >= b) && continue
        total += weight * f(t)
    end
    h * half / 2 * total
end
lognormal_cdf(t, m, s) = t <= 0 ? zero(t) : erfc(-(log(t) - m) / (s * sqrt(big(2)))) / 2
# P(l <= delay < u) for a delay from a Uniform(0, w) primary: ∫_l^u (F(t) - F(t - w)) / w dt
oracle_mass(l, u, w, m, s) = tanh_sinh(t -> (lognormal_cdf(t, m, s) - lognormal_cdf(t - w, m, s)) / w, big(l), big(u))
oracle_loglik(mu, sigma) = setprecision(BigFloat, 256) do
    sum(eachindex(DF.delay)) do i
        m, s, d, w, T = big(mu[i]), big(sigma[i]), DF.delay[i], DF.pwindow[i], DF.obs_time[i]
        # the normaliser in pieces at the window's corners, each smooth for the quadrature
        normaliser = sum(oracle_mass(a, b, w, m, s) for (a, b) in zip([0.0, w], [w, T]) if b > a)
        DF.n[i] * Float64(log(oracle_mass(d, d + DF.swindow[i], w, m, s)) - log(normaliser))
    end
end
disagree = filter(u -> (a = epi_loglik(u); abs(a - Base.invokelatest(likelihood, to_rk(u))) / max(1.0, abs(a)) > 1e-10), points)
oracle_rows = map(disagree) do u
    o = oracle_loglik(epi_rows(u)...)
    (; brm=Base.invokelatest(likelihood, to_rk(u)) - o, epidist=epi_loglik(u) - o)
end
brm_err = isempty(oracle_rows) ? 0.0 : maximum(r -> abs(r.brm), oracle_rows)
epi_err = isempty(oracle_rows) ? 0.0 : maximum(r -> abs(r.epidist), oracle_rows)
@printf "%d points differ by more than 1e-10 relative; there, max |BRM - oracle| = %.2e, max |epidist - oracle| = %.2e\n" length(disagree) brm_err epi_err
parity = Dict("points" => length(points), "finite" => finite,
              "max_row_value_error" => maximum(row_errors),
              "max_rel_loglik_diff" => maximum(diffs), "median_rel_loglik_diff" => median(diffs),
              "points_differing" => length(disagree),
              "max_abs_brm_minus_oracle" => brm_err, "max_abs_epidist_minus_oracle" => epi_err)
open(io -> JSON.print(io, Dict("N_rows" => N, "N_linelist" => meta["n_linelist"], "parity" => parity,
                               "rk_coordinates" => rk_names, "epidist_coordinates" => epi_names), 2),
     joinpath(DIR, "zones_parity.json"), "w")

# ---------------------------------------------------------------- fits
if FIT
    epi_fit = JSON.parsefile(joinpath(DIR, "epidist_fit.json"))
    summary = Dict(r["variable"] => r for r in epi_fit["summary"])
    inits = [zeros(length(rk_names)) .+ 0.1 .* randn(Xoshiro(77 + c), length(rk_names)) for c in 1:4]
    run_fit(seed) = completion_warmup_mcmc([Xoshiro(seed + c) for c in 1:4], problem;
                                           init=inits, min_completed=4, n_draws=1000)
    cold = @elapsed run_fit(2000)
    secs = @elapsed out = run_fit(1000)
    draws = reduce(hcat, [r.posterior_position for r in out.results])      # dim × draws
    # Each zone's meanlog and sdlog per draw, from the rows of that zone.
    first_row = [findfirst(==(z), DF.zone) for z in ZONES]
    per_zone = [rk_rows(draws[:, j]) for j in axes(draws, 2)]
    meanlog = [p[1][first_row[k]] for p in per_zone, k in eachindex(ZONES)]
    sdlog = [p[2][first_row[k]] for p in per_zone, k in eachindex(ZONES)]
    chains = [r.posterior_position for r in out.results]
    arr = permutedims(cat([permutedims(c) for c in chains]...; dims=3), (1, 3, 2))
    ess_, rhat_ = MCMCDiagnosticTools.ess(arr), MCMCDiagnosticTools.rhat(arr)
    truth = Dict(r["zone"] => r for r in meta["truth"])     # one record per zone
    zones_out = map(eachindex(ZONES)) do k
        z = ZONES[k]
        epi_m = summary["b_Intercept"]["mean"] + summary["r_zone[$z,Intercept]"]["mean"]
        epi_s = summary["b_sigma_Intercept"]["mean"] + summary["r_zone__sigma[$z,Intercept]"]["mean"]
        Dict("zone" => z, "truth_meanlog" => truth[z]["meanlog"], "truth_sdlog" => truth[z]["sdlog"],
             "brm_meanlog" => Dict("mean" => mean(meanlog[:, k]), "q5" => quantile(meanlog[:, k], 0.05),
                                   "q95" => quantile(meanlog[:, k], 0.95)),
             "brm_sdlog" => Dict("mean" => mean(sdlog[:, k]), "q5" => quantile(sdlog[:, k], 0.05),
                                 "q95" => quantile(sdlog[:, k], 0.95)),
             # epidist's posterior means of the intercept plus the zone effect (sums of means).
             "epidist_meanlog_mean" => epi_m, "epidist_log_sdlog_mean" => epi_s)
    end
    for r in zones_out
        @printf "zone %s: meanlog truth %.2f  BRM %.3f [%.3f, %.3f]  epidist %.3f | sdlog truth %.2f  BRM %.3f [%.3f, %.3f]  epidist exp(mean log) %.3f\n" r["zone"] r["truth_meanlog"] r["brm_meanlog"]["mean"] r["brm_meanlog"]["q5"] r["brm_meanlog"]["q95"] r["epidist_meanlog_mean"] r["truth_sdlog"] r["brm_sdlog"]["mean"] r["brm_sdlog"]["q5"] r["brm_sdlog"]["q95"] exp(r["epidist_log_sdlog_mean"])
    end
    @printf "BRM RKBRMI fit: %.1f s warm (%.1f s first); min ess %.0f, max rhat %.3f; epidist wall %.1f s incl. compile\n" secs cold minimum(ess_) maximum(rhat_) epi_fit["wall_s"]
    open(io -> JSON.print(io, Dict("zones" => zones_out, "brm_wall_s" => secs, "brm_first_wall_s" => cold,
                                   "brm_min_ess" => minimum(ess_), "brm_max_rhat" => maximum(rhat_),
                                   "brm_ess" => ess_, "brm_rhat" => rhat_, "rk_coordinates" => rk_names,
                                   "epidist_wall_s" => epi_fit["wall_s"],
                                   "epidist_divergences" => epi_fit["divergences"],
                                   "threads" => Threads.nthreads()), 2),
         joinpath(DIR, "zones_fits.json"), "w")
end

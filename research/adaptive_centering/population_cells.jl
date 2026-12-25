# Population cells on a synthetic version of the shape in snag
# adaptive-centrin-fe1c24fa: `adaptive_centering_problem(sb, problem, backend)`
# with its population cells (the default) against `population = false` (only
# the random-effect cells adapt; every population coefficient keeps its
# emitted, centred frame), under NUTS through WarmupHMC's completion sampler.
#
# What defines the benchmark, all below:
# - data: `reporter_data(; seed=20261219)`, 61 groups x 20 rows; three binary
#   responses (logistic margins) whose group intercepts are drawn correlated
#   (SD 0.6, correlation 0.5). `a` and `c` each have 8 standard-normal slopes
#   of which two are non-zero (0.6, -0.4); `b` has 6 standard-normal slopes
#   drawn as 0.03 N(0, 1), so their shared scale `s` sits near 0, where a
#   centred slope crawls along the funnel `beta_k ~ Normal(0, s)`;
# - model and priors: `model`, as written. `a_lp` and `c_lp` each carry a
#   whole-predictor `r2d2(R2 = Beta(1, 1), alpha = 0.5)` (8 slope cells each),
#   `b_lp`'s 6 slopes share `s ~ Exponential(1)` (6 cells, compiled centred),
#   `a_lp`'s and `c_lp`'s intercepts share the correlated block `(1 | p | g)`
#   (122 cells) and `b_lp`'s has its own `(1 | g)` (61 cells). SBBRMI scopes
#   an R2D2 decomposition to every predictor of a shared block or to none, so
#   `b_lp` cannot join `p`;
# - sampling: `completion_warmup_mcmc` with WarmupHMC's defaults apart from
#   `min_completed = n_chains` (every chain runs to the end; a quorum would
#   select chains by speed), no admission screen (`stuck_stepsize_ratio = Inf`,
#   `max_admitted_divergent_fraction = 1.0`, `max_admitted_log_mass_gap = Inf`:
#   a screened-out chain is a result of the comparison, reported with its
#   divergences, not dropped) and `n_draws = 1000`; chain `i` of an arm uses
#   `Xoshiro(1000seed + i)`, the same RNGs in both arms; AutoEnzyme(Reverse)
#   gradients; WarmupHMC's default `init`;
# - timing: each wrapper's gradient (and the plain Stan target's) is timed
#   first, as microseconds per `logdensity_and_gradient` call over 50 fixed
#   points after compilation, and each arm then runs one short untimed chain,
#   so that neither timed arm pays for compilation: an arm's `seconds` is the
#   wall time of its timed run alone. Wrappers keep their adaptation state, so
#   every timed arm builds a fresh one;
# - reported per chain: model-gradient calls (all, and behind the final
#   draws), calls per retained draw, step size and divergences; per arm: the
#   spread of calls per draw (max / min over chains), minimum bulk and tail ESS
#   and maximum R-hat over every coordinate (MCMCDiagnosticTools `ess_rhat`),
#   and the same over the shared-scale slopes and `s`.
#
#     julia -t 4 --project=test research/adaptive_centering/population_cells.jl [seed] [n_chains] [n_draws] [output_dir]
using BayesianRegressionModels, Distributions, Random, LinearAlgebra, Statistics
using StanBlocks, Enzyme, LogDensityProblems, WarmupHMC, MCMCDiagnosticTools
using DifferentiationInterface: AutoEnzyme
const BRM = BayesianRegressionModels
const AD = AutoEnzyme(; mode=Enzyme.Reverse)

function reporter_data(; G=61, per=20, seed=20261219)
    rng = Xoshiro(seed)
    n = G * per
    g = repeat(1:G; inner=per)
    L = cholesky([1.0 0.5 0.5; 0.5 1.0 0.5; 0.5 0.5 1.0]).L
    u = 0.6 .* (L * randn(rng, 3, G))
    Xa, Xc, Xb = randn(rng, n, 8), randn(rng, n, 8), randn(rng, n, 6)
    beta_a = [0.6, -0.4, 0, 0, 0, 0, 0, 0]
    beta_c = [0, 0, 0.6, 0, -0.4, 0, 0, 0]
    beta_b = 0.03 .* randn(rng, 6)
    logistic(v) = inv(1 + exp(-v))
    draw(eta) = Int.(rand(rng, n) .< logistic.(eta))
    ya = draw(-0.2 .+ Xa * beta_a .+ u[1, g])
    yc = draw(0.3 .+ Xc * beta_c .+ u[2, g])
    yb = draw(0.0 .+ Xb * beta_b .+ u[3, g])
    cols(prefix, X) = (Symbol(prefix, j) => X[:, j] for j in axes(X, 2))
    (; g, ya, yc, yb, cols("xa", Xa)..., cols("xc", Xc)..., cols("xb", Xb)...)
end

model(d) = @brm d begin
    a_lp ~ 1 + xa1 + xa2 + xa3 + xa4 + xa5 + xa6 + xa7 + xa8 + (1 | p | g)
    effect(a_lp, :) ~ r2d2(R2 = Beta(1, 1), alpha = 0.5)
    c_lp ~ 1 + xc1 + xc2 + xc3 + xc4 + xc5 + xc6 + xc7 + xc8 + (1 | p | g)
    effect(c_lp, :) ~ r2d2(R2 = Beta(1, 1), alpha = 0.5)
    s ~ Exponential(1)
    b_lp ~ 1 + xb1 + xb2 + xb3 + xb4 + xb5 + xb6 + (1 | g)
    effect(b_lp, xb1) ~ Normal(0, s)
    effect(b_lp, xb2) ~ Normal(0, s)
    effect(b_lp, xb3) ~ Normal(0, s)
    effect(b_lp, xb4) ~ Normal(0, s)
    effect(b_lp, xb5) ~ Normal(0, s)
    effect(b_lp, xb6) ~ Normal(0, s)
    cor(:, p) ~ LKJCholesky(2, 4)
    ya .~ BernoulliLogit.(a_lp)
    yc .~ BernoulliLogit.(c_lp)
    yb .~ BernoulliLogit.(b_lp)
end

# Microseconds per `logdensity_and_gradient` call over 50 fixed points, for about
# `seconds`, after one compiling call.
function gradient_cost(p, d; seconds=5)
    rng = Xoshiro(7)
    xs = [0.3 .* randn(rng, d) for _ in 1:50]
    LogDensityProblems.logdensity_and_gradient(p, xs[1])
    n, t0 = 0, time_ns()
    while time_ns() - t0 < seconds * 1e9
        foreach(x -> LogDensityProblems.logdensity_and_gradient(p, x), xs)
        n += length(xs)
    end
    (time_ns() - t0) / n / 1e3
end

function summarize(label, out, names, focus, n_draws, us_per_gradient)
    chains = [Matrix(r.posterior_position)[:, 1:n_draws] for r in out.results]
    A = permutedims(cat((permutedims(c) for c in chains)...; dims=3), (1, 3, 2))
    ess, rhat = ess_rhat(A)
    tail = ess_rhat(A; kind=:tail)[1]
    sel = findall(in(focus), names)
    per_chain = map(out.completion.chains) do c
        r = only(r for r in out.results if r.chain_index == c.chain_index)
        (; arm=label, chain=c.chain_index, status=c.status,
           gradient_calls=c.gradient_calls,
           sampling_gradient_calls=c.sampling_gradient_calls,
           calls_per_draw=c.gradient_calls / n_draws,
           sampling_calls_per_draw=c.sampling_gradient_calls / r.n_samples,
           stepsize=c.stepsize, divergences=r.n_divergent_samples,
           seconds=c.finished_at_seconds)
    end
    calls = [c.calls_per_draw for c in per_chain]
    arm = (; arm=label, n_completed=out.completion.n_completed,
        us_per_gradient=round(us_per_gradient; digits=1),
        calls_spread=maximum(calls) / minimum(calls),
        min_calls_per_draw=minimum(calls), max_calls_per_draw=maximum(calls),
        min_bulk_ess=minimum(ess), min_tail_ess=minimum(tail), max_rhat=maximum(rhat),
        focus_min_bulk_ess=minimum(ess[sel]), focus_max_rhat=maximum(rhat[sel]),
        divergences=out.completion.n_divergent_samples,
        seconds=out.completion.elapsed_seconds)
    println(label, ": ", arm)
    foreach(c -> println("    ", c), per_chain)
    worst = sortperm(rhat; rev=true)[1:5]
    foreach(j -> println("    R-hat ", round(rhat[j]; digits=3), " ESS ",
                         round(ess[j]; digits=1), "  ", names[j]), worst)
    flush(stdout)
    arm, per_chain
end

function write_tsv(path, rows)
    open(path, "w") do io
        println(io, join(keys(first(rows)), '\t'))
        foreach(r -> println(io, join(values(r), '\t')), rows)
    end
end

function run(; seed=1, n_chains=4, n_draws=1000, output_dir=nothing)
    sb = SBBRMI(model(reporter_data()); mod=@__MODULE__)
    problem = Base.invokelatest(stan_instantiate, sb)
    names = StanBlocks.BridgeStan.param_unc_names(problem.model)
    focus = vcat(["s"], filter(n -> startswith(n, "pop_b_lp_beta_pop."), names))
    rows = adaptive_centering_controls(adaptive_centering_problem(sb, problem, AD; block_means=false), sb)
    println("Julia ", VERSION, "; threads ", Threads.nthreads(), "; dim ", length(names),
            "; cells ", length(rows), " (", count(r -> r.family === :pop, rows), " :pop)")
    rngs() = [Xoshiro(1000seed + i) for i in 1:n_chains]
    sample(adaptive, rngs, n_draws) = completion_warmup_mcmc(rngs, adaptive;
        min_completed=length(rngs), n_draws, stuck_stepsize_ratio=Inf,
        max_admitted_divergent_fraction=1.0, max_admitted_log_mass_gap=Inf)
    arm_list = (("population cells", true), ("population = false", false))
    stan_us = gradient_cost(problem, length(names))
    cost = Dict(population => gradient_cost(
        adaptive_centering_problem(sb, problem, AD; block_means=false, population), length(names))
        for (_, population) in arm_list)
    println("µs per gradient: plain Stan ", round(stan_us; digits=1), "; ",
            join(("$label " * string(round(cost[population]; digits=1))
                  for (label, population) in arm_list), "; "))
    for (_, population) in arm_list
        sample(adaptive_centering_problem(sb, problem, AD; block_means=false, population), [Xoshiro(0)], 10)
    end
    arms, chains = NamedTuple[], NamedTuple[]
    for (label, population) in arm_list
        adaptive = adaptive_centering_problem(sb, problem, AD; block_means=false, population)
        out = sample(adaptive, rngs(), n_draws)
        arm, per_chain = summarize(label, out, names, focus, n_draws, cost[population])
        push!(arms, merge(arm, (; stan_us_per_gradient=round(stan_us; digits=1))))
        append!(chains, per_chain)
    end
    if !isnothing(output_dir)
        mkpath(output_dir)
        write_tsv(joinpath(output_dir, "arms_seed$(seed).tsv"), arms)
        write_tsv(joinpath(output_dir, "chains_seed$(seed).tsv"), chains)
    end
    (; arms, chains)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run(; seed=length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 1,
        n_chains=length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 4,
        n_draws=length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1000,
        output_dir=length(ARGS) >= 4 ? ARGS[4] : nothing)
end

# Fit-side probe: a count reading of the slot level inside the integrated `slot`
# component of the sparse Laplace, `integrate = (:trip_season, :slot, :prof_g)`,
# `solver = :exact`. Simulated data only.
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, LogDensityProblems
using Random, Statistics, LinearAlgebra, Distributions
using DifferentiationInterface: AutoEnzyme
import Enzyme
const BRM = BayesianRegressionModels

function simulate(; seed=1, S=40, P=5, T=30, N=300)
    rng = Xoshiro(seed)
    prof_of_slot = rand(rng, 1:P, S)
    slot = rand(rng, 1:S, N); prof_g = prof_of_slot[slot]
    trip_season = rand(rng, 1:T, N)
    day_type = rand(rng, ["wd", "sa"], N)
    b_slot = 0.8 .* randn(rng, S); b_prof = 0.5 .* randn(rng, P); b_ts = 0.3 .* randn(rng, T)
    base = Dict("wd" => 0.8, "sa" => 0.2)
    theta = [base[d] for d in day_type] .+ b_prof[prof_g] .+ b_slot[slot]
    n_prev = rand(rng, 3:30, N)
    prev_total = [rand(rng, Poisson(n_prev[i] * exp(theta[i]))) for i in 1:N]
    n = rand(rng, 1:6, N)
    mu = exp.(theta .+ b_ts[trip_season] .+ log.(n))
    shape = 5.0
    total = [rand(rng, NegativeBinomial(shape, shape / (shape + m))) for m in mu]
    lprev = log.((prev_total .+ 0.5) ./ n_prev)
    e_prev = sqrt.(1 ./ (prev_total .+ 0.5))
    (; day_type, prof_g, slot, trip_season, n_prev=float.(n_prev), log_n_prev=log.(n_prev),
       prev_total, log_n=log.(n), total, lprev, e_prev), (; b_slot, b_prof, b_ts, theta)
end

const poisson_reading = @brm begin
    theta ~ 0 + factor(day_type) + (1 | prof_g) + (1 | slot)
    log(m_prev) ~ 0 + offset(theta) + offset(log_n_prev)
    prev_total .~ Poisson.(m_prev)
    shape ~ Exponential(10.)
    log(mu) ~ 0 + factor(day_type) + offset(theta) + (1 | trip_season) + offset(log_n)
    total .~ NegativeBinomial2.(mu, shape)
end

const nb2_reading = @brm begin
    theta ~ 0 + factor(day_type) + (1 | prof_g) + (1 | slot)
    log(m_prev) ~ 0 + offset(theta) + offset(log_n_prev)
    shape ~ Exponential(10.)
    prev_total .~ NegativeBinomial2.(m_prev, n_prev .* shape)
    log(mu) ~ 0 + factor(day_type) + offset(theta) + (1 | trip_season) + offset(log_n)
    total .~ NegativeBinomial2.(mu, shape)
end

const gaussian_reading = @brm begin
    theta ~ 0 + factor(day_type) + (1 | prof_g) + (1 | slot)
    lprev .~ Normal.(theta, e_prev)
    shape ~ Exponential(10.)
    log(mu) ~ 0 + factor(day_type) + offset(theta) + (1 | trip_season) + offset(log_n)
    total .~ NegativeBinomial2.(mu, shape)
end

sparse_of(t) = hasproperty(t, :cells) ? t : (hasproperty(t, :problem) ? sparse_of(t.problem) : t)

function probe(builder, data; label, integrate=(:trip_season, :slot, :prof_g))
    ad = AutoEnzyme(; mode=Enzyme.Reverse)
    rk = RKBRMI(builder(data))
    t0 = time()
    lap = brm_laplace_problem(rk; ad_backend=ad, integrate, solver=:exact)
    build_s = time() - t0
    p = sparse_of(lap)
    d = LogDensityProblems.dimension(lap)
    println("== $label: dimension $d, built in $(round(build_s; digits=1)) s, type $(typeof(p).name.name)")
    if hasproperty(p, :cells)
        fams = Dict(Int8(1) => :poisson, Int8(2) => :binomial, Int8(3) => :nb2)
        rows = Dict{Tuple{Symbol,Any},Int}()
        for (r, f) in zip(p.response, p.family)
            k = (r, get(fams, f, f)); rows[k] = get(rows, k, 0) + 1
        end
        println("   regression row terms: ", rows, "; observation cells: ", length(p.cells),
                "; affine: ", p.affine, "; integrated: ", length(p.integrated))
    end
    rng = Xoshiro(7)
    for k in 1:3
        x = 0.1 .* randn(rng, d)
        t1 = time()
        v, g = LogDensityProblems.logdensity_and_gradient(lap, x)
        el = time() - t1
        u = normalize(randn(rng, d)); h = 1e-5
        fd = (LogDensityProblems.logdensity(lap, x .+ h .* u) -
              LogDensityProblems.logdensity(lap, x .- h .* u)) / 2h
        println("   point $k: value $(round(v; sigdigits=10)), finite $(isfinite(v) && all(isfinite, g)), ",
                "directional gradient $(round(dot(g, u); sigdigits=8)) vs central difference ",
                "$(round(fd; sigdigits=8)), $(round(el; digits=3)) s")
    end
    lap, rk
end

include(joinpath(@__DIR__, "..", "..", "test", "fitting_packages.jl"))
data, truth = simulate()
println("rows ", length(data.total), ", zero readings ", count(==(0), data.prev_total),
        ", readings below 5 ", count(<(5), data.prev_total))
for (label, builder) in (("Gaussian log reading (control)", gaussian_reading),
                         ("Poisson count reading", poisson_reading),
                         ("NB2 count reading, shape n_prev*shape", nb2_reading))
    try
        probe(builder, data; label)
    catch err
        println("== $label FAILED: ", sprint(showerror, err)[1:min(end, 3000)])
    end
end

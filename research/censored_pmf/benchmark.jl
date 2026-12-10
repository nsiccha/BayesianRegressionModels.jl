# Compare the current Gamma daily-mass helper with an immutable Git revision:
#   julia --project=test research/censored_pmf/benchmark.jl <baseline-sha>
# Both implementations use the SAME Julia, dependencies, inputs and process.
# This measures the helper, not a downstream renewal model or a sampler.
using BayesianRegressionModels, Enzyme, LinearAlgebra, Statistics

module BaselineCensoredPMF
using Distributions, Random
import SpecialFunctions, LogExpFunctions
macro _brm_source(def)
    esc(def)
end
end

function pmf_score(fn, D, w, drop_zero, shift, a, b)
    p = fn(D, w, drop_zero, true, shift, a, b)
    score = zero(a * b)
    for k in eachindex(p)
        score += (0.3 + k / length(p)) * log(p[k])
    end
    score
end

function pmf_three_score(fn, D, w, drop_zero, shift, a, b)
    pmf_score(fn, 41, w, true, shift, a, b) +
        pmf_score(fn, 31, w, false, shift, a + 1, b * 1.5) +
        pmf_score(fn, 31, w, false, shift, a * 0.6, b * 2)
end

function pmf_gradient(score, fn, D, w, drop_zero, shift, a, b)
    g, v = Enzyme.autodiff(Enzyme.ReverseWithPrimal, score, Enzyme.Active,
        Enzyme.Const(fn), Enzyme.Const(D), Enzyme.Const(w), Enzyme.Const(drop_zero),
        Enzyme.Const(shift), Enzyme.Active(a), Enzyme.Active(b))
    (v, g[end - 1], g[end])
end

function pmf_timing(fn, args; repetitions=300)
    total = 0.0
    started = time_ns()
    for i in 1:repetitions
        # Two nearby inputs prevent lifting a constant result out of the loop.
        a = args[end - 1] + (i % 2) * eps(args[end - 1])
        result = fn(args[1:end - 2]..., a, args[end])
        total += sum(result)
    end
    ((time_ns() - started) / repetitions, total)
end

function benchmark_censored_pmf(baseline; repetitions=300, batches=11)
    BLAS.set_num_threads(1)
    repo = normpath(joinpath(@__DIR__, "..", ".."))
    object = baseline * ":src/censored_delays.jl"
    source = read(`git -C $repo show $object`, String)
    source = first(split(source, "# ---- formula plan shared by both backends"))
    Base.include_string(BaselineCensoredPMF, source, "censored_delays_at_" * baseline)
    # Newly loaded baseline methods must be visible to this benchmark's calls.
    Base.invokelatest(_benchmark_censored_pmf, baseline, repetitions, batches)
end

function _benchmark_censored_pmf(baseline, repetitions, batches)
    before = BaselineCensoredPMF._cd_pmf_gamma
    after = BayesianRegressionModels._cd_pmf_gamma
    println("baseline=", baseline, " julia=", VERSION, " threads=", Threads.nthreads(),
        " blas_threads=", BLAS.get_num_threads())
    println("BRM=", pathof(BayesianRegressionModels), " Enzyme=", pathof(Enzyme))
    println("case,operation,before_min_us,after_min_us,before_median_us,after_median_us,median_speedup,max_absolute_difference")
    for (name, D, w, dz, shift, a, b) in (
        ("generation", 41, 1, true, 0, 2.5, 1.6),
        ("observation", 31, 1, false, 0, 4.0, 2.0),
        ("shape_below_one", 31, 1, false, 0, 0.7, 4.0),
        ("shifted", 52, 1, true, -6, 2.262, 1 / 0.126),
        ("two_day_window", 41, 2, true, 0, 2.5, 1.6),
        ("real_width", 41, 1.0, true, 0, 2.5, 1.6),
        ("noninteger_width", 41, 1.3, true, 0, 2.5, 1.6),
        ("three_gamma_pmfs", 41, 1, true, 0, 2.5, 1.6),
    )
        score = name == "three_gamma_pmfs" ? pmf_three_score : pmf_score
        gradient = (args...) -> pmf_gradient(score, args...)
        for (operation, fn) in (("value", score), ("gradient", gradient))
            oldargs = (before, D, float(w), dz, shift, a, b)
            newargs = (after, D, w, dz, shift, a, b)
            oldvalue, newvalue = fn(oldargs...), fn(newargs...)
            @assert all(isapprox.(oldvalue, newvalue; rtol=2e-9, atol=1e-9)) (name, operation, oldvalue, newvalue)
            delta = maximum(abs.(oldvalue .- newvalue))
            pmf_timing(fn, oldargs; repetitions=5)
            pmf_timing(fn, newargs; repetitions=5)
            oldtimes, newtimes = Float64[], Float64[]
            for batch in 1:batches
                # Interleave the two revisions to limit shared-host drift.
                if isodd(batch)
                    push!(oldtimes, first(pmf_timing(fn, oldargs; repetitions)))
                    push!(newtimes, first(pmf_timing(fn, newargs; repetitions)))
                else
                    push!(newtimes, first(pmf_timing(fn, newargs; repetitions)))
                    push!(oldtimes, first(pmf_timing(fn, oldargs; repetitions)))
                end
            end
            println(join((name, operation, minimum(oldtimes) / 1000,
                minimum(newtimes) / 1000, median(oldtimes) / 1000,
                median(newtimes) / 1000, median(oldtimes) / median(newtimes), delta), ','))
        end
    end
    nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Pass the full baseline Git commit SHA")
    benchmark_censored_pmf(only(ARGS))
end

# SAEM estimates of the warfarin PK model and of the joint PK/PD model on the
# public 32-subject data, for the comparison with the MCMC fits in
# docs/src/warfarin.md. Each model is lowered to RKBRMI and fitted by
# `brm_nlme_fit` with NLMEEstimation's `saem`, started from the prior medians;
# the fit maximises the marginal posterior of the population parameters under
# the declaration's own priors.
#
#   julia --startup-file=no --project=<env> research/warfarin/saem.jl [iterations] [pk] [joint]
#
# <env> is a copy of the test environment that adds NLMEEstimation and the ODE
# solver packages (docs/src/warfarin.md, "Reproduce").
#
# Writes results/saem/pk and results/saem/joint, each with population.tsv (the
# population estimates under the names of the MCMC population tables), fits.tsv
# (the run) and receipt.tsv, and results/saem/pk/subjects.tsv: each subject's PK
# parameters at its conditional mode, in the columns of
# results/pk_subject_medians.tsv.
#
# The joint model solves an ODE at the tolerances the model declares (relative
# 1e-5, absolute 1e-3). The search for the subjects' conditional modes finds few
# there, so the joint fit keeps the search's outcome instead of requiring a mode
# for every subject: results/saem/joint/modes.tsv says per subject whether one
# was found, and scan.tsv shows one subject's conditional log-likelihood at
# points closer together than the search's steps.

using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, StanBlocks
using NLMEEstimation: NLMEEstimation, saem, SAEMOptions
using OrdinaryDiffEqLowOrderRK, SciMLBase, SciMLSensitivity    # RKBRMI's ode_rk45
using Enzyme, Random

include(joinpath(@__DIR__, "..", "mcmc_harness.jl"))    # write_tsv, fmt
include(joinpath(@__DIR__, "joint_reproduce.jl"))       # reproduce.jl, data.jl, the models
include(joinpath(@__DIR__, "quantities.jl"))            # PK_QUANTITIES, PD_QUANTITIES

const SAEM_RESULTS = joinpath(@__DIR__, "results", "saem")

"One population quantity at the SAEM point, on the scale the MCMC table reports it."
function population_estimate(point, spec)
    value = spec.kind === :intercept ? getproperty(point, spec.logical).Intercept :
            spec.kind === :sd ? only(getproperty(point, spec.logical).sd) :
            getproperty(point, spec.logical)
    return spec.transform(value)
end

"What a results directory's numbers are the numbers of."
function write_saem_receipt(path, entries)
    rows = vcat(provenance_rows(),
                [("NLMEEstimation", string(pkgversion(NLMEEstimation)))],
                [(String(k), string(v)) for (k, v) in entries])
    write_tsv(path, ["key", "value"], rows)
end

"""
Fit `brmi` by SAEM from the prior medians and write `results/saem/<tag>/`: the
receipt first, then the population estimates of `quantities` and the run's
report. Returns `brm_nlme_fit`'s result.
"""
function saem_into(tag, brmi, quantities; model_source, seed, options, ebes=true,
                   estimator="brm_nlme_fit(RKBRMI(model), NLMEEstimation.saem), then empirical_bayes at the estimate")
    dir = joinpath(SAEM_RESULTS, tag)
    isdir(dir) || mkpath(dir)
    write_saem_receipt(joinpath(dir, "receipt.tsv"),
        ["model" => model_source,
         "data" => "research/warfarin/data/warfarin_data.txt (32 subjects) through data.jl",
         "estimator" => estimator,
         "start" => "prior medians (brm_nlme_start)",
         "options" => "SAEMOptions(iterations=$(options.iterations), burnin=$(options.burnin), mcmc_burnin=$(options.mcmc_burnin))",
         "seed" => seed])
    seconds = @elapsed fit = brm_nlme_fit(RKBRMI(brmi), saem; rng=Random.Xoshiro(seed), options, ebes)
    point = fit.estimates.point
    println("SAEM ", tag, " point: ", point)
    println("SAEM ", tag, " subject effects: ", fit.estimates.eta.names)
    write_tsv(joinpath(dir, "population.tsv"), ["quantity", "unit", "description", "estimate"],
              [(q.name, q.unit, q.description, fmt(population_estimate(point, q))) for q in quantities])
    write_tsv(joinpath(dir, "fits.tsv"),
              ["subjects", "objective", "iterations", "interrupted", "seconds"],
              [(length(fit.result.subjects), fit.result.objective, fit.result.iterations,
                fit.result.interrupted, round(seconds; digits=1))])
    println("SAEM ", tag, ": ", fit.result.iterations, " iterations, ", round(seconds; digits=0), " s")
    return fit
end

"""
Each subject's PK parameters at the SAEM estimate and its conditional mode:
the subject's value of each linear predictor (population intercept, weight
offset and the subject's effect), with the lag on the log scale as the cell
computes it.
"""
function subject_rows(fit, data)
    point, eta = fit.estimates.point, fit.estimates.eta
    column = Dict(subject => j for (j, subject) in enumerate(eta.subjects))
    # `eta.names` are "<predictor>:<coefficient>"; `eta.values` has one column per subject.
    effect(predictor, s) = eta.values[only(findall(==("$predictor:Intercept"), eta.names)), column[s]]
    return map(data.subject) do s
        lag_logit = point.lag_logit.Intercept + effect(:lag_logit, s)
        log_ka = point.log_ka.Intercept + effect(:log_ka, s)
        log_cl = point.log_cl0.Intercept + 0.75 * data.log_weight_ratio[s] + effect(:log_cl0, s)
        log_v = point.log_v0.Intercept + data.log_weight_ratio[s] + effect(:log_v0, s)
        (s, data.source_subject[s], -log1pexp(-lag_logit), log_ka, log_cl, log_v)
    end
end

"""
What the search for the conditional modes did for each subject: whether it
found a mode, its iterations, and the standardized gradient of the subject's
complete-data log-density where it stopped.
"""
function mode_search_rows(fit, data)
    search, subjects = fit.ebes, fit.estimates.eta.subjects
    length(subjects) == length(search.converged) ||
        error("the mode search and the estimates list different subjects")
    row = Dict(subject => k for (k, subject) in enumerate(subjects))
    return map(data.subject) do s
        k = row[s]
        (s, data.source_subject[s], search.converged[k] ? "yes" : "no", search.iterations[k],
         fmt(search.gradient_norm[k]))
    end
end

"""
One subject's conditional log-likelihood along one of its effects: at nine
points around where the mode search stopped, `spacings` prior standard
deviations of the effect apart, each value minus the value at the centre. On a
smooth log-likelihood a column's differences are proportional to the step, and
a hundred times smaller in the next column.
"""
function scan_rows(fit; subject=1, effect="log_r0:Intercept", spacings=(1e-3, 1e-5, 1e-7), steps=-4:4)
    result, search = fit.result, fit.ebes
    k = only(findall(==(subject), fit.estimates.eta.subjects))
    j = only(findall(==(effect), fit.estimates.eta.names))
    sd = sqrt(result.omega_matrix[j, j])
    stopped = search.modes isa AbstractMatrix ? search.modes[:, k] : copy(search.modes[k])
    value(offset) = begin
        eta = copy(stopped)
        eta[j] += offset * sd
        NLMEEstimation.conditional_loglikelihood(fit.model, search.subjects[k], result.theta,
                                                 result.sigma, eta)
    end
    centre = value(0.0)
    return [(step, (round(value(step * h) - centre; sigdigits=2) for h in spacings)...)
            for step in steps]
end

function saem_all(; iterations=300, seed=20261208, models=("pk", "joint"))
    data = warfarin_data()
    options = SAEMOptions(; iterations, burnin=iterations ÷ 2)
    if "pk" in models
        pk = saem_into("pk", warfarin_pk_brmi(data), PK_QUANTITIES;
                       model_source="research/warfarin/reproduce.jl (warfarin_pk_brmi)", seed, options)
        write_tsv(joinpath(SAEM_RESULTS, "pk", "subjects.tsv"),
                  ["subject", "source_subject", "pk_log_tlag", "pk_log_ka", "pk_log_cl", "pk_log_v"],
                  subject_rows(pk, data))
    end
    if "joint" in models
        joint = saem_into("joint", warfarin_joint_brmi(data), vcat(PK_QUANTITIES, PD_QUANTITIES);
                          model_source="research/warfarin/joint_reproduce.jl (warfarin_joint_brmi)",
                          seed=seed + 1, options, ebes=(; require_convergence=false),
                          estimator="brm_nlme_fit(RKBRMI(model), NLMEEstimation.saem; " *
                                    "ebes=(; require_convergence=false)): empirical_bayes at the " *
                                    "estimate, kept where it finds no mode")
        write_tsv(joinpath(SAEM_RESULTS, "joint", "modes.tsv"),
                  ["subject", "source_subject", "mode_found", "iterations", "standardized_gradient"],
                  mode_search_rows(joint, data))
        write_tsv(joinpath(SAEM_RESULTS, "joint", "scan.tsv"),
                  ["step", "h_1e_3", "h_1e_5", "h_1e_7"], scan_rows(joint))
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    saem_all(; iterations = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 300,
               models = length(ARGS) > 1 ? Tuple(ARGS[2:end]) : ("pk", "joint"))
end

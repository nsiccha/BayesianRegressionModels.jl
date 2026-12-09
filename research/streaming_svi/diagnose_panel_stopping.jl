# Does the current SVI stopping rule still report a premature plateau on the
# all-data panel of diagnose_panel.jl (todo 2026-11-01T13-39-26-728-03rfuds)?
# From the repo, after `julia --project=test test/setup_env.jl`:
#   julia --project=test research/streaming_svi/diagnose_panel_stopping.jl OUTPUT_DIR [long]
#   python3 research/streaming_svi/panel_stopping_check.py OUTPUT_DIR
# Both need the usual compute-token wrapper. Fits the batch of all six windows
# (8 subjects × 72 rows) in the mean-field family the oracle optimizes
# (centering = nothing, coupling = nothing) and in the default family, each
# with the todo's short controls (seeds 90-94) and with the default controls
# (seeds 90-91). With `long`, it runs instead diagnose_panel.jl's long controls
# (seeds 90-91): whether a later stop reaches the optimum the default stop misses.
include(joinpath(@__DIR__, "..", "..", "test", "fitting_packages.jl"))
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, Enzyme, Statistics
include(joinpath(@__DIR__, "..", "..", "test", "nlme_svi_streaming_fixture.jl"))
length(ARGS) in (1, 2) && (length(ARGS) == 1 || ARGS[2] == "long") ||
    error("usage: diagnose_panel_stopping.jl OUTPUT_DIR [long]")
output_dir = abspath(ARGS[1])
mkpath(output_dir)
labels = ["s$i" for i in 1:8]
# The same synthetic windows as diagnose_panel.jl.
windows = [svi_stream_data(Xoshiro(70+i), labels, 12) for i in 1:6]
open(joinpath(output_dir, "panel-stats.tsv"), "w") do io
    for (i,w) in enumerate(windows), label in labels
        y = w.y[w.subject .== label]
        println(io, join((i,label,length(y),sum(y),sum(abs2,y)), '\t'))
    end
end
all_data = (; subject=reduce(vcat, [w.subject for w in windows]),
    x=reduce(vcat, [w.x for w in windows]), y=reduce(vcat, [w.y for w in windows]))
short = (; max_iterations=4000, window=50, min_windows=20, patience=8, polish_windows=15)
families = (("meanfield", (; centering=nothing, coupling=nothing)), ("default", NamedTuple()))
long = (; max_iterations=30000, window=100, min_windows=200, patience=20, polish_windows=50)
runs = if length(ARGS) == 2
    Any[(f, "long", long, seed) for (f, _) in families for seed in 90:91]
else
    vcat(Any[(f, "short", short, seed) for (f, _) in families for seed in 90:94],
        Any[(f, "default", NamedTuple(), seed) for (f, _) in families for seed in 90:91])
end
fam = Dict(families)
open(joinpath(output_dir, "stopping-fits.tsv"), "w") do io
    for (family, controls_name, controls, seed) in runs
        fit = brm_svi_fit(svi_stream_model(all_data); rng=Xoshiro(seed), batch_size=8,
            ndraws=4000, fam[family]..., controls...)
        d = fit.diagnostics
        names = string.(fit.coordinates)
        μ, σ = vec(mean(fit.draws; dims=2)), vec(std(fit.draws; dims=2))
        for j in eachindex(names)
            println(io, join((family, controls_name, seed, "draws", names[j], μ[j], σ[j]^2), '\t'))
        end
        # The identifiable subject means a + τ z_i, from the joint draws. The
        # unit coordinates follow the subjects' level order s1, …, s8.
        ia, il = findfirst(==("a"), names), findfirst(n -> occursin("tau", n), names)
        zs = setdiff(eachindex(names), (ia, il))
        length(zs) == length(labels) || error("expected one unit coordinate per subject: $names")
        for (label, iz) in zip(labels, zs)
            m = fit.draws[ia, :] .+ exp.(fit.draws[il, :]) .* fit.draws[iz, :]
            println(io, join((family, controls_name, seed, "subject_mean", label, mean(m), var(m)), '\t'))
        end
        # The mean-field factor itself, as diagnose_panel.jl records it (its unit
        # factors are over the model's coordinates only without centering).
        if family == "meanfield"
            s = brm_svi_checkpoint(fit)
            for (j, name) in enumerate(s.globals)
                println(io, join((family, controls_name, seed, "factor", name, s.q.μ[j], exp(2s.q.ρ[j])), '\t'))
            end
            for label in labels
                f = s.units[label]
                println(io, join((family, controls_name, seed, "factor", label, only(f.M), inv(only(f.Λ))), '\t'))
            end
        end
        println(io, join((family, controls_name, seed, "run", "converged", Int(d.converged), d.iterations), '\t'))
        println(io, join((family, controls_name, seed, "run", "final_elbo_window", d.elbo_windows[end], length(d.elbo_windows)), '\t'))
        flush(io)
        println("PANEL_STOP family=$family controls=$controls_name seed=$seed converged=$(d.converged) " *
            "finished=$(d.finished) iterations=$(d.iterations) seconds=$(round(d.seconds; digits=1)) " *
            "coordinates=$names draw_means=$(round.(μ; digits=4))")
        println("PANEL_STOP_STAGES $(d.stages)")
        println("PANEL_STOP_STATIONARITY $(d.stationarity)")
        flush(stdout)
    end
end

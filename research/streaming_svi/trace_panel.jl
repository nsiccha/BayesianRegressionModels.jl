# Where on the scale/unit ridge does each stop leave the mean-field panel fit
# (todo 2026-11-01T13-39-26-728-03rfuds)? Records the factor `q` at every window
# of the all-data batch of diagnose_panel_stopping.jl through `snapshot`, under
# one set of controls, so `panel_trace_check.py` can score each window against the
# exact mean-field optimum (ELBO shortfall, log-scale error, exact gradient).
#
# In a session that has loaded test/fitting_packages.jl, BRM, ReactiveKernels,
# ReactiveKernelsPPL, Enzyme and test/nlme_svi_streaming_fixture.jl:
#   include("research/streaming_svi/trace_panel.jl")
#   panel_trace(OUT, "label", seed; controls...)
# appends one row per window to OUT/trace.tsv and one summary row to OUT/runs.tsv.
# `q` is the raw iterate before polishing and the running average during it
# (`q_kind`), as a result stopped at that window would return.
using Random, Statistics

const PANEL_LABELS = ["s$i" for i in 1:8]
const PANEL_DATA = let windows = [svi_stream_data(Xoshiro(70+i), PANEL_LABELS, 12) for i in 1:6]
    (; subject=reduce(vcat, [w.subject for w in windows]),
       x=reduce(vcat, [w.x for w in windows]), y=reduce(vcat, [w.y for w in windows]))
end
const PANEL_LONG = (; max_iterations=30000, window=100, min_windows=200, patience=20,
    polish_windows=50)
const PANEL_SHORT = (; max_iterations=4000, window=50, min_windows=20, patience=8,
    polish_windows=15)
const PANEL_MEANFIELD = (; centering=nothing, coupling=nothing)

function panel_trace(out, label, seed; every=nothing, controls...)
    mkpath(out)
    rows = Vector{String}()
    function record(s)
        q = s.q
        isempty(rows) && println("PANEL_TRACE_GLOBALS ", s.coordinates[s.globals])
        # Unit factors follow the subjects' level order s1, …, s8.
        levels = string.(s.levels)
        order = [findfirst(==(l), levels) for l in PANEL_LABELS]
        any(isnothing, order) && error("unexpected unit levels $(s.levels)")
        Ms = [only(q.M[i]) for i in order]
        vs = [inv(only(q.Λ[i])) for i in order]
        push!(rows, join(Any[label, seed, s.iteration, s.phase, s.q_kind,
            q.μ..., (exp.(2 .* q.ρ))..., Ms..., vs...,
            isempty(s.elbo_windows_trimmed) ? NaN : last(s.elbo_windows_trimmed)], '\t'))
    end
    fit = brm_svi_fit(svi_stream_model(PANEL_DATA); rng=Xoshiro(seed), batch_size=8,
        ndraws=0, snapshot=record, snapshot_every=every, controls...)
    d = fit.diagnostics
    open(io -> foreach(r -> println(io, r), rows), joinpath(out, "trace.tsv"), "a")
    names = string.(fit.coordinates)
    st = d.stationarity
    exploration = st.enabled ? st.exploration : nothing
    summary = join(Any[label, seed, Int(d.converged), d.iterations, d.stages.exploring,
        d.stages.settling, d.stages.polishing, Int(d.stages.settled),
        exploration === nothing ? "" : something(get(exploration, :rhat, nothing), ""),
        st.enabled ? something(get(st.current, :rhat, nothing), "") : "",
        round(d.seconds; digits=1)], '\t')
    open(io -> println(io, summary), joinpath(out, "runs.tsv"), "a")
    println("PANEL_TRACE ", summary, " coordinates=", names[1:2])
    fit
end

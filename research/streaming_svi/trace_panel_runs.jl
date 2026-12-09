# The runs of todo 03rfuds's bisect and ladder measurements, through trace_panel.jl.
# In the session of trace_panel.jl, with OUT set:
#   include("research/streaming_svi/trace_panel_runs.jl"); panel_runs(OUT, :bisect)
# then `python3 research/streaming_svi/panel_trace_check.py OUT/<set>`.
#
# :bisect  mean-field, the ladder off (canonical's schedule): the default unit step
#          against 0.2.110's (unit_step 0.1, and the pair curvature it used), under
#          the long and the default controls.
# :ladder  mean-field and the default family with the ladder (the default), under
#          the short, default and long controls.
# :calibrate  the default controls alone, both families.
PANEL_RUN_SETS = Dict(
    :bisect => [
        ("long_noladder", PANEL_LONG, (; PANEL_MEANFIELD..., settle_ladder=false)),
        ("long_noladder_unit0.1", PANEL_LONG, (; PANEL_MEANFIELD..., settle_ladder=false, unit_step=0.1)),
        ("long_noladder_pair", PANEL_LONG, (; PANEL_MEANFIELD..., settle_ladder=false, unit_curvature=:pair)),
        ("default_noladder", (;), (; PANEL_MEANFIELD..., settle_ladder=false)),
        ("default_noladder_unit0.1", (;), (; PANEL_MEANFIELD..., settle_ladder=false, unit_step=0.1)),
    ],
    :ladder => [
        ("short_ladder", PANEL_SHORT, PANEL_MEANFIELD),
        ("default_ladder", (;), PANEL_MEANFIELD),
        ("long_ladder", PANEL_LONG, PANEL_MEANFIELD),
        ("default_family_default_ladder", (;), (;)),
        ("default_family_long_ladder", PANEL_LONG, (;)),
    ],
    # The ladder's tolerances, read on the default controls alone.
    :calibrate => [
        ("default_ladder", (;), PANEL_MEANFIELD),
        ("default_family_default_ladder", (;), (;)),
    ],
)

function panel_runs(out, set; seeds=90:91)
    dir = joinpath(out, string(set))
    for (label, controls, family) in PANEL_RUN_SETS[set], seed in seeds
        fit = panel_trace(dir, label, seed; controls..., family...)
        st = fit.diagnostics.stationarity
        st.enabled && println("PANEL_LADDER ", label, " seed=", seed, " ",
            (; st.ladder.stage, st.ladder.step_factor,
               comparisons=[(; c.stage, c.iteration, c.start_window, c.agreed, c.precise, c.mean_excess,
                   c.rms_error, c.mean_limit,
                   worst=c.worst === nothing ? nothing :
                       (c.worst.coordinate, c.worst.moment, c.worst.z2, c.worst.noise,
                        c.worst.allowance, c.worst.dof))
                   for c in st.ladder.comparisons]))
        flush(stdout)
    end
    dir
end

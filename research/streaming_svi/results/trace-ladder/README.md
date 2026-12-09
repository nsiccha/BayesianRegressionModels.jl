# Settling's step ladder on the plateau panel (todo 03rfuds)

The all-data panel of `diagnose_panel_stopping.jl`: 8 subjects × 72 rows, batch 8. Each run
was traced through `trace_panel.jl` with the run sets of `trace_panel_runs.jl`, on BRM
0.2.511 plus this lane's settling ladder. Each directory's `check.txt` scores the factor
against the exact mean-field optimum (`panel_trace_check.py`): ELBO shortfall in nats, the
error in the mean of `log τ`, the largest error over the ten means, and the exact gradient
in the mean of `log τ`. `runs.tsv` holds one row per run, with these columns:

    label  seed  converged  iterations  exploration iterations  settling iterations
    polishing iterations  settled  exploration's split-Rhat  last split-Rhat  seconds

The mean-field optimum is the reference only for mean-field runs (`centering=nothing,
coupling=nothing`). The default family's runs learn a centering, which changes the
coordinates its factor is stored in. So their rows are not scored here.

- `bisect/` (trace kept, gzipped): the ladder off (`settle_ladder=false`). This
  reproduces canonical 0.2.510 to the digit. The runs compare canonical's default unit
  step with `unit_step=0.1` and `unit_curvature=:pair`, under the long and default
  controls. The regression from 0.2.110 is the default whole unit step.
- `ladder-all-steps/` (scores only): the first ladder, which halved every step,
  the global one included. It is accurate, but settling took 80,000–90,000 iterations.
- `experiments/unitonly/` (scores only): the same with the global step held at
  `polish_lr`, patched into the session. Settling took 8,400–17,000 iterations, with the
  same averages.
- `ladder/` (scores only): the unit-side ladder with unit histories reset at each stage,
  seeds 90–94, under the short, default and long controls. That design was superseded:
  on a 1,000-unit toy every stage had to refill each unit's history, so settling never
  ended. The current ladder reads the globals alone after its first stage.

Superseded traces are not kept in git: rerun the set to regenerate them.

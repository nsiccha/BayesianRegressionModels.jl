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

## The final design

Every set below ran the final design. Its comparison takes:
- each coordinate's change as the larger of this change and half the previous one;
- squared t allowances, at one pooled number of degrees of freedom per stage;
- precision judged on the mean square.

The pooled unit drift test is part of it too, and so is the later-stage tolerance
band: a global that fails split-R̂ in a stage after the first still passes when its
iterates over the stage's last half stay within 0.2 of its sd.

- `calibrate-final/` (trace kept, gzipped): the default controls in both families,
  seeds 90–94 (set `:calibrate`). Mean-field (`default_ladder`) converged at
  13,800–23,200 iterations, with max mean error 0.009–0.020 and ELBO shortfall
  0.0007–0.0032 nats. BRM 0.2.510 had 0.12–0.14 and 0.085 at about 9,000 iterations.
  - Before the band, seeds 91, 93 and 94 ran 2,300–3,300 iterations longer, to
    0.013–0.016 and 0.003 nats.
  The default family's rows are scored in mean-field terms here, which is wrong
  once its centering activates (seed 93's 3.96). Score that family from draws
  instead (below).
- `ladder-final/` (scores only): set `:ladder`, the short, default and long controls
  in both families, seeds 90–94.
  - **Short (4,000 iterations):** every fit reports `converged=false`.
  - **Default:** every fit converges, as in `calibrate-final`; the default family
    converges at 21,000–29,600 iterations.
  - **Long (30,000 iterations, 20,000 of exploring at least):** every fit reports
    `converged=false`, because the budget ends in the ladder's first stage.
    Mean-field's polished average still ends 0.007–0.008 nats short, with max mean
    error 0.034–0.041. The default family is still exploring at 30,000.
  - No fit converges short of its optimum here; the default family's basin
    (below) is outside the stop's reach.
- `stopping-draws-final/`: `diagnose_panel_stopping.jl`'s fits, scored by
  `panel_stopping_check.py`, at the short and default controls in both families,
  seeds 90–94. Every short-control fit reports `converged=false`. Every
  default-control fit converges: mean-field as above, and the default family with
  `log τ` 0.116–0.125 below the exact posterior's mean, against 0.203–0.209 on
  0.2.510.
- `default-reference/`: the same fits at `unit_step=0.05`, 200,000 iterations and
  `settle_ladder=false`, seeds 90–91. The default family reaches a final ELBO
  window of −428.0 and −427.9 here, with a `log τ` sd ratio of 0.93–0.96. At the
  default controls it ends at −429.0 to −429.3, with sd ratio 0.25. A probe varying
  one control at a time traced this to a worse centering basin that the whole unit
  step settles in, not to a stop. It is stationary there, and `centering=nothing`
  reaches −426.7. That is todo `0h5dz0p`.

## The 1507e0u probes

Measured in the session, not kept as files:

- **`floor.jl`, 8 coefficients:** the snag upload's exact-Gaussian probe of 1,000
  units at batch 8. Canonical, with the ladder on or off, held it to its
  200,000-iteration budget at a 53.5-nat gap: 557 of the 1,000 units failed split-R̂
  at 60,000 iterations, although none trended. Under the final design the pooled
  unit test passes them (mean excess 0.0001 against a limit of 0.011). The ladder
  then converged at 125,750 iterations, at stage 4, with a **6.1-nat** gap
  (0.2.242: 56.0).
- **The same probe at `lr_global=0.001`, the slow climb:** the drift gate held
  exploration to its cap of 100,000 iterations. The fit then converged at 167,000
  (stage 1) with a 32.1-nat gap. The iterate's gap held at 40–44 through settling,
  so the fit was not climbing when it stopped; polishing's decaying step removed
  the rest.
- **`test/nlme_svi_settling.jl`, tight globals (1,000 units, batch 8):** the fit
  converged at 82,625 iterations, with gap 1.415 against ELBO-only settling's
  1.683 nats.
  - A 250,000-iteration probe of the earlier design had found every comparison
    imprecise per coordinate. Its stage averages carry 0.10–0.13 sds of noise from
    the global step, and eight halvings left them there.
  - The mean-square change stayed below its limit in all eight comparisons, so
    there was no step bias to find. The final design judges precision on the mean
    square for that reason.

Superseded traces are not kept in git: rerun the set to regenerate them.

"""Score diagnose_panel_stopping.jl's batch fits against two references.

- The mean-field optimum of panel_oracle.py, for the mean-field fits: the
  optimum the original short-run failure missed (max mean error 0.964).
- The exact posterior, by quadrature over l = log(tau): given l, (a, z) is
  Gaussian, so its conditional moments and marginal likelihood are closed form.
  The default family (learned centering, linear coupling) is richer than
  mean-field, so its draws are scored against this.
Run: python3 research/streaming_svi/panel_stopping_check.py OUTPUT_DIR
"""
import csv
import sys
from pathlib import Path

import numpy as np

from panel_oracle import initial, labels, loss_gradient, optimize, read_stats

output_dir = Path(sys.argv[1])
stats = read_stats(output_dir)
saved = read_stats(Path(__file__).parent / 'results')
print('DATA_CHECK max_abs_diff_vs_saved_stats=', np.max(np.abs(stats - saved)))
assert np.max(np.abs(stats - saved)) < 1e-9, 'the synthetic panel changed'
data = stats.sum(axis=0)
mf_mean, mf_var = optimize(data, initial)
mf_loss, _ = loss_gradient(np.r_[mf_mean, .5 * np.log(mf_var)], data, initial)


def exact_posterior(data):
    n, sy, sy2 = data.T
    m0, v0 = initial
    ls = np.linspace(-4.0, 2.0, 24001)
    logw = np.empty_like(ls)
    means = np.empty((len(ls), 9))
    second = np.empty((len(ls), 9))
    subject = np.empty((len(ls), 8, 2))
    for k, l in enumerate(ls):
        tau = np.exp(l)
        P = np.diag(np.r_[1 / v0[0], 1 / v0[2:]])
        P[0, 0] += 4 * n.sum()
        P[0, 1:] += 4 * tau * n
        P[1:, 0] += 4 * tau * n
        P[1:, 1:] += np.diag(4 * tau**2 * n)
        h = np.r_[4 * sy.sum(), 4 * tau * sy]
        C = np.linalg.inv(P)
        mu = C @ h
        sign, logdet = np.linalg.slogdet(P)
        logw[k] = (-.5 * (l - m0[1])**2 / v0[1] + .5 * h @ mu - .5 * logdet)
        means[k] = mu
        second[k] = np.diag(C) + mu**2
        # a + tau z_i: mean and second moment under the conditional Gaussian.
        sm = mu[0] + tau * mu[1:]
        sv = C[0, 0] + tau**2 * np.diag(C)[1:] + 2 * tau * C[0, 1:]
        subject[k] = np.c_[sm, sv + sm**2]
    w = np.exp(logw - logw.max())
    w /= w.sum()
    assert w[0] < 1e-12 and w[-1] < 1e-12, 'grid does not cover the posterior of log(tau)'
    El = w @ ls
    mean = np.r_[w @ means[:, 0], El, w @ means[:, 1:]]
    var = np.r_[w @ second[:, 0] - mean[0]**2, w @ ls**2 - El**2,
                w @ second[:, 1:] - mean[2:]**2]
    sub_mean = w @ subject[:, :, 0]
    sub_var = w @ subject[:, :, 1] - sub_mean**2
    return mean, var, sub_mean, sub_var


ex_mean, ex_var, ex_sub, ex_sub_var = exact_posterior(data)
print('EXACT globals=', ex_mean[:2], 'sd=', np.sqrt(ex_var[:2]))
print('MEANFIELD_OPT globals=', mf_mean[:2], 'sd=', np.sqrt(mf_var[:2]))
# The comparisons below go to the batch's exact references; per-window results
# are diagnose_panel.jl's concern.
print('MEANFIELD_VS_EXACT max_mean_error=', np.max(np.abs(mf_mean - ex_mean)),
      'sd_ratios=', np.sqrt(mf_var / ex_var))

rows = {}
with open(output_dir / 'stopping-fits.tsv') as f:
    for family, controls, seed, kind, name, x, y in csv.reader(f, delimiter='\t'):
        rows.setdefault((family, controls, int(seed)), {}).setdefault(kind, {})[name] = (float(x), float(y))


def ordered(fs):
    globals_ = [k for k in fs if k not in labels]
    a = 'a'
    scale = next(k for k in globals_ if k != 'a' and 'tau' in k)
    units = [k for k in fs if k not in (a, scale)] if labels[0] not in fs else labels
    return np.array([fs[k] for k in [a, scale] + units]).T


for (family, controls, seed), r in sorted(rows.items()):
    converged, iterations = r['run']['converged']
    line = f'FIT {family:9s} {controls:7s} seed={seed} converged={bool(converged)!s:5s} iterations={int(iterations):6d}'
    if 'factor' in r:
        q = ordered(r['factor'])
        line += (f' | factor vs mean-field opt: max_mean_error={np.max(np.abs(q[0]-mf_mean)):.4f}'
                 f' global_error={np.round(q[0][:2]-mf_mean[:2], 4)}'
                 f' sd_ratio_range=[{np.min(np.sqrt(q[1]/mf_var)):.3f}, {np.max(np.sqrt(q[1]/mf_var)):.3f}]')
        # The exact mean-field objective at the factor: its shortfall from the
        # optimum (nats) and its gradient in the log-scale mean, which is still
        # nonzero where the fit stopped short along the scale/unit ridge.
        loss, grad = loss_gradient(np.r_[q[0], .5 * np.log(q[1])], data, initial)
        line += f' elbo_shortfall={loss-mf_loss:.4f} grad_log_tau_mean={-grad[1]:.3f}'
    d = ordered(r['draws'])
    s = np.array([r['subject_mean'][k] for k in labels]).T
    line += (f' | draws vs exact: max_coord_mean_error={np.max(np.abs(d[0]-ex_mean)):.4f}'
             f' global_error={np.round(d[0][:2]-ex_mean[:2], 4)}'
             f' global_sd_ratio={np.round(np.sqrt(d[1][:2]/ex_var[:2]), 3)}'
             f' subject_mean_max_error={np.max(np.abs(s[0]-ex_sub)):.4f}'
             f' subject_sd_ratio_range=[{np.min(np.sqrt(s[1]/ex_sub_var)):.3f}, {np.max(np.sqrt(s[1]/ex_sub_var)):.3f}]')
    print(line)

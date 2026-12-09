"""A NumPy model of brm_svi_fit's mean-field iteration on the plateau panel.

Is the plateau a stationary point biased by the unit step, rather than a slow
drift (todo 2026-11-01T13-39-26-728-03rfuds)? Each iteration draws the globals
(a, l = log tau) once and an antithetic pair per unit, takes Adam on the
globals' [mu; log sd] at a constant step, then each unit's natural-gradient
(improved Bayesian learning rule) step of size beta with the trust regions of
src/nlme_svi.jl. With beta = 1 and the exact curvature (the orthogonal
design's on a scalar unit) a unit's mean jumps to its conditional optimum under
the drawn globals, so it jitters with them, and the globals' gradient reads that
jitter as unit variance. This model is a diagnostic, not BRM's optimizer: no
clip, no sd bound, no settling or averaging schedule beyond what it is asked for.
Run: python3 research/streaming_svi/sim_panel_svi.py
"""
from pathlib import Path

import numpy as np

from panel_oracle import initial, optimize, read_stats

data = read_stats(Path(__file__).parent / 'results').sum(axis=0)
n, sy, sy2 = data.T
mf_mean, mf_var = optimize(data, initial)


def run(seed, iterations, beta, lr=0.01, curvature='exact', start=None, whiten=False,
        record=None):
    """Run `iterations` at constant steps; return the iterate trace of
    [mu_a, mu_l, log sd_a, log sd_l, M_1..8, log sd_1..8] and the final state."""
    rng = np.random.default_rng(seed)
    if start is None:
        mu = np.array([0.0, np.log(0.7)])
        rho = np.log(np.array([0.1, 0.1]))
        M, Lam = np.zeros(8), np.ones(8)
    else:
        mu, rho, M, Lam = (x.copy() for x in start)
    m, v, t = np.zeros(4), np.zeros(4), 0
    trace = np.empty((iterations, 20))
    for k in range(iterations):
        sd = np.exp(rho)
        e = rng.standard_normal(2)
        a, l = mu + sd * e
        tau = np.exp(l)
        ei = rng.standard_normal(8)
        s = 1 / np.sqrt(Lam)
        ga = gl = 0.0
        gz = np.zeros(8)
        for sign in (1, -1):
            z = M + sign * s * ei
            r = sy - n * (a + tau * z)
            ga += 4 * r.sum() / 2
            gl += 4 * tau * np.dot(z, r) / 2
            gz += (-z + 4 * tau * r) / 2
        w = np.array([ga - a / 4, gl - (l - np.log(0.7)) / 0.16])
        grad = np.r_[w, w * e * sd + 1]
        t += 1
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        step = lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        if whiten:
            step[:2] *= sd
        mu = mu + step[:2]
        rho = rho + step[2:]
        h = 1 + 4 * n * tau**2
        H = h if curvature == 'exact' else h * ei**2
        G = H - Lam
        b = np.minimum(beta, 1 / np.maximum(np.abs(G / Lam), 1e-300))
        new = Lam + b * G + b**2 / 2 * G**2 / Lam
        d = b * gz / new
        d *= np.minimum(1, 1 / np.maximum(np.abs(d) * np.sqrt(Lam), 1e-300))
        M, Lam = M + d, new
        trace[k] = np.r_[mu, rho, M, -0.5 * np.log(Lam)]
    return trace, (mu, rho, M, Lam)


def summary(label, trace, tail):
    x = trace[-tail:].mean(axis=0)
    err = x[1] - mf_mean[1]
    print(f'{label:34s} mean over last {tail}: log_tau={x[1]:+.4f} (err {err:+.4f})'
          f' a={x[0]:+.4f} (err {x[0]-mf_mean[0]:+.4f})'
          f' max_unit_mean_err={np.max(np.abs(x[4:12]-mf_mean[2:])):.4f}')


if __name__ == '__main__':
    print('MEANFIELD_OPT a, log_tau =', np.round(mf_mean[:2], 4),
          'sd =', np.round(np.sqrt(mf_var[:2]), 4))
    for seed in (90, 91):
        for beta, curvature in ((1.0, 'exact'), (0.1, 'pair'), (0.1, 'exact')):
            trace, _ = run(seed, 20000, beta, curvature=curvature)
            summary(f'seed={seed} beta={beta} {curvature}', trace, 10000)

"""Score trace_panel.jl's per-window factors against the exact mean-field optimum.

For each run (label, seed) it prints the factor at the last window of each
phase and at the end: the exact ELBO shortfall from the mean-field optimum
(nats), the log-scale mean's error, the largest mean error over all ten
coordinates, and the exact ELBO gradient in the log-scale mean (positive: the
factor still has the ridge to climb). With --rows it prints every window.
Run: python3 research/streaming_svi/panel_trace_check.py OUTPUT_DIR [--rows]
(OUTPUT_DIR/trace.tsv, or the committed trace.tsv.gz.)
"""
import csv
import gzip
import sys
from pathlib import Path

import numpy as np

from panel_oracle import initial, loss_gradient, optimize, read_stats

output_dir = Path(sys.argv[1])
every_row = '--rows' in sys.argv[2:]
data = read_stats(Path(__file__).parent / 'results').sum(axis=0)
mf_mean, mf_var = optimize(data, initial)
mf_loss, _ = loss_gradient(np.r_[mf_mean, .5 * np.log(mf_var)], data, initial)
print('MEANFIELD_OPT globals=', np.round(mf_mean[:2], 4), 'sd=', np.round(np.sqrt(mf_var[:2]), 4))


def score(row):
    # label seed iteration phase q_kind  μ(2) σ²(2)  M(8) v(8)  elbo
    x = np.array(row[5:25], dtype=float)
    mean = np.r_[x[0:2], x[4:12]]
    var = np.r_[x[2:4], x[12:20]]
    loss, grad = loss_gradient(np.r_[mean, .5 * np.log(var)], data, initial)
    return dict(iteration=int(row[2]), phase=row[3], kind=row[4],
                shortfall=loss - mf_loss, log_tau_error=mean[1] - mf_mean[1],
                max_mean_error=np.max(np.abs(mean - mf_mean)),
                grad_log_tau=-grad[1], elbo_window=float(row[25]))


runs = {}
trace = output_dir / 'trace.tsv'
with (open(trace) if trace.exists() else gzip.open(output_dir / 'trace.tsv.gz', 'rt')) as f:
    for row in csv.reader(f, delimiter='\t'):
        runs.setdefault((row[0], int(row[1])), []).append(score(row))


def show(s):
    return (f"it={s['iteration']:6d} {s['phase']:10s} {s['kind']:16s} "
            f"shortfall={s['shortfall']:.4f} log_tau_err={s['log_tau_error']:+.4f} "
            f"max_mean_err={s['max_mean_error']:.4f} grad_log_tau={s['grad_log_tau']:+.3f}")


for (label, seed), rows in sorted(runs.items()):
    print(f'RUN {label} seed={seed}')
    if every_row:
        for s in rows:
            print('  ', show(s))
        continue
    for k, s in enumerate(rows):
        if k + 1 == len(rows) or rows[k + 1]['phase'] != s['phase']:
            print('  ', show(s))

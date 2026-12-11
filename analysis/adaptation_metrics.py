"""
Adaptation metrics after the behaviour change (Table 10 of the paper).

Input : results/framework_epoch_trajectories.csv  (written by code/TFRS_SIMULATION.m)
Output: results/adaptation_table.csv  and a printed summary with paired tests.

Metrics per scenario, scheme and density (epochs 3-7 = from the change onwards):
  half_epochs      : epochs after the change until the UAR has fallen back by at least
                     half of its jump at the change epoch (only scenarios that reach it)
  reached          : share of scenarios in which half of the jump is removed by epoch 7
  bad_dev_epochs   : sum over epochs 3-7 of URF*N, i.e. device-epochs served by an
                     unreliable relay
  lost_kpkts       : sum over epochs 3-7 of (1-DSR)*N*100 / 1000, i.e. thousands of
                     undelivered test packets (100 test packets per device and epoch)
  infeasible       : share of epochs 3-7 in which no feasible solution was found
                     (the deployed solution violates V(z) <= tau)

Paired comparisons: Wilcoxon signed-rank test (TFRS vs Cao-Social and Militano-Coalition,
same scenarios), Holm correction across the two baselines for each (density, metric).
TFRS with trust only as a weight (TFRS_TRUST_WEIGHT) appears in the table but not in the tests.

Usage:  python adaptation_metrics.py  [path/to/framework_epoch_trajectories.csv]
Requires: pandas, numpy, scipy
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

TAU = 0.15
CHANGE = 3          # 0-based epoch of the behaviour change
LAST = 7            # last epoch
PKTS = 100          # test packets per device and epoch

import os
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "results", "framework_epoch_trajectories.csv")
d = pd.read_csv(path)

rows = []
for (N, method, mc), g in d.groupby(["NetworkSize", "Method", "MonteCarlo"]):
    g = g.set_index("Epoch")
    pre, peak = g.UAR[CHANGE - 1], g.UAR[CHANGE]
    jump = peak - pre
    half = np.nan
    if jump > 0:
        for t in range(CHANGE, LAST + 1):
            if g.UAR[t] <= pre + 0.5 * jump:
                half = t - CHANGE
                break
    else:
        half = 0
    post = g.loc[CHANGE:LAST]
    rows.append(dict(
        N=N, Method=method, mc=mc,
        half_epochs=half, reached=not np.isnan(half),
        bad_dev_epochs=(post.URF * N).sum(),
        lost_kpkts=((1 - post.DSR) * N * PKTS).sum() / 1000,
        infeasible=(post.ConstraintViolation > TAU).mean(),
    ))
r = pd.DataFrame(rows)

summary = (r.groupby(["N", "Method"])
             .agg(half_epochs=("half_epochs", "mean"),
                  reached=("reached", "mean"),
                  bad_dev_epochs=("bad_dev_epochs", "mean"),
                  lost_kpkts=("lost_kpkts", "mean"),
                  infeasible=("infeasible", "mean"))
             .round(2).reset_index())
summary.to_csv(os.path.join(root, "results", "adaptation_table.csv"), index=False)
print(summary.to_string(index=False))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, idx in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[idx]))
        adj[idx] = running
    return adj


print("\nPaired Wilcoxon (TFRS minus baseline), Holm across the two baselines")
baselines = ["CAO_SOCIAL", "MILITANO_COALITION"]
for N in sorted(r.N.unique()):
    a = r[(r.N == N) & (r.Method == "TFRS")].set_index("mc")
    for metric in ["bad_dev_epochs", "lost_kpkts"]:
        diffs, pvals = [], []
        for b in baselines:
            c = r[(r.N == N) & (r.Method == b)].set_index("mc").loc[a.index]
            diffs.append(np.median(a[metric] - c[metric]))
            pvals.append(wilcoxon(a[metric], c[metric]).pvalue)
        adj = holm(pvals)
        txt = " | ".join(f"vs {b}: median diff {dv:+.2f}, p_Holm={pv:.2g}"
                         for b, dv, pv in zip(baselines, diffs, adj))
        print(f"N={N:3d} {metric:15s} {txt}")

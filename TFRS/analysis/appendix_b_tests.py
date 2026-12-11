"""
Paired tests of Appendix B of the paper.

Part 1 (Table A1): stricter multiplicity checks on the paired tests at all densities.
    Input : results/paired_statistical_tests_allN.csv (written by code/TFRS_SIMULATION.m)
    The simulator applies the Holm correction across the two baselines for each
    density and metric. This script also applies it across all 16 tests of a density
    (8 metrics x 2 baselines) and across all 80 tests (5 densities).

Part 2 (Table A2): comparison of the schemes at epoch 7, four epochs after the
    behaviour change, at N = 100 and N = 300.
    Input : results/framework_epoch_trajectories.csv
    Paired Wilcoxon signed-rank test of each baseline against TFRS over the 20
    scenarios, with the Holm correction across the 16 tests (4 metrics x 2 baselines
    x 2 densities).

Output: results/appendix_b_holm_checks.csv, results/appendix_b_epoch7.csv,
        and a printed summary.

Usage:  python appendix_b_tests.py
Requires: pandas, numpy, scipy
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
res = os.path.join(root, "results")

BASELINES = ["CAO_SOCIAL", "MILITANO_COALITION"]
A1_METRICS = ["OutageFraction", "UuLoad", "OffloadRatio", "URF", "DSR", "AC",
              "TailLatency_ms", "SelectedRelayLifetime_h"]
A2_METRICS = ["UAR", "DSR", "NumRelayed", "TailLatency_ms"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, idx in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[idx]))
        adj[idx] = running
    return adj


# ---- Part 1: Holm across 16 tests per density and across all 80 tests --------------
s = pd.read_csv(os.path.join(res, "paired_statistical_tests_allN.csv"))
s = s[s.Baseline.isin(BASELINES) & s.Metric.isin(A1_METRICS)].copy()
s["Holm_16_per_density"] = np.nan
for N, g in s.groupby("NetworkSize"):
    s.loc[g.index, "Holm_16_per_density"] = holm(g.P_Value.values)
s["Holm_80_all"] = holm(s.P_Value.values)
cols = ["NetworkSize", "Baseline", "Metric", "RawMedianDifference",
        "MedianDifference_CI_Low", "MedianDifference_CI_High",
        "Holm_Adjusted_P", "Holm_16_per_density", "Holm_80_all", "RankBiserial"]
s[cols].to_csv(os.path.join(res, "appendix_b_holm_checks.csv"), index=False)
print("Table A1: tests that are significant with Holm across 2 baselines but not across 16 or 80")
flag = s[(s.Holm_Adjusted_P < 0.05) & ((s.Holm_16_per_density >= 0.05) | (s.Holm_80_all >= 0.05))]
print(flag[["NetworkSize", "Baseline", "Metric", "Holm_Adjusted_P",
            "Holm_16_per_density", "Holm_80_all"]].round(4).to_string(index=False)
      if len(flag) else "  none")

# ---- Part 2: epoch-7 comparison ----------------------------------------------------
d = pd.read_csv(os.path.join(res, "framework_epoch_trajectories.csv"))
d = d[d.Epoch == 7]
rows, pv = [], []
for N in [100, 300]:
    a = d[(d.NetworkSize == N) & (d.Method == "TFRS")].set_index("MonteCarlo")
    for m in A2_METRICS:
        rows.append(dict(NetworkSize=N, Scheme="TFRS", Metric=m, Mean=a[m].mean(), P_Holm=np.nan))
        for b in BASELINES:
            c = d[(d.NetworkSize == N) & (d.Method == b)].set_index("MonteCarlo").loc[a.index]
            p = wilcoxon(a[m], c[m]).pvalue
            rows.append(dict(NetworkSize=N, Scheme=b, Metric=m, Mean=c[m].mean(), P_Holm=p))
            pv.append(len(rows) - 1)
t = pd.DataFrame(rows)
t.loc[pv, "P_Holm"] = holm(t.loc[pv, "P_Holm"].values)
t.to_csv(os.path.join(res, "appendix_b_epoch7.csv"), index=False)
print("\nTable A2: epoch 7, mean over 20 scenarios, Holm across 16 tests")
print(t.pivot_table(index=["NetworkSize", "Scheme"], columns="Metric",
                    values=["Mean", "P_Holm"]).round(3).to_string())

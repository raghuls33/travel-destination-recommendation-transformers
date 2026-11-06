"""Two-group comparison of model accuracies (BERT vs one other model).

Usage: python stats_compare.py results/bert_runs.csv results/roberta_runs.csv --out results/bert_vs_roberta.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import TTestIndPower


def summary(a):
    m, s, n = a.mean(), a.std(ddof=1), len(a)
    ci = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
    return m, s, n, ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group_a")
    ap.add_argument("group_b")
    ap.add_argument("--out", default="comparison.png")
    a = ap.parse_args()

    na = os.path.basename(a.group_a).split("_")[0]
    nb = os.path.basename(a.group_b).split("_")[0]
    xa = pd.read_csv(a.group_a)["accuracy"].values
    xb = pd.read_csv(a.group_b)["accuracy"].values

    t, p = stats.ttest_ind(xa, xb, equal_var=False)            # Welch's t-test
    pooled = np.sqrt(((len(xa) - 1) * xa.var(ddof=1) + (len(xb) - 1) * xb.var(ddof=1)) / (len(xa) + len(xb) - 2))
    d = (xa.mean() - xb.mean()) / pooled if pooled > 0 else float("nan")
    power = TTestIndPower().power(effect_size=abs(d), nobs1=len(xa), ratio=len(xb) / len(xa), alpha=0.05)

    for name, x in ((na, xa), (nb, xb)):
        m, s, n, ci = summary(x)
        print(f"{name:8s} mean {m:.4f}  sd {s:.4f}  n {n}  95% CI ±{ci:.4f}")
    print(f"Welch t = {t:.3f}, p = {p:.4g}, Cohen's d = {d:.3f}, achieved power = {power:.2f}")

    ms = [summary(xa), summary(xb)]
    plt.figure(figsize=(4, 4))
    plt.bar([na.upper(), nb.upper()], [m[0] * 100 for m in ms], yerr=[m[3] * 100 for m in ms],
            capsize=6, color=["#4C72B0", "#DD8452"])
    plt.ylabel("Mean accuracy (%)")
    plt.title(f"{na.upper()} vs {nb.upper()} (error bars: 95% CI)")
    plt.tight_layout()
    plt.savefig(a.out, dpi=200)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()

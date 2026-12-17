"""Figures for the pilot. Reads results/runs.csv, writes results/*.png."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3
ENV_LABEL = {"survival": "Survival\n(longer = better)", "timeout": "Timeout puzzle\n(longer = worse)",
             "fixed": "Fixed horizon\n(control)"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False})


def ci(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


r = pd.read_csv(os.path.join(RES, "runs.csv"))

# Fig 1: lag-return correlation by environment (H1)
d = r[(r["mode"] == "async") & (r["method"] == "naive") & (r["K"] == 4)]
envs = ["survival", "timeout", "fixed"]
m = [d[d["env"] == e]["rho_lag_ret"].mean() for e in envs]
e95 = [ci(d[d["env"] == e]["rho_lag_ret"]) for e in envs]
fig, ax = plt.subplots(figsize=(6, 3.6), dpi=160)
x = np.arange(3)
ax.bar(x, m, width=0.5, color=S1, yerr=e95, ecolor=TEXT2, capsize=4)
ax.axhline(0, color=TEXT2, lw=1)
for xi, v in zip(x, m):
    ax.text(float(xi), v + (0.05 if v >= 0 else -0.05), f"{v:+.2f}", ha="center",
            va="bottom" if v >= 0 else "top", color=TEXT)
ax.set_xticks(x, [ENV_LABEL[e] for e in envs])
ax.set_ylim(-0.6, 1.0)
ax.set_ylabel("Spearman ρ(lag, return)\nwithin batch")
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.set_title("Rollout age predicts outcome, with the sign set by the game", color=TEXT, loc="left")
fig.text(0.01, 0.01, "Async loop, K=4, naive learner, 8 seeds, 95% CI", color=TEXT2, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(RES, "fig1_lag_return_corr.png"))

# Fig 2: AUC vs staleness bound K (H2/H3), small multiples
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), dpi=160)
series = [("naive", "Naive async", S1), ("tis", "Truncated IS", S2), ("lagstrat", "Lag-stratified baseline", S3)]
Ks = [1, 2, 4, 8]
for ax, env in zip(axes, envs):
    sync = r[(r["env"] == env) & (r["mode"] == "sync")]["auc"]
    ax.axhline(sync.mean(), color=TEXT2, lw=1.5, ls="--")
    ax.annotate("sync", (8, sync.mean()), xytext=(0, 3), textcoords="offset points",
                color=TEXT2, ha="center", va="bottom", fontsize=8)
    for meth, lab, col in series:
        q = r[(r["env"] == env) & (r["mode"] == "async") & (r["method"] == meth)]
        mu = [q[q["K"] == k]["auc"].mean() for k in Ks]
        er = [ci(q[q["K"] == k]["auc"]) for k in Ks]
        ax.errorbar(Ks, mu, yerr=er, color=col, lw=2, marker="o", ms=5, capsize=3, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ks, [str(k) for k in Ks])
    ax.set_xlim(0.8, 11)
    ax.set_title(ENV_LABEL[env].replace("\n", " "), color=TEXT, fontsize=10, loc="left")
    ax.set_xlabel("staleness bound K")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
axes[0].set_ylabel("AUC (mean return over budget)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(0.995, 0.93), ncol=3)
fig.suptitle("Sample efficiency at matched env steps: lag-agnostic TIS holds, lag-stratified fails",
             color=TEXT, x=0.01, ha="left")
fig.text(0.01, 0.01, "200k env steps, 8 seeds, 95% CI. Dashed = synchronous training.", color=TEXT2, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 0.86))
fig.savefig(os.path.join(RES, "fig2_auc_vs_K.png"))
print("ok")

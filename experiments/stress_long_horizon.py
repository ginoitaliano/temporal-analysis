"""Stress test: where does truncated IS break down and speculative repair pay off?
Longer horizons and larger action spaces make per-step importance ratios more extreme.

Usage:  python experiments/stress_long_horizon.py --seeds 4
Writes: results/stress_runs.csv
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tempo.envs import Survival  # noqa: E402
from tempo.loop import Cfg, run_async, run_sync  # noqa: E402

SETTINGS = {  # name: (horizon, n_actions, p_die)
    "H40_A6": (40, 6, 0.3),
    "H120_A6": (120, 6, 0.1),
    "H40_A32": (40, 32, 0.3),
    "H120_A32": (120, 32, 0.1),
}
CFG = Cfg(batch=32, workers=128, lr=1.0, budget_steps=300_000, eval_every=2_000)


def job(args):
    setting, mode, K, method, seed = args
    H, A, pd_ = SETTINGS[setting]
    env = Survival(horizon=H, n_actions=A, p_die=pd_, seed=seed)
    if mode == "sync":
        curve, batches = run_sync(env, CFG, seed)
    else:
        curve, batches = run_async(env, CFG, seed, K, method)
    curve = [x for x in curve if x["steps"] <= CFG.budget_steps]
    rets = np.array([x["ret"] for x in curve], dtype=float)
    acc = np.array([b.get("accept_frac", np.nan) for b in batches], dtype=float)
    return dict(setting=setting, mode=mode, K=K, method=method, seed=seed,
                auc=float(rets.mean()), final=float(rets[-1]),
                wall_at_budget=float(curve[-1]["wall"]),
                accept_frac=float(np.nanmean(acc)) if np.isfinite(acc).any() else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    a = vars(ap.parse_args())
    jobs = []
    for s, seed in itertools.product(SETTINGS, range(a["seeds"])):
        jobs.append((s, "sync", 0, "naive", seed))
        for K, m in itertools.product([4, 8], ["naive", "tis", "specrepair"]):
            jobs.append((s, "async", K, m, seed))
    t0 = time.time()
    with Pool(a["procs"]) as p:
        rows = p.map(job, jobs, chunksize=2)
    pd.DataFrame(rows).to_csv(os.path.join(a["out"], "stress_runs.csv"), index=False)
    print(f"{len(jobs)} runs in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

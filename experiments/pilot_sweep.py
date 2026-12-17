"""Pilot sweep: does rollout age (policy lag) correlate with outcome in async RL,
does that cost sample efficiency, and do staleness-aware learners recover it?

Usage:  python experiments/pilot_sweep.py --seeds 8 --procs 2   (--procs defaults to all CPUs)
Writes: results/curves.csv, results/runs.csv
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
from tempo.envs import FixedHorizon, Survival, TimeoutPuzzle  # noqa: E402
from tempo.loop import Cfg, run_async, run_sync  # noqa: E402

ENV_FACTORY = {
    "survival": lambda s: Survival(horizon=40, n_actions=6, p_die=0.3, seed=s),
    "timeout": lambda s: TimeoutPuzzle(length=12, timeout=45, n_actions=6, p_back=0.15, seed=s),
    "fixed": lambda s: FixedHorizon(horizon=40, n_actions=6, seed=s),
}
KS = [1, 2, 4, 8]
METHODS = ["naive", "tis", "lagstrat", "lagstrat_tis", "decay", "drop1", "specrepair"]
# Methods also run with shuffled timing (lag decoupled from outcome)
SHUFFLED_METHODS = ["naive", "tis", "lagstrat", "decay", "drop1", "specrepair"]
CFG = Cfg(batch=32, workers=128, lr=1.0, budget_steps=200_000, eval_every=1_000)


def job(args):
    env_name, mode, K, method, seed = args
    env = ENV_FACTORY[env_name](seed)
    if mode == "sync":
        curve, batches = run_sync(env, CFG, seed)
    elif mode == "async_shuffled":
        cfg = Cfg(**{**CFG.__dict__, "shuffle_timing": True})
        curve, batches = run_async(env, cfg, seed, K, method)
    else:
        curve, batches = run_async(env, CFG, seed, K, method)
    curve = [x for x in curve if x["steps"] <= CFG.budget_steps]
    tag = dict(env=env_name, mode=mode, K=K, method=method, seed=seed)
    c = pd.DataFrame(curve).assign(**tag)

    def col(rows, key):
        return np.array([x.get(key, np.nan) for x in rows], dtype=float)

    steps, rets, wall = col(curve, "steps"), col(curve, "ret"), col(curve, "wall")
    reach = steps[rets >= 0.9]
    rho_ret, rho_len = col(batches, "rho_lag_ret"), col(batches, "rho_lag_len")
    summary = dict(
        tag,
        auc=float(rets.mean()),                      # mean return over the training budget
        final=float(rets[-1]),
        steps_to_90=float(reach[0]) if len(reach) else np.nan,
        wall_at_budget=float(wall[-1]),
        mean_lag=float(col(batches, "mean_lag").mean()),
        max_lag=int(col(batches, "max_lag").max()),
        rho_lag_ret=float(np.nanmean(rho_ret)) if np.isfinite(rho_ret).any() else np.nan,
        rho_lag_len=float(np.nanmean(rho_len)) if np.isfinite(rho_len).any() else np.nan,
        n_batches=len(batches),
        # speculative repair only (NaN otherwise)
        accept_frac=float(np.nanmean(col(batches, "accept_frac"))) if method == "specrepair" else np.nan,
        repaired_frac=(float(np.nansum(col(batches, "n_repaired")) / max(np.nansum(col(batches, "n_stale")), 1))
                       if method == "specrepair" else np.nan),
        resim_steps_frac=(float(np.nansum(col(batches, "suffix_steps")) / steps[-1])
                          if method == "specrepair" else np.nan),
    )
    return c, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    a = vars(ap.parse_args())
    os.makedirs(a["out"], exist_ok=True)
    jobs = []
    for env_name, seed in itertools.product(ENV_FACTORY, range(a["seeds"])):
        jobs.append((env_name, "sync", 0, "naive", seed))
        for K, m in itertools.product(KS, METHODS):
            jobs.append((env_name, "async", K, m, seed))
        for K, m in itertools.product(KS, SHUFFLED_METHODS):  # causal ablation
            jobs.append((env_name, "async_shuffled", K, m, seed))
    t0 = time.time()
    with Pool(a["procs"]) as p:
        out = p.map(job, jobs, chunksize=4)
    curves = pd.concat([c for c, _ in out], ignore_index=True)
    runs = pd.DataFrame([s for _, s in out])
    curves.to_csv(os.path.join(a["out"], "curves.csv"), index=False)
    runs.to_csv(os.path.join(a["out"], "runs.csv"), index=False)
    print(f"{len(jobs)} runs in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

"""Discrete-event simulation of a synchronous vs asynchronous RL post-training loop.

Time model (arbitrary units):
  - one env step costs 1 unit; each episode has a fixed reset overhead
  - one learner update costs `update_cost` units
  - async: N workers run continuously, each pinned to the policy version that was
    live when its episode started (no in-flight weight swaps)
  - admission control (AReaL-style bounded staleness): workers may not start more
    than (version + K + 1) * B episodes in total; K = 0 reproduces synchronous training
  - learner consumes the B earliest-finished trajectories (FIFO by completion time);
    lag = learner version at consumption - version the trajectory was generated with
  - episode wall time = length * (1 + jitter) + variable reset, so lag varies within a
    batch even when every episode has the same length
  - sync: B episodes per iteration, learner waits for the slowest one

Learner: GRPO-style REINFORCE on a tabular softmax policy. Advantages are
batch-normalized returns. Variants:
  naive        score function under current policy, no correction
  tis          per-step truncated importance ratio min(pi_cur/pi_beh, c)
  lagstrat     baseline computed within lag strata (trajectories sharing a policy version)
  lagstrat_tis both
  decay        advantage weighted by 0.5 ** lag
  drop1        trajectories with lag > 1 get zero weight
  specrepair   speculative repair of stale trajectories before the update (see spec_repair)
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import rankdata


@dataclass
class Cfg:
    batch: int = 32
    workers: int = 64
    lr: float = 1.0
    update_cost: float = 8.0
    reset_cost: float = 2.0
    budget_steps: int = 300_000
    eval_every: int = 5_000
    tis_clip: float = 2.0
    step_jitter: float = 0.5
    # Causal ablation: draw each episode's wall time from a pool of recent episode
    # lengths instead of its own length. Same lag distribution, but lag no longer
    # carries information about the outcome.
    shuffle_timing: bool = False


@dataclass
class Traj:
    states: np.ndarray
    actions: np.ndarray
    ret: float
    length: int
    version: int
    p_beh: np.ndarray
    start: float
    end: float


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _spearman(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return math.nan
    # Spearman rho = Pearson correlation of average ranks
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def grad(batch, logits, version, method, cfg):
    p_cur = softmax(logits)
    R = np.array([t.ret for t in batch])
    lags = np.array([version - t.version for t in batch])
    std = R.std() + 1e-6
    if method.startswith("lagstrat"):
        base = np.empty_like(R)
        for lag in np.unique(lags):
            m = lags == lag
            base[m] = R[m].mean() if m.sum() >= 2 else R.mean()
    else:
        base = np.full_like(R, R.mean())
    adv = (R - base) / std
    if method == "decay":       # down-weight stale data: w = 0.5 ** lag
        adv = adv * 0.5 ** lags
    elif method == "drop1":     # drop anything more than one version stale from the gradient
        adv = np.where(lags > 1, 0.0, adv)
    g = np.zeros_like(logits)
    use_tis = method.endswith("tis")
    for tr, a in zip(batch, adv):
        if a == 0.0:
            continue
        S, A = tr.states, tr.actions
        w = np.ones(len(S))
        if use_tis:
            w = np.minimum(p_cur[S, A] / tr.p_beh[S, A], cfg.tis_clip)
        np.add.at(g, (S, A), a * w)
        np.add.at(g, S, -(a * w)[:, None] * p_cur[S])
    return g / len(batch)


def batch_stats(batch, version, dropped):
    lags = [version - t.version for t in batch]
    return dict(
        mean_lag=float(np.mean(lags)),
        max_lag=int(np.max(lags)),
        rho_lag_ret=_spearman(lags, [t.ret for t in batch]),
        rho_lag_len=_spearman(lags, [t.length for t in batch]),
        n_dropped=len(dropped),
        ret_kept=float(np.mean([t.ret for t in batch])),
        ret_dropped=float(np.mean([t.ret for t in dropped])) if dropped else math.nan,
        len_kept=float(np.mean([t.length for t in batch])),
        len_dropped=float(np.mean([t.length for t in dropped])) if dropped else math.nan,
    )


class _Tracker:
    def __init__(self, env, cfg):
        self.env, self.cfg = env, cfg
        self.next_eval = 0
        self.curve = []

    def maybe_eval(self, steps, wall, version, logits):
        while steps >= self.next_eval:
            self.curve.append(dict(steps=self.next_eval, wall=wall, version=version,
                                   ret=self.env.exact_return(softmax(logits))))
            self.next_eval += self.cfg.eval_every


def run_sync(env, cfg: Cfg, seed: int):
    rng = np.random.default_rng(seed)
    logits = np.zeros((env.n_states, env.n_actions))
    version, wall, steps = 0, 0.0, 0
    tr = _Tracker(env, cfg)
    batches = []
    tr.maybe_eval(0, 0.0, 0, logits)
    while steps < cfg.budget_steps:
        p = softmax(logits)
        batch = []
        for _ in range(cfg.batch):
            s, a, R, L = env.rollout(p, rng)
            batch.append(Traj(s, a, R, L, version, p, wall, wall + episode_time(L, cfg, rng)))
        wall = max(t.end for t in batch) + cfg.update_cost
        steps += sum(t.length for t in batch)
        batches.append(batch_stats(batch, version, []))
        logits = logits + cfg.lr * grad(batch, logits, version, "naive", cfg)
        version += 1
        tr.maybe_eval(steps, wall, version, logits)
    return tr.curve, batches


def run_async(env, cfg: Cfg, seed: int, K: float, method: str):
    rng = np.random.default_rng(seed)
    logits = np.zeros((env.n_states, env.n_actions))
    probs = softmax(logits)
    version, steps = 0, 0
    tr = _Tracker(env, cfg)
    tr.maybe_eval(0, 0.0, 0, logits)
    heap, counter = [], 0
    buffer: list[Traj] = []
    pending = None  # (apply_time, new_logits)
    batches = []

    started = 0
    idle = 0  # workers blocked by admission control

    def admit():
        # AReaL-style bound: never start more than (version + K + 1) batches of episodes
        return started < (version + K + 1) * cfg.batch

    recent_lengths: list[int] = []

    def start(t0):
        nonlocal counter, started
        s, a, R, L = env.rollout(probs, rng)
        L_time = L
        if cfg.shuffle_timing:
            recent_lengths.append(L)
            del recent_lengths[:-256]
            L_time = recent_lengths[rng.integers(len(recent_lengths))]
        end = t0 + episode_time(L_time, cfg, rng)
        heapq.heappush(heap, (end, counter, Traj(s, a, R, L, version, probs, t0, end)))
        counter += 1
        started += 1

    for _ in range(cfg.workers):
        if admit():
            start(0.0)
        else:
            idle += 1

    while steps < cfg.budget_steps:
        # next event: a finished episode or a pending weight update, whichever is first
        if pending is not None and (not heap or pending[0] <= heap[0][0]):
            t = pending[0]
            logits = pending[1]
            probs = softmax(logits)
            version += 1
            pending = None
            tr.maybe_eval(steps, t, version, logits)
            while idle and admit():
                start(t)
                idle -= 1
        else:
            t, _, traj = heapq.heappop(heap)
            steps += traj.length
            buffer.append(traj)
            if admit():
                start(t)
            else:
                idle += 1
        if pending is None and len(buffer) >= cfg.batch:
            batch, buffer = buffer[:cfg.batch], buffer[cfg.batch:]
            stats = batch_stats(batch, version, [])
            delay = 0.0
            if method == "specrepair":
                batch, rep = repair_batch(env, batch, probs, version, cfg, rng)
                steps += rep["suffix_steps"]
                delay = rep["repair_time"]
                stats.update(rep)
            batches.append(stats)
            new = logits + cfg.lr * grad(batch, logits, version, method, cfg)
            pending = (t + delay + cfg.update_cost, new)
    return tr.curve, batches


def spec_repair(env, traj: Traj, p_cur, rng):
    """Speculative-decoding repair of a stale trajectory.

    The stale policy is the draft and the current policy is the verifier. Step k is kept
    with probability min(1, p_cur / p_beh). At the first rejection the action is resampled
    from the residual max(0, p_cur - p_beh), the game is restored to that step, and the
    episode is finished with the current policy. The result is an exact sample from p_cur.

    Returns (traj_states, traj_actions, ret, length, j) where j is the rejection index,
    or j = None if every step was accepted (trajectory unchanged).
    """
    S, A = traj.states, traj.actions
    ratio = p_cur[S, A] / traj.p_beh[S, A]
    u = rng.random(len(S))
    rejected = np.flatnonzero(u >= np.minimum(1.0, ratio))
    if len(rejected) == 0:
        return S, A, traj.ret, traj.length, None
    j = int(rejected[0])
    resid = np.maximum(p_cur[S[j]] - traj.p_beh[S[j]], 0.0)
    a_new = int(rng.choice(len(resid), p=resid / resid.sum()))
    s, a, R, L = env.resume(p_cur, rng, S, A, j, a_new)
    return s, a, R, L, j


def repair_batch(env, batch, p_cur, version, cfg, rng):
    """Repair every stale trajectory in a batch. Repairs run in parallel, so the batch
    waits for the slowest one. Re-simulated steps count toward the env-step budget."""
    out, times = [], [0.0]
    n_stale = n_rej = suffix_steps = stale_steps = kept_steps = 0
    for tr in batch:
        if tr.version == version:
            out.append(tr)
            continue
        n_stale += 1
        stale_steps += tr.length
        s, a, R, L, j = spec_repair(env, tr, p_cur, rng)
        if j is None:
            kept_steps += tr.length
        else:
            n_rej += 1
            kept_steps += j
            suffix_steps += L - j
            times.append(episode_time(L - j, cfg, rng))
        out.append(Traj(s, a, R, L, version, p_cur, tr.start, tr.end))
    return out, dict(
        n_stale=n_stale, n_repaired=n_rej, suffix_steps=suffix_steps,
        accept_frac=kept_steps / stale_steps if stale_steps else math.nan,
        repair_time=max(times),
    )


def episode_time(length, cfg, rng):
    """Wall time of an episode: per-step env latency with jitter plus a variable reset.
    Jitter gives every env (including fixed-horizon) lag variance that is unrelated to outcome."""
    return length * (1.0 + cfg.step_jitter * rng.random()) + cfg.reset_cost * (0.5 + rng.random())

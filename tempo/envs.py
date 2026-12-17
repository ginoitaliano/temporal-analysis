"""Small tabular games where episode length is coupled to outcome in different ways.

Each env exposes:
  n_states, n_actions
  rollout(probs, rng) -> (states, actions, ret, length)
  exact_return(probs) -> expected return of the policy (closed form / DP, no sampling noise)
  resume(probs, rng, states, actions, j, first_action) -> (states, actions, ret, length)
      restore the game to step j of an existing trajectory (save-state), take
      first_action there, and finish the episode with `probs`. Steps 0..j-1 are kept.

Hidden "rules" (the correct action per state) are drawn from the env seed, so the
agent has to learn them.

  Survival      longer episode = better play   (positive length-return coupling)
  TimeoutPuzzle longer episode = worse play    (negative coupling: failures hit the timeout)
  FixedHorizon  every episode is the same length (no coupling; control)
"""
from __future__ import annotations

import numpy as np


def _sample(cum_row: np.ndarray, u: float) -> int:
    return int(np.searchsorted(cum_row, u, side="right"))


class Survival:
    """State = step index. Wrong action kills the agent with prob p_die.
    Return = fraction of the horizon survived."""

    kind = "survival"

    def __init__(self, horizon: int = 30, n_actions: int = 4, p_die: float = 0.3, seed: int = 0):
        r = np.random.default_rng(10_000 + seed)
        self.H, self.n_actions, self.p_die = horizon, n_actions, p_die
        self.n_states = horizon
        self.correct = r.integers(0, n_actions, size=horizon)

    def rollout(self, probs, rng):
        return self._run(probs, rng, [], [], None)

    def resume(self, probs, rng, states, actions, j, first_action):
        return self._run(probs, rng, list(states[:j]), list(actions[:j]), first_action)

    def _run(self, probs, rng, states, actions, first_action):
        cum = np.cumsum(probs, axis=1)
        t0 = len(states)
        u = rng.random((self.H, 2))
        for t in range(t0, self.H):
            if t == t0 and first_action is not None:
                a = int(first_action)
            else:
                a = min(_sample(cum[t], u[t, 0]), self.n_actions - 1)
            states.append(t)
            actions.append(a)
            if a != self.correct[t] and u[t, 1] < self.p_die:
                return np.array(states), np.array(actions), t / self.H, t + 1
        return np.array(states), np.array(actions), 1.0, self.H

    def exact_return(self, probs):
        pc = probs[np.arange(self.H), self.correct]
        q = pc + (1 - pc) * (1 - self.p_die)
        return float(np.cumprod(q).sum() / self.H)


class TimeoutPuzzle:
    """State = position on a chain of length L. Correct action moves forward;
    a wrong action moves back with prob p_back. Reward 1 on reaching the goal
    before the timeout T, else 0. Failures always run the full T steps."""

    kind = "timeout"

    def __init__(self, length: int = 10, timeout: int = 40, n_actions: int = 4,
                 p_back: float = 0.1, seed: int = 0):
        r = np.random.default_rng(20_000 + seed)
        self.L, self.T, self.n_actions, self.p_back = length, timeout, n_actions, p_back
        self.n_states = length
        self.correct = r.integers(0, n_actions, size=length)

    def rollout(self, probs, rng):
        return self._run(probs, rng, [], [], 0, None)

    def resume(self, probs, rng, states, actions, j, first_action):
        # states[j] is the position the game was in at step j (save-state)
        return self._run(probs, rng, list(states[:j]), list(actions[:j]), int(states[j]), first_action)

    def _run(self, probs, rng, states, actions, x, first_action):
        cum = np.cumsum(probs, axis=1)
        t0 = len(states)
        u = rng.random((self.T, 2))
        for t in range(t0, self.T):
            if t == t0 and first_action is not None:
                a = int(first_action)
            else:
                a = min(_sample(cum[x], u[t, 0]), self.n_actions - 1)
            states.append(x)
            actions.append(a)
            if a == self.correct[x]:
                x += 1
                if x == self.L:
                    return np.array(states), np.array(actions), 1.0, t + 1
            elif u[t, 1] < self.p_back:
                x = max(0, x - 1)
        return np.array(states), np.array(actions), 0.0, self.T

    def exact_return(self, probs):
        f = probs[np.arange(self.L), self.correct]
        b = (1 - f) * self.p_back
        b[0] = 0.0  # can't move back from 0
        s = 1 - f - b
        dist = np.zeros(self.L)
        dist[0] = 1.0
        success = 0.0
        for _ in range(self.T):
            new = dist * s
            new[1:] += dist[:-1] * f[:-1]
            new[:-1] += dist[1:] * b[1:]
            success += dist[-1] * f[-1]
            dist = new
        return float(success)


class FixedHorizon:
    """Same rules as Survival but nobody dies: every episode is H steps.
    Return = fraction of correct actions."""

    kind = "fixed"

    def __init__(self, horizon: int = 30, n_actions: int = 4, seed: int = 0):
        r = np.random.default_rng(30_000 + seed)
        self.H, self.n_actions = horizon, n_actions
        self.n_states = horizon
        self.correct = r.integers(0, n_actions, size=horizon)

    def rollout(self, probs, rng):
        cum = np.cumsum(probs, axis=1)
        u = rng.random(self.H)
        actions = np.array([min(_sample(cum[t], u[t]), self.n_actions - 1) for t in range(self.H)])
        states = np.arange(self.H)
        return states, actions, float(np.mean(actions == self.correct)), self.H

    def resume(self, probs, rng, states, actions, j, first_action):
        cum = np.cumsum(probs, axis=1)
        u = rng.random(self.H)
        new = [int(first_action)] + [min(_sample(cum[t], u[t]), self.n_actions - 1)
                                     for t in range(j + 1, self.H)]
        acts = np.concatenate([np.asarray(actions[:j], dtype=int), np.array(new, dtype=int)])
        return np.arange(self.H), acts, float(np.mean(acts == self.correct)), self.H

    def exact_return(self, probs):
        return float(probs[np.arange(self.H), self.correct].mean())


ENVS = {"survival": Survival, "timeout": TimeoutPuzzle, "fixed": FixedHorizon}

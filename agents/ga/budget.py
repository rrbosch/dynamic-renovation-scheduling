"""Planning-budget split across the episode (DESIGN.md §2.7).

The note: "Divide budget up into initial optimization and reoptimization.
Allocate a larger portion of time (50%?) for init opt, then the remainder for
re-opt with time proportional to the length of the remaining horizon."

* init round (t=0): ``init_frac * total_budget_s``;
* re-opt round at epoch t (t = reopt_every, 2*reopt_every, ...):
  ``(1-init_frac) * B * (L - t) / sum_t' (L - t')`` with L = eval_length;
* rounds allotted less than ``min_round_budget_s`` are skipped and their
  allocation carried forward, pooling late-horizon slivers into occasional
  real re-optimizations.

``budget_mode='generations'`` swaps wall-clock for fixed generation counts —
bit-reproducible, used by tests.
"""
from __future__ import annotations

import time

import numpy as np


class BudgetSchedule:
    """Per-episode allocation of planning budget over optimization rounds."""

    def __init__(self, cfg, eval_length: int):
        self.cfg = cfg
        self.eval_length = int(eval_length)
        L = self.eval_length
        self._alloc = np.zeros(L)
        reopt_ts = np.arange(cfg.reopt_every, L, cfg.reopt_every)
        if len(reopt_ts) > 0:
            w = (L - reopt_ts).astype(float)
            self._alloc[reopt_ts] = (1.0 - cfg.init_frac) * cfg.total_budget_s \
                * w / w.sum()
        self._carry = 0.0

    def round_budget(self, t: int) -> 'RoundBudget | None':
        """Budget for an optimization round starting at epoch ``t``; None if no
        round is due at ``t`` (not scheduled, or allocation below the floor —
        then the allocation carries forward)."""
        cfg = self.cfg
        if cfg.budget_mode == 'generations':
            if t == 0:
                return RoundBudget(generations=cfg.init_generations)
            if t % cfg.reopt_every == 0 and t < self.eval_length:
                return RoundBudget(generations=cfg.reopt_generations)
            return None
        if t == 0:
            return RoundBudget(seconds=cfg.init_frac * cfg.total_budget_s)
        if t >= self.eval_length or self._alloc[t] <= 0.0:
            return None
        avail = self._alloc[t] + self._carry
        if avail < cfg.min_round_budget_s:
            self._carry = avail
            return None
        self._carry = 0.0
        return RoundBudget(seconds=avail)


class RoundBudget:
    """One round's budget: wall-clock seconds or a fixed generation count."""

    def __init__(self, seconds: float | None = None,
                 generations: int | None = None):
        if (seconds is None) == (generations is None):
            raise ValueError("exactly one of seconds/generations required")
        self.seconds = seconds
        self.generations = generations
        self._t_start = time.monotonic()

    def exhausted(self, gens_done: int) -> bool:
        if self.generations is not None:
            return gens_done >= self.generations
        return (time.monotonic() - self._t_start) >= self.seconds

    def frac_elapsed(self, gens_done: int) -> float:
        """Elapsed fraction in [0, 1] — drives the scenario-count schedule.

        In generations mode the fraction is taken at the *end* of the upcoming
        generation (gens_done + 1) / target, so a 1-generation round evaluates
        at n_max rather than n_min.
        """
        if self.generations is not None:
            if self.generations <= 0:
                return 1.0
            return min(1.0, (gens_done + 1) / self.generations)
        if self.seconds <= 0.0:
            return 1.0
        return min(1.0, (time.monotonic() - self._t_start) / self.seconds)

    def elapsed_s(self) -> float:
        return time.monotonic() - self._t_start

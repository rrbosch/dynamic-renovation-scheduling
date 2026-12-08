"""Planning-budget split across the episode (DESIGN.md §2.7; REOPT_DESIGN.md; synthesis D20).

Two pools per evaluation episode: the initial round at t = 0 gets
``init_frac * total_budget_s``; the re-optimization rounds share the rest.

Re-optimization rounds are budgeted from the *remaining* pool at the moment
the round starts (2026-09-28, user directive): every round's share is the
allocation rule applied to ``pool - used`` over the rounds still to come
(this one included), so overruns and underruns of earlier rounds — a round
always finishes its last generation past the deadline, and skipped rounds
spend nothing — are absorbed by later rounds instead of compounding.

Allocation rules (``GAConfig.budget_alloc``):

* ``'equal'``        — remaining / (number of future rounds);
* ``'proportional'`` — remaining * (L - t) / sum over future rounds t' of (L - t'),
                       L = eval_length (the note's "time proportional to the
                       length of the remaining horizon").

Rounds allotted less than ``min_round_budget_s`` are skipped; their share
stays in the pool and flows to the later rounds automatically.

The set of future rounds is the periodic schedule ``t = reopt_every, 2*reopt_every, ...``
by default; an event-driven policy passes its own expected future rounds to
``round_budget`` (e.g. from the trigger-rate formula of REOPT_DESIGN.md §3.1).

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
        self.init_pool = float(cfg.init_frac) * float(cfg.total_budget_s)
        self.reopt_pool = (1.0 - float(cfg.init_frac)) * float(cfg.total_budget_s)
        self.used_init = 0.0
        self.used_reopt = 0.0
        self.n_rounds = 0                 # re-optimization rounds actually run
        self.schedule = [int(t) for t in np.arange(cfg.reopt_every, self.eval_length,
                                                   cfg.reopt_every)]
        self.alloc = str(getattr(cfg, 'budget_alloc', 'proportional'))
        if self.alloc not in ('equal', 'proportional'):
            raise ValueError(f"budget_alloc must be 'equal' or 'proportional', got {self.alloc!r}")

    # ------------------------------------------------------------------
    # Accounting
    # ------------------------------------------------------------------

    @property
    def remaining_reopt(self) -> float:
        return max(0.0, self.reopt_pool - self.used_reopt)

    def record(self, t: int, elapsed_s: float) -> None:
        """Charge the wall-clock a round actually consumed to its pool."""
        if int(t) == 0:
            self.used_init += float(elapsed_s)
        else:
            self.used_reopt += float(elapsed_s)
            self.n_rounds += 1

    def is_scheduled(self, t: int) -> bool:
        t = int(t)
        return 0 < t < self.eval_length and (t % self.cfg.reopt_every == 0)

    def expected_future_rounds(self, t: int) -> list[int]:
        """Epochs of the periodic rounds still to come, including ``t`` itself."""
        return [s for s in self.schedule if s >= int(t)]

    def share(self, t: int, future: list[int] | None = None) -> float:
        """Seconds the allocation rule assigns to a round starting at ``t``
        given the remaining pool and the rounds still expected (``future``
        must include ``t``)."""
        future = self.expected_future_rounds(t) if future is None else list(future)
        remaining = self.remaining_reopt
        if remaining <= 0.0 or not future:
            return 0.0
        if self.alloc == 'equal':
            return remaining / len(future)
        w = np.array([max(self.eval_length - int(s), 0) for s in future], dtype=float)
        wt = float(max(self.eval_length - int(t), 0))
        return remaining * wt / w.sum() if w.sum() > 0 else 0.0

    # ------------------------------------------------------------------
    # Rounds
    # ------------------------------------------------------------------

    def round_budget(self, t: int, future: list[int] | None = None) -> 'RoundBudget | None':
        """Budget for an optimization round starting at epoch ``t``; None if no
        round is due at ``t`` (not scheduled, allocation below the floor, or
        the pool is exhausted). ``future`` (event-driven policies): the epochs
        of the rounds still expected, ``t`` included, replacing the periodic
        schedule for this call."""
        cfg = self.cfg
        t = int(t)
        if cfg.budget_mode == 'generations':
            if t == 0:
                return RoundBudget(generations=cfg.init_generations)
            if self.is_scheduled(t) or (future is not None and t in future):
                return RoundBudget(generations=cfg.reopt_generations)
            return None
        if t == 0:
            return RoundBudget(seconds=self.init_pool)
        if t >= self.eval_length:
            return None
        if future is None and not self.is_scheduled(t):
            return None
        s = self.share(t, future)
        if s <= 0.0 or s < cfg.min_round_budget_s:
            return None
        return RoundBudget(seconds=s)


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

    def remaining_s(self) -> float | None:
        """Wall-clock seconds left in a seconds-budget round (None for generation budgets)."""
        if self.seconds is None:
            return None
        return self.seconds - (time.monotonic() - self._t_start)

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

"""Progressive Lower Bound Evaluation for the single-objective GA (DESIGN.md §2.3).

The PLBE paper's elimination-pruning evaluator (Bosch, Rogetzer, van Heeswijk
& Mes, arXiv:2602.15554, Algorithm 2 — its dominant implementation avenue)
adapted to (mu+lambda) truncation selection: the survival *cutoff* (the mu-th
best settled fitness) plays the role of the Pareto-dominance test, the
closure-pattern cache plays S_eval, the XGBoost quantile surrogate plays the
paper's regressor, and the refinement priority is the paper's
summed-contribution rule — exactify the uncached pattern with the largest total
discounted weight x estimate first. Offspring are processed most-promising-first
so strong candidates settle early and tighten the cutoff for the rest; every
exact solve lands in the global cache and benefits all later resolves for free.

An offspring whose optimistic bound cannot beat the cutoff is *pruned*
(``censored``): its fitness is recorded as the bound (informative for
tournaments, like the paper's estimate-marking) but it can never survive into
the elite population. (The paper's lazy-evaluation avenue is not implemented.)
"""
from __future__ import annotations

import bisect

import numpy as np

from agents.ga.operators import Individual
from agents.ga.patterns import PatternCostCache


class PLBEEvaluator:
    """Turns simulated individuals (maint+risk + pattern weights) into settled
    or censored fitness values against the global pattern cache."""

    def __init__(self, cache: PatternCostCache, prune_margin_frac: float = 0.0,
                 max_solves_per_gen: int = 0):
        self.cache = cache
        self.margin = float(prune_margin_frac)
        self.max_solves = int(max_solves_per_gen)   # 0 = uncapped
        # Per-generation diagnostics (reset by begin_generation).
        self.n_settled = 0
        self.n_censored = 0
        self._solves_at_start = cache.n_solves

    def begin_generation(self) -> None:
        self.n_settled = 0
        self.n_censored = 0
        self._solves_at_start = self.cache.n_solves

    def solves_this_gen(self) -> int:
        return self.cache.n_solves - self._solves_at_start

    # ------------------------------------------------------------------

    def settle(self, ind: Individual) -> float:
        """Fully evaluate: solve every uncached pattern the individual uses.

        Used for the initial population and for elite extensions when the
        scenario count grows — those must be exact (no pruning applies).
        """
        travel = 0.0
        for gid, w in ind.pattern_w.items():
            travel += w * self.cache.solve(gid)
        ind.fitness = (ind.mr_sum + travel) / max(ind.n_eval, 1)
        ind.censored = False
        ind.settled = True
        return ind.fitness

    def bound(self, ind: Individual) -> float:
        """Optimistic fitness bound from cached values + surrogate estimates."""
        if not ind.pattern_w:
            return ind.mr_sum / max(ind.n_eval, 1)
        gids = np.fromiter(ind.pattern_w.keys(), dtype=int)
        w = np.fromiter(ind.pattern_w.values(), dtype=float)
        vals = self.cache.bounds(gids)
        return (ind.mr_sum + float(w @ vals)) / max(ind.n_eval, 1)

    # ------------------------------------------------------------------

    def evaluate_offspring(self, offspring: list[Individual],
                           settled_fitnesses: list[float],
                           mu: int) -> None:
        """PLBE-evaluate a generation of offspring against the survival cutoff.

        ``settled_fitnesses``: fitnesses of the current settled pool (the
        parents), extended in place as offspring settle. The cutoff is the
        mu-th best of that pool — an offspring that cannot beat it cannot
        survive, so its exact travel is never computed.
        """
        self.begin_generation()
        pool = sorted(settled_fitnesses)

        def cutoff() -> float:
            if len(pool) < mu:
                return float('inf')
            c = pool[mu - 1]
            return c + self.margin * abs(c)

        order = np.argsort([self.bound(ind) for ind in offspring])
        for idx in order:
            ind = offspring[int(idx)]
            gids = np.fromiter(ind.pattern_w.keys(), dtype=int) \
                if ind.pattern_w else np.empty(0, dtype=int)
            w = np.fromiter(ind.pattern_w.values(), dtype=float) \
                if ind.pattern_w else np.empty(0)
            vals = self.cache.bounds(gids)
            cached = np.array([self.cache.has(int(g)) for g in gids], dtype=bool)
            lb = (ind.mr_sum + float(w @ vals)) / max(ind.n_eval, 1)

            budget_hit = False
            while lb < cutoff() and not cached.all():
                if self.max_solves and self.solves_this_gen() >= self.max_solves:
                    budget_hit = True
                    break
                # Summed-contribution priority: largest weighted estimate first.
                contrib = np.where(~cached, w * vals, -np.inf)
                j = int(np.argmax(contrib))
                exact = self.cache.solve(int(gids[j]))
                lb += w[j] * (exact - vals[j]) / max(ind.n_eval, 1)
                vals[j] = exact
                cached[j] = True

            if (not budget_hit) and cached.all() and lb < cutoff():
                ind.fitness = lb
                ind.censored = False
                ind.settled = True
                self.n_settled += 1
                bisect.insort(pool, lb)
            else:
                ind.fitness = lb          # the bound, estimate-marking style
                ind.censored = True
                ind.settled = False
                self.n_censored += 1

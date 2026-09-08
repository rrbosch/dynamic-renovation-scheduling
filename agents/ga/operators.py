"""Variation operators + adaptive operator selection (DESIGN.md §2.5).

Mutation moves are the idea note's set — change the times of non-zero actions,
add non-zero actions, swap non-zero actions — closed under removal and type
change so the plan can shrink as well as grow. Mutation *sites* are biased by
per-asset marginal cost contributions (the note's "deconstructing costs into
marginal contributions"): the simulator attributes discounted maint+risk
exactly and travel via the F1 additive marginals, and operators sample the
asset from the shift-to-positive normalized score simplex (uniform fallback) —
the recipe of the PLBE paper's TrafficBased/MOBased mutations.

Crossover pool (the note's open "Crossovers can be ...?"), rationale in
DESIGN.md §2.5: asset-row uniform (building block = a whole per-asset schedule;
search the co-occurrence space), cost-guided rows (inherit each asset from the
parent that handles it more cheaply), temporal window (preserve cross-asset
coordination inside time windows — the PLBE paper's Gantt analyses show *which
closures co-occur* is what matters), and pass-through (lets the bandit shut
crossover off).

Operator selection uses the PLBE paper's decayed-counter bandit
(CompositeMutation/CompositeCrossover): usage and success counters start at an
optimism prior, both decay c <- tau*c + 1 each generation, operators are drawn
proportional to success/usage. The decay fixed point drifts idle operators back
to score 1.0 — automatic resurrection, no explicit exploration term.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from env.mdp import InfraEnv

_NONE = InfraEnv.ACTION_NONE
_REPAIR = InfraEnv.ACTION_REPAIR
_RENOVATE = InfraEnv.ACTION_RENOVATE
_RESTRICT = InfraEnv.ACTION_RESTRICT

_ADD_TYPE_P = np.array([0.5, 0.3, 0.2])           # renovate, repair, restrict
_ADD_TYPES = np.array([_RENOVATE, _REPAIR, _RESTRICT])


@dataclass
class Individual:
    """A candidate plan plus its evaluation state (DESIGN.md §2.2-§2.3).

    ``mr_sum`` / ``pattern_w`` / ``attr`` are *raw sums* over the ``n_eval``
    scenarios evaluated so far (nested CRN sets), so growing n merges by simple
    addition. ``fitness`` = (mr_sum + travel from pattern_w) / n_eval; for a
    censored individual it is the optimistic bound instead (never an elite).
    """
    genome: np.ndarray
    mr_sum: float = 0.0
    pattern_w: dict = field(default_factory=dict)
    attr: np.ndarray | None = None
    n_eval: int = 0
    fitness: float = float('inf')
    censored: bool = False          # pruned by PLBE (bound >= cutoff): never an elite
    settled: bool = False           # fitness is exact (all patterns solved)
    origin_x: int = -1
    origin_m: tuple = ()
    parent_fitness: float = float('inf')

    def key(self) -> bytes:
        return self.genome.tobytes()

    def merge_sim(self, mr_sum: float, pattern_w: dict, attr: np.ndarray,
                  n_new: int) -> None:
        self.mr_sum += float(mr_sum)
        for gid, w in pattern_w.items():
            self.pattern_w[gid] = self.pattern_w.get(gid, 0.0) + w
        self.attr = attr if self.attr is None else self.attr + attr
        self.n_eval += int(n_new)

    def asset_scores(self) -> np.ndarray | None:
        """Per-asset mean attributed cost (for site biasing), or None."""
        if self.attr is None or self.n_eval == 0:
            return None
        return self.attr / self.n_eval


class OperatorBandit:
    """Decayed-counter adaptive operator selection (PLBE paper mechanics)."""

    def __init__(self, n_ops: int, tau: float, prior: float,
                 adaptive: bool = True):
        self.n_ops = int(n_ops)
        self.tau = float(tau)
        self.adaptive = bool(adaptive)
        self.usage = np.full(self.n_ops, float(prior))
        self.success = np.full(self.n_ops, float(prior))

    def draw(self, rng: np.random.Generator) -> int:
        if not self.adaptive:
            return int(rng.integers(self.n_ops))
        rate = self.success / np.maximum(self.usage, 1e-12)
        p = rate / rate.sum()
        op = int(rng.choice(self.n_ops, p=p))
        self.usage[op] += 1.0
        return op

    def decay(self) -> None:
        if self.adaptive:
            self.usage = self.usage * self.tau + 1.0
            self.success = self.success * self.tau + 1.0

    def credit(self, op: int) -> None:
        if self.adaptive and op >= 0:
            self.success[op] += 1.0


# ---------------------------------------------------------------------------
# Site sampling helpers
# ---------------------------------------------------------------------------

def _asset_simplex(scores: np.ndarray | None, n: int,
                   rng: np.random.Generator) -> int:
    """Sample an asset from shift-to-positive normalized scores (uniform
    fallback) — the PLBE paper's site-selection recipe."""
    if scores is None:
        return int(rng.integers(n))
    s = np.asarray(scores, dtype=float)
    s = s - s.min()
    tot = s.sum()
    if not np.isfinite(tot) or tot <= 0.0:
        return int(rng.integers(n))
    return int(rng.choice(n, p=s / tot))


def _nz_epochs(col: np.ndarray) -> np.ndarray:
    return np.nonzero(col)[0]


# ---------------------------------------------------------------------------
# Mutations (in-place on a copy owned by the caller; return True if changed)
# ---------------------------------------------------------------------------

def mut_shift(g: np.ndarray, rng: np.random.Generator,
              scores: np.ndarray | None) -> bool:
    """Move one non-zero action along its asset row by a geometric step.

    Direction is position-dependent (late actions tend to move earlier), the
    PLBE paper's TrafficBasedMutation rule.
    """
    H, N = g.shape
    i = _asset_simplex(scores, N, rng)
    nz = _nz_epochs(g[:, i])
    if len(nz) == 0:
        return mut_add(g, rng, scores)
    t = int(rng.choice(nz))
    step = int(rng.geometric(0.35))
    earlier = rng.random() < (t / max(H - 1, 1))
    t_new = int(np.clip(t - step if earlier else t + step, 0, H - 1))
    if t_new == t:
        return False
    g[t_new, i] = g[t, i]
    g[t, i] = _NONE
    return True


def mut_add(g: np.ndarray, rng: np.random.Generator,
            scores: np.ndarray | None) -> bool:
    """Insert a non-zero action at a biased asset, uniform epoch."""
    H, N = g.shape
    i = _asset_simplex(scores, N, rng)
    t = int(rng.integers(H))
    a = int(_ADD_TYPES[rng.choice(3, p=_ADD_TYPE_P)])
    if g[t, i] == a:
        return False
    g[t, i] = a
    return True


def mut_swap(g: np.ndarray, rng: np.random.Generator,
             scores: np.ndarray | None) -> bool:
    """Exchange two non-zero genes of one asset (retiming), or the genes of
    two assets at one epoch (a coordination move)."""
    H, N = g.shape
    if rng.random() < 0.5:
        i = _asset_simplex(scores, N, rng)
        nz = _nz_epochs(g[:, i])
        if len(nz) >= 2:
            t1, t2 = rng.choice(nz, size=2, replace=False)
            g[t1, i], g[t2, i] = g[t2, i], g[t1, i]
            return g[t1, i] != g[t2, i]
    if N < 2:
        return False
    i, j = rng.choice(N, size=2, replace=False)
    nz = np.nonzero(g[:, i] | g[:, j])[0]
    if len(nz) == 0:
        return False
    t = int(rng.choice(nz))
    g[t, i], g[t, j] = g[t, j], g[t, i]
    return True


def mut_remove(g: np.ndarray, rng: np.random.Generator,
               scores: np.ndarray | None) -> bool:
    """Delete one non-zero gene (plans must be able to shrink)."""
    H, N = g.shape
    i = _asset_simplex(scores, N, rng)
    nz = _nz_epochs(g[:, i])
    if len(nz) == 0:
        ts, is_ = np.nonzero(g)
        if len(ts) == 0:
            return False
        k = int(rng.integers(len(ts)))
        g[ts[k], is_[k]] = _NONE
        return True
    g[int(rng.choice(nz)), i] = _NONE
    return True


def mut_flip(g: np.ndarray, rng: np.random.Generator,
             scores: np.ndarray | None) -> bool:
    """Change the action type of one non-zero gene."""
    H, N = g.shape
    i = _asset_simplex(scores, N, rng)
    nz = _nz_epochs(g[:, i])
    if len(nz) == 0:
        return mut_add(g, rng, scores)
    t = int(rng.choice(nz))
    others = [a for a in (_REPAIR, _RENOVATE, _RESTRICT) if a != g[t, i]]
    g[t, i] = int(others[rng.integers(len(others))])
    return True


MUTATIONS = (mut_shift, mut_add, mut_swap, mut_remove, mut_flip)
MUTATION_NAMES = ('shift', 'add', 'swap', 'remove', 'flip')


# ---------------------------------------------------------------------------
# Crossovers ((H,N) x (H,N) -> two children)
# ---------------------------------------------------------------------------

def _norm_scores(s: np.ndarray | None, n: int) -> np.ndarray:
    if s is None:
        return np.full(n, 1.0 / n)
    s = np.asarray(s, dtype=float)
    s = s - s.min()
    tot = s.sum()
    if not np.isfinite(tot) or tot <= 0.0:
        return np.full(n, 1.0 / n)
    return s / tot


def x_row_uniform(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                  sa=None, sb=None) -> tuple[np.ndarray, np.ndarray]:
    """Each asset's whole row from parent A or B with p=1/2 (complementary)."""
    N = a.shape[1]
    mask = rng.random(N) < 0.5
    c1, c2 = b.copy(), a.copy()
    c1[:, mask] = a[:, mask]
    c2[:, mask] = b[:, mask]
    return c1, c2


def x_row_guided(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                 sa=None, sb=None) -> tuple[np.ndarray, np.ndarray]:
    """Inherit each asset from the parent with the lower attributed cost share
    (probabilistically) — the PLBE paper's score-weighted CustomCrossover."""
    N = a.shape[1]
    wa = _norm_scores(sa, N)
    wb = _norm_scores(sb, N)
    tot = wa + wb
    p_take_a = np.where(tot > 0, wb / np.where(tot > 0, tot, 1.0), 0.5)
    mask = rng.random(N) < p_take_a
    c1, c2 = b.copy(), a.copy()
    c1[:, mask] = a[:, mask]
    c2[:, mask] = b[:, mask]
    return c1, c2


def x_temporal_window(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                      sa=None, sb=None) -> tuple[np.ndarray, np.ndarray]:
    """Swap a time window [t1, t2) across all assets."""
    H = a.shape[0]
    if H < 2:
        return a.copy(), b.copy()
    t1, t2 = np.sort(rng.choice(H + 1, size=2, replace=False))
    c1, c2 = a.copy(), b.copy()
    c1[t1:t2] = b[t1:t2]
    c2[t1:t2] = a[t1:t2]
    return c1, c2


def x_none(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
           sa=None, sb=None) -> tuple[np.ndarray, np.ndarray]:
    """Pass-through (mutation-only reproduction)."""
    return a.copy(), b.copy()


CROSSOVERS = (x_row_uniform, x_row_guided, x_temporal_window, x_none)
CROSSOVER_NAMES = ('row_uniform', 'row_guided', 'temporal_window', 'none')

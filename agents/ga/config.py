"""Configuration for the adaptive GA planner (agents/ga).

Every field of :class:`GAConfig` is a valid ``agent.extra`` key of the ``ga``
agent type; ``experiments/configs.py`` validates extras against
``GAConfig.extra_keys()`` so typos fail loudly (the `_check_extra_keys`
convention). Design rationale for every knob: agents/ga/DESIGN.md.
"""
from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class GAConfig:
    """All knobs of the adaptive GA planner.

    Budget (DESIGN.md §2.7)
    -----------------------
    total_budget_s      wall-clock planning budget per evaluation episode (s).
    init_frac           fraction of the budget spent on the initial optimization
                        at t=0 (the note's "50%?"); the rest is spread over
                        re-optimization rounds proportional to remaining horizon.
    reopt_every         re-optimize every k-th epoch (1 = every epoch).
    min_round_budget_s  rounds allotted less than this are skipped and their
                        budget carried forward (pooling late-horizon slivers).
    budget_mode         'wallclock' (benchmark mode) or 'generations'
                        (deterministic: fixed generation counts, for tests).
    init_generations    generations for the t=0 round in 'generations' mode.
    reopt_generations   generations per re-opt round in 'generations' mode.

    Scenarios (DESIGN.md §2.2, §2.6)
    --------------------------------
    n_min, n_max        SAA scenario-count schedule: n grows geometrically from
                        n_min to n_max with the round's elapsed budget fraction
                        (the note's "start small (n=10) ... towards n=200").

    Population
    ----------
    pop_size            mu = lambda; small because the population is seeded from
                        one strong individual (the note).
    tournament_k        tournament size for parent selection.

    PLBE (DESIGN.md §2.3)
    ---------------------
    search_fidelity     'exact'    — travel g(kappa) from exact TAP (F3), made
                                     affordable by PLBE pruning + the global
                                     pattern cache (default);
                        'additive' — F1 additive travel (bound == value, PLBE
                                     degenerates to plain evaluation; ablation).
    prune_margin_frac   prune an offspring iff optimistic bound >= cutoff *
                        (1 + margin); 0.0 = the PLBE paper's stance.
    max_pattern_solves_per_gen  optional hard cap on new exact travel solves per
                        generation (0/None = uncapped); overflow censors the
                        remaining offspring at their bounds.
    use_subset_max_bound  add the CostliestSubsetHeuristic-style bound (max exact
                        cost over cached patterns componentwise-dominated by the
                        query) on top of the F1 bound.
    subset_max_scan_cap max cached patterns scanned per subset-max query batch
                        (memory/time guard; most recent patterns are scanned).

    Seeding (DESIGN.md §2.4)
    ------------------------
    seed_dp             build the per-asset certainty-equivalent DP seed (the
                        note's "plan per asset, ignoring network effects").
    seed_u_quantiles    CE degradation-noise levels, one DP seed each: 'mean'
                        (u* = CDF at the mean increment) or a float quantile.
    dp_n_grid, dp_nf_max  per-asset DP resolution (smaller than the
                        clairvoyant's 128/24 — seeds need speed, not precision).
    reseed_failed_assets  at re-opt rounds, force renovate-now in an elite copy
                        for failed assets the plan does not address soon.
    reseed_lead_epochs  "soon" = a renovate within this many epochs.

    Operators (DESIGN.md §2.5)
    --------------------------
    adaptive_operators  decayed-counter operator bandit (PLBE paper's
                        CompositeMutation); False = uniform operator choice.
    bandit_tau          decay of usage/success counters per generation.
    bandit_prior        initial counter value (optimism prior).
    attribution_bias    bias mutation sites by per-asset marginal cost
                        contributions (the note's "deconstructing costs").
    """

    # --- budget ---
    total_budget_s: float = 600.0
    init_frac: float = 0.5
    reopt_every: int = 1
    min_round_budget_s: float = 0.5
    budget_mode: str = 'wallclock'
    init_generations: int = 30
    reopt_generations: int = 2
    # --- scenarios ---
    n_min: int = 10
    n_max: int = 200
    # --- population ---
    pop_size: int = 24
    tournament_k: int = 2
    # --- PLBE ---
    search_fidelity: str = 'exact'
    prune_margin_frac: float = 0.0
    max_pattern_solves_per_gen: int = 0
    use_subset_max_bound: bool = True
    subset_max_scan_cap: int = 4096
    # --- seeding ---
    seed_dp: bool = True
    seed_u_quantiles: tuple = ('mean',)
    dp_n_grid: int = 64
    dp_nf_max: int = 12
    reseed_failed_assets: bool = True
    reseed_lead_epochs: int = 4
    # --- operators ---
    adaptive_operators: bool = True
    bandit_tau: float = 0.9
    bandit_prior: float = 50.0
    attribution_bias: bool = True

    def __post_init__(self):
        if self.budget_mode not in ('wallclock', 'generations'):
            raise ValueError(f"budget_mode must be 'wallclock' or 'generations', "
                             f"got {self.budget_mode!r}")
        if self.search_fidelity not in ('exact', 'additive'):
            raise ValueError(f"search_fidelity must be 'exact' or 'additive', "
                             f"got {self.search_fidelity!r}")
        if not (0.0 < self.init_frac <= 1.0):
            raise ValueError(f"init_frac must be in (0, 1], got {self.init_frac}")
        if self.n_min < 1 or self.n_max < self.n_min:
            raise ValueError(f"need 1 <= n_min <= n_max, got {self.n_min}, {self.n_max}")
        if self.pop_size < 2:
            raise ValueError(f"pop_size must be >= 2, got {self.pop_size}")

    @classmethod
    def extra_keys(cls) -> set:
        """The valid ``agent.extra`` key set (single source of truth)."""
        return {f.name for f in fields(cls)}

    @classmethod
    def from_extra(cls, extra: dict) -> 'GAConfig':
        """Build from an ``agent.extra`` dict (JSON-typed values).

        JSON lists become tuples; ``max_pattern_solves_per_gen: null`` -> 0.
        """
        kw = dict(extra)
        if 'seed_u_quantiles' in kw:
            kw['seed_u_quantiles'] = tuple(kw['seed_u_quantiles'])
        if kw.get('max_pattern_solves_per_gen') is None:
            kw.pop('max_pattern_solves_per_gen', None)
        return cls(**kw)

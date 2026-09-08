"""Configuration for the PLBE genetic-algorithm planner (agents/ga).

Every field of :class:`GAConfig` is a valid ``agent.extra`` key of the ``ga``
agent type; ``experiments/configs.py`` validates extras against
``GAConfig.extra_keys()`` so typos fail loudly (the `_check_extra_keys`
convention). Design rationale: agents/ga/DESIGN.md (SAA planner) and
agents/ga/CLAIRVOYANT_DESIGN.md (perfect-information solver).
"""
from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class GAConfig:
    """All knobs of the PLBE GA planner.

    Mode
    ----
    mode                'saa'         — non-anticipative receding-horizon planner:
                                        sample-average approximation over CRN
                                        scenarios, re-optimized every
                                        ``reopt_every`` epochs (DESIGN.md);
                        'clairvoyant' — perfect-information solver: the episode's
                                        exact noise is replayed, the plan is
                                        optimized once at t=0 with the whole
                                        budget and then replayed
                                        (CLAIRVOYANT_DESIGN.md).

    Budget (DESIGN.md §2.7)
    -----------------------
    total_budget_s      wall-clock planning budget per evaluation episode (s).
                        Clairvoyant mode spends all of it on the single solve;
                        ``init_frac`` and the re-opt knobs are then ignored.
    init_frac           SAA: fraction spent on the t=0 round; the rest is spread
                        over re-optimization rounds ∝ remaining horizon.
    reopt_every         SAA: re-optimize every k-th epoch (1 = every epoch).
    min_round_budget_s  SAA: rounds allotted less than this are skipped and
                        their budget carried forward.
    budget_mode         'wallclock' (benchmark mode) or 'generations'
                        (deterministic: fixed generation counts, for tests).
    init_generations    generations for the t=0 round in 'generations' mode
                        (clairvoyant: the whole solve).
    reopt_generations   SAA: generations per re-opt round in 'generations' mode.
    stall_generations   stop a round after this many consecutive generations
                        without a strict improvement of the best settled
                        fitness (0 = off; the budget is then the only stop).

    Scenarios (SAA only; DESIGN.md §2.2, §2.6)
    ------------------------------------------
    n_min, n_max        scenario-count schedule: n grows geometrically from
                        n_min to n_max with the round's elapsed budget fraction.

    Population
    ----------
    pop_size            mu = lambda; small because the population is seeded
                        from a few strong constructive individuals.
    tournament_k        tournament size for parent selection.

    PLBE (DESIGN.md §2.3) — the paper's elimination-pruning variant
    ---------------------------------------------------------------
    search_fidelity     'exact'    — travel g(kappa) from exact TAP (F3),
                                     made affordable by PLBE (default);
                        'additive' — F1 additive travel as the *solver*
                                     (cheap ablation arm; the surrogate is
                                     then never needed).
    prune_margin_frac   prune iff optimistic bound >= cutoff * (1 + margin);
                        0.0 = the paper's stance.
    max_pattern_solves_per_gen  optional hard cap on new exact travel solves
                        per generation (0 = uncapped).

    Surrogate — the paper's XGBoost quantile regressor (CLAIRVOYANT_DESIGN.md §6)
    --------------------------------------------------------------------------
    surrogate_quantile  pinball-loss quantile alpha of the XGBoost estimator
                        for uncached patterns (paper's dominant variant: 0.2).
    surrogate_min_train first fit once this many exact pattern costs are cached
                        (until then unseen patterns are bounded by the
                        all-nominal baseline, 0 — the paper's pre-regressor rule).
    surrogate_retrain_interval  refit every this many new exact solves
                        (paper: 1000, paced by simulations, not cache size).
    surrogate_n_estimators, surrogate_max_depth  XGBoost size (paper: 1000, 8;
                        early stopping on a 10 % holdout).

    Seeding (CLAIRVOYANT_DESIGN.md §7; user directive 2026-09-08)
    -----------------------------------------------------------
    n_constructive_seeds  number of constructive seeds: for a random
                        permutation of the assets, solve each asset's exact
                        per-asset DP with the already-placed assets' plans
                        fixed (their closure patterns priced through the
                        lookup below) and the not-yet-placed assets treated as
                        non-existent (never closed, never failing).
    seed_lookup         how the seed DPs price the placed assets' patterns:
                        'f1'    — cached exact value where present, else the
                                  F1 additive estimate (cheap, unbiased on
                                  Anaheim; never the surrogate — an immature
                                  surrogate mispriced seeds by 100x in the
                                  2026-09-08 check);
                        'exact' — every lookup pattern solved exactly (BCD-like
                                  cost; small instances only).
    search_tap_rel_gap  TAP relative gap during the search (pattern cache,
                        seeds, settlement) — the paper's loose 1 % accuracy;
                        the final plan (clairvoyant) / the harness's own steps
                        always use the env's strict gap. 0 = leave unchanged.
    seed_u_quantiles    SAA: certainty-equivalent degradation-noise levels for
                        the seed DPs — 'mean' (CDF at the mean increment) or a
                        float quantile; the seeds cycle through the levels.
                        Ignored in clairvoyant mode (replayed noise is used).
    dp_n_grid, dp_nf_max  per-asset DP resolution (Gamma grid; markov is exact).
    reseed_failed_assets  SAA re-opt rounds: force renovate-now in an elite copy
                        for failed assets the plan does not address soon.
    reseed_lead_epochs  "soon" = a renovate within this many epochs.

    Operators (DESIGN.md §2.5)
    --------------------------
    adaptive_operators  decayed-counter operator bandit (paper's
                        CompositeMutation/Crossover); False = uniform choice.
    bandit_tau          decay of usage/success counters per generation.
    bandit_prior        initial counter value (optimism prior).
    attribution_bias    bias mutation sites by per-asset cost attribution.

    Clairvoyant reporting
    ---------------------
    report_bounds       also compute the DP-based lower bounds (LB0 /
                        LB-cache) of agents.clairvoyant for the gap column.
    """

    # --- mode ---
    mode: str = 'saa'
    # --- budget ---
    total_budget_s: float = 600.0
    init_frac: float = 0.5
    reopt_every: int = 1
    min_round_budget_s: float = 0.5
    budget_mode: str = 'wallclock'
    init_generations: int = 30
    reopt_generations: int = 2
    stall_generations: int = 0
    # --- scenarios (saa) ---
    n_min: int = 10
    n_max: int = 200
    # --- population ---
    pop_size: int = 24
    tournament_k: int = 2
    # --- PLBE ---
    search_fidelity: str = 'exact'
    prune_margin_frac: float = 0.0
    max_pattern_solves_per_gen: int = 0
    search_tap_rel_gap: float = 0.01
    # --- surrogate ---
    surrogate_quantile: float = 0.2
    surrogate_min_train: int = 500
    surrogate_retrain_interval: int = 1000
    surrogate_n_estimators: int = 1000
    surrogate_max_depth: int = 8
    # --- seeding ---
    n_constructive_seeds: int = 2
    seed_lookup: str = 'f1'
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
    # --- clairvoyant ---
    report_bounds: bool = True

    def __post_init__(self):
        if self.mode not in ('saa', 'clairvoyant'):
            raise ValueError(f"mode must be 'saa' or 'clairvoyant', got {self.mode!r}")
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
        if not (0.0 < self.surrogate_quantile < 1.0):
            raise ValueError(f"surrogate_quantile must be in (0, 1), "
                             f"got {self.surrogate_quantile}")
        if self.n_constructive_seeds < 0:
            raise ValueError("n_constructive_seeds must be >= 0")
        if self.seed_lookup not in ('f1', 'exact'):
            raise ValueError(f"seed_lookup must be 'f1' or 'exact', got {self.seed_lookup!r}")
        if self.search_tap_rel_gap < 0.0:
            raise ValueError("search_tap_rel_gap must be >= 0")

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

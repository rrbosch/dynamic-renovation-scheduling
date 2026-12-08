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
                        'analytical'      — non-anticipative receding-horizon planner
                                        with ANALYTIC expected-cost evaluation
                                        (belief propagation over the hidden
                                        condition; requires every sigma_h == 0):
                                        same re-optimization schedule as 'saa',
                                        the scenario knobs are ignored
                                        (ANALYTICAL_DESIGN.md; synthesis paper);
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
    init_frac           fraction spent on the t=0 round; the rest is the
                        re-optimization pool.
    reopt_every         re-optimize every k-th epoch (1 = every epoch).
    budget_alloc        how the re-optimization pool is shared: 'equal' (same
                        seconds per remaining round) or 'proportional' (∝ the
                        remaining horizon). Every round is budgeted from the
                        pool's REMAINING seconds over the rounds still to come,
                        so overruns/underruns never compound (budget.py; D20).
    min_round_budget_s  rounds allotted less than this are skipped; their share
                        stays in the pool for the later rounds.
    init_plan_path      '' = every episode solves its own t=0 round. Otherwise a
                        snapshot written by experiments/ga_init_solve.py (plan,
                        elites, pattern cache, surrogate, operator bandits): the
                        t=0 problem is identical in every episode (same root
                        state and belief), so it is solved ONCE with the full
                        init pool and every episode resumes from it. The
                        snapshot must match this config's search settings, its
                        init seconds (init_frac * total_budget_s) and the
                        instance (fingerprints checked); the re-opt pool is
                        unchanged. belief / saa modes only.

    Re-optimization policy (REOPT_DESIGN.md; D20)
    ---------------------------------------------
    reopt_policy        'periodic' — rounds at t = k, 2k, ... (k = reopt_every);
                        'event'    — a round whenever the event fires (below);
                        'hybrid'   — periodic rounds plus event rounds.
    reopt_event_threshold  theta: only assets at condition >= theta can fire.
    reopt_event_band    band width for "gets worse" (a crossing of a multiple of
                        the band; reaching failure counts). 0 = 1/markov_n_states
                        of the env config (Markov twins); Gamma instances must
                        set the twin's 1/K explicitly.
    reopt_event_lead    an asset the current plan renovates within this many
                        epochs does not fire (0 = every crossing counts).
    reopt_event_prior_epochs  shrinkage weight (in epochs) of the trigger-rate
                        formula against the observed rate when the event
                        policy estimates its future rounds for the budget.
    nervousness_window  epochs over which plan changes are counted (metric).
    budget_mode         'wallclock' (benchmark mode) or 'generations'
                        (deterministic: fixed generation counts, for tests).
    init_generations    generations for the t=0 round in 'generations' mode
                        (clairvoyant: the whole solve).
    reopt_generations   SAA: generations per re-opt round in 'generations' mode.
    stall_generations   stop a round after this many consecutive generations
                        without a strict improvement of the best settled
                        fitness (0 = off; the budget is then the only stop).
    stall_seconds       method-independent convergence stop (Robbert, 2026-10-18):
                        a round stops once the incumbent plan has not changed for
                        this many seconds (GA: no strict improvement of the best
                        plan; descent: no accepted column — the descent also stops
                        when a full pass finds no improving neighbour). 0 = off.
                        Wall-clock budgets only.
    stall_min_generations  the GA's time stall fires only once at least this many
                        consecutive generations have also run without a strict
                        improvement (Robbert, 2026-11-02: "over an hour and >= 2
                        iterations"; syn5's random-duration t=0 solves stopped after
                        3-7 generations because one generation outlasted the 60-min
                        stall). 0 = time alone (the syn1-syn6 rule). The descent is
                        unaffected: a pass without an accepted column ends it anyway.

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
    surrogate_gate_mape deployment gate of the F2 pricing surrogate (a median-
                        quantile twin of the pruning surrogate, fitted at the same
                        times): the DP lookups use it only while its rolling MAPE on
                        the last 200 exactly-solved patterns is below this (0.25).
    surrogate_audit_every  while the gate is open, every this-many-th unseen pattern
                        the DP lookups would price is solved exactly instead, so the
                        MAPE keeps measuring the deployed pricer (10; 0 = no audit).
                        Patterns with more closures than any training pattern are
                        always solved exactly (support guard).
    plan_log            write every round's plan to agent_metrics.csv as a diff against the
                        previous plan (column ga_plan_diff, agents/ga/plan_log.py; False).
                        Logging only: no effect on the search; not part of the t=0 round.
    table_compact_rows  at the start of a re-opt round (t > 0), drop the pattern table's
                        unsolved patterns once there are more than this many (300 000;
                        0 = never). Under random durations every enumerated pattern is
                        registered and the table grew to millions of rows per worker
                        (syn5/syn7 MA1 OOM kills, 2026-11-13). Not part of the t=0 round.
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

    Coordinate descent (coord.py; user directive 2026-10-14)
    --------------------------------------------------------
    cd_sweeps           per-asset DP coordinate descent: at most this many full
                        sweeps over the assets (a sweep that accepts nothing stops
                        early); 0 = off. Proposals are CE per-asset DP columns
                        priced with the cheap lookups; acceptance is on the true
                        fitness (belief / replayed), so the step never worsens it.
    cd_polish           run the descent at the end of every GA round (t=0 and
                        re-opt rounds) when cd_sweeps > 0.
    cd_frac             share of a wall-clock GA round kept free for the polish
                        (the GA loop stops early by this fraction; a stall exit
                        hands its leftover time to the polish). Ignored in
                        'generations' budget mode.
    reopt_method        'ga' — a re-optimization round is a GA round (+ polish);
                        'cd' — a re-optimization round is the descent only (no
                        generations): the cheap every-epoch variant. The t=0
                        round is always a GA round. Requires cd_sweeps >= 1.
    cd_lookup           travel pricing of uncached patterns inside the DP:
                        'gated' (default) = PLBE's F2 pricing surrogate once its
                        rolling out-of-sample MAPE is below surrogate_gate_mape,
                        exact TAP solves until then; 'exact'; 'f1' (additive,
                        congestion-blind); 'surrogate' (pruning bound once fitted).
    cd_tol              relative improvement an accepted column must bring.
    memetic             memetic GA (2026-10-20): every memetic_every generations a
                        coordinate-descent phase (cd_method, depth cd_sweeps) is applied,
                        Lamarckian, to the memetic_top best distinct plans of the
                        population that have not been descended before in this round
                        (Hart's rule: no redundant local search on the same solution).
                        Standard memetic parametrisation: local search frequency tau =
                        memetic_every, depth delta = cd_sweeps (Sudholt, Handbook of
                        Memetic Algorithms ch. 5). Needs cd_sweeps >= 1 and a
                        deterministic fitness. The final polish (cd_polish) still runs
                        unless the best plan was already descended. A phase runs only
                        when the F2 pricing gate is open (cd_lookup 'gated' with the
                        pricer's rolling MAPE below surrogate_gate_mape); before that it
                        is skipped (ga_memetic_gated) — Robbert 2026-10-20.
    memetic_every       local search frequency tau (generations between CD phases).
    memetic_scope       'all' (default) or 'reopt': with 'reopt' the t=0 round is a
                        plain GA round and phases run only in re-optimisation rounds;
                        the memetic knobs then leave the t=0 snapshot fingerprint, so
                        MA re-opt arms share the GA arms' t=0 solve (syn3, 2026-10-20).
    init_method         t=0 round: 'ga' (default: seeds + generations) or 'cd' (the
                        constructive seeds, then coordinate descent to convergence on the
                        best seed, no generations — the CD t=0 plan of syn3). 'cd' needs
                        cd_sweeps >= 1 and a deterministic fitness.
    memetic_top         plans descended per phase (best distinct, not yet descended).
    reopt_gen_skip_frac, reopt_gen_ema_alpha  deadline rule for re-opt rounds (t > 0;
                        2026-11-13): exponentially weighted averages (weight alpha on the
                        newest, 0.1) of the wall time of a generation and of a memetic phase
                        are kept per episode. A generation is not started (the round ends)
                        when the round's remaining time is below skip_frac x the average
                        generation time; a memetic phase is skipped when it is below
                        skip_frac x the average phase time (0.5; 0 = off, rounds then stop
                        only at the next generation boundary as before). Not part of the
                        t=0 round.
    mut_dp              add the descent's move to the mutation pool (2026-10-19):
                        one asset's whole column replaced by its per-asset DP best
                        response to the other columns (operators.DPColumnMutation;
                        patterns priced by the gated lookup cd_lookup). Acceptance is
                        the GA's own; the operator bandit learns its success rate.
                        Needs a deterministic fitness (analytical / clairvoyant).
    mut_dp_max_per_gen  cap on draws of the DP mutation per generation (0 = none):
                        the bandit is cost-blind and the move is dearer than a gene
                        edit while the pricing gate is closed.
    mut_dp_max_solves   a DP-mutation call that would need more than this many exact
                        pattern solves (gate closed) declines instead (0 = no guard).
                        Smoke 2026-10-19: unguarded, 22 calls = 264 s of a 300 s round.
    cd_method           'cd' — random asset order per sweep (Gauss–Seidel);
                        'gcd' — greedy: assets in cd_order, restart the pass from the
                        top after every accepted column. Used by the polish; a
                        descent re-opt round uses reopt_method's own choice.
    cd_order            visit order of the greedy variant: 'degradation' (worst
                        condition first), 'intervention' (earliest planned
                        intervention first) or 'random'.
    reopt_method        (see above) also accepts 'gcd': descent rounds in greedy mode.
    plan_discount       rho in (0, 1]: the planner discounts with rho * gamma per epoch
                        instead of the env's gamma (Robbert, 2026-10-30: a tuned cost
                        function approximation of the OLFC objective, Powell 2019). The
                        open-loop tail prices the far future as if the plan were never
                        revised; rho < 1 shrinks that weight. Every evaluator, seed and
                        descent proposal of an affected round sees the planning gamma;
                        realized costs keep the true gamma. 1.0 = the plain OLFC.
                        ga_best_fitness of an affected round is the rho-discounted cost.
    plan_discount_scope 'reopt' (default): rho applies to re-optimisation rounds only,
                        so the arm shares the plain t=0 snapshot; 'all': also t=0.

    Belief mode (ANALYTICAL_DESIGN.md §3)
    ---------------------------------
    analytical_repair_bins  number of bins M used to re-atomize a Gamma-family
                        segment belief after a repair (exact bin masses and
                        conditional-mean locations; exact at det_blend = 1).
                        Measured: 16 bins deviate < 2e-5 (relative) from 96
                        bins on N=20 plans; cost scales with the bin count.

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
    budget_alloc: str = 'proportional'
    min_round_budget_s: float = 0.5
    init_plan_path: str = ''
    # --- re-optimization policy ---
    reopt_policy: str = 'periodic'
    reopt_event_threshold: float = 0.9
    reopt_event_band: float = 0.0
    reopt_event_lead: int = 0
    reopt_event_prior_epochs: float = 20.0
    nervousness_window: int = 20
    budget_mode: str = 'wallclock'
    init_generations: int = 30
    reopt_generations: int = 2
    stall_generations: int = 0
    stall_seconds: float = 0.0
    stall_min_generations: int = 0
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
    surrogate_gate_mape: float = 0.25
    surrogate_audit_every: int = 10
    table_compact_rows: int = 300_000
    plan_log: bool = False
    # --- seeding ---
    n_constructive_seeds: int = 2
    seed_lookup: str = 'gated'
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
    # --- belief ---
    analytical_repair_bins: int = 16
    # random renovation durations (D29, agents/ga/analytical_random.py): joint closure
    # patterns per epoch enumerated best first until covered mass >= 1 - eps or cap (D5)
    analytical_pattern_cap: int = 16
    analytical_pattern_eps: float = 0.01
    # --- coordinate descent (coord.py) ---
    cd_sweeps: int = 0
    cd_polish: bool = True
    cd_frac: float = 0.25
    reopt_method: str = 'ga'
    cd_lookup: str = 'gated'
    cd_tol: float = 1e-6
    cd_method: str = 'cd'
    cd_order: str = 'degradation'
    memetic: bool = False
    memetic_every: int = 5
    memetic_top: int = 3
    reopt_gen_skip_frac: float = 0.5
    reopt_gen_ema_alpha: float = 0.1
    memetic_scope: str = 'all'
    init_method: str = 'ga'
    mut_dp: bool = False
    mut_dp_max_per_gen: int = 0
    mut_dp_max_solves: int = 25
    # --- planning discount (tuned OLFC objective, 2026-10-30) ---
    plan_discount: float = 1.0
    plan_discount_scope: str = 'reopt'
    # --- clairvoyant ---
    report_bounds: bool = True

    def __post_init__(self):
        if self.mode == 'belief':                      # pre-2026-10-18 name of the analytical mode
            object.__setattr__(self, 'mode', 'analytical')
        if self.mode not in ('saa', 'analytical', 'clairvoyant'):
            raise ValueError(f"mode must be 'saa', 'analytical' or 'clairvoyant', "
                             f"got {self.mode!r}")
        if self.analytical_pattern_cap < 1 or not (0.0 <= self.analytical_pattern_eps < 1.0):
            raise ValueError("analytical_pattern_cap must be >= 1 and analytical_pattern_eps in [0, 1)")
        if self.analytical_repair_bins < 2:
            raise ValueError(f"analytical_repair_bins must be >= 2, got {self.analytical_repair_bins}")
        if self.budget_mode not in ('wallclock', 'generations'):
            raise ValueError(f"budget_mode must be 'wallclock' or 'generations', "
                             f"got {self.budget_mode!r}")
        if self.budget_alloc not in ('equal', 'proportional'):
            raise ValueError(f"budget_alloc must be 'equal' or 'proportional', "
                             f"got {self.budget_alloc!r}")
        if self.reopt_policy not in ('periodic', 'event', 'hybrid'):
            raise ValueError(f"reopt_policy must be 'periodic', 'event' or 'hybrid', "
                             f"got {self.reopt_policy!r}")
        if not (0.0 <= self.reopt_event_threshold <= 1.0):
            raise ValueError("reopt_event_threshold must be in [0, 1]")
        if self.reopt_event_band < 0.0 or self.reopt_event_lead < 0:
            raise ValueError("reopt_event_band and reopt_event_lead must be >= 0")
        if self.nervousness_window < 1:
            raise ValueError("nervousness_window must be >= 1")
        if self.search_fidelity not in ('exact', 'additive'):
            raise ValueError(f"search_fidelity must be 'exact' or 'additive', "
                             f"got {self.search_fidelity!r}")
        if not (0.0 < self.init_frac <= 1.0):
            raise ValueError(f"init_frac must be in (0, 1], got {self.init_frac}")
        if self.init_plan_path and self.mode == 'clairvoyant':
            raise ValueError("init_plan_path applies to the belief / saa modes only "
                             "(the clairvoyant t=0 problem differs per episode)")
        if self.n_min < 1 or self.n_max < self.n_min:
            raise ValueError(f"need 1 <= n_min <= n_max, got {self.n_min}, {self.n_max}")
        if self.pop_size < 2:
            raise ValueError(f"pop_size must be >= 2, got {self.pop_size}")
        if not (0.0 < self.surrogate_quantile < 1.0):
            raise ValueError(f"surrogate_quantile must be in (0, 1), "
                             f"got {self.surrogate_quantile}")
        if self.n_constructive_seeds < 0:
            raise ValueError("n_constructive_seeds must be >= 0")
        if self.seed_lookup not in ('gated', 'f1', 'exact', 'surrogate'):
            raise ValueError(f"seed_lookup must be 'gated', 'f1', 'exact' or 'surrogate', "
                             f"got {self.seed_lookup!r}")
        if not (0.0 < self.surrogate_gate_mape <= 1.0):
            raise ValueError("surrogate_gate_mape must be in (0, 1]")
        if self.surrogate_audit_every < 0:
            raise ValueError("surrogate_audit_every must be >= 0")
        if self.table_compact_rows < 0:
            raise ValueError("table_compact_rows must be >= 0")
        if self.reopt_gen_skip_frac < 0.0:
            raise ValueError("reopt_gen_skip_frac must be >= 0")
        if not (0.0 < self.reopt_gen_ema_alpha <= 1.0):
            raise ValueError("reopt_gen_ema_alpha must be in (0, 1]")
        # --- coordinate descent ---
        if self.cd_sweeps < 0:
            raise ValueError("cd_sweeps must be >= 0 (0 = off)")
        if not (0.0 <= self.cd_frac < 1.0):
            raise ValueError(f"cd_frac must be in [0, 1), got {self.cd_frac}")
        if self.reopt_method not in ('ga', 'cd', 'gcd'):
            raise ValueError(f"reopt_method must be 'ga', 'cd' or 'gcd', got {self.reopt_method!r}")
        if self.cd_method not in ('cd', 'gcd'):
            raise ValueError(f"cd_method must be 'cd' or 'gcd', got {self.cd_method!r}")
        if self.cd_order not in ('random', 'degradation', 'intervention'):
            raise ValueError(f"cd_order must be 'random', 'degradation' or 'intervention', "
                             f"got {self.cd_order!r}")
        if self.cd_lookup not in ('gated', 'f1', 'exact', 'surrogate'):
            raise ValueError(f"cd_lookup must be 'gated', 'f1', 'exact' or 'surrogate', "
                             f"got {self.cd_lookup!r}")
        if self.cd_tol < 0.0:
            raise ValueError("cd_tol must be >= 0")
        if self.reopt_method in ('cd', 'gcd') and self.cd_sweeps <= 0:
            raise ValueError("reopt_method='cd'/'gcd' needs cd_sweeps >= 1")
        if self.mode == 'saa' and (self.cd_sweeps > 0 or self.reopt_method in ('cd', 'gcd')):
            raise ValueError("coordinate descent needs a deterministic fitness "
                             "(mode 'analytical' or 'clairvoyant'), not 'saa'")
        if self.memetic:
            if self.cd_sweeps <= 0:
                raise ValueError("memetic needs cd_sweeps >= 1 (the local search depth)")
            if self.mode == 'saa':
                raise ValueError("memetic needs a deterministic fitness (mode 'analytical' or 'clairvoyant'), not 'saa'")
        if self.memetic_every < 1:
            raise ValueError("memetic_every must be >= 1")
        if self.memetic_scope not in ('all', 'reopt'):
            raise ValueError(f"memetic_scope must be 'all' or 'reopt', got {self.memetic_scope!r}")
        if self.init_method not in ('ga', 'cd'):
            raise ValueError(f"init_method must be 'ga' or 'cd', got {self.init_method!r}")
        if self.init_method == 'cd':
            if self.cd_sweeps <= 0:
                raise ValueError("init_method='cd' needs cd_sweeps >= 1")
            if self.mode == 'saa':
                raise ValueError("init_method='cd' needs a deterministic fitness (mode 'analytical' or 'clairvoyant'), not 'saa'")
        if self.memetic_top < 1:
            raise ValueError("memetic_top must be >= 1")
        if self.mode == 'saa' and self.mut_dp:
            raise ValueError("mut_dp needs a deterministic fitness (mode 'analytical' or 'clairvoyant'), not 'saa'")
        if self.mut_dp_max_per_gen < 0:
            raise ValueError("mut_dp_max_per_gen must be >= 0 (0 = uncapped)")
        if self.mut_dp_max_solves < 0:
            raise ValueError("mut_dp_max_solves must be >= 0 (0 = no guard)")
        if self.stall_seconds < 0.0:
            raise ValueError("stall_seconds must be >= 0 (0 = off)")
        if self.stall_min_generations < 0:
            raise ValueError("stall_min_generations must be >= 0 (0 = time alone)")
        if self.search_tap_rel_gap < 0.0:
            raise ValueError("search_tap_rel_gap must be >= 0")
        if not (0.0 < self.plan_discount <= 1.0):
            raise ValueError(f"plan_discount must be in (0, 1], got {self.plan_discount}")
        if self.plan_discount_scope not in ('all', 'reopt'):
            raise ValueError(f"plan_discount_scope must be 'all' or 'reopt', "
                             f"got {self.plan_discount_scope!r}")
        if self.mode == 'clairvoyant' and self.plan_discount != 1.0:
            raise ValueError("plan_discount applies to the non-anticipative modes only "
                             "(the clairvoyant optimises the realized cost)")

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

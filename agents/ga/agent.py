"""PLBE genetic-algorithm planner — SAA receding-horizon policy or clairvoyant solver.

Two modes share one search core (population, operators, PLBE evaluation,
constructive seeds):

* ``mode='saa'`` (DESIGN.md): non-anticipative online planning. At each
  optimization round the agent optimizes an intended open-loop plan (one gene
  per asset per epoch) over the remaining horizon against n CRN scenarios
  sampled from the *realized* root state, executes the plan until the next
  round, and re-optimizes warm-started from the shifted elite plans. In OR terms
  this is open-loop feedback control (Bertsekas, "Dynamic Programming and
  Optimal Control", vol. 1, §6.2) with a genetic algorithm as the inner
  optimizer and a sample-average approximation objective (Kleywegt, Shapiro &
  Homem-de-Mello 2002, SIAM J. Optim.).
* ``mode='analytical'`` (ANALYTICAL_DESIGN.md; synthesis paper): the same receding-
  horizon planner, but the fitness of a plan is its EXPECTED cost computed
  analytically — the closure trajectory is deterministic under deterministic
  renovation durations (the precondition), and the risk term is propagated
  through the belief over each asset's hidden condition (Gamma closed forms /
  the exact markov chain). Deterministic fitness, no scenarios.
* ``mode='clairvoyant'`` (CLAIRVOYANT_DESIGN.md): perfect-information solver.
  The episode's exact noise is replayed (``agents.clairvoyant.replay_episode_noise``),
  the plan is optimized once at t = 0 with the whole budget against that single
  realization (the fitness is then deterministic — the PLBE paper's own
  evaluation contract), simulated exactly, and replayed by ``act``. Reports the
  same ``clairvoyant_cost / lb / gap`` metrics as ``ClairvoyantAgent``.

The inner GA adapts Progressive Lower Bound Evaluation from the team's static
scheduling paper (Bosch, Rogetzer, van Heeswijk & Mes, "Progressive Lower
Bound Evaluation for Urban Road Renovation Scheduling", arXiv:2602.15554) —
closure-pattern-level caching of exact travel solves, an XGBoost quantile
(pinball alpha = 0.2) surrogate for unseen patterns, progressive
exactification, elimination pruning against the survival cutoff — and its
decayed-counter adaptive operator selection.

Harness contract: the clairvoyant pattern — no env reference held between
episodes (pickles small for n_workers>1); the env arrives per episode via
``on_episode_start``. In SAA mode the initial optimization runs lazily in the
first ``act`` call so the agent only ever sees realized states
(non-anticipative by construction); in clairvoyant mode it runs in
``on_episode_start``. Actions are projected onto ``env.feasible_actions``.
"""
from __future__ import annotations

import time

import numpy as np

from agents.base import Agent
from env.mdp import InfraEnv, State, compute_additive_travel_lut
from env.travel_model import AdditiveTravel, ExactTravel

from agents.ga.budget import BudgetSchedule, RoundBudget
from agents.ga.config import GAConfig
from agents.ga.evaluator import PLBEEvaluator
from agents.ga.operators import (CROSSOVERS, DP_COLUMN_NAME, MUTATION_NAMES, MUTATIONS,
                                 DPColumnMutation, Individual, OperatorBandit, x_none)
from agents.ga.patterns import PatternCostCache, PatternTable
from agents.ga.scenarios import CENoiseBank, ReplayBank, ScenarioBank, n_schedule
from agents.ga.seed import build_constructive_seed, ce_uniform, force_renovate_failed
from agents.ga.simulate import simulate_batch
from agents.ga.analytical import check_analytical_preconditions, simulate_analytical
from agents.ga.coord import CDResult, coordinate_descent
from agents.ga.analytical_dp import AnalyticalProposer
from agents.ga.reopt import (event_band, event_fired, expected_event_rounds, nervousness,
                             shrunk_rate, trigger_rate_formula)
from agents.ga.surrogate import PatternQuantileSurrogate

_GA_SEED_SALT = 0x6761      # 'ga' — operator rng stream independent of env/others
_X_NONE_IDX = CROSSOVERS.index(x_none)


class _MemeticTotals:
    """Per-round totals of the memetic GA's descent phases (+ the final polish)."""

    def __init__(self):
        self.phases = self.descents = self.skipped = self.gated = 0
        self.accepted = self.sweeps = self.proposals = self.lut_solves = 0
        self.seconds = 0.0; self.cd_seconds = 0.0
        self.fitness_before = None; self.fitness_after = None
        self.converged = True

    def add(self, cd: 'CDResult') -> None:
        self.accepted += cd.accepted; self.sweeps += cd.sweeps; self.proposals += cd.proposals
        self.lut_solves += cd.lut_exact_solves; self.cd_seconds += cd.seconds
        if self.fitness_before is None:
            self.fitness_before = cd.fitness_before
        self.fitness_after = cd.fitness
        self.converged = self.converged and cd.converged

    def as_result(self, genome) -> 'CDResult':
        return CDResult(genome, self.fitness_after if self.fitness_after is not None else float('nan'),
                        self.fitness_before if self.fitness_before is not None else float('nan'),
                        self.sweeps, self.accepted, self.proposals, self.converged, self.lut_solves,
                        self.cd_seconds)

    def metrics(self) -> dict:
        return {'ga_memetic_phases': self.phases, 'ga_memetic_descents': self.descents,
                'ga_memetic_accepted': self.accepted, 'ga_memetic_seconds': self.seconds,
                'ga_memetic_skipped': self.skipped, 'ga_memetic_gated': self.gated}


class GAPlannerAgent(Agent):
    """PLBE GA planner (agent_type ``'ga'``; ``mode`` = 'saa' | 'clairvoyant')."""

    def __init__(self, config: GAConfig | None = None, seed: int = 0):
        self.cfg = config or GAConfig()
        self.seed = int(seed)
        # Per-episode state (populated by on_episode_start):
        self._env: InfraEnv | None = None
        self._horizon = 0
        self._episode_idx = 0
        self._plan: np.ndarray | None = None
        self._plan_t0 = 0
        self._elite_genomes: list[np.ndarray] = []
        self._sched: BudgetSchedule | None = None
        self._rng: np.random.Generator | None = None
        self._f1_lut: tuple[np.ndarray, np.ndarray] | None = None
        self._f1: AdditiveTravel | None = None
        self._solver = None
        self._x_bandit: OperatorBandit | None = None
        self._m_bandit: OperatorBandit | None = None
        self._mutations: list = list(MUTATIONS)      # per-round pool (+ DP mutation when mut_dp)
        self._dp_mut: DPColumnMutation | None = None
        self._dp_draws_gen = 0
        self._cd_memo: dict | None = None            # memetic: proposal memo of the current GA round
        self._descended: set = set()                 # memetic: genomes descended in the current round
        self._executed: np.ndarray | None = None        # clairvoyant: exact plan
        self._replay: ReplayBank | None = None
        # Re-optimization policy state (reopt.py)
        self._prev_state: State | None = None
        self._event_band = 0.0
        self._event_prior = 0.0
        self._n_trigger_epochs = 0
        self._n_reopt = 0
        self._n_skipped = 0
        self._last_trigger = 'none'
        self._nerv: list[float] = []
        self._init_snap: dict | None = None      # shared t=0 solve (init_snapshot.py)
        self._round_rho = 1.0                    # planning discount of the last round
        # Pattern store + surrogate persist across episodes within a process
        # (values are a pure function of network + config; the surrogate only
        # gets better with more cached patterns).
        self._table: PatternTable | None = None
        self._cache: PatternCostCache | None = None
        self._surrogate: PatternQuantileSurrogate | None = None
        self.step_metrics: dict = {}
        self.last_solution_cost: float | None = None
        self.last_bounds: dict = {}

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------

    def on_episode_start(self, phase, episode_idx, base_seed, env, horizon):
        cfg = self.cfg
        self._env = env
        self._horizon = int(horizon)
        self._episode_idx = int(episode_idx)
        self._plan = None
        self._plan_t0 = 0
        self._elite_genomes = []
        self._executed = None
        self._replay = None
        self._sched = BudgetSchedule(cfg, self._horizon)
        if cfg.mode == 'analytical':
            check_analytical_preconditions(env.config)
        self._prev_state = None
        self._n_trigger_epochs = 0
        self._n_reopt = 0
        self._n_skipped = 0
        self._last_trigger = 'none'
        self._nerv = []
        # deadline rule (reopt_gen_skip_frac): moving averages of generation / memetic-phase
        # wall time, re-opt rounds only, per episode
        self._gen_ema = None
        self._mem_ema = None
        self._n_gen_deadline_stops = 0
        self._n_mem_deadline_skips = 0
        # plan_log: absolute plan in force and the latest round's diff (agents/ga/plan_log.py)
        self._plan_abs = None
        self._plan_diff = ''
        self._plan_diff_t = -1
        if cfg.reopt_policy in ('event', 'hybrid'):
            self._event_band = event_band(env.config, cfg.reopt_event_band)
            self._event_prior = trigger_rate_formula(env.config, self._event_band,
                                                     cfg.reopt_event_threshold)
        self._rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, _GA_SEED_SALT, int(episode_idx)]))
        self._f1_lut = compute_additive_travel_lut(env)   # 2N exact solves, once
        self._f1 = AdditiveTravel(*self._f1_lut)
        self._solver = (ExactTravel.from_env(env)
                        if cfg.search_fidelity == 'exact' else self._f1)
        n = env.config.n_assets
        if self._table is None or self._table.n_assets != n:
            self._table = PatternTable(n)
            self._cache = None
            self._surrogate = None
        if self._surrogate is None and cfg.search_fidelity == 'exact':
            self._surrogate = PatternQuantileSurrogate(
                n, quantile=cfg.surrogate_quantile,
                min_train=cfg.surrogate_min_train,
                retrain_interval=cfg.surrogate_retrain_interval,
                n_estimators=cfg.surrogate_n_estimators,
                max_depth=cfg.surrogate_max_depth, seed=self.seed)
        if self._cache is None:
            pricer = None
            if cfg.search_fidelity == 'exact':
                # F2 pricing twin (median quantile) for the per-asset DP lookups (gated)
                pricer = PatternQuantileSurrogate(
                    n, quantile=0.5, min_train=cfg.surrogate_min_train,
                    retrain_interval=cfg.surrogate_retrain_interval,
                    n_estimators=cfg.surrogate_n_estimators,
                    max_depth=cfg.surrogate_max_depth, seed=self.seed + 1)
            self._cache = PatternCostCache(self._table, self._solver, self._surrogate, pricer,
                                           audit_every=cfg.surrogate_audit_every)
        else:   # rebind the per-episode solver (values stay valid: same physics)
            self._cache.solver = self._solver
        self._x_bandit = OperatorBandit(len(CROSSOVERS), cfg.bandit_tau,
                                        cfg.bandit_prior, cfg.adaptive_operators)
        self._m_bandit = OperatorBandit(len(MUTATIONS) + (1 if cfg.mut_dp else 0),
                                        cfg.bandit_tau, cfg.bandit_prior, cfg.adaptive_operators)
        self.step_metrics = {}
        self.last_solution_cost = None
        self.last_bounds = {}
        self._init_snap = None
        if cfg.init_plan_path:
            self._load_init_snapshot()
        if cfg.mode == 'clairvoyant':
            self._solve_clairvoyant(phase, int(episode_idx), int(base_seed))

    def _load_init_snapshot(self) -> None:
        """Shared t=0 solve (init_snapshot.py): restore the state the t=0 round left
        behind — pattern table/cache, surrogate, operator bandits now; the plan and
        elites at the first act (after checking the observed root). Reloaded fresh
        every episode, so episodes never see each other's re-opt rounds."""
        from agents.ga.init_snapshot import load_snapshot
        snap = load_snapshot(self.cfg.init_plan_path, self, self._env, self._horizon)
        self._table = snap['table']
        self._surrogate = snap['surrogate']
        self._cache = snap['cache']
        if self._cache is not None:
            self._cache.solver = self._solver
        self._x_bandit = snap['x_bandit']
        self._m_bandit = snap['m_bandit']
        self._init_snap = snap

    # ------------------------------------------------------------------
    # Acting
    # ------------------------------------------------------------------

    def act(self, state: State) -> np.ndarray:
        if self._env is None:
            raise RuntimeError(
                "GAPlannerAgent.act called before on_episode_start; the "
                "evaluation harness must call on_episode_start(phase, "
                "episode_idx, base_seed, env, horizon) each episode.")
        env = self._env
        n = env.config.n_assets
        t = int(state.t)
        if t >= self._horizon:
            return np.zeros(n, dtype=int)

        if self.cfg.mode == 'clairvoyant':
            a = self._executed[t].astype(int)
        else:
            if self._plan is None and self._init_snap is not None:
                self._apply_init_snapshot(state, t)
            elif self._plan is None:
                rb = self._sched.round_budget(0) or RoundBudget(generations=1)
                self._last_trigger = 'initial'
                self._optimize(state, t, rb)
            elif t > self._plan_t0:
                due, reason, future = self._reopt_due(state, t)
                if due:
                    rb = self._sched.round_budget(t, future=future)
                    if rb is not None:
                        self._last_trigger = reason
                        self._n_reopt += 1
                        self._optimize(state, t, rb)
                    else:
                        self._n_skipped += 1
                # keep the per-epoch counters current also when no round runs
                # (step_metrics is otherwise only rebuilt inside _optimize)
                self.step_metrics['ga_trigger_epochs'] = self._n_trigger_epochs
                self.step_metrics['ga_reopt_skipped'] = self._n_skipped
            self._prev_state = state.copy()
            a = self._plan[t - self._plan_t0].astype(int)
            if self.cfg.plan_log:               # this epoch's round as a diff ('' when no round ran)
                self.step_metrics['ga_plan_diff'] = self._plan_diff if self._plan_diff_t == t else ''
        feas = env.feasible_actions(state)
        return np.where(feas[np.arange(n), a], a, InfraEnv.ACTION_NONE)

    def _apply_init_snapshot(self, state: State, t: int) -> None:
        """Take over the shared t=0 round: plan + elites, its seconds charged to the
        init pool (the re-opt pool is independent of it), its metrics reported."""
        from agents.ga.init_snapshot import root_matches
        snap = self._init_snap
        if t != 0 or not root_matches(snap['root'], state):
            raise RuntimeError(f"{self.cfg.init_plan_path}: the observed t={t} root state "
                               f"differs from the snapshot's root — the shared t=0 plan "
                               f"does not apply to this episode")
        self._plan = np.asarray(snap['plan']).copy()
        self._plan_t0 = 0
        self._log_plan(0)
        self._elite_genomes = [np.asarray(g).copy() for g in snap['elites']]
        self._sched.record(0, snap['used_init_s'])
        self._last_trigger = 'initial'
        self.step_metrics = {**snap['step_metrics'], 'ga_init_shared': True, 'ga_plan_discount': 1.0,
                             'ga_budget_used_init_s': snap['used_init_s']}
        self._init_snap = None          # the big objects now live on the agent

    # ------------------------------------------------------------------
    # Re-optimization policy (REOPT_DESIGN.md; reopt.py)
    # ------------------------------------------------------------------

    def _event_now(self, state: State, t: int) -> bool:
        """Did the event fire between the previous observed state and ``state``?"""
        if self._prev_state is None:
            return False
        cfg = self.cfg
        rows = None
        if cfg.reopt_event_lead > 0 and self._plan is not None:
            k = t - self._plan_t0
            rows = self._plan[k:k + cfg.reopt_event_lead]
        fired = event_fired(self._prev_state.d, self._prev_state.h, state.d, state.h,
                            cfg.reopt_event_threshold, self._event_band,
                            plan_rows=rows, lead=cfg.reopt_event_lead)
        return bool(fired.any())

    def _reopt_due(self, state: State, t: int):
        """(due, reason, future_rounds) for epoch ``t`` under the configured policy.
        ``future_rounds`` is None for a plain periodic round (the schedule's own
        future) and an explicit epoch list for event rounds (the budget divisor)."""
        cfg = self.cfg
        policy = cfg.reopt_policy
        periodic_due = self._sched.is_scheduled(t)
        if policy == 'periodic':
            return periodic_due, 'periodic', None
        fired = self._event_now(state, t)
        if fired:
            self._n_trigger_epochs += 1
        if policy == 'hybrid' and periodic_due:
            return True, 'periodic', None
        if not fired:
            return False, 'none', None
        p_hat = shrunk_rate(self._n_trigger_epochs, t, self._event_prior,
                            cfg.reopt_event_prior_epochs)
        future = expected_event_rounds(t, self._horizon, p_hat)
        if policy == 'hybrid':
            future = sorted(set(future) | set(self._sched.expected_future_rounds(t + 1)))
            if future[0] != t:
                future = [t] + [f for f in future if f > t]
        return True, 'event', future

    # ------------------------------------------------------------------
    # Clairvoyant solve (CLAIRVOYANT_DESIGN.md §9)
    # ------------------------------------------------------------------

    def _solve_clairvoyant(self, phase: str, episode_idx: int, base_seed: int) -> None:
        from agents.clairvoyant import (_asset_classes, _asset_params,
                                        _lower_bounds, simulate_intended)
        cfg = self.cfg
        env = self._env
        H = self._horizon
        n = env.config.n_assets
        t_start = time.monotonic()
        bank = ReplayBank(env, phase, episode_idx, base_seed, H)
        self._replay = bank
        root = State(bank.d_init.copy(), np.zeros(n), np.zeros(n),
                     np.zeros(n), np.zeros(n))
        root.t = 0
        if cfg.budget_mode == 'generations':
            rb = RoundBudget(generations=cfg.init_generations)
        else:
            rb = RoundBudget(seconds=cfg.total_budget_s)
        self._optimize(root, 0, rb, bank=bank)

        u, eps, d0 = bank.u_col, bank.eps_col, bank.d_init
        cost, executed = simulate_intended(env, u, eps, d0, self._plan.astype(int), H)
        self._executed = executed
        self.last_solution_cost = float(cost)
        bounds: dict = {}
        if cfg.report_bounds:
            ecfg = env.config
            edges = env.network.asset_edges
            if edges is None:
                edges = env.network.asset_indices[:, None]
            nominal = env.network.nominal_capacities
            factors = np.array([1.0, ecfg.eta_load, ecfg.eta_ren])
            params = [_asset_params(ecfg, i) for i in range(n)]
            classes_sol = np.stack(
                [_asset_classes(params[i], d0[i], executed[:, i], u[:, i], eps[:, i], H)
                 for i in range(n)], axis=1)
            bounds = _lower_bounds(env, u, eps, d0, H, params, classes_sol, edges,
                                   nominal, factors, cfg.dp_n_grid, cfg.dp_nf_max, cost)
        self.last_bounds = bounds
        self.step_metrics.update({
            'clairvoyant_cost': float(cost),
            'lb': bounds.get('lb'), 'gap': bounds.get('gap'),
            'ga_lb0': bounds.get('lb0'), 'ga_lb_cache': bounds.get('lb_cache'),
            'ga_lb_cache_valid': bounds.get('lb_cache_valid'),
            'ga_total_seconds': time.monotonic() - t_start,
        })

    # ------------------------------------------------------------------
    # One optimization round (DESIGN.md §2.6)
    # ------------------------------------------------------------------

    def _optimize(self, root: State, t0: int, rb: RoundBudget, bank=None) -> None:
        """One optimization round at the search TAP accuracy (the paper's loose
        1 % gap); the env's strict gap is restored on exit so the harness's own
        steps, the clairvoyant's final simulation and the bounds stay exact.
        Likewise for the planning discount (plan_discount): the round sees an env
        config with gamma * rho, and the true config is restored on exit."""
        cfg = self.cfg
        tap = getattr(self._env, 'tap_fn', None)
        strict = getattr(tap, 'rel_gap_tol', None)
        relax = (cfg.search_tap_rel_gap > 0.0 and strict is not None
                 and hasattr(tap, 'set_rel_gap') and cfg.search_tap_rel_gap > strict)
        if relax:
            tap.set_rel_gap(cfg.search_tap_rel_gap)
        true_cfg = self._env.config
        self._round_rho = (cfg.plan_discount if cfg.plan_discount != 1.0 and
                           (cfg.plan_discount_scope == 'all' or t0 > 0) else 1.0)
        if self._round_rho != 1.0:
            import dataclasses
            self._env.config = dataclasses.replace(true_cfg, gamma=true_cfg.gamma * self._round_rho)
        t_round = time.monotonic()
        try:
            self._maybe_compact_table(t0)
            if t0 > 0 and cfg.reopt_method in ('cd', 'gcd') and self._plan is not None:
                self._cd_round_impl(root, t0, rb)        # descent only, no generations
            else:
                self._optimize_impl(root, t0, rb, bank)
        finally:
            if relax:
                tap.set_rel_gap(strict)
            self._env.config = true_cfg
            # Charge the wall-clock actually spent (incl. the overrun of the
            # last generation) to the round's pool — later rounds are budgeted
            # from what remains (budget.py).
            self._sched.record(t0, time.monotonic() - t_round)
            self.step_metrics['ga_budget_used_reopt_s'] = self._sched.used_reopt
            self.step_metrics['ga_budget_remaining_reopt_s'] = self._sched.remaining_reopt
            self.step_metrics['ga_rounds'] = self._sched.n_rounds

    def _maybe_compact_table(self, t0: int) -> None:
        """Re-opt rounds only: drop the pattern table's unsolved rows once there are more
        than ``cfg.table_compact_rows`` (patterns.PatternCostCache.compact_table). Charged
        to the round; logged as ga_table_rows / ga_table_dropped."""
        cache, n_max = self._cache, int(self.cfg.table_compact_rows)
        dropped = 0
        if t0 > 0 and n_max > 0 and cache is not None and len(self._table) - len(cache) > n_max:
            dropped = cache.compact_table()
            from agents.ga.analytical_random import forget_table
            forget_table(self._table)
        self._table_dropped = getattr(self, '_table_dropped', 0) + dropped

    def _optimize_impl(self, root: State, t0: int, rb: RoundBudget, bank=None) -> None:
        cfg = self.cfg
        env = self._env
        ecfg = env.config
        H = self._horizon - t0
        t_start = time.monotonic()
        clair = cfg.mode == 'clairvoyant'
        analytic = clair or cfg.mode == 'analytical'     # deterministic fitness, no n schedule

        if bank is None and cfg.mode != 'analytical':
            bank = ScenarioBank(self.seed, root, t0, H, ecfg)
        ev = PLBEEvaluator(self._cache, cfg.prune_margin_frac,
                           cfg.max_pattern_solves_per_gen)

        self._dp_mut = None
        if cfg.mut_dp:
            self._dp_mut = DPColumnMutation(
                env, root, H, self._cache, self._f1, lookup=cfg.cd_lookup,
                gate_mape=cfg.surrogate_gate_mape,
                noises=self._seed_noise(bank, H) if clair else None,
                n_grid=cfg.dp_n_grid, nf_max=cfg.dp_nf_max, max_solves=cfg.mut_dp_max_solves)
        self._mutations = list(MUTATIONS) + ([self._dp_mut] if self._dp_mut is not None else [])
        self._cd_memo = {}                          # proposal memo shared by this round's descents
        self._descended: set = set()                # genomes already descended this round (Hart's rule)
        mem = _MemeticTotals()
        pop, seed_stats = self._init_population(root, t0, H, bank)
        n_cur = 1 if analytic else n_schedule(rb.frac_elapsed(0), cfg.n_min, cfg.n_max)
        self._simulate_into(pop, root, bank, 0, n_cur)
        for ind in pop:
            ev.settle(ind)
        pop.sort(key=lambda i: i.fitness)
        seed_stats['seed_costs'] = [float(i.fitness) for i in pop[:len(seed_stats.get('seed_kinds', []))]]

        gens = 0
        stall = 0
        best = pop[0].fitness
        t_improve = time.monotonic()                 # time of the last strict improvement
        cd_only = (t0 == 0 and cfg.init_method == 'cd')   # syn3: CD t=0 plan, no generations
        memetic_on = cfg.memetic and (cfg.memetic_scope == 'all' or t0 > 0)
        # deadline rule (2026-11-13, Robbert): in re-opt rounds, do not start a generation or a
        # memetic phase expected not to fit (remaining < skip_frac x its moving average)
        deadline_rule = t0 > 0 and rb.seconds is not None and cfg.reopt_gen_skip_frac > 0.0
        ema_a = cfg.reopt_gen_ema_alpha
        while not cd_only and not rb.exhausted(gens) and not self._polish_due(rb):
            if cfg.stall_seconds and rb.seconds is not None and \
                    time.monotonic() - t_improve >= cfg.stall_seconds and \
                    stall >= cfg.stall_min_generations:
                break                                # plan unchanged for stall_seconds (and generations)
            if deadline_rule and self._gen_ema is not None and \
                    rb.remaining_s() < cfg.reopt_gen_skip_frac * self._gen_ema:
                self._n_gen_deadline_stops += 1
                break                                # the next generation would overrun the round
            t_gen = time.monotonic()
            if not analytic:
                n_t = n_schedule(rb.frac_elapsed(gens), cfg.n_min, cfg.n_max)
                if n_t > n_cur:
                    self._simulate_into(pop, root, bank, n_cur, n_t)
                    for ind in pop:
                        ev.settle(ind)
                    n_cur = n_t
                    pop.sort(key=lambda i: i.fitness)

            offspring = self._make_offspring(pop)
            self._simulate_into(offspring, root, bank, 0, n_cur)
            ev.evaluate_offspring(offspring, [i.fitness for i in pop],
                                  mu=cfg.pop_size)

            self._x_bandit.decay()
            self._m_bandit.decay()
            for o in offspring:
                if o.settled and o.fitness < o.parent_fitness:
                    self._x_bandit.credit(o.origin_x)
                    for m in o.origin_m:
                        self._m_bandit.credit(m)

            survivors = pop + [o for o in offspring if o.settled]
            survivors.sort(key=lambda i: i.fitness)
            pop = survivors[:cfg.pop_size]
            gens += 1
            if deadline_rule:
                dt = time.monotonic() - t_gen
                self._gen_ema = dt if self._gen_ema is None else (1 - ema_a) * self._gen_ema + ema_a * dt
            if memetic_on and gens % cfg.memetic_every == 0:
                if deadline_rule and self._mem_ema is not None and \
                        rb.remaining_s() < cfg.reopt_gen_skip_frac * self._mem_ema:
                    self._n_mem_deadline_skips += 1          # the phase would overrun the round
                else:
                    t_mem, d0 = time.monotonic(), mem.descents
                    if self._memetic_phase(pop, root, bank, ev, rb, mem):
                        pop.sort(key=lambda i: i.fitness)
                    if deadline_rule and mem.descents > d0:  # gated / empty phases are not timed
                        dt = time.monotonic() - t_mem
                        self._mem_ema = dt if self._mem_ema is None else (1 - ema_a) * self._mem_ema + ema_a * dt
            if pop[0].fitness < best - 1e-9 * max(1.0, abs(best)):
                best = pop[0].fitness
                stall = 0
                t_improve = time.monotonic()
            else:
                stall += 1
                if cfg.stall_generations and stall >= cfg.stall_generations:
                    break

        top = pop[0]
        genome, fitness = top.genome, float(top.fitness)
        elites = [ind.genome for ind in pop]
        cd = None
        if cd_only or (cfg.cd_sweeps > 0 and cfg.cd_polish and genome.tobytes() not in self._descended):
            # polish the GA's best plan by per-asset DP coordinate descent (coord.py);
            # the GA top stays in the elites as a warm start, the worst elite is dropped
            cd = self._run_cd(genome, fitness, root, bank, ev, rb)
            mem.add(cd)
            if cd.accepted > 0:
                genome, fitness = cd.genome, cd.fitness
                elites = [cd.genome] + elites[:-1]
        if memetic_on and mem.fitness_after is not None:
            cd = mem.as_result(genome)              # the round's descent totals
        self._commit_plan(root, t0, genome, fitness, elites, cd, {
            'ga_reopt_method': 'ga',
            'ga_generations': gens,
            **mem.metrics(),
            **self._mut_dp_metrics(),
            'ga_n_scenarios': n_cur,
            'ga_settled': ev.n_settled,
            'ga_censored': ev.n_censored,
            'ga_round_seconds': time.monotonic() - t_start,
            'ga_gen_ema_s': self._gen_ema if self._gen_ema is not None else 0.0,
            'ga_memetic_ema_s': self._mem_ema if self._mem_ema is not None else 0.0,
            'ga_gen_deadline_stops': self._n_gen_deadline_stops,
            'ga_memetic_deadline_skips': self._n_mem_deadline_skips,
            **{k: v for k, v in seed_stats.items() if k != 'seed_kinds'},
        })

    def _mut_dp_metrics(self) -> dict:
        """The DP mutation's counters for the round (zeros when off) and the mutation
        bandit's current draw probabilities (the adaptation made visible)."""
        dp = self._dp_mut
        out = {'ga_mut_dp_calls': (dp.n_calls if dp else 0),
               'ga_mut_dp_changed': (dp.n_changed if dp else 0),
               'ga_mut_dp_declined': (dp.n_declined if dp else 0),
               'ga_mut_dp_seconds': (dp.seconds if dp else 0.0),
               'ga_mut_dp_lut_solves': (dp.lut_exact_solves if dp else 0)}
        b = self._m_bandit
        names = list(MUTATION_NAMES) + ([DP_COLUMN_NAME] if b is not None and b.n_ops > len(MUTATIONS) else [])
        if b is not None:
            rate = b.success / np.maximum(b.usage, 1e-12)
            p = rate / rate.sum() if b.adaptive else np.full(b.n_ops, 1.0 / b.n_ops)
            out.update({f'ga_mut_p_{n}': float(p[k]) for k, n in enumerate(names)})
        return out

    def _log_plan(self, t0: int) -> None:
        """plan_log: diff of the plan just installed at ``t0`` against the plan in force
        before it, on absolute epochs (agents/ga/plan_log.py); reported by act()."""
        if not self.cfg.plan_log:
            return
        from agents.ga.plan_log import encode_diff
        n = self._env.config.n_assets
        if getattr(self, '_plan_abs', None) is None or self._plan_abs.shape != (self._horizon, n):
            self._plan_abs = np.zeros((self._horizon, n), dtype=np.uint8)
        new = self._plan_abs.copy()
        k = min(len(self._plan), self._horizon - t0)
        new[t0:t0 + k] = np.asarray(self._plan[:k], dtype=np.uint8)
        self._plan_diff = encode_diff(self._plan_abs, new, t0)
        self._plan_diff_t = t0
        self._plan_abs = new

    def _commit_plan(self, root: State, t0: int, genome: np.ndarray, fitness: float,
                     elites: list, cd: CDResult | None, extra: dict) -> None:
        """Install the round's plan (nervousness vs the previous plan, elites for
        the next warm start) and rebuild ``step_metrics``; the CD keys are always
        present so result columns are stable."""
        cfg = self.cfg
        if self._plan is not None and t0 > self._plan_t0:
            k = t0 - self._plan_t0
            W = cfg.nervousness_window
            self._nerv.append(nervousness(self._plan[k:k + W], genome[:W]))
        self._plan = genome
        self._plan_t0 = t0
        self._log_plan(t0)
        self._elite_genomes = list(elites)
        sur = self._surrogate
        self.step_metrics = {
            'ga_mode': cfg.mode,
            'ga_reopt_policy': cfg.reopt_policy,
            'ga_reopt_count': self._n_reopt,
            'ga_reopt_trigger': self._last_trigger,
            'ga_trigger_epochs': self._n_trigger_epochs,
            'ga_reopt_skipped': self._n_skipped,
            'ga_trigger_prior_p': self._event_prior,
            'ga_nervousness_last': (self._nerv[-1] if self._nerv else 0.0),
            'ga_nervousness_mean': (float(np.mean(self._nerv)) if self._nerv else 0.0),
            'ga_round_t': t0,
            'ga_plan_discount': self._round_rho,
            'ga_best_fitness': float(fitness),
            'ga_cache_patterns': len(self._cache),
            'ga_table_rows': len(self._table),
            'ga_table_dropped': getattr(self, '_table_dropped', 0),
            'ga_cache_solves': self._cache.n_solves,
            'ga_surrogate_fits': (sur.n_fits if sur is not None else 0),
            'ga_pricer_mape': self._cache.pricer_mape,
            'ga_pricer_ready': self._cache.pricer_ready(cfg.surrogate_gate_mape),
            'ga_pricer_priced': self._cache.n_priced,
            'ga_pricer_audit': self._cache.n_audit,
            'ga_surrogate_pinball': (sur.log[-1].get('pinball') if sur is not None and sur.log else None),
            'ga_surrogate_coverage': (sur.log[-1].get('coverage') if sur is not None and sur.log else None),
            'ga_cd_sweeps': (cd.sweeps if cd else 0),
            'ga_cd_accepted': (cd.accepted if cd else 0),
            'ga_cd_proposals': (cd.proposals if cd else 0),
            'ga_cd_fitness_before': (cd.fitness_before if cd else None),
            'ga_cd_fitness_after': (cd.fitness if cd else None),
            'ga_cd_seconds': (cd.seconds if cd else 0.0),
            'ga_cd_converged': (cd.converged if cd else None),
            'ga_cd_lut_solves': (cd.lut_exact_solves if cd else 0),
            **extra,
        }

    # ------------------------------------------------------------------
    # Coordinate descent (coord.py)
    # ------------------------------------------------------------------

    def _polish_due(self, rb: RoundBudget) -> bool:
        """Wall-clock share of a GA round reserved for the polish has arrived."""
        cfg = self.cfg
        if not (cfg.cd_sweeps > 0 and cfg.cd_polish and cfg.cd_frac > 0.0):
            return False
        if rb.seconds is None:
            return False                     # generations mode: the polish is not timed
        return rb.elapsed_s() >= rb.seconds * (1.0 - cfg.cd_frac)

    def _evaluate_genomes(self, genomes: list, root: State, bank, ev) -> list:
        """Batched true fitness of plans from ``root`` (one belief / replayed
        evaluation per genome; exact travel at the search fidelity)."""
        inds = [Individual(genome=np.asarray(g, dtype=np.uint8)) for g in genomes]
        self._simulate_into(inds, root, bank, 0, 1)
        return [float(ev.settle(ind)) for ind in inds]

    def _run_cd(self, genome: np.ndarray, fitness, root: State, bank, ev,
                rb: RoundBudget, method: str | None = None) -> CDResult:
        """Coordinate descent on ``genome`` from ``root``; ``method`` 'cd' | 'gcd'
        (default: cfg.cd_method — the polish; descent rounds pass reopt_method).
        Proposals: the analytical per-asset DP in analytical mode; in clairvoyant mode
        the CE DP on the replayed path (which is the truth there)."""
        cfg = self.cfg
        H = genome.shape[0]
        method = method or cfg.cd_method
        clair = cfg.mode == 'clairvoyant'
        noises = self._seed_noise(bank, H) if clair else []
        stop = (lambda: rb.exhausted(0)) if rb.seconds is not None else None
        return coordinate_descent(
            self._env, root, genome, noises, self._cache, self._f1,
            lambda gs: self._evaluate_genomes(gs, root, bank, ev), self._rng,
            fitness=fitness, max_sweeps=cfg.cd_sweeps, lookup=cfg.cd_lookup,
            n_grid=cfg.dp_n_grid, nf_max=cfg.dp_nf_max, tol=cfg.cd_tol, stop=stop,
            proposals='ce' if clair else 'analytical', greedy=(method == 'gcd'),
            order=cfg.cd_order, stall_seconds=(cfg.stall_seconds if rb.seconds is not None else 0.0),
            gate_mape=cfg.surrogate_gate_mape,
            memo=(self._cd_memo if cfg.memetic else None))   # memetic GA rounds only

    def _memetic_gate_open(self) -> bool:
        """Memetic phases run only when the descent's pattern pricing is cheap: the gated
        lookup with the pricer deployed (rolling MAPE below surrogate_gate_mape). Without a
        pricer (additive search fidelity: exact solves are the cheap F1 model) or with a
        non-gated cd_lookup the gate does not apply."""
        cfg = self.cfg
        if cfg.cd_lookup != 'gated' or self._cache is None or self._cache.pricer is None:
            return True
        return bool(self._cache.pricer_ready(cfg.surrogate_gate_mape))

    def _memetic_phase(self, pop: list, root: State, bank, ev, rb: RoundBudget,
                       mem: '_MemeticTotals') -> bool:
        """One local-search phase of the memetic GA: descend the ``memetic_top`` best
        distinct plans not descended before this round (Lamarckian write-back into the
        population). Returns True if any individual was replaced."""
        cfg = self.cfg
        t = time.monotonic()
        mem.phases += 1
        if not self._memetic_gate_open():
            # Robbert 2026-10-20: phases only once the F2 pricing gate is open — with a cold
            # cache every descent prices its LUTs by exact TAP solves (smoke: > 40 min for
            # 20 generations vs 6 min plain)
            mem.gated += 1
            mem.seconds += time.monotonic() - t
            return False
        targets, seen = [], set()
        for k, ind in enumerate(pop):
            key = ind.key()
            if key in seen or key in self._descended:
                continue
            seen.add(key)
            targets.append(k)
            if len(targets) >= cfg.memetic_top:
                break
        if not targets:
            mem.skipped += 1
            mem.seconds += time.monotonic() - t
            return False
        replaced = False
        for k in targets:
            if rb.seconds is not None and rb.exhausted(0):
                break
            ind = pop[k]
            self._descended.add(ind.key())
            cd = self._run_cd(ind.genome, float(ind.fitness), root, bank, ev, rb)
            self._descended.add(cd.genome.tobytes())    # the descended plan is converged (or budget-bound)
            mem.add(cd); mem.descents += 1
            if cd.accepted > 0:
                new = Individual(genome=np.ascontiguousarray(cd.genome, dtype=np.uint8))
                self._simulate_into([new], root, bank, 0, 1)
                ev.settle(new)
                pop[k] = new
                replaced = True
        mem.seconds += time.monotonic() - t
        return replaced

    def _cd_round_impl(self, root: State, t0: int, rb: RoundBudget) -> None:
        """A re-optimization round that is the descent only: the incumbent plan,
        shifted to ``t0`` and re-evaluated from the observed root, improved by
        per-asset DP coordinate descent. No generations, no seeds."""
        cfg = self.cfg
        H = self._horizon - t0
        shift = t0 - self._plan_t0
        t_start = time.monotonic()
        inc = np.ascontiguousarray(self._plan[shift:], dtype=np.uint8)
        bank = None if cfg.mode == 'analytical' else self._replay
        ev = PLBEEvaluator(self._cache, cfg.prune_margin_frac, cfg.max_pattern_solves_per_gen)
        self._cd_memo = None                        # no memo outside memetic GA rounds
        cd = self._run_cd(inc, None, root, bank, ev, rb, method=cfg.reopt_method)
        elites = [cd.genome] + [np.ascontiguousarray(g[shift:]) for g in self._elite_genomes
                                if g.shape[0] - shift == H][:max(cfg.pop_size - 1, 0)]
        self._dp_mut = None
        self._commit_plan(root, t0, cd.genome, cd.fitness, elites, cd, {
            'ga_reopt_method': cfg.reopt_method,
            'ga_generations': 0,
            **_MemeticTotals().metrics(),
            **self._mut_dp_metrics(),
            'ga_n_scenarios': 1,
            'ga_settled': 0,
            'ga_censored': 0,
            'ga_round_seconds': time.monotonic() - t_start,
        })

    # ------------------------------------------------------------------
    # Population construction
    # ------------------------------------------------------------------

    def _seed_noise(self, bank, H: int, quantiles=None) -> list[tuple[np.ndarray, np.ndarray]]:
        """(u, eps) columns the constructive seeds (and the coordinate descent)
        plan against: the replayed path in clairvoyant mode, else one CE path per
        quantile (``quantiles`` default: ``seed_u_quantiles``)."""
        if self.cfg.mode == 'clairvoyant':
            return [(bank.u_col, bank.eps_col)]
        ecfg = self._env.config
        if self.cfg.mode == 'analytical':
            # no certainty-equivalent path in analytical mode: the DPs are analytical and
            # the closure classes do not depend on the noise
            n = int(ecfg.n_assets)
            return [(np.full((H, n), 0.5), np.zeros((H, n)))]
        out = []
        for q in (quantiles or self.cfg.seed_u_quantiles):
            ce = CENoiseBank(ecfg, H, ce_uniform(ecfg.alpha0, ecfg.dt, q))
            out.append((ce.u[0], ce.eps[0]))
        return out

    def _init_population(self, root: State, t0: int, H: int, bank):
        cfg = self.cfg
        rng = self._rng
        seeds: list[np.ndarray] = []
        kinds: list[str] = []
        stats: dict = {'seed_exact_solves': 0}

        if t0 == 0 or not self._elite_genomes:
            if cfg.n_constructive_seeds > 0:
                noises = self._seed_noise(bank, H)
                # analytical mode: the seeds' per-asset DP is the analytical one (no CE path;
                # the noise column only fixes the closure classes, which it does not affect)
                proposer = (AnalyticalProposer(self._env.config, root, H)
                            if cfg.mode == 'analytical' else None)
                for s in range(cfg.n_constructive_seeds):
                    u, eps = noises[s % len(noises)]
                    g, st = build_constructive_seed(
                        self._env, root, H, u, eps, self._cache, self._f1, rng,
                        n_grid=cfg.dp_n_grid, nf_max=cfg.dp_nf_max,
                        lookup=cfg.seed_lookup, proposer=proposer,
                        gate_mape=cfg.surrogate_gate_mape)
                    seeds.append(g)
                    kinds.append('constructive')
                    stats['seed_exact_solves'] += st['seed_exact_solves']
        else:
            shift = t0 - self._plan_t0
            for g in self._elite_genomes:
                if g.shape[0] - shift == H:
                    seeds.append(np.ascontiguousarray(g[shift:]))
                    kinds.append('elite')
        seeds.append(np.zeros((H, self._env.config.n_assets), dtype=np.uint8))
        kinds.append('donothing')
        if cfg.reseed_failed_assets and seeds:
            patched = force_renovate_failed(seeds[0], root,
                                            self._env.config.d_fail,
                                            cfg.reseed_lead_epochs)
            if patched is not None:
                seeds.insert(1, patched)
                kinds.insert(1, 'reseed')

        # Dedup, cap, and fill with mutants of the seeds (uncredited origins).
        uniq: dict[bytes, np.ndarray] = {}
        for g in seeds:
            uniq.setdefault(g.tobytes(), g)
        genomes = list(uniq.values())[:cfg.pop_size]
        stats['seed_kinds'] = kinds[:len(genomes)]
        while len(genomes) < cfg.pop_size:
            g = genomes[int(rng.integers(len(genomes)))].copy()
            for _ in range(1 + int(rng.geometric(0.5))):
                self._mutations[self._draw_mutation(rng)](g, rng, None)
            genomes.append(g)
        return [Individual(genome=g) for g in genomes], stats

    def _make_offspring(self, pop: list[Individual]) -> list[Individual]:
        cfg = self.cfg
        rng = self._rng
        parent_keys = {ind.key() for ind in pop}
        offspring: list[Individual] = []
        tries = 0
        self._dp_draws_gen = 0                       # mut_dp_max_per_gen counter
        while len(offspring) < cfg.pop_size:
            tries += 1
            pa = self._tournament(pop)
            pb = self._tournament(pop)
            xi = self._x_bandit.draw(rng)
            sa = pa.asset_scores() if cfg.attribution_bias else None
            sb = pb.asset_scores() if cfg.attribution_bias else None
            children = CROSSOVERS[xi](pa.genome, pb.genome, rng, sa, sb)
            for c in children:
                if len(offspring) >= cfg.pop_size:
                    break
                n_mut = int(rng.geometric(0.5)) - 1
                if xi == _X_NONE_IDX:
                    n_mut = max(1, n_mut)
                m_ids = []
                for _ in range(n_mut):
                    mi = self._draw_mutation(rng)
                    if self._mutations[mi](c, rng, sa if rng.random() < 0.5 else sb):
                        m_ids.append(mi)
                if c.tobytes() in parent_keys and tries < 10 * cfg.pop_size:
                    continue    # duplicate of a parent — redraw
                offspring.append(Individual(
                    genome=c, origin_x=xi, origin_m=tuple(m_ids),
                    parent_fitness=min(pa.fitness, pb.fitness)))
        return offspring

    def _draw_mutation(self, rng: np.random.Generator) -> int:
        """Bandit draw over the round's mutation list; the DP mutation's draws are capped
        per generation by mut_dp_max_per_gen (a capped draw falls back to a uniform
        gene-edit mutation)."""
        mi = self._m_bandit.draw(rng)
        dp_idx = len(MUTATIONS)
        if mi == dp_idx:
            cap = self.cfg.mut_dp_max_per_gen
            if cap and self._dp_draws_gen >= cap:
                return int(rng.integers(len(MUTATIONS)))
            self._dp_draws_gen += 1
        return mi

    def _tournament(self, pop: list[Individual]) -> Individual:
        k = min(self.cfg.tournament_k, len(pop))
        idx = self._rng.integers(len(pop), size=k)
        return pop[int(idx.min())]           # pop is sorted: lowest index wins

    # ------------------------------------------------------------------

    def _simulate_into(self, inds: list[Individual], root: State,
                       bank, lo: int, hi: int) -> None:
        """Simulate scenarios [lo, hi) for all individuals and merge results."""
        if hi <= lo or not inds:
            return
        genomes = np.stack([ind.genome for ind in inds])
        if self.cfg.mode == 'analytical':
            res = simulate_analytical(genomes, root, self._env.config, self._table,
                                      self._f1_lut, self.cfg.analytical_repair_bins,
                                      self.cfg.analytical_pattern_cap,
                                      self.cfg.analytical_pattern_eps)
        else:
            res = simulate_batch(genomes, root, bank, lo, hi, self._env.config,
                                 self._table, self._f1_lut)
        for b, ind in enumerate(inds):
            ind.merge_sim(res.mr_sum[b], res.pattern_w[b], res.attr_sum[b],
                          res.n_scen)

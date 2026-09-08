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
from agents.ga.operators import (CROSSOVERS, MUTATIONS, Individual,
                                 OperatorBandit, x_none)
from agents.ga.patterns import PatternCostCache, PatternTable
from agents.ga.scenarios import CENoiseBank, ReplayBank, ScenarioBank, n_schedule
from agents.ga.seed import build_constructive_seed, ce_uniform, force_renovate_failed
from agents.ga.simulate import simulate_batch
from agents.ga.surrogate import PatternQuantileSurrogate

_GA_SEED_SALT = 0x6761      # 'ga' — operator rng stream independent of env/others
_X_NONE_IDX = CROSSOVERS.index(x_none)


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
        self._executed: np.ndarray | None = None        # clairvoyant: exact plan
        self._replay: ReplayBank | None = None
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
            self._cache = PatternCostCache(self._table, self._solver, self._surrogate)
        else:   # rebind the per-episode solver (values stay valid: same physics)
            self._cache.solver = self._solver
        self._x_bandit = OperatorBandit(len(CROSSOVERS), cfg.bandit_tau,
                                        cfg.bandit_prior, cfg.adaptive_operators)
        self._m_bandit = OperatorBandit(len(MUTATIONS), cfg.bandit_tau,
                                        cfg.bandit_prior, cfg.adaptive_operators)
        self.step_metrics = {}
        self.last_solution_cost = None
        self.last_bounds = {}
        if cfg.mode == 'clairvoyant':
            self._solve_clairvoyant(phase, int(episode_idx), int(base_seed))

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
            if self._plan is None:
                rb = self._sched.round_budget(0) or RoundBudget(generations=1)
                self._optimize(state, t, rb)
            elif t > self._plan_t0:
                rb = self._sched.round_budget(t)
                if rb is not None:
                    self._optimize(state, t, rb)
            a = self._plan[t - self._plan_t0].astype(int)
        feas = env.feasible_actions(state)
        return np.where(feas[np.arange(n), a], a, InfraEnv.ACTION_NONE)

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
            'ga_total_seconds': time.monotonic() - t_start,
        })

    # ------------------------------------------------------------------
    # One optimization round (DESIGN.md §2.6)
    # ------------------------------------------------------------------

    def _optimize(self, root: State, t0: int, rb: RoundBudget, bank=None) -> None:
        """One optimization round at the search TAP accuracy (the paper's loose
        1 % gap); the env's strict gap is restored on exit so the harness's own
        steps, the clairvoyant's final simulation and the bounds stay exact."""
        cfg = self.cfg
        tap = getattr(self._env, 'tap_fn', None)
        strict = getattr(tap, 'rel_gap_tol', None)
        relax = (cfg.search_tap_rel_gap > 0.0 and strict is not None
                 and hasattr(tap, 'set_rel_gap') and cfg.search_tap_rel_gap > strict)
        if relax:
            tap.set_rel_gap(cfg.search_tap_rel_gap)
        try:
            self._optimize_impl(root, t0, rb, bank)
        finally:
            if relax:
                tap.set_rel_gap(strict)

    def _optimize_impl(self, root: State, t0: int, rb: RoundBudget, bank=None) -> None:
        cfg = self.cfg
        env = self._env
        ecfg = env.config
        H = self._horizon - t0
        t_start = time.monotonic()
        clair = cfg.mode == 'clairvoyant'

        if bank is None:
            bank = ScenarioBank(self.seed, root, t0, H, ecfg)
        ev = PLBEEvaluator(self._cache, cfg.prune_margin_frac,
                           cfg.max_pattern_solves_per_gen)

        pop, seed_stats = self._init_population(root, t0, H, bank)
        n_cur = 1 if clair else n_schedule(rb.frac_elapsed(0), cfg.n_min, cfg.n_max)
        self._simulate_into(pop, root, bank, 0, n_cur)
        for ind in pop:
            ev.settle(ind)
        pop.sort(key=lambda i: i.fitness)
        seed_stats['seed_costs'] = [float(i.fitness) for i in pop[:len(seed_stats.get('seed_kinds', []))]]

        gens = 0
        stall = 0
        best = pop[0].fitness
        while not rb.exhausted(gens):
            if not clair:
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
            if pop[0].fitness < best - 1e-9 * max(1.0, abs(best)):
                best = pop[0].fitness
                stall = 0
            else:
                stall += 1
                if cfg.stall_generations and stall >= cfg.stall_generations:
                    break

        top = pop[0]
        self._plan = top.genome
        self._plan_t0 = t0
        self._elite_genomes = [ind.genome for ind in pop]
        sur = self._surrogate
        self.step_metrics = {
            'ga_round_t': t0,
            'ga_generations': gens,
            'ga_n_scenarios': n_cur,
            'ga_best_fitness': float(top.fitness),
            'ga_cache_patterns': len(self._cache),
            'ga_cache_solves': self._cache.n_solves,
            'ga_settled': ev.n_settled,
            'ga_censored': ev.n_censored,
            'ga_round_seconds': time.monotonic() - t_start,
            'ga_surrogate_fits': (sur.n_fits if sur is not None else 0),
            'ga_surrogate_pinball': (sur.log[-1].get('pinball') if sur is not None and sur.log else None),
            'ga_surrogate_coverage': (sur.log[-1].get('coverage') if sur is not None and sur.log else None),
            **{k: v for k, v in seed_stats.items() if k != 'seed_kinds'},
        }

    # ------------------------------------------------------------------
    # Population construction
    # ------------------------------------------------------------------

    def _seed_noise(self, bank, H: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """(u, eps) columns the constructive seeds plan against."""
        if self.cfg.mode == 'clairvoyant':
            return [(bank.u_col, bank.eps_col)]
        ecfg = self._env.config
        out = []
        for q in self.cfg.seed_u_quantiles:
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
                for s in range(cfg.n_constructive_seeds):
                    u, eps = noises[s % len(noises)]
                    g, st = build_constructive_seed(
                        self._env, root, H, u, eps, self._cache, self._f1, rng,
                        n_grid=cfg.dp_n_grid, nf_max=cfg.dp_nf_max,
                        lookup=cfg.seed_lookup)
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
                MUTATIONS[self._m_bandit.draw(rng)](g, rng, None)
            genomes.append(g)
        return [Individual(genome=g) for g in genomes], stats

    def _make_offspring(self, pop: list[Individual]) -> list[Individual]:
        cfg = self.cfg
        rng = self._rng
        parent_keys = {ind.key() for ind in pop}
        offspring: list[Individual] = []
        tries = 0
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
                    mi = self._m_bandit.draw(rng)
                    if MUTATIONS[mi](c, rng, sa if rng.random() < 0.5 else sb):
                        m_ids.append(mi)
                if c.tobytes() in parent_keys and tries < 10 * cfg.pop_size:
                    continue    # duplicate of a parent — redraw
                offspring.append(Individual(
                    genome=c, origin_x=xi, origin_m=tuple(m_ids),
                    parent_fitness=min(pa.fitness, pb.fitness)))
        return offspring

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
        res = simulate_batch(genomes, root, bank, lo, hi, self._env.config,
                             self._table, self._f1_lut)
        for b, ind in enumerate(inds):
            ind.merge_sim(res.mr_sum[b], res.pattern_w[b], res.attr_sum[b],
                          res.n_scen)

"""Adaptive GA planner: receding-horizon SAA with PLBE-accelerated evaluation.

Non-anticipative online planning baseline (DESIGN.md): at each optimization
round the agent optimizes an intended open-loop plan (one gene per asset per
epoch) over the remaining horizon against n CRN scenarios sampled from the
*realized* root state, executes the plan until the next round, and
re-optimizes warm-started from the shifted elite plans. In OR terms this is
open-loop feedback control (Bertsekas, "Dynamic Programming and Optimal
Control", vol. 1, §6.2) with a genetic algorithm as the inner optimizer and a
sample-average approximation objective (Kleywegt, Shapiro & Homem-de-Mello
2002, "The sample average approximation method for stochastic discrete
optimization", SIAM J. Optim.).

The inner GA adapts Progressive Lower Bound Evaluation from the team's static
scheduling paper (Bosch, Rogetzer, van Heeswijk & Mes, "Progressive Lower
Bound Evaluation for Urban Road Renovation Scheduling", arXiv:2602.15554) —
closure-pattern-level caching of exact travel solves, optimistic F1/subset-max
bounds, progressive exactification, pruning against the survival cutoff — and
its decayed-counter adaptive operator selection. Surrogate-assisted
evolutionary computation lineage: Jin 2011, "Surrogate-assisted evolutionary
computation: Recent advances and future challenges", Swarm Evol. Comput.

Harness contract: the clairvoyant pattern — no env reference held between
episodes (pickles small for n_workers>1); the env arrives per episode via
``on_episode_start``; the initial optimization runs lazily in the first
``act`` call so the agent only ever sees realized states (non-anticipative by
construction). Actions are projected onto ``env.feasible_actions`` before
being returned.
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
from agents.ga.scenarios import ScenarioBank, n_schedule
from agents.ga.seed import build_dp_seed, force_renovate_failed
from agents.ga.simulate import simulate_batch

_GA_SEED_SALT = 0x6761      # 'ga' — operator rng stream independent of env/others
_X_NONE_IDX = CROSSOVERS.index(x_none)


class GAPlannerAgent(Agent):
    """Receding-horizon adaptive GA planner (agent_type ``'ga'``)."""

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
        # Pattern store persists across episodes within a process (values are a
        # pure function of network + config — worker processes get a fresh one).
        self._table: PatternTable | None = None
        self._cache: PatternCostCache | None = None
        self.step_metrics: dict = {}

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
        self._sched = BudgetSchedule(cfg, self._horizon)
        self._rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, _GA_SEED_SALT, int(episode_idx)]))
        self._f1_lut = compute_additive_travel_lut(env)   # 2N exact solves, once
        self._f1 = AdditiveTravel(*self._f1_lut)
        self._solver = (ExactTravel.from_env(env)
                        if cfg.search_fidelity == 'exact' else self._f1)
        if self._table is None or self._table.n_assets != env.config.n_assets:
            self._table = PatternTable(env.config.n_assets)
            self._cache = None
        if self._cache is None:
            self._cache = PatternCostCache(
                self._table, self._solver, self._f1,
                use_subset_max=cfg.use_subset_max_bound,
                subset_scan_cap=cfg.subset_max_scan_cap)
        else:   # rebind per-episode models (values stay valid: same physics)
            self._cache.solver = self._solver
            self._cache.f1 = self._f1
        self._x_bandit = OperatorBandit(len(CROSSOVERS), cfg.bandit_tau,
                                        cfg.bandit_prior, cfg.adaptive_operators)
        self._m_bandit = OperatorBandit(len(MUTATIONS), cfg.bandit_tau,
                                        cfg.bandit_prior, cfg.adaptive_operators)
        self.step_metrics = {}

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
    # One optimization round (DESIGN.md §2.6)
    # ------------------------------------------------------------------

    def _optimize(self, root: State, t0: int, rb: RoundBudget) -> None:
        cfg = self.cfg
        env = self._env
        ecfg = env.config
        H = self._horizon - t0
        t_start = time.monotonic()

        bank = ScenarioBank(self.seed, root, t0, H, np.asarray(ecfg.alpha0),
                            np.asarray(ecfg.beta), ecfg.mu_h, ecfg.sigma_h,
                            ecfg.dt, ecfg.restrict_degrad_multiplier)
        ev = PLBEEvaluator(self._cache, cfg.prune_margin_frac,
                           cfg.max_pattern_solves_per_gen)

        pop = self._init_population(root, t0, H)
        n_cur = n_schedule(rb.frac_elapsed(0), cfg.n_min, cfg.n_max)
        self._simulate_into(pop, root, bank, 0, n_cur)
        for ind in pop:
            ev.settle(ind)
        pop.sort(key=lambda i: i.fitness)

        gens = 0
        while not rb.exhausted(gens):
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
                if not o.censored and o.fitness < o.parent_fitness:
                    self._x_bandit.credit(o.origin_x)
                    for m in o.origin_m:
                        self._m_bandit.credit(m)

            survivors = pop + [o for o in offspring if not o.censored]
            survivors.sort(key=lambda i: i.fitness)
            pop = survivors[:cfg.pop_size]
            gens += 1

        best = pop[0]
        self._plan = best.genome
        self._plan_t0 = t0
        self._elite_genomes = [ind.genome for ind in pop]
        self.step_metrics = {
            'ga_round_t': t0,
            'ga_generations': gens,
            'ga_n_scenarios': n_cur,
            'ga_best_fitness': float(best.fitness),
            'ga_cache_patterns': len(self._cache._values),
            'ga_cache_solves': self._cache.n_solves,
            'ga_settled': ev.n_settled,
            'ga_censored': ev.n_censored,
            'ga_round_seconds': time.monotonic() - t_start,
        }

    # ------------------------------------------------------------------
    # Population construction
    # ------------------------------------------------------------------

    def _init_population(self, root: State, t0: int, H: int) -> list[Individual]:
        cfg = self.cfg
        rng = self._rng
        seeds: list[np.ndarray] = []

        if t0 == 0 or not self._elite_genomes:
            if cfg.seed_dp:
                for q in cfg.seed_u_quantiles:
                    seeds.append(build_dp_seed(self._env, root, H, self._f1_lut,
                                               q, cfg.dp_n_grid, cfg.dp_nf_max))
        else:
            shift = t0 - self._plan_t0
            for g in self._elite_genomes:
                if g.shape[0] - shift == H:
                    seeds.append(np.ascontiguousarray(g[shift:]))
        seeds.append(np.zeros((H, self._env.config.n_assets), dtype=np.uint8))
        if cfg.reseed_failed_assets and seeds:
            patched = force_renovate_failed(seeds[0], root,
                                            self._env.config.d_fail,
                                            cfg.reseed_lead_epochs)
            if patched is not None:
                seeds.insert(1, patched)

        # Dedup, cap, and fill with mutants of the seeds (uncredited origins).
        uniq: dict[bytes, np.ndarray] = {}
        for g in seeds:
            uniq.setdefault(g.tobytes(), g)
        genomes = list(uniq.values())[:cfg.pop_size]
        while len(genomes) < cfg.pop_size:
            g = genomes[int(rng.integers(len(genomes)))].copy()
            for _ in range(1 + int(rng.geometric(0.5))):
                MUTATIONS[self._m_bandit.draw(rng)](g, rng, None)
            genomes.append(g)
        return [Individual(genome=g) for g in genomes]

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
                       bank: ScenarioBank, lo: int, hi: int) -> None:
        """Simulate scenarios [lo, hi) for all individuals and merge results."""
        if hi <= lo or not inds:
            return
        genomes = np.stack([ind.genome for ind in inds])
        res = simulate_batch(genomes, root, bank, lo, hi, self._env.config,
                             self._table, self._f1_lut)
        for b, ind in enumerate(inds):
            ind.merge_sim(res.mr_sum[b], res.pattern_w[b], res.attr_sum[b],
                          res.n_scen)

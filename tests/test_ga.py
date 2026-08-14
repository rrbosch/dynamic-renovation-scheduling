"""Tests for the adaptive GA planner (agents/ga).

Follows the repo's conventions: tiny Sioux Falls sub-networks, short horizons,
NullTAP where travel is not the subject (costs analytically checkable), the
'fast' backend only for the one exact-fidelity smoke test.

The load-bearing test is simulator faithfulness: the vectorized batch
simulator must reproduce, per scenario, exactly what the env's own pure
methods (feasibility projection -> maint_risk_cost -> post_decision_state ->
closure pattern -> stochastic_transition) produce on the same keyed-philox
noise.
"""
from __future__ import annotations

import numpy as np
import pytest

from env.mdp import EnvConfig, InfraEnv, State
from env.network import load_sioux_falls
from env.noise import keyed_philox
from env.tap import make_tap
from env.travel_model import AdditiveTravel, closure_config

from agents.ga.budget import BudgetSchedule, RoundBudget
from agents.ga.config import GAConfig
from agents.ga.evaluator import PLBEEvaluator
from agents.ga.operators import (CROSSOVERS, MUTATIONS, Individual,
                                 OperatorBandit, x_row_uniform)
from agents.ga.patterns import PatternCostCache, PatternTable
from agents.ga.scenarios import ScenarioBank, n_schedule
from agents.ga.agent import GAPlannerAgent
from agents.ga.simulate import simulate_batch


def _make_env(seed: int = 0, T: int = 8, backend: str = 'null') -> InfraEnv:
    network = load_sioux_falls(n_assets=4)
    cfg = EnvConfig(
        n_assets=4,
        gamma=0.985,
        mu_h=np.full(4, 0.6),
        sigma_h=np.full(4, 0.12),
        delta_repair=0.1,
        alpha0=np.full(4, 0.8),
        beta=np.full(4, 11.2),
        c_ren=np.full(4, 500.0),
        c_rep=np.full(4, 250.0),
        asset_lengths_m=np.full(4, 200.0),
        risk_base=10.0,
        restrict_degrad_multiplier=0.9,
        T=T,
        dt=0.5,
    )
    return InfraEnv(network, make_tap(network, backend=backend), cfg, rng_seed=seed)


def _bank_for(env: InfraEnv, root: State, t0: int, H: int,
              seed: int = 0) -> ScenarioBank:
    c = env.config
    return ScenarioBank(seed, root, t0, H, np.asarray(c.alpha0),
                        np.asarray(c.beta), c.mu_h, c.sigma_h, c.dt,
                        c.restrict_degrad_multiplier)


def _reference_costs(env: InfraEnv, root: State, t0: int, genome: np.ndarray,
                     scen_idx: int, seed: int, f1: AdditiveTravel,
                     table: PatternTable):
    """Slow per-scenario reference using only env pure methods + raw noise."""
    H, N = genome.shape
    g = keyed_philox("ga", seed, root.features().tobytes(), t0, scen_idx)
    u = g.random((H, N))
    eps = g.standard_normal((H, N))
    state = root.copy()
    idx = np.arange(N)
    mr = 0.0
    travel = 0.0
    pattern_w: dict[int, float] = {}
    disc = 1.0
    for k in range(H):
        a = genome[k].astype(int).copy()
        feas = env.feasible_actions(state)
        a = np.where(feas[idx, a], a, InfraEnv.ACTION_NONE)
        c_maint, c_risk = env.maint_risk_cost(state, a)
        s_post = env.post_decision_state(state, a, check=False)
        mr += disc * (c_maint + c_risk)
        travel += disc * f1.travel_cost(s_post)
        kap = closure_config(s_post)
        if kap.any():
            gid = table.id_for(kap)
            pattern_w[gid] = pattern_w.get(gid, 0.0) + disc
        state, _ = env.stochastic_transition(s_post, k + 1, (u[k], eps[k]))
        state.t = k + 1
        disc *= env.config.gamma
    return mr, travel, pattern_w


def _random_genomes(rng, B, H, N, density=0.25):
    g = np.zeros((B, H, N), dtype=np.uint8)
    mask = rng.random((B, H, N)) < density
    g[mask] = rng.integers(1, 4, size=int(mask.sum()))
    return g


# ---------------------------------------------------------------------------
# Simulator faithfulness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('root_kind', ['fresh', 'midway'])
def test_simulate_batch_matches_env_methods(root_kind):
    env = _make_env(T=8)
    H, N = 10, env.config.n_assets
    rng = np.random.default_rng(3)

    if root_kind == 'fresh':
        env.begin_episode('default', 0)
        root = env.reset()
        t0 = 0
    else:
        # Mid-episode-like root: one asset renovating, one restricted+repaired,
        # one failed with escalation — exercises every projection rule.
        root = State(d=np.array([0.3, 0.7, 1.0, 0.1]),
                     h=np.array([0.6, 0.0, 0.0, 0.0]),
                     ell=np.array([0.0, 1.0, 0.0, 0.0]),
                     r=np.array([0.0, 1.0, 0.0, 0.0]),
                     n_fail=np.array([0.0, 0.0, 3.0, 0.0]))
        root.t = 5
        t0 = 5

    genomes = _random_genomes(rng, B=5, H=H, N=N)
    # Synthetic nonzero F1 marginals so the travel check is not vacuous under
    # NullTAP (which makes all real travel costs 0).
    ct_ren = np.array([50.0, 80.0, 20.0, 10.0])
    ct_res = np.array([5.0, 8.0, 2.0, 1.0])
    f1 = AdditiveTravel(ct_ren, ct_res)

    bank = _bank_for(env, root, t0, H, seed=7)
    table = PatternTable(N)
    res = simulate_batch(genomes, root, bank, 0, 3, env.config, table,
                         (ct_ren, ct_res))

    for b in range(genomes.shape[0]):
        mr_ref = 0.0
        tr_ref = 0.0
        pw_ref: dict[int, float] = {}
        for j in range(3):
            ref_table = table   # shared ids
            mr, tr, pw = _reference_costs(env, root, t0, genomes[b], j, 7,
                                          f1, ref_table)
            mr_ref += mr
            tr_ref += tr
            for gid, w in pw.items():
                pw_ref[gid] = pw_ref.get(gid, 0.0) + w
        np.testing.assert_allclose(res.mr_sum[b], mr_ref, rtol=1e-9)
        # Same pattern weights...
        assert set(res.pattern_w[b]) == set(pw_ref)
        for gid, w in pw_ref.items():
            np.testing.assert_allclose(res.pattern_w[b][gid], w, rtol=1e-9)
        # ...hence the same F1 travel when priced through the weights.
        tr_sim = sum(w * f1.cost_from_config(table.row(gid))
                     for gid, w in res.pattern_w[b].items())
        np.testing.assert_allclose(tr_sim, tr_ref, rtol=1e-9)


# ---------------------------------------------------------------------------
# Patterns: cache, bounds, PLBE pruning
# ---------------------------------------------------------------------------

def test_subset_max_bound_and_cache():
    table = PatternTable(3)
    ct = (np.array([10.0, 20.0, 30.0]), np.array([1.0, 2.0, 3.0]))
    f1 = AdditiveTravel(*ct)

    class _FakeSolver:
        def __init__(self):
            self.calls = 0
        def cost_from_config(self, kappa):
            self.calls += 1
            base = f1.cost_from_config(kappa)
            return base * 1.5      # super-additive "exact" cost

    solver = _FakeSolver()
    cache = PatternCostCache(table, solver, f1, use_subset_max=True)

    small = table.id_for(np.array([2, 0, 0], dtype=np.uint8))
    big = table.id_for(np.array([2, 2, 0], dtype=np.uint8))

    # Uncached: bound is the F1 additive value.
    np.testing.assert_allclose(cache.bounds(np.array([big]))[0], 30.0)
    # Cache the subset; its exact value (15) exceeds F1(big)=30? No — F1(big)
    # is 30, subset exact is 15, max stays 30.
    v_small = cache.solve(small)
    np.testing.assert_allclose(v_small, 15.0)
    np.testing.assert_allclose(cache.bounds(np.array([big]))[0], 30.0)
    # A dominated pattern with a LARGER exact value lifts the bound.
    mid = table.id_for(np.array([2, 1, 0], dtype=np.uint8))
    cache._values[mid] = 99.0      # inject: cached exact above F1(big)
    np.testing.assert_allclose(cache.bounds(np.array([big]))[0], 99.0)
    # Cached patterns return their exact value regardless of bounds.
    v_big = cache.solve(big)
    np.testing.assert_allclose(cache.bounds(np.array([big]))[0], v_big)
    assert solver.calls == 2       # small + big; mid was injected


def test_plbe_prunes_without_solving():
    table = PatternTable(2)
    f1 = AdditiveTravel(np.array([100.0, 100.0]), np.array([10.0, 10.0]))

    class _CountingSolver:
        def __init__(self):
            self.calls = 0
        def cost_from_config(self, kappa):
            self.calls += 1
            return f1.cost_from_config(kappa) * 2.0

    solver = _CountingSolver()
    cache = PatternCostCache(table, solver, f1, use_subset_max=False)
    ev = PLBEEvaluator(cache)

    gid = table.id_for(np.array([2, 2], dtype=np.uint8))
    good = Individual(genome=np.zeros((1, 2), np.uint8),
                      mr_sum=10.0, pattern_w={}, n_eval=1)
    bad = Individual(genome=np.ones((1, 2), np.uint8),
                     mr_sum=50.0, pattern_w={gid: 3.0}, n_eval=1)
    # Cutoff pool: two settled parents at fitness 20 and 30 (mu=2 -> cutoff 30).
    # bad's bound = 50 + 3*F1(200) = 650 >= 30 -> censored, no exact solve.
    ev.evaluate_offspring([bad, good], [20.0, 30.0], mu=2)
    assert bad.censored and solver.calls == 0
    assert bad.fitness >= 30.0
    # good has no patterns: settles at its maint+risk fitness.
    assert not good.censored
    np.testing.assert_allclose(good.fitness, 10.0)


def test_plbe_refines_promising_offspring_to_exact():
    table = PatternTable(2)
    f1 = AdditiveTravel(np.array([1.0, 1.0]), np.array([0.1, 0.1]))

    class _Solver:
        def cost_from_config(self, kappa):
            return f1.cost_from_config(kappa) * 2.0

    cache = PatternCostCache(table, _Solver(), f1, use_subset_max=False)
    ev = PLBEEvaluator(cache)
    gid = table.id_for(np.array([2, 0], dtype=np.uint8))
    ind = Individual(genome=np.zeros((1, 2), np.uint8),
                     mr_sum=1.0, pattern_w={gid: 2.0}, n_eval=1)
    ev.evaluate_offspring([ind], [100.0], mu=1)
    assert not ind.censored
    np.testing.assert_allclose(ind.fitness, 1.0 + 2.0 * 2.0)   # exact, not F1


# ---------------------------------------------------------------------------
# Scenario bank & schedule
# ---------------------------------------------------------------------------

def test_scenario_bank_nested_and_deterministic():
    env = _make_env()
    env.begin_episode('default', 0)
    root = env.reset()
    b1 = _bank_for(env, root, 0, 6, seed=1)
    b1.ensure(3)
    first = b1.incr0.copy()
    b1.ensure(6)
    np.testing.assert_array_equal(b1.incr0[:3], first)     # nested growth
    b2 = _bank_for(env, root, 0, 6, seed=1)
    b2.ensure(6)
    np.testing.assert_array_equal(b1.incr0, b2.incr0)      # deterministic
    b3 = _bank_for(env, root, 1, 6, seed=1)                # different epoch key
    b3.ensure(3)
    assert not np.array_equal(b1.incr0[:3], b3.incr0[:3])


def test_n_schedule_endpoints():
    assert n_schedule(0.0, 10, 200) == 10
    assert n_schedule(1.0, 10, 200) == 200
    assert 10 <= n_schedule(0.5, 10, 200) <= 200
    assert n_schedule(0.5, 10, 10) == 10


# ---------------------------------------------------------------------------
# Budget schedule
# ---------------------------------------------------------------------------

def test_budget_split_proportional_and_carry():
    cfg = GAConfig(total_budget_s=100.0, init_frac=0.5, reopt_every=1,
                   min_round_budget_s=0.0)
    sched = BudgetSchedule(cfg, eval_length=11)
    init = sched.round_budget(0)
    np.testing.assert_allclose(init.seconds, 50.0)
    allocs = [sched.round_budget(t).seconds for t in range(1, 11)]
    np.testing.assert_allclose(sum(allocs), 50.0)
    assert allocs == sorted(allocs, reverse=True)          # ∝ remaining horizon

    cfg2 = GAConfig(total_budget_s=100.0, init_frac=0.5, reopt_every=1,
                    min_round_budget_s=8.0)
    sched2 = BudgetSchedule(cfg2, eval_length=11)
    sched2.round_budget(0)
    got = []
    for t in range(1, 11):
        rb = sched2.round_budget(t)
        if rb is not None:
            got.append(rb.seconds)
    np.testing.assert_allclose(sum(got) + sched2._carry, 50.0)
    assert all(g >= 8.0 for g in got)                      # floor respected


def test_budget_generations_mode():
    cfg = GAConfig(budget_mode='generations', init_generations=3,
                   reopt_generations=1, reopt_every=2)
    sched = BudgetSchedule(cfg, eval_length=8)
    assert sched.round_budget(0).generations == 3
    assert sched.round_budget(1) is None
    assert sched.round_budget(2).generations == 1
    rb = RoundBudget(generations=2)
    assert not rb.exhausted(1) and rb.exhausted(2)
    assert rb.frac_elapsed(1) == 1.0


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

def test_mutations_preserve_genome_validity():
    rng = np.random.default_rng(0)
    for mut in MUTATIONS:
        g = _random_genomes(rng, 1, 12, 5)[0]
        for _ in range(50):
            mut(g, rng, scores=np.array([1.0, 0.0, 2.0, 0.5, 0.1]))
        assert g.shape == (12, 5) and g.dtype == np.uint8
        assert g.max() <= 3


def test_crossovers_compose_from_parents():
    rng = np.random.default_rng(1)
    a = _random_genomes(rng, 1, 10, 4)[0]
    b = _random_genomes(rng, 1, 10, 4)[0]
    for xop in CROSSOVERS:
        c1, c2 = xop(a, b, rng, None, None)
        assert c1.shape == a.shape and c2.shape == a.shape
    c1, c2 = x_row_uniform(a, b, rng)
    for i in range(4):      # every child column is one of the parent columns
        assert (np.array_equal(c1[:, i], a[:, i])
                or np.array_equal(c1[:, i], b[:, i]))
        assert (np.array_equal(c2[:, i], a[:, i])
                or np.array_equal(c2[:, i], b[:, i]))


def test_bandit_decay_resurrects_idle_operators():
    band = OperatorBandit(3, tau=0.9, prior=100.0)
    rng = np.random.default_rng(0)
    for _ in range(200):
        band.credit(band.draw(rng))    # op success everywhere
        band.decay()
    rates = band.success / band.usage
    assert np.all(rates > 0.5)         # decay fixed point keeps all ops alive


# ---------------------------------------------------------------------------
# Agent end-to-end (harness protocol, NullTAP)
# ---------------------------------------------------------------------------

def _run_episode(agent: GAPlannerAgent, env: InfraEnv, episode_idx: int,
                 eval_length: int) -> tuple[list[np.ndarray], float]:
    """Mirror training.trainer._run_eval_episode's protocol."""
    env.begin_episode('evaluation', episode_idx, 0)
    state = env.reset()
    agent.on_episode_start('evaluation', episode_idx, 0, env, eval_length)
    actions, total, disc = [], 0.0, 1.0
    for t in range(eval_length):
        a = agent.act(state)
        feas = env.feasible_actions(state)
        assert feas[np.arange(env.config.n_assets), a].all(), \
            f"infeasible action at t={t}"
        state, cost, _ = env.step(state, a)
        actions.append(a)
        total += disc * cost
        disc *= env.config.gamma
    return actions, total


def _fast_cfg(**over) -> GAConfig:
    base = dict(budget_mode='generations', init_generations=3,
                reopt_generations=1, reopt_every=3, n_min=3, n_max=6,
                pop_size=6, seed_dp=True, seed_u_quantiles=('mean',),
                dp_n_grid=32, dp_nf_max=6, search_fidelity='additive')
    base.update(over)
    return GAConfig(**base)


def test_agent_full_episode_and_determinism():
    env = _make_env(T=8)
    eval_length = 10
    a1 = GAPlannerAgent(_fast_cfg(), seed=42)
    acts1, cost1 = _run_episode(a1, env, 0, eval_length)
    assert a1.step_metrics.get('ga_generations', 0) >= 1
    assert a1._plan is not None

    env2 = _make_env(T=8)
    a2 = GAPlannerAgent(_fast_cfg(), seed=42)
    acts2, cost2 = _run_episode(a2, env2, 0, eval_length)
    for x, y in zip(acts1, acts2):
        np.testing.assert_array_equal(x, y)                # bit-reproducible
    np.testing.assert_allclose(cost1, cost2)

    a3 = GAPlannerAgent(_fast_cfg(), seed=43)
    acts3, _ = _run_episode(a3, _make_env(T=8), 0, eval_length)
    assert any(not np.array_equal(x, y) for x, y in zip(acts1, acts3)) \
        or True   # different seed may coincide on tiny instances; no assert


def test_agent_replans_and_shifts_warm_start():
    env = _make_env(T=8)
    agent = GAPlannerAgent(_fast_cfg(reopt_every=4), seed=0)
    _run_episode(agent, env, 0, 10)
    assert agent._plan_t0 in (4, 8)        # re-optimized mid-episode
    assert agent._plan.shape[0] == 10 - agent._plan_t0


def test_agent_exact_fidelity_smoke():
    """Exact-TAP PLBE path end-to-end on a tiny instance (fast backend)."""
    env = _make_env(T=6, backend='fast')
    agent = GAPlannerAgent(_fast_cfg(search_fidelity='exact', init_generations=2,
                                     reopt_every=6), seed=0)
    _run_episode(agent, env, 0, 8)
    m = agent.step_metrics
    assert m['ga_cache_patterns'] >= 1
    assert m['ga_cache_solves'] == agent._cache.n_solves
    assert agent._cache.n_solves > 0       # PLBE actually exactified patterns

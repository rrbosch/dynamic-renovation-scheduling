"""Tests for the PLBE GA planner (agents/ga) — SAA and clairvoyant modes.

Follows the repo's conventions: tiny Sioux Falls sub-networks, short horizons,
NullTAP where travel is not the subject (costs analytically checkable), the
'fast' backend only for the exact-fidelity smoke tests.

Load-bearing tests: (1) simulator faithfulness — the vectorized batch
simulator must reproduce, per scenario, exactly what the env's own pure
methods produce on the same noise, for BOTH dynamics families; (2) the
clairvoyant mode's reported cost is reproduced by replaying its plan through
``env.step``; (3) the constructive seed treats not-yet-placed assets as
non-existent; (4) PLBE prunes without solving and settles to exact values.
"""
from __future__ import annotations

import numpy as np
import pytest

from env.mdp import EnvConfig, InfraEnv, State
from env.network import load_sioux_falls
from env.noise import keyed_philox
from env.tap import make_tap
from env.travel_model import AdditiveTravel, closure_config

from agents.clairvoyant import replay_episode_noise, simulate_intended
from agents.ga.budget import BudgetSchedule, RoundBudget
from agents.ga.config import GAConfig
from agents.ga.evaluator import PLBEEvaluator
from agents.ga.operators import (CROSSOVERS, MUTATIONS, Individual,
                                 OperatorBandit, x_row_uniform)
from agents.ga.patterns import PatternCostCache, PatternTable
from agents.ga.scenarios import CENoiseBank, ReplayBank, ScenarioBank, n_schedule
from agents.ga.seed import build_constructive_seed, ce_uniform
from agents.ga.surrogate import PatternQuantileSurrogate
from agents.ga.agent import GAPlannerAgent
from agents.ga.simulate import closure_trajectory, simulate_batch
import agents.ga.seed as seed_mod


def _make_env(seed: int = 0, T: int = 8, backend: str = 'null',
              dynamics: str = 'gamma_wiener', hazard: str = 'escalating',
              sigma_h: float = 0.12, K: int = 4) -> InfraEnv:
    network = load_sioux_falls(n_assets=4)
    cfg = EnvConfig(
        n_assets=4,
        gamma=0.985,
        mu_h=np.full(4, 0.6),
        sigma_h=np.full(4, sigma_h),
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
        dynamics=dynamics,
        markov_n_states=K,
        markov_hazard=hazard,
    )
    return InfraEnv(network, make_tap(network, backend=backend), cfg, rng_seed=seed)


def _bank_for(env: InfraEnv, root: State, t0: int, H: int,
              seed: int = 0) -> ScenarioBank:
    return ScenarioBank(seed, root, t0, H, env.config)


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


_CT = (np.array([50.0, 80.0, 20.0, 10.0]), np.array([5.0, 8.0, 2.0, 1.0]))


def _check_sim_vs_reference(env, root, t0, genomes, n_scen=3, seed=7):
    """Batch simulator == env pure methods, per scenario, incl. pattern weights."""
    f1 = AdditiveTravel(*_CT)
    N = env.config.n_assets
    H = genomes.shape[1]
    bank = _bank_for(env, root, t0, H, seed=seed)
    table = PatternTable(N)
    res = simulate_batch(genomes, root, bank, 0, n_scen, env.config, table, _CT)
    for b in range(genomes.shape[0]):
        mr_ref, tr_ref, pw_ref = 0.0, 0.0, {}
        for j in range(n_scen):
            mr, tr, pw = _reference_costs(env, root, t0, genomes[b], j, seed, f1, table)
            mr_ref += mr
            tr_ref += tr
            for gid, w in pw.items():
                pw_ref[gid] = pw_ref.get(gid, 0.0) + w
        np.testing.assert_allclose(res.mr_sum[b], mr_ref, rtol=1e-9)
        assert set(res.pattern_w[b]) == set(pw_ref)
        for gid, w in pw_ref.items():
            np.testing.assert_allclose(res.pattern_w[b][gid], w, rtol=1e-9)
        tr_sim = sum(w * f1.cost_from_config(table.row(gid))
                     for gid, w in res.pattern_w[b].items())
        np.testing.assert_allclose(tr_sim, tr_ref, rtol=1e-9)


# ---------------------------------------------------------------------------
# Simulator faithfulness (both dynamics families)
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
        root = State(d=np.array([0.3, 0.7, 1.0, 0.1]),
                     h=np.array([0.6, 0.0, 0.0, 0.0]),
                     ell=np.array([0.0, 1.0, 0.0, 0.0]),
                     r=np.array([0.0, 1.0, 0.0, 0.0]),
                     n_fail=np.array([0.0, 0.0, 3.0, 0.0]))
        root.t = 5
        t0 = 5
    _check_sim_vs_reference(env, root, t0, _random_genomes(rng, 5, H, N))


@pytest.mark.parametrize('hazard,sigma_h', [('escalating', 0.0), ('uniform', 0.0),
                                            ('escalating', 0.3)])
def test_simulate_batch_matches_env_markov(hazard, sigma_h):
    """Markov chain (uniform/escalating hazard, deterministic-drift or geometric
    renovation), mid-episode root with an off-grid condition (after repair) and
    a renovating asset."""
    env = _make_env(T=8, dynamics='markov', hazard=hazard, sigma_h=sigma_h)
    H, N = 12, env.config.n_assets
    rng = np.random.default_rng(11)
    root = State(d=np.array([0.25, 0.65, 1.0, 0.5]),
                 h=np.array([1.0, 0.0, 0.0, 0.0]),
                 ell=np.array([0.0, 1.0, 0.0, 0.0]),
                 r=np.array([0.0, 1.0, 0.0, 0.0]),
                 n_fail=np.array([0.0, 0.0, 2.0, 0.0]))
    root.t = 3
    _check_sim_vs_reference(env, root, 3, _random_genomes(rng, 6, H, N, density=0.35))
    env.begin_episode('default', 1)
    root2 = env.reset()
    _check_sim_vs_reference(env, root2, 0, _random_genomes(rng, 4, H, N), seed=9)


def test_replay_bank_matches_clairvoyant_noise():
    env = _make_env(T=8)
    H = 10
    u, eps, d0 = replay_episode_noise(env, 'evaluation', 2, 5, H)
    bank = ReplayBank(env, 'evaluation', 2, 5, H)
    np.testing.assert_array_equal(bank.u_col, u)
    np.testing.assert_array_equal(bank.eps_col, eps)
    np.testing.assert_array_equal(bank.d_init, d0)
    assert bank.n == 1 and bank.slices(0, 1).incr0.shape == (1, H, 4)


def test_closure_trajectory_matches_simulate_intended_classes():
    env = _make_env(T=8)
    H, N = 10, 4
    u, eps, d0 = replay_episode_noise(env, 'evaluation', 0, 5, H)
    root = State(d0.copy(), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N))
    genome = _random_genomes(np.random.default_rng(2), 1, H, N)[0]
    kappa = closure_trajectory(env, root, genome, u, eps)
    _, executed = simulate_intended(env, u, eps, d0, genome.astype(int), H)
    # classes implied by the executed (projected) plan must agree
    state = root.copy()
    for t in range(H):
        s_post = env.post_decision_state(state, executed[t], check=False)
        np.testing.assert_array_equal(kappa[t], closure_config(s_post))
        state, _ = env.stochastic_transition(s_post, t + 1, (u[t], eps[t]))
        state.t = t + 1


# ---------------------------------------------------------------------------
# Surrogate, cache, PLBE pruning
# ---------------------------------------------------------------------------

def _synthetic_patterns(rng, n, N=6):
    rows = np.zeros((n, N), dtype=np.uint8)
    for i in range(n):
        m = int(rng.integers(1, 4))
        idx = rng.choice(N, size=m, replace=False)
        rows[i, idx] = rng.choice([1, 2], size=m)
    w = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    vals = (rows == 1) @ (0.3 * w) + (rows == 2) @ w
    vals = vals * (1.0 + 0.1 * rng.standard_normal(n))
    return rows, np.maximum(vals, 0.0)


def test_surrogate_fit_predict_quantile():
    rng = np.random.default_rng(0)
    rows, vals = _synthetic_patterns(rng, 300)
    sur = PatternQuantileSurrogate(6, quantile=0.2, min_train=50, n_estimators=200,
                                   max_depth=4, seed=1)
    assert not sur.trained
    assert sur.fit(rows[:10], vals[:10]) is False          # below min_train
    assert sur.fit(rows, vals) is True and sur.trained
    p = sur.predict(rows[:20])
    assert p.shape == (20,) and np.all(np.isfinite(p)) and np.all(p >= 0.0)
    log = sur.log[-1]
    assert log['n_train'] + log['n_val'] == 300 and 'pinball' in log
    # pinball(0.2) under-predicts on average: most holdout values sit above
    assert log['coverage'] > 0.5


def test_cache_bounds_zero_before_fit_then_surrogate():
    table = PatternTable(6)
    rng = np.random.default_rng(1)
    rows, vals = _synthetic_patterns(rng, 120)
    all_gids = table.ids_for(rows)
    lookup = {int(g): float(v) for g, v in zip(all_gids, vals)}
    gids = np.unique(all_gids)                          # distinct patterns only
    assert len(gids) >= 50

    class _Solver:
        def __init__(self):
            self.calls = 0
        def cost_from_config(self, kappa):
            self.calls += 1
            return lookup[table.id_for(np.asarray(kappa, np.uint8))]

    solver = _Solver()
    sur = PatternQuantileSurrogate(6, quantile=0.2, min_train=30, retrain_interval=20,
                                   n_estimators=100, max_depth=4)
    cache = PatternCostCache(table, solver, sur)
    # untrained: uncached ids are bounded by the 0 baseline, cached ids exact
    np.testing.assert_allclose(cache.bounds(gids[:5]), 0.0)
    v0 = cache.solve(int(gids[0]))
    np.testing.assert_allclose(cache.bounds(gids[:1])[0], v0)
    for g in gids[1:30]:
        cache.solve(int(g))
    assert sur.trained and sur.n_fits == 1            # first fit at min_train
    est = cache.bounds(gids[30:40])
    assert np.all(np.isfinite(est)) and np.any(est > 0.0)
    for g in gids[30:50]:
        cache.solve(int(g))
    assert sur.n_fits == 2                            # refit after +20 solves
    assert solver.calls == 50 and len(cache) == 51    # 50 distinct solves + all-nominal


def test_plbe_prunes_without_solving():
    table = PatternTable(2)

    class _CountingSolver:
        def __init__(self):
            self.calls = 0
        def cost_from_config(self, kappa):
            self.calls += 1
            return 100.0 * float(np.sum(kappa == 2))

    solver = _CountingSolver()
    cache = PatternCostCache(table, solver, None)
    ev = PLBEEvaluator(cache)
    gid = table.id_for(np.array([2, 2], dtype=np.uint8))
    good = Individual(genome=np.zeros((1, 2), np.uint8), mr_sum=10.0,
                      pattern_w={}, n_eval=1)
    bad = Individual(genome=np.ones((1, 2), np.uint8), mr_sum=50.0,
                     pattern_w={gid: 3.0}, n_eval=1)
    # Cutoff pool: two settled parents at 20 and 30 (mu=2 -> cutoff 30).
    # bad's maint+risk alone (50) already exceeds it -> censored, no solve.
    ev.evaluate_offspring([bad, good], [20.0, 30.0], mu=2)
    assert bad.censored and not bad.settled and solver.calls == 0
    assert bad.fitness >= 30.0
    assert good.settled and not good.censored
    np.testing.assert_allclose(good.fitness, 10.0)


def test_plbe_refines_promising_offspring_to_exact():
    table = PatternTable(2)

    class _Solver:
        def cost_from_config(self, kappa):
            return 2.0 * float(np.sum(kappa == 2))

    cache = PatternCostCache(table, _Solver(), None)
    ev = PLBEEvaluator(cache)
    gid = table.id_for(np.array([2, 0], dtype=np.uint8))
    ind = Individual(genome=np.zeros((1, 2), np.uint8), mr_sum=1.0,
                     pattern_w={gid: 2.0}, n_eval=1)
    ev.evaluate_offspring([ind], [100.0], mu=1)
    assert ind.settled and not ind.censored
    np.testing.assert_allclose(ind.fitness, 1.0 + 2.0 * 2.0)   # exact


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
    env_mk = _make_env(dynamics='markov')
    bmk = _bank_for(env_mk, root, 0, 6, seed=1)
    bmk.ensure(2)
    assert bmk.incr0 is None and bmk.u.shape == (2, 6, 4)  # markov keeps uniforms


def test_ce_noise_bank_is_constant_path():
    env = _make_env()
    u_star = ce_uniform(env.config.alpha0, env.config.dt, 'mean')
    bank = CENoiseBank(env.config, 5, u_star)
    sl = bank.slices(0, 1)
    np.testing.assert_allclose(sl.u[0], np.broadcast_to(u_star, (5, 4)))
    np.testing.assert_array_equal(sl.eps, 0.0)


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
# Constructive seed
# ---------------------------------------------------------------------------

def test_constructive_seed_places_assets_in_permutation_order(monkeypatch):
    """Not-yet-placed assets are absent from every partial plan the lookup is
    priced on (their genes are NONE => never closed); placed assets' plans stay
    fixed; the finished seed beats do-nothing on its own noise path."""
    env = _make_env(T=12)
    H, N = 14, 4
    u, eps, d0 = replay_episode_noise(env, 'evaluation', 0, 3, H)
    root = State(d0.copy(), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N))
    table = PatternTable(N)

    class _Solver:
        def cost_from_config(self, kappa):
            return 7.0 * float(np.sum(kappa == 2)) + 1.0 * float(np.sum(kappa == 1))

    cache = PatternCostCache(table, _Solver(), None)
    partial_plans = []
    real = seed_mod.closure_trajectory

    def spy(env_, root_, genome, u_, eps_):
        partial_plans.append(genome.copy())
        return real(env_, root_, genome, u_, eps_)

    monkeypatch.setattr(seed_mod, 'closure_trajectory', spy)
    rng = np.random.default_rng(5)
    f1 = AdditiveTravel(*_CT)
    X, stats = build_constructive_seed(env, root, H, u, eps, cache, f1, rng,
                                       n_grid=32, nf_max=6, lookup='exact')
    perm = stats['seed_order']
    assert sorted(perm) == list(range(N)) and len(partial_plans) == N
    for j, plan in enumerate(partial_plans):
        unplaced = [i for i in range(N) if i not in perm[:j]]
        assert not plan[:, unplaced].any()                  # absent assets: NONE
        for i in perm[:j]:
            np.testing.assert_array_equal(plan[:, i], X[:, i])   # placed: fixed
    assert X.shape == (H, N) and X.dtype == np.uint8 and X.max() <= 3
    assert stats['seed_exact_solves'] > 0 and stats['seed_estimated'] == 0
    c_seed, _ = simulate_intended(env, u, eps, d0, X.astype(int), H)
    c_dn, _ = simulate_intended(env, u, eps, d0, np.zeros((H, N), int), H)
    assert c_seed <= c_dn + 1e-9
    # the default F1 lookup prices uncached patterns without any exact solve
    cache2 = PatternCostCache(PatternTable(N), _Solver(), None)
    X2, st2 = build_constructive_seed(env, root, H, u, eps, cache2, f1,
                                      np.random.default_rng(6), n_grid=32, nf_max=6)
    assert cache2.n_solves == 0 and st2['seed_estimated'] > 0
    assert X2.shape == (H, N)


# ---------------------------------------------------------------------------
# Agent end-to-end (harness protocol)
# ---------------------------------------------------------------------------

def _run_episode(agent, env: InfraEnv, episode_idx: int, eval_length: int,
                 base_seed: int = 0) -> tuple[list[np.ndarray], float]:
    """Mirror training.trainer._run_eval_episode's protocol."""
    env.begin_episode('evaluation', episode_idx, base_seed)
    state = env.reset()
    agent.on_episode_start('evaluation', episode_idx, base_seed, env, eval_length)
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


def _donothing_cost(env: InfraEnv, episode_idx: int, eval_length: int,
                    base_seed: int = 0) -> float:
    env.begin_episode('evaluation', episode_idx, base_seed)
    state = env.reset()
    total, disc = 0.0, 1.0
    for _ in range(eval_length):
        state, cost, _ = env.step(state, np.zeros(env.config.n_assets, int))
        total += disc * cost
        disc *= env.config.gamma
    return total


def _fast_cfg(**over) -> GAConfig:
    base = dict(budget_mode='generations', init_generations=3,
                reopt_generations=1, reopt_every=3, n_min=3, n_max=6,
                pop_size=6, n_constructive_seeds=1, seed_u_quantiles=('mean',),
                dp_n_grid=32, dp_nf_max=6, search_fidelity='additive',
                report_bounds=False)
    base.update(over)
    return GAConfig(**base)


def test_agent_full_episode_and_determinism():
    env = _make_env(T=8)
    eval_length = 10
    a1 = GAPlannerAgent(_fast_cfg(), seed=42)
    acts1, cost1 = _run_episode(a1, env, 0, eval_length)
    assert a1.step_metrics.get('ga_generations', 0) >= 1
    assert a1._plan is not None
    a2 = GAPlannerAgent(_fast_cfg(), seed=42)
    acts2, cost2 = _run_episode(a2, _make_env(T=8), 0, eval_length)
    for x, y in zip(acts1, acts2):
        np.testing.assert_array_equal(x, y)                # bit-reproducible
    np.testing.assert_allclose(cost1, cost2)


def test_agent_replans_and_shifts_warm_start():
    env = _make_env(T=8)
    agent = GAPlannerAgent(_fast_cfg(reopt_every=4), seed=0)
    _run_episode(agent, env, 0, 10)
    assert agent._plan_t0 in (4, 8)        # re-optimized mid-episode
    assert agent._plan.shape[0] == 10 - agent._plan_t0


def test_agent_exact_fidelity_smoke():
    """Exact-TAP PLBE path end-to-end on a tiny instance (fast backend), with the
    surrogate forced to fit on a handful of patterns."""
    env = _make_env(T=6, backend='fast')
    agent = GAPlannerAgent(_fast_cfg(search_fidelity='exact', init_generations=2,
                                     reopt_every=6, surrogate_min_train=4,
                                     surrogate_retrain_interval=4,
                                     surrogate_n_estimators=50, surrogate_max_depth=3),
                           seed=0)
    _run_episode(agent, env, 0, 8)
    m = agent.step_metrics
    assert m['ga_cache_patterns'] >= 1
    assert m['ga_cache_solves'] == agent._cache.n_solves
    assert agent._cache.n_solves > 0       # PLBE actually exactified patterns
    assert m['ga_surrogate_fits'] >= 1     # the quantile surrogate was trained


@pytest.mark.parametrize('dynamics', ['gamma_wiener', 'markov'])
def test_agent_clairvoyant_mode(dynamics):
    """Clairvoyant mode: the reported cost is reproduced by replaying the plan
    through env.step, it is never worse than do-nothing on the same realized
    episode, LB <= cost, and the solve is deterministic."""
    env = _make_env(T=8, dynamics=dynamics, sigma_h=0.0 if dynamics == 'markov' else 0.12)
    H = 10
    cfg = _fast_cfg(mode='clairvoyant', init_generations=4, pop_size=6,
                    report_bounds=True)
    a1 = GAPlannerAgent(cfg, seed=1)
    acts1, replayed = _run_episode(a1, env, 0, H, base_seed=3)
    assert a1.last_solution_cost is not None
    np.testing.assert_allclose(replayed, a1.last_solution_cost, rtol=1e-9, atol=1e-6)
    assert a1.step_metrics['clairvoyant_cost'] == pytest.approx(a1.last_solution_cost)
    assert a1.step_metrics['lb'] <= a1.last_solution_cost + 1e-6
    dn = _donothing_cost(_make_env(T=8, dynamics=dynamics,
                                   sigma_h=0.0 if dynamics == 'markov' else 0.12),
                         0, H, base_seed=3)
    assert a1.last_solution_cost <= dn + 1e-6
    a2 = GAPlannerAgent(cfg, seed=1)
    acts2, _ = _run_episode(a2, _make_env(T=8, dynamics=dynamics,
                                          sigma_h=0.0 if dynamics == 'markov' else 0.12),
                            0, H, base_seed=3)
    for x, y in zip(acts1, acts2):
        np.testing.assert_array_equal(x, y)


def test_agent_clairvoyant_exact_fidelity_smoke():
    env = _make_env(T=6, backend='fast')
    agent = GAPlannerAgent(_fast_cfg(mode='clairvoyant', search_fidelity='exact',
                                     init_generations=2, surrogate_min_train=4,
                                     surrogate_retrain_interval=4,
                                     surrogate_n_estimators=50, surrogate_max_depth=3,
                                     report_bounds=True), seed=0)
    _, replayed = _run_episode(agent, env, 1, 8, base_seed=2)
    np.testing.assert_allclose(replayed, agent.last_solution_cost, rtol=1e-9, atol=1e-6)
    assert agent._cache.n_solves > 0
    assert agent.step_metrics['ga_generations'] == 2

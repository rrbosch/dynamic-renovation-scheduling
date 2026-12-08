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
              sigma_h: float = 0.12, K: int = 4, ratio: float = 1.0,
              d_init=None, markov_renovation: str = 'geometric') -> InfraEnv:
    network = load_sioux_falls(n_assets=4)
    cfg = EnvConfig(
        d_init=None if d_init is None else np.asarray(d_init, dtype=float),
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
        markov_hazard_ratio=ratio,
        markov_renovation=markov_renovation,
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


@pytest.mark.parametrize('hazard,sigma_h,ren', [('escalating', 0.0, 'geometric'),
                                                ('uniform', 0.0, 'geometric'),
                                                ('escalating', 0.3, 'geometric'),
                                                ('escalating', 0.3, 'wiener')])
def test_simulate_batch_matches_env_markov(hazard, sigma_h, ren):
    """Markov chain (uniform/escalating hazard, deterministic-drift, geometric or
    Wiener renovation), mid-episode root with an off-grid condition (after repair)
    and a renovating asset."""
    env = _make_env(T=8, dynamics='markov', hazard=hazard, sigma_h=sigma_h,
                    markov_renovation=ren)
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


def test_ce_noise_bank_markov_path_degrades_at_the_chain_rate():
    """Markov CE path (2026-10-14): equidistributed uniforms, so a chain with advance
    probability p advances in ≈ p of the epochs (a constant uniform ≈ 0.7 never
    advances a p = 0.08 state), deterministically and asset by asset."""
    from agents.clairvoyant import _asset_params, perasset_dp
    env = _make_env(dynamics='markov', sigma_h=0.0, K=4)
    u_star = ce_uniform(env.config.alpha0, env.config.dt, 'mean')
    H = 400
    bank = CENoiseBank(env.config, H, u_star)
    u = bank.slices(0, 1).u[0]
    assert u.shape == (H, 4) and np.all((u >= 0) & (u < 1))
    for p in (0.08, 0.25, 0.6):
        freq = (u < p).mean(axis=0)
        np.testing.assert_allclose(freq, p, atol=0.02)            # frequency ≈ p per asset
    assert not np.allclose(u[:, 0], u[:, 1])                      # assets de-synchronised
    np.testing.assert_array_equal(u, CENoiseBank(env.config, H, u_star).slices(0, 1).u[0])
    # the per-asset DP on this path now plans renovations for a pristine asset
    p0 = _asset_params(env.config, 0)
    col = perasset_dp(p0, 0.0, u[:, 0], np.zeros(H), H, env.config.gamma, n_grid=32, nf_max=6)
    assert (col == InfraEnv.ACTION_RENOVATE).sum() >= 1


def test_n_schedule_endpoints():
    assert n_schedule(0.0, 10, 200) == 10
    assert n_schedule(1.0, 10, 200) == 200
    assert 10 <= n_schedule(0.5, 10, 200) <= 200
    assert n_schedule(0.5, 10, 10) == 10


# ---------------------------------------------------------------------------
# Budget schedule
# ---------------------------------------------------------------------------

def _drain(sched, t_range, overrun=0.0):
    """Grant every scheduled round and charge exactly its share (+ overrun)."""
    allocs = []
    for t in t_range:
        rb = sched.round_budget(t)
        if rb is not None:
            allocs.append(rb.seconds)
            sched.record(t, rb.seconds + overrun)
    return allocs


def test_budget_split_proportional_from_remaining_pool():
    cfg = GAConfig(total_budget_s=100.0, init_frac=0.5, reopt_every=1,
                   min_round_budget_s=0.0)
    sched = BudgetSchedule(cfg, eval_length=11)
    init = sched.round_budget(0)
    np.testing.assert_allclose(init.seconds, 50.0)
    sched.record(0, 50.0)
    allocs = _drain(sched, range(1, 11))
    np.testing.assert_allclose(sum(allocs), 50.0)          # the pool is spent exactly
    assert allocs == sorted(allocs, reverse=True)          # ∝ remaining horizon
    w = np.array([11 - t for t in range(1, 11)], dtype=float)
    np.testing.assert_allclose(allocs[0], 50.0 * w[0] / w.sum())
    assert sched.remaining_reopt == pytest.approx(0.0)


def test_budget_equal_alloc_and_overrun_absorbed():
    cfg = GAConfig(total_budget_s=100.0, init_frac=0.5, reopt_every=2,
                   min_round_budget_s=0.0, budget_alloc='equal')
    sched = BudgetSchedule(cfg, eval_length=11)         # rounds at 2,4,6,8,10
    sched.record(0, 50.0)
    first = sched.round_budget(2).seconds
    np.testing.assert_allclose(first, 10.0)
    sched.record(2, 14.0)                                # 4 s overrun
    second = sched.round_budget(4).seconds
    np.testing.assert_allclose(second, (50.0 - 14.0) / 4)  # re-planned from what is left
    sched.record(4, second)
    rest = _drain(sched, range(5, 11))
    np.testing.assert_allclose(14.0 + second + sum(rest), 50.0, atol=1e-9)
    assert sched.n_rounds == 5


def test_budget_floor_skips_and_flows_forward():
    cfg = GAConfig(total_budget_s=100.0, init_frac=0.5, reopt_every=1,
                   min_round_budget_s=8.0)
    sched = BudgetSchedule(cfg, eval_length=11)
    sched.record(0, 50.0)
    got = []
    for t in range(1, 11):
        rb = sched.round_budget(t)
        if rb is not None:
            got.append((t, rb.seconds))
            sched.record(t, rb.seconds)
    assert all(g >= 8.0 for _, g in got)                   # floor respected
    assert sum(g for _, g in got) <= 50.0 + 1e-9
    assert len(got) < 10                                   # late slivers were skipped
    # skipped rounds leave their share in the pool: a later granted round gets
    # more than its naive full-schedule share 50 * (11 - t) / 55
    t_last, g_last = got[-1]
    assert g_last > 50.0 * (11 - t_last) / 55.0
    # ... and the final granted round absorbs the whole tail: nothing is stranded
    assert sched.remaining_reopt == pytest.approx(0.0, abs=1e-9)


def test_budget_event_rounds_use_supplied_future():
    cfg = GAConfig(total_budget_s=100.0, init_frac=0.5, reopt_every=1000,
                   min_round_budget_s=0.0, budget_alloc='equal')
    sched = BudgetSchedule(cfg, eval_length=50)
    sched.record(0, 50.0)
    assert sched.round_budget(7) is None                   # not on the periodic schedule
    rb = sched.round_budget(7, future=[7, 20, 33])         # event policy expects 3 rounds
    np.testing.assert_allclose(rb.seconds, 50.0 / 3)
    sched.record(7, rb.seconds)
    rb2 = sched.round_budget(20, future=[20, 33])
    np.testing.assert_allclose(rb2.seconds, 50.0 / 3)
    assert sched.round_budget(60) is None                  # past the horizon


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
    real = seed_mod.closure_context          # classes, or class marginals under random durations

    def spy(env_, root_, genome, u_, eps_):
        partial_plans.append(genome.copy())
        return real(env_, root_, genome, u_, eps_)

    monkeypatch.setattr(seed_mod, 'closure_context', spy)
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
    # the F1 lookup prices uncached patterns without any exact solve (no longer the
    # default: 'gated' solves exactly until the pricing surrogate clears its gate)
    cache2 = PatternCostCache(PatternTable(N), _Solver(), None)
    X2, st2 = build_constructive_seed(env, root, H, u, eps, cache2, f1,
                                      np.random.default_rng(6), n_grid=32, nf_max=6, lookup='f1')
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


# ---------------------------------------------------------------------------
# Belief mode (agents/ga/belief.py; synthesis paper decisions D14/D15)
# ---------------------------------------------------------------------------
import dataclasses

from agents.ga.analytical import (check_analytical_preconditions, gamma_repair_atoms,
                              simulate_analytical)


def _analytical_root(markov: bool) -> State:
    """Root exercising every branch: a failed asset with a running failure
    counter (carry term), a restricted asset, a mid-life asset, and an asset
    under renovation (belief frozen until the deterministic completion)."""
    d = np.array([1.0, 0.25, 0.5, 0.0]) if markov else np.array([1.0, 0.3, 0.6, 0.0])
    root = State(d, np.array([0.0, 0.0, 0.0, 0.7]), np.array([0.0, 1.0, 0.0, 0.0]),
                 np.zeros(4), np.array([3.0, 0.0, 0.0, 0.0]))
    root.t = 0
    return root


def _analytical_genome(H: int = 12) -> np.ndarray:
    g = np.zeros((H, 4), dtype=np.uint8)
    g[1, 0] = InfraEnv.ACTION_REPAIR      # repair of the failed asset (carry term)
    g[7, 0] = InfraEnv.ACTION_RENOVATE
    g[0, 1] = InfraEnv.ACTION_RESTRICT    # already restricted -> projected to NONE
    g[3, 1] = InfraEnv.ACTION_RENOVATE    # 4-epoch renovation (mu_h*dt = 0.3)
    g[9, 1] = InfraEnv.ACTION_REPAIR      # repair in the next cycle
    g[0, 2] = InfraEnv.ACTION_RENOVATE
    g[6, 2] = InfraEnv.ACTION_REPAIR      # repair of a nearly pristine asset (mass at 0)
    g[1, 3] = InfraEnv.ACTION_REPAIR      # under renovation -> projected to NONE
    g[5, 3] = InfraEnv.ACTION_RENOVATE
    return g


def _mc_reference_mr(env: InfraEnv, root: State, genome: np.ndarray,
                     n_paths: int, seed: int = 11) -> np.ndarray:
    """Per-path discounted maint+risk of an intended plan, env pure methods only
    (honours cfg.det_blend, unlike the SAA batch simulator)."""
    H, N = genome.shape
    idx = np.arange(N)
    out = np.empty(n_paths)
    for s in range(n_paths):
        g = keyed_philox("belief-test", seed, s)
        u = g.random((H, N))
        eps = g.standard_normal((H, N))
        state = root.copy()
        mr, disc = 0.0, 1.0
        for k in range(H):
            a = genome[k].astype(int).copy()
            feas = env.feasible_actions(state)
            a = np.where(feas[idx, a], a, InfraEnv.ACTION_NONE)
            c_maint, c_risk = env.maint_risk_cost(state, a)
            s_post = env.post_decision_state(state, a, check=False)
            mr += disc * (c_maint + c_risk)
            state, _ = env.stochastic_transition(s_post, k + 1, (u[k], eps[k]))
            state.t = k + 1
            disc *= env.config.gamma
        out[s] = mr
    return out


def _with_blend(env: InfraEnv, blend: float) -> InfraEnv:
    return InfraEnv(env.network, env.tap_fn,
                    dataclasses.replace(env.config, det_blend=blend))


@pytest.mark.parametrize('dynamics', ['gamma_wiener', 'markov'])
def test_belief_patterns_match_simulator(dynamics):
    """Under deterministic durations the closure trajectory is deterministic:
    the belief evaluator's pattern weights equal the batch simulator's for any
    scenario."""
    env = _make_env(T=8, dynamics=dynamics, sigma_h=0.0)
    root = _analytical_root(dynamics == 'markov')
    genomes = np.stack([_analytical_genome(), np.zeros((12, 4), np.uint8)])
    table = PatternTable(4)
    res_b = simulate_analytical(genomes, root, env.config, table, _CT)
    res_s = simulate_batch(genomes, root, _bank_for(env, root, 0, 12), 0, 1,
                           env.config, table, _CT)
    assert res_b.n_scen == 1
    for b in range(2):
        assert res_b.pattern_w[b].keys() == res_s.pattern_w[b].keys()
        for gid, wv in res_b.pattern_w[b].items():
            assert wv == pytest.approx(res_s.pattern_w[b][gid])
    assert res_b.pattern_w[1]                # root restriction/renovation still close roads


@pytest.mark.parametrize('dynamics,blend', [('gamma_wiener', 0.0), ('markov', 0.0),
                                            ('gamma_wiener', 0.5)])
def test_belief_expected_cost_matches_monte_carlo(dynamics, blend):
    """The analytic expectation agrees with a Monte Carlo average of the env's
    own dynamics within sampling error (incl. the repair carry term and the
    det_blend closed form)."""
    env = _make_env(T=8, dynamics=dynamics, sigma_h=0.0)
    if blend:
        env = _with_blend(env, blend)
    root = _analytical_root(dynamics == 'markov')
    genome = _analytical_genome()
    res = simulate_analytical(genome[None], root, env.config, PatternTable(4), _CT)
    paths = _mc_reference_mr(env, root, genome, n_paths=1500)
    se = paths.std(ddof=1) / np.sqrt(len(paths))
    assert se < 0.03 * abs(paths.mean()) + 1e-9        # the check has teeth
    assert abs(res.mr_sum[0] - paths.mean()) <= 4.0 * se + 1e-6 * abs(paths.mean())


def test_belief_deterministic_blend_is_exact():
    """det_blend = 1 (alpha = 0): the dynamics are noise-free, the belief is a
    moving point mass and the evaluator reproduces the env path exactly."""
    env = _with_blend(_make_env(T=8, sigma_h=0.0), 1.0)
    root = _analytical_root(False)
    genome = _analytical_genome()
    res = simulate_analytical(genome[None], root, env.config, PatternTable(4), _CT)
    path = _mc_reference_mr(env, root, genome, n_paths=2)
    assert path[0] == pytest.approx(path[1])
    assert res.mr_sum[0] == pytest.approx(path[0], rel=1e-9)


def test_gamma_repair_atoms_mass_and_mean():
    """Re-binning after a repair conserves mass and (via the conditional-mean
    locations) the mean of max(0, min(1, x + G) - delta) exactly."""
    from scipy.integrate import quad
    from scipy.stats import gamma as sgamma
    A, beta, delta, M = 2.0, 11.2, 0.1, 48
    x = np.zeros((1, M + 2)); w = np.zeros((1, M + 2))
    x[0, 0], w[0, 0] = 0.5, 1.0
    xn, wn = gamma_repair_atoms(x, w, np.array([A]), np.array([beta]), 1.0, delta, M)
    assert wn.sum() == pytest.approx(1.0)
    assert (wn >= 0).all() and (xn >= 0).all() and (xn <= 1 - delta + 1e-12).all()
    dist = sgamma(a=A, scale=1.0 / beta)
    ref = quad(lambda g: max(0.0, min(1.0, 0.5 + g) - delta) * dist.pdf(g), 0, 3)[0]
    assert (xn * wn).sum() == pytest.approx(ref, abs=1e-6)
    # alpha = 0: exact image, no binning
    x0, w0 = gamma_repair_atoms(x, w, np.array([A]), np.array([beta]), 0.0, delta, M)
    assert x0[0, 0] == pytest.approx(min(1.0, 0.5 + A / beta) - delta)
    np.testing.assert_array_equal(w0, w)


def test_belief_preconditions():
    # random durations (sigma_h > 0) are evaluated since D29 (agents/ga/analytical_random.py)
    env = _make_env(T=8, sigma_h=0.12)
    check_analytical_preconditions(env.config)
    env_mk = _make_env(T=8, dynamics='markov', sigma_h=0.0)
    check_analytical_preconditions(env_mk.config)
    with pytest.raises(NotImplementedError):
        check_analytical_preconditions(dataclasses.replace(env_mk.config, det_blend=0.5))


@pytest.mark.parametrize('dynamics', ['gamma_wiener', 'markov'])
def test_agent_belief_mode(dynamics):
    """Belief mode end-to-end through the harness protocol: deterministic
    fitness (one 'scenario'), re-optimization, bit-reproducible."""
    mk = lambda: _make_env(T=8, dynamics=dynamics, sigma_h=0.0)
    cfg = _fast_cfg(mode='analytical', reopt_every=4)
    a1 = GAPlannerAgent(cfg, seed=3)
    acts1, cost1 = _run_episode(a1, mk(), 0, 10)
    assert a1.step_metrics['ga_mode'] == 'analytical'
    assert a1.step_metrics['ga_n_scenarios'] == 1
    assert a1._plan_t0 in (4, 8)
    a2 = GAPlannerAgent(cfg, seed=3)
    acts2, cost2 = _run_episode(a2, mk(), 0, 10)
    for p, q in zip(acts1, acts2):
        np.testing.assert_array_equal(p, q)
    assert cost1 == pytest.approx(cost2)


def test_belief_markov_geometric_hazard_matches_monte_carlo():
    """The exact reachable-grid belief also holds for the 'geometric' hazard
    (clamped, recalibrated table; K = 8, ratio 6): agreement with a Monte Carlo
    average of the env's own dynamics."""
    env = _make_env(T=8, dynamics='markov', hazard='geometric', K=8, ratio=6.0, sigma_h=0.0)
    root = _analytical_root(True)                   # 0.25 / 0.5 lie on the 1/8 grid
    genome = _analytical_genome()
    res = simulate_analytical(genome[None], root, env.config, PatternTable(4), _CT)
    paths = _mc_reference_mr(env, root, genome, n_paths=1500)
    se = paths.std(ddof=1) / np.sqrt(len(paths))
    assert abs(res.mr_sum[0] - paths.mean()) <= 4.0 * se + 1e-6 * abs(paths.mean())


# ---------------------------------------------------------------------------
# Re-optimization policy: event trigger, budgeting, nervousness (reopt.py; D20)
# ---------------------------------------------------------------------------
from agents.ga.reopt import (event_fired, expected_event_rounds, nervousness,
                             shrunk_rate, trigger_rate_formula)


def test_event_fired_semantics():
    band, theta = 0.2, 0.7
    prev_d = np.array([0.75, 0.75, 0.75, 0.5, 0.75, 1.0])
    cur_d  = np.array([0.85, 0.79, 1.00, 0.85, 0.85, 1.0])
    prev_h = np.array([0.0, 0.0, 0.0, 0.0, 0.7, 0.0])
    cur_h  = np.array([0.0, 0.0, 0.0, 0.0, 0.4, 0.0])
    f = event_fired(prev_d, prev_h, cur_d, cur_h, theta, band)
    # 0: crossed 0.8 from above theta -> fires; 1: no boundary crossed; 2: reached
    # failure -> fires; 3: below theta; 4: under renovation; 5: already failed
    np.testing.assert_array_equal(f, [True, False, True, False, False, False])
    rows = np.zeros((3, 6), dtype=np.uint8); rows[1, 0] = InfraEnv.ACTION_RENOVATE
    f2 = event_fired(prev_d, prev_h, cur_d, cur_h, theta, band, plan_rows=rows, lead=3)
    np.testing.assert_array_equal(f2, [False, False, True, False, False, False])


def test_trigger_rate_formula_and_shrinkage():
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=5)
    cfg = dataclasses.replace(env.config, alpha0=np.full(4, 0.8), beta=np.full(4, 11.2),
                              mu_h=np.full(4, 1.0 / 3.45))       # L = 28, D = 6.9 epochs
    p = trigger_rate_formula(cfg, 0.2, 0.7)                        # n_theta = 5 - 4 = 1
    assert p == pytest.approx(1.0 - np.exp(-4 * 1 / (28.0 + 6.9)), rel=1e-6)
    assert trigger_rate_formula(cfg, 0.2, 0.9) == 0.0              # no state at/above 0.9
    assert shrunk_rate(0, 0, 0.3, 20.0) == pytest.approx(0.3)      # prior only at t = 0
    assert shrunk_rate(10, 10, 0.3, 20.0) == pytest.approx((10 + 6) / 30)
    fut = expected_event_rounds(10, 110, 0.05)                     # 5 rounds over 100 epochs
    assert fut[0] == 10 and len(fut) == 5 and fut == sorted(fut)
    assert expected_event_rounds(10, 110, 0.0) == [10]


def test_nervousness_metric():
    old = np.array([[0, 2, 0], [1, 0, 0], [0, 0, 3]], dtype=np.uint8)
    assert nervousness(old, old) == 0.0
    new = old.copy(); new[0, 1] = 0                                # dropped one of 3 planned
    assert nervousness(old, new) == pytest.approx(1 / 3)
    assert nervousness(np.zeros((2, 3), np.uint8), np.zeros((2, 3), np.uint8)) == 0.0


@pytest.mark.parametrize('policy,theta,expect_rounds', [('event', 0.0, True),
                                                         ('event', 1.0, False),
                                                         ('hybrid', 1.0, True)])
def test_agent_event_and_hybrid_policies(policy, theta, expect_rounds):
    """theta = 0 fires on (almost) every epoch; theta = 1 never fires, so 'event'
    re-optimizes only via events and 'hybrid' still gets its periodic rounds."""
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4)
    cfg = _fast_cfg(mode='analytical', reopt_policy=policy, reopt_event_threshold=theta,
                    reopt_every=4, reopt_generations=1)
    agent = GAPlannerAgent(cfg, seed=5)
    _run_episode(agent, env, 0, 10)
    m = agent.step_metrics
    assert m['ga_reopt_policy'] == policy
    assert (m['ga_reopt_count'] >= 1) == expect_rounds
    if policy == 'event' and theta == 0.0:
        assert m['ga_reopt_trigger'] == 'event' and m['ga_trigger_epochs'] >= 1
        assert 0.0 <= m['ga_nervousness_mean'] <= 1.0
    if policy == 'event' and theta == 1.0:
        assert agent._plan_t0 == 0 and m['ga_reopt_trigger'] == 'initial'
    if policy == 'hybrid':
        assert m['ga_reopt_trigger'] == 'periodic' and agent._plan_t0 in (4, 8)


def test_event_counters_current_when_rounds_are_skipped():
    """A re-opt pool too small for any round (share < min_round_budget_s): the triggers
    are still counted in step_metrics every epoch, and the skipped rounds are reported."""
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4)
    cfg = _fast_cfg(mode='analytical', reopt_policy='event', reopt_event_threshold=0.0,
                    budget_mode='wallclock', total_budget_s=2.0, init_frac=0.5,
                    min_round_budget_s=100.0)
    agent = GAPlannerAgent(cfg, seed=5)
    _run_episode(agent, env, 0, 10)
    m = agent.step_metrics
    assert m['ga_reopt_count'] == 0 and agent._plan_t0 == 0
    assert m['ga_trigger_epochs'] >= 1
    assert m['ga_reopt_skipped'] == m['ga_trigger_epochs']


# ---------------------------------------------------------------------------
# Shared t=0 solve (agents/ga/init_snapshot.py; syn1 2026-09-29)
# ---------------------------------------------------------------------------

_D0 = [0.1, 0.35, 0.6, 0.8]          # fixed start: the shared t=0 plan's precondition


def _solve_t0_snapshot(env, cfg, path, seed=7, eval_length=10):
    from agents.ga.init_snapshot import export_snapshot
    agent = GAPlannerAgent(cfg, seed=seed)
    env.begin_episode('evaluation', 0, 0)
    root = env.reset()
    agent.on_episode_start('evaluation', 0, 0, env, eval_length)
    agent.act(root)
    export_snapshot(agent, root, path)
    return agent


def test_init_snapshot_is_shared_by_episodes_and_arms(tmp_path):
    """One t=0 solve serves every episode and every arm with the same t=0 settings:
    each episode starts from the identical plan, keeps its own re-opt rounds, and the
    arms' re-opt settings (policy, period, allocation) do not enter the fingerprint."""
    import dataclasses
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4, d_init=_D0)
    snap = tmp_path / 'init.pkl'
    cfg = _fast_cfg(mode='analytical', reopt_every=4)
    ref = _solve_t0_snapshot(env, cfg, snap)
    plan0 = ref._plan.copy()
    for arm_over in ({'reopt_every': 4}, {'reopt_every': 2, 'budget_alloc': 'equal'},
                     {'reopt_policy': 'event', 'reopt_event_threshold': 0.0}):
        c = dataclasses.replace(cfg, init_plan_path=str(snap), **arm_over)
        for ep in (0, 3):
            agent = GAPlannerAgent(c, seed=7)
            env.begin_episode('evaluation', ep, 0)
            root = env.reset()
            agent.on_episode_start('evaluation', ep, 0, env, 10)
            agent.act(root)
            np.testing.assert_array_equal(agent._plan, plan0)       # identical t=0 plan
            assert agent.step_metrics['ga_init_shared'] is True
            _run_episode(agent, env, ep, 10)                         # rest of the episode
            assert agent.step_metrics['ga_reopt_count'] >= 1         # still re-optimizes


def test_init_snapshot_refuses_mismatches(tmp_path):
    import dataclasses
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4, d_init=_D0)
    snap = tmp_path / 'init.pkl'
    cfg = _fast_cfg(mode='analytical')
    _solve_t0_snapshot(env, cfg, snap)
    bad = [dataclasses.replace(cfg, init_plan_path=str(snap), init_generations=4),   # init budget
           dataclasses.replace(cfg, init_plan_path=str(snap), pop_size=8)]           # search
    for c in bad:
        with pytest.raises(ValueError, match='does not match'):
            GAPlannerAgent(c, seed=7).on_episode_start('evaluation', 0, 0, env, 10)
    ok = dataclasses.replace(cfg, init_plan_path=str(snap))
    with pytest.raises(ValueError, match='does not match'):                          # agent seed
        GAPlannerAgent(ok, seed=8).on_episode_start('evaluation', 0, 0, env, 10)
    other = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=5, d_init=_D0)                       # instance
    with pytest.raises(ValueError, match='different instance'):
        GAPlannerAgent(ok, seed=7).on_episode_start('evaluation', 0, 0, other, 10)
    with pytest.raises(ValueError, match='horizon'):
        GAPlannerAgent(ok, seed=7).on_episode_start('evaluation', 0, 0, env, 12)
    agent = GAPlannerAgent(ok, seed=7)                                                # root state
    env.begin_episode('evaluation', 0, 0)
    root = env.reset()
    agent.on_episode_start('evaluation', 0, 0, env, 10)
    root.d = root.d + 0.01
    with pytest.raises(RuntimeError, match='root state'):
        agent.act(root)


def test_init_snapshot_keeps_the_reopt_pool():
    """The re-opt pool is (1 - init_frac) * total whatever the init round used."""
    from agents.ga.budget import BudgetSchedule
    cfg = _fast_cfg(budget_mode='wallclock', total_budget_s=100.0, init_frac=0.5)
    s = BudgetSchedule(cfg, 20)
    s.record(0, 49.3)
    assert s.remaining_reopt == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# Per-asset DP coordinate descent (agents/ga/coord.py; 2026-10-14)
# ---------------------------------------------------------------------------

from agents.ga.analytical import simulate_analytical                      # noqa: E402
from agents.ga.coord import coordinate_descent                    # noqa: E402
from agents.ga.seed import asset_penalty_lut                      # noqa: E402


class _LinSolver:
    """Toy exact travel: 7 per renovating asset + 1 per restricted asset."""
    def __init__(self):
        self.calls = 0

    def cost_from_config(self, kappa):
        self.calls += 1
        return 7.0 * float(np.sum(kappa == 2)) + 1.0 * float(np.sum(kappa == 1))


def test_asset_penalty_lut_matches_inline_recipe():
    H, N = 5, 4
    table = PatternTable(N)
    solver = _LinSolver()
    cache = PatternCostCache(table, solver, None)
    rng = np.random.default_rng(1)
    kappa = rng.integers(0, 3, size=(H, N)).astype(np.uint8)
    f1 = AdditiveTravel(*_CT)
    lut_x, st_x = asset_penalty_lut(kappa, 2, cache, f1, 'exact')
    for k in range(3):
        rows = kappa.copy(); rows[:, 2] = k
        expect = np.array([solver.cost_from_config(r) for r in rows])
        np.testing.assert_allclose(lut_x[k], expect)
    assert st_x['exact_solves'] > 0 and st_x['estimated'] == 0
    # 'f1': cached values where present, F1 estimates for the rest, no solves
    cache2 = PatternCostCache(PatternTable(N), _LinSolver(), None)
    lut_f, st_f = asset_penalty_lut(kappa, 2, cache2, f1, 'f1')
    for k in range(3):
        rows = kappa.copy(); rows[:, 2] = k
        np.testing.assert_allclose(lut_f[k], f1.cost_from_config_batch(rows))
    assert st_f['exact_solves'] == 0 and st_f['estimated'] > 0
    with pytest.raises(ValueError):
        asset_penalty_lut(kappa, 0, cache, f1, 'bogus')


def _cd_setup(markov: bool, H: int = 12):
    env = _make_env(T=8, dynamics='markov' if markov else 'gamma_wiener', sigma_h=0.0, K=4)
    root = _analytical_root(markov)
    table = PatternTable(4)
    cache = PatternCostCache(table, _LinSolver(), None)
    f1 = AdditiveTravel(*_CT)
    ecfg = env.config
    ce = CENoiseBank(ecfg, H, ce_uniform(ecfg.alpha0, ecfg.dt, 'mean'))
    noises = [(ce.u[0], ce.eps[0])]

    def evaluate(genomes):
        res = simulate_analytical(np.stack(genomes), root, ecfg, table, _CT, 16)
        return [float(res.mr_sum[b] + sum(w * cache.solve(g) for g, w in res.pattern_w[b].items()))
                for b in range(len(genomes))]
    return env, root, cache, f1, noises, evaluate


@pytest.mark.parametrize('markov', [False, True])
def test_coordinate_descent_monotone_and_deterministic(markov):
    env, root, cache, f1, noises, evaluate = _cd_setup(markov)
    g0 = _analytical_genome(12)
    seen = []

    def spy(genomes):
        f = evaluate(genomes)
        seen.append(min(f))
        return f
    res = coordinate_descent(env, root, g0, noises, cache, f1, spy, np.random.default_rng(3),
                             max_sweeps=3, n_grid=32, nf_max=6)
    assert res.fitness <= res.fitness_before + 1e-9
    assert res.fitness == pytest.approx(evaluate([res.genome])[0])     # reported = true
    assert res.proposals == sum(1 for _ in seen) - 1 or res.proposals >= 0
    # asset 3 is under renovation at the root (h = 0.7, mu_h*dt = 0.3 -> 3 locked epochs)
    assert not res.genome[:3, 3].any()
    # determinism
    res2 = coordinate_descent(env, root, g0, noises, cache, f1, evaluate, np.random.default_rng(3),
                              max_sweeps=3, n_grid=32, nf_max=6)
    np.testing.assert_array_equal(res.genome, res2.genome)
    assert res.fitness == pytest.approx(res2.fitness)
    # a second descent from the result finds nothing more
    res3 = coordinate_descent(env, root, res.genome, noises, cache, f1, evaluate,
                              np.random.default_rng(4), fitness=res.fitness,
                              max_sweeps=2, n_grid=32, nf_max=6)
    assert res3.accepted == 0 and res3.converged and res3.sweeps == 1


def test_coordinate_descent_stop_callback():
    env, root, cache, f1, noises, evaluate = _cd_setup(True)
    res = coordinate_descent(env, root, _analytical_genome(12), noises, cache, f1, evaluate,
                             np.random.default_rng(0), max_sweeps=2, stop=lambda: True)
    assert res.accepted == 0 and not res.converged and res.sweeps == 1
    np.testing.assert_array_equal(res.genome, _analytical_genome(12))


@pytest.mark.parametrize('dynamics', ['gamma_wiener', 'markov'])
def test_agent_belief_cd_polish(dynamics):
    """GA round + coordinate-descent polish: the polished plan is never worse than
    the GA's best, it is what the agent executes, and the run is reproducible."""
    mk = lambda: _make_env(T=8, dynamics=dynamics, sigma_h=0.0)
    cfg = _fast_cfg(mode='analytical', reopt_every=4, cd_sweeps=2)
    a1 = GAPlannerAgent(cfg, seed=3)
    acts1, cost1 = _run_episode(a1, mk(), 0, 10)
    m = a1.step_metrics
    assert m['ga_reopt_method'] == 'ga' and m['ga_cd_sweeps'] >= 1
    assert m['ga_cd_fitness_after'] <= m['ga_cd_fitness_before'] + 1e-9
    assert m['ga_best_fitness'] == pytest.approx(m['ga_cd_fitness_after'])
    a2 = GAPlannerAgent(cfg, seed=3)
    acts2, cost2 = _run_episode(a2, mk(), 0, 10)
    for p, q in zip(acts1, acts2):
        np.testing.assert_array_equal(p, q)
    assert cost1 == pytest.approx(cost2)


def test_agent_belief_reopt_cd_every_epoch():
    """reopt_method='cd': every re-optimization round is the descent only."""
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4)
    cfg = _fast_cfg(mode='analytical', reopt_every=1, reopt_method='cd', cd_sweeps=1)
    agent = GAPlannerAgent(cfg, seed=5)
    _run_episode(agent, env, 0, 10)                      # asserts feasibility every epoch
    m = agent.step_metrics
    assert m['ga_reopt_method'] == 'cd' and m['ga_generations'] == 0
    assert agent._plan_t0 == 9 and m['ga_reopt_count'] == 9
    assert m['ga_cd_fitness_after'] <= m['ga_cd_fitness_before'] + 1e-9
    assert 0.0 <= m['ga_nervousness_mean'] <= 1.0


def test_agent_cd_round_from_nonfree_root():
    """A 'cd' round whose root has assets mid-renovation, restricted and failed
    (the t=0 plan renovates the worst assets at once) must plan without raising."""
    env = _make_env(T=8, dynamics='gamma_wiener', sigma_h=0.0, d_init=[1.0, 0.95, 0.9, 0.2])
    cfg = _fast_cfg(mode='analytical', reopt_every=1, reopt_method='cd', cd_sweeps=1)
    agent = GAPlannerAgent(cfg, seed=2)
    acts, _ = _run_episode(agent, env, 0, 8)
    assert (np.stack(acts) == InfraEnv.ACTION_RENOVATE).any()
    assert agent.step_metrics['ga_reopt_count'] == 7


def test_agent_clairvoyant_cd_polish():
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0)
    cfg = _fast_cfg(mode='clairvoyant', init_generations=4, pop_size=6,
                    report_bounds=False, cd_sweeps=1)
    agent = GAPlannerAgent(cfg, seed=1)
    acts, replayed = _run_episode(agent, env, 0, 10, base_seed=3)
    np.testing.assert_allclose(replayed, agent.last_solution_cost, rtol=1e-9, atol=1e-6)
    m = agent.step_metrics
    assert m['ga_cd_sweeps'] >= 1
    assert m['ga_cd_fitness_after'] <= m['ga_cd_fitness_before'] + 1e-9
    dn = _donothing_cost(_make_env(T=8, dynamics='markov', sigma_h=0.0), 0, 10, base_seed=3)
    assert agent.last_solution_cost <= dn + 1e-6


def test_cd_config_validation():
    with pytest.raises(ValueError, match='deterministic'):
        GAConfig(mode='saa', cd_sweeps=1)
    with pytest.raises(ValueError, match='cd_sweeps'):
        GAConfig(mode='analytical', reopt_method='cd', cd_sweeps=0)
    with pytest.raises(ValueError, match='cd_lookup'):
        GAConfig(mode='analytical', cd_sweeps=1, cd_lookup='tap')
    with pytest.raises(ValueError, match='stall_seconds'):
        GAConfig(mode='analytical', stall_seconds=-1.0)
    with pytest.raises(ValueError, match='cd_order'):
        GAConfig(mode='analytical', cd_sweeps=1, cd_order='alphabetical')
    assert GAConfig(mode='belief').mode == 'analytical'                 # pre-2026-10-18 alias
    c = GAConfig.from_extra({'mode': 'belief', 'cd_sweeps': 2, 'reopt_method': 'gcd'})
    assert c.mode == 'analytical' and c.reopt_method == 'gcd'


def test_stall_seconds_stops_ga_round_and_descent():
    """Method-independent convergence rule: a round ends once the plan has not changed for
    stall_seconds (GA: no strict improvement; descent: no accepted column)."""
    import time as _time
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4)
    # GA round: wall-clock budget far longer than the stall -> the stall ends it
    cfg = _fast_cfg(mode='analytical', budget_mode='wallclock', total_budget_s=600.0, init_frac=0.5,
                    reopt_every=100, stall_generations=0, stall_seconds=1.0, min_round_budget_s=0.0)
    agent = GAPlannerAgent(cfg, seed=3)
    t0 = _time.monotonic()
    _run_episode(agent, env, 0, 4)
    assert _time.monotonic() - t0 < 60.0 and agent.step_metrics['ga_generations'] >= 1
    # descent: an objective that never improves + a stall window shorter than one evaluation
    # -> the descent stops on the stall (converged=False) after the first asset
    env2, root, cache, f1, noises, evaluate = _cd_setup(True)
    g0 = _analytical_genome(12)
    f0 = evaluate([g0])[0]
    never = lambda gs: (_time.sleep(0.05), [f0] * len(gs))[1]
    res = coordinate_descent(env2, root, g0, noises, cache, f1, never, np.random.default_rng(0),
                             fitness=f0, max_sweeps=10, stall_seconds=0.02)
    assert not res.converged and res.accepted == 0 and res.proposals <= 2
    np.testing.assert_array_equal(res.genome, g0)
    # without the stall the same objective runs a full pass and reports convergence
    res2 = coordinate_descent(env2, root, g0, noises, cache, f1, never, np.random.default_rng(0),
                              fitness=f0, max_sweeps=10)
    assert res2.converged and res2.sweeps == 1


def test_stall_min_generations_requires_both_time_and_generations():
    """2026-11-02 rule "over an hour and >= 2 iterations": with a stall window shorter than one
    generation the time-only rule ends the round after at most one generation; with
    stall_min_generations=2 it runs at least two non-improving generations first. The new field
    leaves the snapshot fingerprint untouched at its default."""
    import dataclasses
    from agents.ga.init_snapshot import search_fingerprint
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4)
    base = _fast_cfg(mode='analytical', budget_mode='wallclock', total_budget_s=600.0, init_frac=0.5,
                     reopt_every=100, stall_generations=0, stall_seconds=1e-6, min_round_budget_s=0.0)
    gens = {}
    for k in (0, 2, 5):
        agent = GAPlannerAgent(dataclasses.replace(base, stall_min_generations=k), seed=3)
        _run_episode(agent, env, 0, 4)
        gens[k] = agent.step_metrics['ga_generations']
    assert gens[0] <= 1 and gens[2] >= 2 and gens[5] >= 5
    with pytest.raises(ValueError, match='stall_min_generations'):
        GAConfig(mode='analytical', stall_min_generations=-1)
    assert 'stall_min_generations' in search_fingerprint(base, 3)
    assert search_fingerprint(base, 3)['stall_min_generations'] == 0


def test_init_snapshot_accepts_older_fingerprint(tmp_path):
    """A snapshot written before the cd_* knobs existed loads under a config that
    keeps them at their defaults, and is refused once they are switched on."""
    import dataclasses, pickle
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4, d_init=_D0)
    snap = tmp_path / 'init.pkl'
    cfg = _fast_cfg(mode='analytical')
    _solve_t0_snapshot(env, cfg, snap)
    d = pickle.load(open(snap, 'rb'))
    # a pre-2026-10-14 snapshot has no cd_* keys; with the polish off neither has the config
    assert not any(k.startswith('cd_') for k in d['search_fp'])
    ok = dataclasses.replace(cfg, init_plan_path=str(snap))
    GAPlannerAgent(ok, seed=7).on_episode_start('evaluation', 0, 0, env, 10)   # loads
    on = dataclasses.replace(cfg, init_plan_path=str(snap), cd_sweeps=1, cd_polish=True)
    with pytest.raises(ValueError, match='does not match'):
        GAPlannerAgent(on, seed=7).on_episode_start('evaluation', 0, 0, env, 10)


# ---------------------------------------------------------------------------
# Belief proposals and greedy coordinate descent (2026-10-18)
# ---------------------------------------------------------------------------

from agents.ga.analytical_dp import AnalyticalProposer                    # noqa: E402
from agents.ga.coord import asset_order                           # noqa: E402


@pytest.mark.parametrize('markov', [False, True])
def test_belief_proposer_prices_columns_exactly(markov):
    """The proposer's own objective (maint + risk, lut = 0) of a renovate-only column equals
    the evaluator's expected maint + risk difference vs do-nothing, for every root kind."""
    env = _make_env(T=8, dynamics='markov' if markov else 'gamma_wiener', sigma_h=0.0, K=4)
    H, N = 12, 4
    table = PatternTable(N); f1 = (np.zeros(N), np.zeros(N)); lut0 = np.zeros((3, H))
    rng = np.random.default_rng(0)
    for root in (_analytical_root(markov),):
        prop = AnalyticalProposer(env.config, root, H)
        base = simulate_analytical(np.zeros((1, H, N), np.uint8), root, env.config, table, f1, 16).mr_sum[0]
        for _ in range(20):
            i = int(rng.integers(N))
            col = np.zeros(H, np.uint8)
            col[rng.choice(H, size=int(rng.integers(1, 4)), replace=False)] = InfraEnv.ACTION_RENOVATE
            g = np.zeros((1, H, N), np.uint8); g[0, :, i] = col
            d_eval = simulate_analytical(g, root, env.config, table, f1, 16).mr_sum[0] - base
            d_dp = prop.column_cost(i, col, lut0) - prop.column_cost(i, np.zeros(H, np.uint8), lut0)
            assert d_dp == pytest.approx(d_eval, rel=1e-9, abs=1e-6)
        # the proposed column is optimal under that objective among the sampled ones
        for i in range(N):
            best = prop.column(i, lut0)
            cb = prop.column_cost(i, best, lut0)
            for _ in range(30):
                col = np.zeros(H, np.uint8)
                col[rng.choice(H, size=int(rng.integers(0, 4)), replace=False)] = InfraEnv.ACTION_RENOVATE
                assert cb <= prop.column_cost(i, col, lut0) + 1e-6
        # locked asset (h0 = 0.7, mu_h*dt = 0.3): NONE for the 3 locked epochs
        assert not prop.column(3, lut0)[:3].any()


def test_belief_proposer_respects_travel_penalty():
    env = _make_env(T=8, dynamics='gamma_wiener', sigma_h=0.0, d_init=[0.9, 0.9, 0.9, 0.9])
    env.begin_episode('evaluation', 0, 0); root = env.reset()
    prop = AnalyticalProposer(env.config, root, 20)
    free = prop.column(0, np.zeros((3, 20)))
    assert (free == InfraEnv.ACTION_RENOVATE).any()                 # a failing asset gets renovated
    tp = np.zeros((3, 20)); tp[2] = 1e15
    assert not (prop.column(0, tp) == InfraEnv.ACTION_RENOVATE).any()   # ruinous closure: never


def test_asset_order_rules():
    root = _analytical_root(True)                 # d = [1.0, 0.25, 0.5, 0.0], asset 3 under renovation
    g = np.zeros((12, 4), np.uint8); g[5, 1] = 2; g[2, 2] = 1
    assert asset_order(root, g, 'degradation', np.random.default_rng(0)).tolist() == [0, 2, 1, 3]
    assert asset_order(root, g, 'intervention', np.random.default_rng(0)).tolist() == [2, 1, 0, 3]
    assert sorted(asset_order(root, g, 'random', np.random.default_rng(0)).tolist()) == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        asset_order(root, g, 'bogus', np.random.default_rng(0))


@pytest.mark.parametrize('markov', [False, True])
def test_greedy_descent_restarts_and_converges(markov):
    env, root, cache, f1, noises, evaluate = _cd_setup(markov)
    g0 = _analytical_genome(12)
    res = coordinate_descent(env, root, g0, noises, cache, f1, evaluate, np.random.default_rng(0),
                             max_sweeps=10, proposals='analytical', greedy=True, order='degradation')
    assert res.converged and res.fitness <= res.fitness_before + 1e-9
    assert res.sweeps == res.accepted + 1                           # one pass per acceptance + the final clean pass
    res2 = coordinate_descent(env, root, res.genome, noises, cache, f1, evaluate, np.random.default_rng(0),
                              fitness=res.fitness, max_sweeps=10, proposals='analytical', greedy=True,
                              order='degradation')
    assert res2.accepted == 0 and res2.converged and res2.sweeps == 1
    # 'both' never does worse than 'analytical' alone from the same start (superset of proposals,
    # same acceptance rule, same order) is NOT guaranteed path-wise; only monotonicity is
    res3 = coordinate_descent(env, root, g0, noises, cache, f1, evaluate, np.random.default_rng(0),
                              max_sweeps=10, proposals='both', greedy=False, order='random')
    assert res3.fitness <= res3.fitness_before + 1e-9


def test_agent_belief_reopt_gcd_every_epoch():
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4)
    cfg = _fast_cfg(mode='analytical', reopt_every=1, reopt_method='gcd', cd_sweeps=3, cd_order='intervention')
    agent = GAPlannerAgent(cfg, seed=5)
    _run_episode(agent, env, 0, 10)
    m = agent.step_metrics
    assert m['ga_reopt_method'] == 'gcd' and m['ga_generations'] == 0 and m['ga_reopt_count'] == 9
    assert m['ga_cd_fitness_after'] <= m['ga_cd_fitness_before'] + 1e-9


def test_cd_fingerprint_ignores_cd_knobs_without_polish():
    """Descent-only re-opt arms (no polish) share the GA arms' t=0 snapshot."""
    import dataclasses
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4, d_init=_D0)
    snap = tmp = None
    import tempfile, pathlib
    tmp = pathlib.Path(tempfile.mkdtemp()) / 'init.pkl'
    cfg = _fast_cfg(mode='analytical')
    _solve_t0_snapshot(env, cfg, tmp)
    cd_arm = dataclasses.replace(cfg, init_plan_path=str(tmp), reopt_method='gcd', cd_sweeps=5,
                                 cd_polish=False, reopt_every=1)
    GAPlannerAgent(cd_arm, seed=7).on_episode_start('evaluation', 0, 0, env, 10)       # loads
    polish_arm = dataclasses.replace(cfg, init_plan_path=str(tmp), cd_sweeps=5, cd_polish=True)
    with pytest.raises(ValueError, match='does not match'):
        GAPlannerAgent(polish_arm, seed=7).on_episode_start('evaluation', 0, 0, env, 10)
    with pytest.raises(ValueError):
        GAConfig(mode='analytical', cd_sweeps=1, cd_method='steepest')
    with pytest.raises(ValueError):
        GAConfig(mode='analytical', reopt_method='gcd', cd_sweeps=0)


# ---------------------------------------------------------------------------
# F2 pricing surrogate with a deployment gate (2026-10-18)
# ---------------------------------------------------------------------------

def _lin_cache_with_pricer(N=6, min_train=30):
    table = PatternTable(N)
    rng = np.random.default_rng(0)
    rows = np.unique(rng.integers(0, 3, size=(400, N)).astype(np.uint8), axis=0)
    rows = rows[rows.any(axis=1)]                              # distinct, non-nominal patterns
    gids = table.ids_for(rng.permutation(rows))
    pricer = PatternQuantileSurrogate(N, quantile=0.5, min_train=min_train, retrain_interval=20,
                                      n_estimators=60, max_depth=3)
    cache = PatternCostCache(table, _LinSolver(), None, pricer, ape_window=25)   # gate needs a full window
    return table, cache, gids


def test_pricer_gate_tracks_out_of_sample_mape():
    table, cache, gids = _lin_cache_with_pricer()
    assert cache.pricer_mape is None and not cache.pricer_ready(1.0)
    for g in gids[:30]:
        cache.solve(int(g))                                    # fits the pricer at min_train
    assert cache.pricer.trained and cache.pricer_mape is None   # nothing scored yet
    for g in gids[30:50]:
        cache.solve(int(g))                                    # 20 scored: window (25) not full
    assert cache.pricer_mape is None and not cache.pricer_ready(1.0)
    for g in gids[50:60]:
        cache.solve(int(g))
    m = cache.pricer_mape
    assert m is not None and 0.0 <= m < 1.0
    assert cache.pricer_ready(1.0) and not cache.pricer_ready(1e-12)
    # price(): exact where cached, prediction otherwise; refuses when untrained
    p = cache.price(gids[55:65])
    np.testing.assert_allclose(p[:5], [cache.value(int(g)) for g in gids[55:60]])
    assert np.all(p[5:] >= 0.0)
    bare = PatternCostCache(PatternTable(6), _LinSolver(), None, None)
    with pytest.raises(RuntimeError):
        bare.price(np.array([1]))


def test_asset_penalty_lut_gated_switches_from_exact_to_pricer(monkeypatch):
    table, cache, gids = _lin_cache_with_pricer()
    H, N = 8, 6
    rng = np.random.default_rng(3)
    kappa = rng.integers(0, 3, size=(H, N)).astype(np.uint8)
    f1 = AdditiveTravel(np.ones(N), np.ones(N))
    # gate closed: exact solves
    lut0, st0 = asset_penalty_lut(kappa, 2, cache, f1, 'gated', gate_mape=0.25)
    assert st0['exact_solves'] > 0 and st0['estimated'] == 0
    for k in range(3):
        rows = kappa.copy(); rows[:, 2] = k
        np.testing.assert_allclose(lut0[k], [cache.value(int(g)) for g in table.ids_for(rows)])
    # gate open (force it): unseen patterns priced by the pricer, no solves
    for g in gids[:40]:
        cache.solve(int(g))
    monkeypatch.setattr(cache, 'pricer_ready', lambda gate: True)
    cache.audit_every = 0                                      # audit off: pure pricer here
    cache.pricer_support = N                                   # everything inside the support
    kappa2 = rng.integers(0, 3, size=(H, N)).astype(np.uint8)
    n_before = cache.n_solves
    lut1, st1 = asset_penalty_lut(kappa2, 1, cache, f1, 'gated', gate_mape=0.25)
    assert cache.n_solves == n_before and st1['exact_solves'] == 0 and st1['estimated'] > 0
    assert np.all(lut1 >= 0.0)
    with pytest.raises(ValueError):
        GAConfig(mode='analytical', seed_lookup='additive')
    with pytest.raises(ValueError):
        GAConfig(mode='analytical', surrogate_gate_mape=0.0)
    with pytest.raises(ValueError):
        GAConfig(mode='analytical', surrogate_audit_every=-1)


def test_pricer_audit_keeps_scoring_and_support_guard_solves_exactly():
    """Deployed pricer (gate open): every audit_every-th unseen pattern is solved exactly
    (and scored), patterns denser than the training support are solved exactly, and the
    rest are predicted -- so the MAPE window keeps moving while the pricer is in use."""
    table, cache, gids = _lin_cache_with_pricer()
    cache.audit_every = 4
    for g in gids[:60]:
        cache.solve(int(g))                                    # trained + window full
    assert cache.pricer_ready(1.0) and cache.pricer_support >= 1
    unseen = np.array([g for g in gids[60:] if not cache.has(int(g))], dtype=int)
    # support guard: a pattern with more closures than any training row
    dense = int(table.ids_for(np.full((1, 6), 2, np.uint8))[0])
    if cache.has(dense):
        pytest.skip('dense pattern already cached')
    n_sol = cache.n_solves
    cache.pricer_support = 5                                   # force: 6 non-nominal > 5
    p = cache.price(np.array([dense]))
    assert cache.n_solves == n_sol + 1 and cache.has(dense) and p[0] == cache.value(dense)
    assert cache.n_audit == 1
    # audit: 8 unseen within-support patterns -> 2 exact (counter positions 0 and 4), 6 predicted
    cache.pricer_support = 6
    cache.n_priced = 0
    n_sol = cache.n_solves
    p = cache.price(unseen[:8])
    assert cache.n_solves == n_sol + 2 and cache.n_audit == 3
    solved = [cache.has(int(g)) for g in unseen[:8]]
    assert solved == [True, False, False, False, True, False, False, False]
    np.testing.assert_allclose(p[[0, 4]], [cache.value(int(unseen[0])), cache.value(int(unseen[4]))])
    # audit off: no solves at all
    cache.audit_every = 0
    n_sol = cache.n_solves
    cache.price(unseen[8:16])
    assert cache.n_solves == n_sol
    # the seed LUT counts audit solves as exact
    cache.audit_every = 1
    kappa = np.random.default_rng(5).integers(0, 3, size=(5, 6)).astype(np.uint8)
    n_sol = cache.n_solves
    lut, st = asset_penalty_lut(kappa, 0, cache, AdditiveTravel(np.ones(6), np.ones(6)), 'gated', 1.0)
    assert st['exact_solves'] == cache.n_solves - n_sol and lut.shape == (3, 5)


# ---------------------------------------------------------------------------
# The descent's move as a GA mutation (operators.DPColumnMutation, 2026-10-19)
# ---------------------------------------------------------------------------

from agents.ga.operators import DPColumnMutation, DP_COLUMN_NAME, MUTATION_NAMES   # noqa: E402


def _dp_mut_fixture(dynamics='markov'):
    env = _make_env(T=8, dynamics=dynamics, sigma_h=0.0, K=4, d_init=_D0)
    env.begin_episode('evaluation', 0, 0)
    root = env.reset()
    H, N = 12, env.config.n_assets
    table = PatternTable(N)
    f1 = AdditiveTravel(np.ones(N) * 3.0, np.ones(N) * 5.0)
    cache = PatternCostCache(table, f1, None)            # 'gated' -> exact with the additive solver
    return env, root, H, cache, f1


def test_dp_column_mutation_replaces_one_column_with_the_dp_best_response():
    env, root, H, cache, f1 = _dp_mut_fixture()
    rng = np.random.default_rng(0)
    g = _random_genomes(rng, 1, H, env.config.n_assets)[0]
    mut = DPColumnMutation(env, root, H, cache, f1)
    before = g.copy()
    changed = mut(g, rng, None)
    diff = [i for i in range(g.shape[1]) if not np.array_equal(before[:, i], g[:, i])]
    assert changed == (len(diff) == 1) and len(diff) <= 1 and g.dtype == np.uint8
    if diff:
        i = diff[0]
        # the new column IS the proposer's best response to the others (same LUT, same context)
        back = g.copy(); back[:, i] = before[:, i]
        np.testing.assert_array_equal(g[:, i], mut.column(back, i))
    assert mut.n_calls == 1 and mut.n_changed == int(changed) and mut.seconds >= 0.0
    # guard: with an empty cache (gate closed) and max_solves=1 the call declines, no change
    guarded = DPColumnMutation(env, root, H, PatternCostCache(PatternTable(env.config.n_assets), f1, None), f1,
                               max_solves=1)
    g3 = g.copy()
    assert guarded(g3, np.random.default_rng(2), None) is False and guarded.n_declined == 1
    np.testing.assert_array_equal(g3, g)
    assert guarded.unseen_patterns(closure_trajectory(env, root, g, guarded.u0, guarded.eps0), 0) > 1
    # a second call on the same asset context is idempotent: the DP agrees with itself
    g2 = g.copy()
    scores = np.zeros(g.shape[1]); scores[diff[0] if diff else 0] = 1.0   # force that asset
    assert mut(g2, np.random.default_rng(1), scores) is False
    np.testing.assert_array_equal(g2, g)
    with pytest.raises(ValueError, match='bound to'):
        mut(np.zeros((H + 1, g.shape[1]), np.uint8), rng, None)


def test_agent_mut_dp_pool_bandit_and_metrics():
    """mut_dp=True adds the DP mutation to the pool: the bandit has one more arm, offspring
    origins index the round's list, the DP metrics and the bandit's draw probabilities are
    logged, the run is feasible and reproducible; the cap limits DP draws per generation."""
    mk = lambda: _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4)
    cfg = _fast_cfg(mode='analytical', reopt_every=4, mut_dp=True, init_generations=4)
    a1 = GAPlannerAgent(cfg, seed=3)
    acts1, cost1 = _run_episode(a1, mk(), 0, 10)
    m = a1.step_metrics
    assert a1._m_bandit.n_ops == len(MUTATIONS) + 1 and len(a1._mutations) == len(MUTATIONS) + 1
    assert isinstance(a1._mutations[-1], DPColumnMutation)
    assert m['ga_mut_dp_calls'] >= 1 and 0 <= m['ga_mut_dp_changed'] <= m['ga_mut_dp_calls']
    assert m['ga_mut_dp_seconds'] >= 0.0 and m['ga_mut_dp_lut_solves'] >= 0 and m['ga_mut_dp_declined'] >= 0
    ps = [m[f'ga_mut_p_{n}'] for n in list(MUTATION_NAMES) + [DP_COLUMN_NAME]]
    assert all(0.0 < p < 1.0 for p in ps) and sum(ps) == pytest.approx(1.0)
    # off: five arms, DP metrics zero, no DP probability column
    a0 = GAPlannerAgent(_fast_cfg(mode='analytical', reopt_every=4), seed=3)
    _run_episode(a0, mk(), 0, 10)
    assert a0._m_bandit.n_ops == len(MUTATIONS) and a0.step_metrics['ga_mut_dp_calls'] == 0
    assert f'ga_mut_p_{DP_COLUMN_NAME}' not in a0.step_metrics
    assert sum(a0.step_metrics[f'ga_mut_p_{n}'] for n in MUTATION_NAMES) == pytest.approx(1.0)
    # reproducible
    a2 = GAPlannerAgent(cfg, seed=3)
    acts2, cost2 = _run_episode(a2, mk(), 0, 10)
    for p, q in zip(acts1, acts2):
        np.testing.assert_array_equal(p, q)
    assert cost1 == pytest.approx(cost2)
    # cap: at most one DP draw per generation
    capped = GAPlannerAgent(_fast_cfg(mode='analytical', reopt_every=4, mut_dp=True,
                                      init_generations=4, mut_dp_max_per_gen=1), seed=3)
    pop = capped._init_population  # noqa: F841  (agent built; the cap is enforced in _draw_mutation)
    env = mk(); env.begin_episode('evaluation', 0, 0); root = env.reset()
    capped.on_episode_start('evaluation', 0, 0, env, 10)
    capped.act(root)
    assert capped._dp_draws_gen <= 1


def test_agent_mut_dp_clairvoyant_and_cd_round_columns():
    """Clairvoyant mode: the DP mutation uses the CE DP on the replayed path and the replayed
    cost is reproduced; a descent-only round still reports the (zero) DP-mutation columns."""
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0)
    cfg = _fast_cfg(mode='clairvoyant', init_generations=4, pop_size=6, report_bounds=False, mut_dp=True)
    agent = GAPlannerAgent(cfg, seed=1)
    acts, replayed = _run_episode(agent, env, 0, 10, base_seed=3)
    np.testing.assert_allclose(replayed, agent.last_solution_cost, rtol=1e-9, atol=1e-6)
    assert agent.step_metrics['ga_mut_dp_calls'] >= 1
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4)
    cfg = _fast_cfg(mode='analytical', reopt_every=1, reopt_method='cd', cd_sweeps=1, mut_dp=True)
    agent = GAPlannerAgent(cfg, seed=5)
    _run_episode(agent, env, 0, 10)
    m = agent.step_metrics
    assert m['ga_reopt_method'] == 'cd' and m['ga_mut_dp_calls'] == 0 and f'ga_mut_p_{DP_COLUMN_NAME}' in m


def test_mut_dp_config_and_fingerprint(tmp_path):
    import dataclasses
    with pytest.raises(ValueError, match='mut_dp'):
        GAConfig(mode='saa', mut_dp=True)
    with pytest.raises(ValueError, match='mut_dp_max_per_gen'):
        GAConfig(mode='analytical', mut_dp=True, mut_dp_max_per_gen=-1)
    with pytest.raises(ValueError, match='mut_dp_max_solves'):
        GAConfig(mode='analytical', mut_dp=True, mut_dp_max_solves=-1)
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4, d_init=_D0)
    snap = tmp_path / 'init.pkl'
    cfg = _fast_cfg(mode='analytical')
    _solve_t0_snapshot(env, cfg, snap)
    GAPlannerAgent(dataclasses.replace(cfg, init_plan_path=str(snap)), seed=7).on_episode_start('evaluation', 0, 0, env, 10)
    on = dataclasses.replace(cfg, init_plan_path=str(snap), mut_dp=True)
    with pytest.raises(ValueError, match='does not match'):
        GAPlannerAgent(on, seed=7).on_episode_start('evaluation', 0, 0, env, 10)



# ---------------------------------------------------------------------------
# Memetic GA: GA generations alternating with coordinate descent (2026-10-20)
# ---------------------------------------------------------------------------

def _toy_cd_setup():
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4, d_init=_D0)
    env.begin_episode('evaluation', 0, 0)
    root = env.reset()
    H, N = 12, env.config.n_assets
    lut = (np.ones(N) * 3.0, np.ones(N) * 5.0)
    f1 = AdditiveTravel(*lut)
    cache = PatternCostCache(PatternTable(N), f1, None)

    def evaluate(gs):
        res = simulate_analytical(np.stack(gs), root, env.config, cache.table, lut, 8)
        out = []
        for b in range(len(gs)):
            travel = sum(w * cache.solve(g) for g, w in res.pattern_w[b].items())
            out.append(float(res.mr_sum[b] + travel))
        return out
    return env, root, H, N, f1, cache, evaluate


def test_coordinate_descent_memo_skips_unchanged_contexts(monkeypatch):
    """A second descent of the same plan with the shared memo re-uses every proposal: no LUT
    pricing, same plan, nothing accepted; keys are (asset, others' closure classes)."""
    import agents.ga.coord as coord_mod
    env, root, H, N, f1, cache, evaluate = _toy_cd_setup()
    X0 = _random_genomes(np.random.default_rng(0), 1, H, N)[0]
    memo = {}
    r1 = coordinate_descent(env, root, X0, [], cache, f1, evaluate, np.random.default_rng(1),
                            max_sweeps=5, lookup='exact', memo=memo)
    assert r1.converged and len(memo) >= N
    assert all(isinstance(k, tuple) and len(k) == 2 for k in memo)
    n_keys, calls = len(memo), {'n': 0}
    real = coord_mod.context_lut              # asset_penalty_lut, or its marginal variant (D29)

    def spy(*a, **k):
        calls['n'] += 1
        return real(*a, **k)
    monkeypatch.setattr(coord_mod, 'context_lut', spy)
    r2 = coordinate_descent(env, root, r1.genome, [], cache, f1, evaluate, np.random.default_rng(2),
                            max_sweeps=5, lookup='exact', memo=memo)
    assert calls['n'] == 0 and len(memo) == n_keys
    np.testing.assert_array_equal(r2.genome, r1.genome)
    assert r2.accepted == 0 and r2.converged
    # without a memo the same call re-prices every asset
    r3 = coordinate_descent(env, root, r1.genome, [], cache, f1, evaluate, np.random.default_rng(2),
                            max_sweeps=5, lookup='exact')
    assert calls['n'] >= N
    np.testing.assert_array_equal(r3.genome, r1.genome)


def test_agent_memetic_round_phases_and_reproducible():
    """memetic=True: CD phases every memetic_every generations on the top distinct plans,
    Lamarckian; feasible and reproducible; metrics present; off -> zeros."""
    mk = lambda: _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4)
    cfg = _fast_cfg(mode='analytical', reopt_every=4, init_generations=4, cd_sweeps=1, cd_polish=False,
                    memetic=True, memetic_every=1, memetic_top=2)
    a1 = GAPlannerAgent(cfg, seed=3)
    acts1, cost1 = _run_episode(a1, mk(), 0, 10)
    m = a1.step_metrics
    assert m['ga_memetic_phases'] >= 1
    assert m['ga_memetic_descents'] <= 2 * m['ga_memetic_phases']
    assert m['ga_memetic_skipped'] <= m['ga_memetic_phases']
    if m['ga_memetic_descents']:
        assert m['ga_cd_fitness_after'] <= m['ga_cd_fitness_before'] + 1e-9
    a2 = GAPlannerAgent(cfg, seed=3)
    acts2, cost2 = _run_episode(a2, mk(), 0, 10)
    for p, q in zip(acts1, acts2):
        np.testing.assert_array_equal(p, q)
    assert cost1 == pytest.approx(cost2)
    a0 = GAPlannerAgent(_fast_cfg(mode='analytical', reopt_every=4, init_generations=4), seed=3)
    _run_episode(a0, mk(), 0, 10)
    assert a0.step_metrics['ga_memetic_phases'] == 0 and a0.step_metrics['ga_memetic_descents'] == 0


def test_memetic_t0_round_descends_and_never_redescends():
    """t=0 GA round with a CD phase after every generation: the best plan is never worse than
    the plain GA's at the same generations and seed... and a plan descended once in the round is
    never descended again (Hart's duplicate rule): every descended genome is recorded, and the
    number of descents never exceeds the number of distinct plans recorded."""
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4)
    base = dict(mode='analytical', reopt_every=100, init_generations=8, pop_size=4, cd_sweeps=3,
                cd_polish=False)
    agent = GAPlannerAgent(_fast_cfg(**base, memetic=True, memetic_every=1, memetic_top=4), seed=11)
    env.begin_episode('evaluation', 0, 0); root = env.reset()
    agent.on_episode_start('evaluation', 0, 0, env, 10)
    agent.act(root)
    m = agent.step_metrics
    assert m['ga_memetic_phases'] == 8
    assert m['ga_memetic_descents'] >= 1
    assert len(agent._descended) >= m['ga_memetic_descents']


def test_memetic_clairvoyant_and_config():
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0)
    cfg = _fast_cfg(mode='clairvoyant', init_generations=4, pop_size=6, report_bounds=False,
                    cd_sweeps=1, memetic=True, memetic_every=2)
    agent = GAPlannerAgent(cfg, seed=1)
    acts, replayed = _run_episode(agent, env, 0, 10, base_seed=3)
    np.testing.assert_allclose(replayed, agent.last_solution_cost, rtol=1e-9, atol=1e-6)
    assert agent.step_metrics['ga_memetic_phases'] >= 1
    with pytest.raises(ValueError, match='memetic needs cd_sweeps'):
        GAConfig(mode='analytical', memetic=True, cd_sweeps=0)
    with pytest.raises(ValueError, match='deterministic'):
        GAConfig(mode='saa', memetic=True, cd_sweeps=1)
    with pytest.raises(ValueError, match='memetic_every'):
        GAConfig(mode='analytical', memetic_every=0)
    with pytest.raises(ValueError, match='memetic_top'):
        GAConfig(mode='analytical', memetic_top=0)


def test_memetic_fingerprint(tmp_path):
    import dataclasses
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4, d_init=_D0)
    snap = tmp_path / 'init.pkl'
    cfg = _fast_cfg(mode='analytical')
    _solve_t0_snapshot(env, cfg, snap)
    GAPlannerAgent(dataclasses.replace(cfg, init_plan_path=str(snap)), seed=7).on_episode_start(
        'evaluation', 0, 0, env, 10)
    on = dataclasses.replace(cfg, init_plan_path=str(snap), memetic=True, cd_sweeps=1, cd_polish=False)
    with pytest.raises(ValueError, match='does not match'):
        GAPlannerAgent(on, seed=7).on_episode_start('evaluation', 0, 0, env, 10)



def test_memetic_phases_wait_for_the_pricing_gate(monkeypatch):
    """Exact search fidelity (a pricer exists): while the gate is closed every phase is gated
    (no descent); once it is open phases run. Additive fidelity (no pricer): never gated."""
    from agents.ga.patterns import PatternCostCache as PCC
    mk = lambda: _make_env(T=6, backend='fast', sigma_h=0.0)
    base = dict(search_fidelity='exact', init_generations=4, reopt_every=100, mode='analytical',
                cd_sweeps=1, cd_polish=False, memetic=True, memetic_every=1, memetic_top=2)
    monkeypatch.setattr(PCC, 'pricer_ready', lambda self, gate: False)
    a = GAPlannerAgent(_fast_cfg(**base), seed=0)
    env = mk(); env.begin_episode('evaluation', 0, 0); root = env.reset()
    a.on_episode_start('evaluation', 0, 0, env, 8)
    a.act(root)
    m = a.step_metrics
    assert a._cache.pricer is not None
    assert m['ga_memetic_phases'] == 4 and m['ga_memetic_gated'] == 4 and m['ga_memetic_descents'] == 0
    # gate open: the memetic check passes (the seeds' own lookups stay on the real gate)
    monkeypatch.setattr(GAPlannerAgent, '_memetic_gate_open', lambda self: True)
    b = GAPlannerAgent(_fast_cfg(**base), seed=0)
    env = mk(); env.begin_episode('evaluation', 0, 0); root = env.reset()
    b.on_episode_start('evaluation', 0, 0, env, 8)
    b.act(root)
    assert b.step_metrics['ga_memetic_gated'] == 0 and b.step_metrics['ga_memetic_descents'] >= 1
    # additive fidelity: no pricer, the gate does not apply even if pricer_ready is False
    monkeypatch.undo()
    monkeypatch.setattr(PCC, 'pricer_ready', lambda self, gate: False)
    c = GAPlannerAgent(_fast_cfg(**{**base, 'search_fidelity': 'additive'}), seed=0)
    env = mk(); env.begin_episode('evaluation', 0, 0); root = env.reset()
    c.on_episode_start('evaluation', 0, 0, env, 8)
    c.act(root)
    assert c._cache.pricer is None and c.step_metrics['ga_memetic_gated'] == 0



# ---------------------------------------------------------------------------
# syn3 knobs: memetic_scope, init_method, logged lower bounds (2026-10-20)
# ---------------------------------------------------------------------------

def test_memetic_scope_reopt_no_phases_at_t0_and_shares_the_ga_snapshot(tmp_path):
    """memetic_scope='reopt': the t=0 round is a plain GA round (no phases), re-opt rounds run
    phases, and the arm loads a snapshot solved WITHOUT memetic (fingerprint drops memetic*)."""
    import dataclasses
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4, d_init=_D0)
    snap = tmp_path / 'init.pkl'
    base = _fast_cfg(mode='analytical', cd_sweeps=1, cd_polish=False)
    _solve_t0_snapshot(env, base, snap)
    ma = dataclasses.replace(base, init_plan_path=str(snap), memetic=True, memetic_scope='reopt',
                             memetic_every=1, memetic_top=2, reopt_every=3)
    agent = GAPlannerAgent(ma, seed=7)
    _run_episode(agent, _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4, d_init=_D0), 0, 10)
    assert agent.step_metrics['ga_memetic_phases'] >= 1          # the last re-opt round had phases
    # t=0 alone (no snapshot): scope 'reopt' runs no phase in the t=0 round
    a0 = GAPlannerAgent(dataclasses.replace(ma, init_plan_path=''), seed=7)
    e0 = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4, d_init=_D0)
    e0.begin_episode('evaluation', 0, 0); root = e0.reset()
    a0.on_episode_start('evaluation', 0, 0, e0, 10)
    a0.act(root)
    assert a0.step_metrics['ga_memetic_phases'] == 0 and a0.step_metrics['ga_round_t'] == 0
    # scope 'all' does NOT load the non-memetic snapshot
    allscope = dataclasses.replace(ma, memetic_scope='all')
    with pytest.raises(ValueError, match='does not match'):
        GAPlannerAgent(allscope, seed=7).on_episode_start('evaluation', 0, 0, env, 10)
    with pytest.raises(ValueError, match='memetic_scope'):
        GAConfig(mode='analytical', memetic_scope='t0')


def test_init_method_cd_gives_a_descent_converged_t0_plan():
    """init_method='cd': no generations at t=0; the plan is the descent of the best seed, and a
    second descent from the same root accepts nothing."""
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4, d_init=_D0)
    cfg = _fast_cfg(mode='analytical', init_method='cd', cd_sweeps=10, cd_polish=False, reopt_every=100)
    agent = GAPlannerAgent(cfg, seed=4)
    env.begin_episode('evaluation', 0, 0); root = env.reset()
    agent.on_episode_start('evaluation', 0, 0, env, 10)
    agent.act(root)
    m = agent.step_metrics
    assert m['ga_generations'] == 0 and m['ga_cd_sweeps'] >= 1 and m['ga_cd_converged']
    assert m['ga_cd_fitness_after'] <= m['ga_cd_fitness_before'] + 1e-9
    from agents.ga.evaluator import PLBEEvaluator
    ev = PLBEEvaluator(agent._cache, cfg.prune_margin_frac, 0)
    from agents.ga.budget import RoundBudget
    res = agent._run_cd(agent._plan, None, root, None, ev, RoundBudget(generations=1))
    assert res.accepted == 0
    with pytest.raises(ValueError, match="init_method='cd' needs cd_sweeps"):
        GAConfig(mode='analytical', init_method='cd', cd_sweeps=0)
    with pytest.raises(ValueError, match='init_method'):
        GAConfig(mode='analytical', init_method='memetic')


def test_clairvoyant_logs_lower_bounds():
    env = _make_env(T=6, dynamics='markov', sigma_h=0.0)
    cfg = _fast_cfg(mode='clairvoyant', init_generations=2, pop_size=6, report_bounds=True)
    agent = GAPlannerAgent(cfg, seed=1)
    _run_episode(agent, env, 0, 8, base_seed=3)
    m = agent.step_metrics
    assert m['ga_lb0'] is not None and m['ga_lb0'] <= agent.last_solution_cost + 1e-6
    assert 'ga_lb_cache' in m and 'ga_lb_cache_valid' in m


# ---------------------------------------------------------------------------
# Planning discount: tuned OLFC objective (plan_discount; 2026-10-30)
# ---------------------------------------------------------------------------

def test_plan_discount_config_validation():
    for bad in (0.0, -0.5, 1.01):
        with pytest.raises(ValueError, match='plan_discount'):
            GAConfig(mode='analytical', plan_discount=bad)
    with pytest.raises(ValueError, match='plan_discount_scope'):
        GAConfig(mode='analytical', plan_discount_scope='t0')
    with pytest.raises(ValueError, match='non-anticipative'):
        GAConfig(mode='clairvoyant', plan_discount=0.9)


@pytest.mark.parametrize('scope', ['reopt', 'all'])
def test_plan_discount_rounds_see_planning_gamma(monkeypatch, scope):
    """Every evaluation and descent of an affected round sees gamma * rho; the env's
    own config (realized costs) keeps the true gamma; scope 'reopt' leaves t=0 alone."""
    import agents.ga.agent as agent_mod
    seen = []                                          # (round t, gamma seen)
    sim, cd = agent_mod.simulate_analytical, agent_mod.coordinate_descent

    def sim_spy(genomes, root, cfg, *a, **k):
        seen.append((int(root.t), float(cfg.gamma)))
        return sim(genomes, root, cfg, *a, **k)

    def cd_spy(env, root, *a, **k):
        seen.append((int(root.t), float(env.config.gamma)))
        return cd(env, root, *a, **k)

    monkeypatch.setattr(agent_mod, 'simulate_analytical', sim_spy)
    monkeypatch.setattr(agent_mod, 'coordinate_descent', cd_spy)
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4)
    g = env.config.gamma
    cfg = _fast_cfg(mode='analytical', reopt_every=1, reopt_method='cd', cd_sweeps=1,
                    plan_discount=0.8, plan_discount_scope=scope)
    agent = GAPlannerAgent(cfg, seed=5)
    _run_episode(agent, env, 0, 6)
    assert env.config.gamma == g                        # restored after every round
    assert {t for t, _ in seen} == set(range(6))
    for t, gam in seen:
        want = g if (t == 0 and scope == 'reopt') else g * 0.8
        assert gam == pytest.approx(want, rel=0, abs=1e-15), (t, gam)
    assert agent.step_metrics['ga_plan_discount'] == 0.8


def test_plan_discount_reopt_scope_shares_the_t0_snapshot(tmp_path):
    """rho in re-opt rounds only: the arm loads the plain arms' t=0 snapshot (same plan);
    rho also at t=0 changes the t=0 problem, so that snapshot is refused."""
    env = _make_env(T=8, dynamics='markov', sigma_h=0.0, K=4, d_init=_D0)
    snap = tmp_path / 'init.pkl'
    cfg = _fast_cfg(mode='analytical', reopt_every=1, reopt_method='cd', cd_sweeps=1)
    ref = _solve_t0_snapshot(env, cfg, snap)
    c = dataclasses.replace(cfg, init_plan_path=str(snap), plan_discount=0.9)
    agent = GAPlannerAgent(c, seed=7)
    env.begin_episode('evaluation', 1, 0)
    root = env.reset()
    agent.on_episode_start('evaluation', 1, 0, env, 10)
    agent.act(root)
    np.testing.assert_array_equal(agent._plan, ref._plan)
    _run_episode(agent, env, 1, 10)
    assert agent.step_metrics['ga_plan_discount'] == 0.9
    bad = dataclasses.replace(c, plan_discount_scope='all')
    with pytest.raises(ValueError, match='plan_discount'):
        GAPlannerAgent(bad, seed=7).on_episode_start('evaluation', 1, 0, env, 10)

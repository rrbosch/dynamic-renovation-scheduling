"""Clairvoyant baseline under the markov degradation model (Exp-3 twins).

Before 2026-09-08 ``agents/clairvoyant.py`` planned against Gamma dynamics only;
on the markov instances its "floor" came out ABOVE the learned policies. These
tests pin the markov-aware version:

  * ``_asset_step`` reproduces ``env.step`` per-asset state + (maint+risk) cost
    exactly for uniform and escalating hazards, with repairs (off-grid conditions)
    and both renovation modes (deterministic drift when every sigma_h == 0, the
    geometric completion draw otherwise);
  * ``perasset_dp`` is EXACT on the markov grid: its reported value equals the
    exact per-asset cost of its own plan, and it matches brute force on short
    horizons;
  * the joint solver is a valid floor on a small markov env: clairvoyant cost
    <= do-nothing and <= a reactive heuristic on the same realization, and the
    returned plan replays through ``env.step`` to the reported cost.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from env.mdp import InfraEnv, EnvConfig
from env.network import load_sioux_falls
from env.tap import make_tap
from agents.heuristics import ReactiveAgent, DoNothingAgent
from agents.clairvoyant import (
    ClairvoyantAgent, _asset_params, _asset_step, _markov_grid, asset_plan_cost,
    perasset_dp, replay_episode_noise, simulate_intended, solve_clairvoyant,
)


def _markov_env(n_assets=1, hazard='escalating', K=4, sigma_h=0.0, T=16, seed=4,
                d_init=None, e_fail=4.0):
    network = load_sioux_falls(n_assets=n_assets)
    n = network.n_assets
    if d_init is None:
        d_init = np.round(np.linspace(0.25, 0.75, n) * K) / K
    cfg = EnvConfig(
        n_assets=n, gamma=0.97, mu_h=np.full(n, 1.5), sigma_h=np.full(n, sigma_h),
        delta_repair=0.1, alpha0=np.full(n, 1.0), beta=np.full(n, e_fail),  # e_fail = beta/alpha0
        c_ren=np.full(n, 1e7), c_rep=np.full(n, 5e6), asset_lengths_m=np.full(n, 200.0),
        risk_base=1e4, T=T, d_init=np.asarray(d_init, dtype=float),
        restrict_degrad_multiplier=0.9, eta_load=0.5,
        dynamics='markov', markov_n_states=K, markov_hazard=hazard,
    )
    return InfraEnv(network, make_tap(network, backend='null'), cfg, rng_seed=seed)


def _params(hazard='escalating', K=4, geometric=False, allow_repair=True):
    return dict(alpha0=1.0, beta=4.0, mu_h=1.5, sigma_h=(0.3 if geometric else 0.0),
                delta=0.1, dt=0.5, d_fail=1.0, eta_ren=0.05, eta_load=0.5, f=0.9,
                c_ren=1e7, c_rep=4e6, L=200.0, risk_base=1e4,
                allow_repair=allow_repair, allow_restrict=True,
                dynamics='markov', K=K, hazard=hazard, geometric_ren=geometric)


# ---------------------------------------------------------------------------
# _asset_step vs env
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("hazard,sigma_h", [('escalating', 0.0), ('uniform', 0.0),
                                            ('escalating', 0.3), ('uniform', 0.3)])
def test_asset_step_matches_env_markov(hazard, sigma_h):
    env = _markov_env(hazard=hazard, sigma_h=sigma_h, d_init=[0.5])
    cfg = env.config
    n = cfg.n_assets
    H = 16
    rng = np.random.default_rng(1)
    plan = rng.integers(0, 4, size=(H, n))
    plan[0, 0] = InfraEnv.ACTION_REPAIR          # force an off-grid condition early

    env.begin_episode("evaluation", 0, 4)
    state = env.reset()
    env_costs, env_states, env_actions = [], [], []
    for t in range(H):
        feas = env.feasible_actions(state)
        a = np.where(feas[np.arange(n), plan[t]], plan[t], 0)
        ns, _, _ = env.step(state, a)
        _, c_maint, c_risk = env.last_cost_breakdown
        env_costs.append(c_maint + c_risk)
        env_states.append((ns.d[0], ns.h[0], ns.ell[0], ns.r[0], ns.n_fail[0]))
        env_actions.append(int(a[0]))
        state = ns

    u, eps, d0 = replay_episode_noise(env, "evaluation", 0, 4, H)
    p = _asset_params(cfg, 0)
    assert p['dynamics'] == 'markov' and p['hazard'] == hazard
    assert p['geometric_ren'] == (sigma_h > 0)
    st = (float(d0[0]), 0.0, 0.0, 0.0, 0.0)
    for t in range(H):
        a_exec, _, pa, st = _asset_step(p, st, int(plan[t, 0]), u[t, 0], eps[t, 0])
        assert a_exec == env_actions[t]
        assert pa == pytest.approx(env_costs[t], rel=1e-9, abs=1e-3)
        assert np.allclose(st, env_states[t], atol=1e-12), (t, st, env_states[t])
    # the trajectory actually left the 1/K grid (repair) and advanced afterwards
    ds = np.array([s[0] for s in env_states])
    assert np.any(np.abs(ds * cfg.markov_n_states - np.round(ds * cfg.markov_n_states)) > 1e-6)


# ---------------------------------------------------------------------------
# DP exactness on the markov grid
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d0", [0.5, 0.62])
def test_markov_grid_is_closed_under_dynamics(d0):
    """Every advance stays on the grid; every state reachable with the repair
    latch clear (advance closure of the 1/K grid + d0) has its repair image on
    the grid (one repair per renovation cycle)."""
    p = _params()
    g = _markov_grid(p, d0)
    step = 1.0 / p['K']
    on = lambda v: np.min(np.abs(g - v)) < 1e-9
    assert on(0.0) and on(1.0) and on(d0)
    assert np.all(np.diff(g) > 0)
    for x in g:
        y = min(1.0, x + step)
        assert on(1.0 if y >= 1.0 - 1e-9 else y)              # advance stays on grid
    # repair-latch-clear states: advance closure of the base points
    s0 = {float(k) / p['K'] for k in range(p['K'] + 1)} | {d0}
    frontier = set(s0)
    while frontier:
        nxt = set()
        for x in frontier:
            y = min(1.0, x + step)
            y = 1.0 if y >= 1.0 - 1e-9 else y
            if all(abs(y - z) > 1e-9 for z in s0):
                nxt.add(y)
        s0 |= nxt
        frontier = nxt
    for x in s0:
        assert on(max(0.0, x - p['delta']))                     # repair image on grid
    assert len(g) <= 2 * len(s0) + 2


@pytest.mark.parametrize("hazard,geometric", [('escalating', False), ('uniform', False),
                                              ('escalating', True)])
def test_dp_value_equals_exact_plan_cost_markov(hazard, geometric):
    """No grid slack on markov: the DP's own value equals the exact cost of its plan."""
    H, gamma = 40, 0.97
    p = _params(hazard=hazard, geometric=geometric)
    rng = np.random.default_rng(7)
    u = rng.uniform(0, 1, H)
    eps = rng.standard_normal(H)
    plan, v = perasset_dp(p, 0.5, u, eps, H, gamma, return_value=True)
    assert v == pytest.approx(asset_plan_cost(p, 0.5, plan, u, eps, gamma), rel=1e-9, abs=1e-3)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dp_matches_bruteforce_markov(seed):
    H, gamma = 7, 0.97
    p = _params()
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 1, H)
    eps = rng.standard_normal(H)
    d0 = 0.5
    best = min(asset_plan_cost(p, d0, np.array(seq), u, eps, gamma)
               for seq in itertools.product(range(4), repeat=H))
    plan = perasset_dp(p, d0, u, eps, H, gamma, nf_max=12)
    dp_cost = asset_plan_cost(p, d0, plan, u, eps, gamma)
    assert dp_cost == pytest.approx(best, rel=1e-9, abs=1e-3)   # exact, not just near


def test_dp_beats_donothing_markov():
    H, gamma = 40, 0.97
    p = _params()
    rng = np.random.default_rng(5)
    u = rng.uniform(0, 1, H)
    eps = rng.standard_normal(H)
    plan = perasset_dp(p, 0.75, u, eps, H, gamma)
    assert asset_plan_cost(p, 0.75, plan, u, eps, gamma) < \
        asset_plan_cost(p, 0.75, np.zeros(H, int), u, eps, gamma)


# ---------------------------------------------------------------------------
# Joint solver on a small markov env: floor property + faithful replay
# ---------------------------------------------------------------------------

def _run_agent_cost(env, agent, seed, ep, horizon, use_hook=False):
    env.begin_episode("evaluation", ep, seed)
    state = env.reset()
    if use_hook:
        agent.on_episode_start("evaluation", ep, seed, env, horizon)
    gamma = env.config.gamma
    total = 0.0
    for t in range(horizon):
        a = np.asarray(agent.act(state), dtype=int)
        state, cost, _ = env.step(state, a)
        total += (gamma ** t) * cost
    return total


@pytest.mark.parametrize("sigma_h", [0.0, 0.3])
def test_clairvoyant_is_floor_on_markov_env(sigma_h):
    env = _markov_env(n_assets=4, sigma_h=sigma_h, T=14, seed=3)
    H = env.config.T + 2
    seed, ep = 3, 0
    u, eps, d0 = replay_episode_noise(env, "evaluation", ep, seed, H)
    cost, executed, bounds = solve_clairvoyant(env, u, eps, d0, H)
    assert np.isfinite(cost)
    assert bounds['bcd_converged'] and bounds['lb'] <= cost + 1e-6
    dn = _run_agent_cost(env, DoNothingAgent(env.config), seed, ep, H)
    re = _run_agent_cost(env, ReactiveAgent(threshold=0.7, env_config=env.config), seed, ep, H)
    assert cost <= dn + 1e-6 and cost <= re + 1e-6
    # replay through env.step reproduces the reported cost
    agent = ClairvoyantAgent(use_dp=True)
    replayed = _run_agent_cost(env, agent, seed, ep, H, use_hook=True)
    assert replayed == pytest.approx(cost, rel=1e-9, abs=1e-3)
    assert agent.last_solution_cost == pytest.approx(cost)


def test_simulate_intended_matches_env_step_markov():
    env = _markov_env(n_assets=3, sigma_h=0.3, T=12, seed=8)
    H = env.config.T + 2
    u, eps, d0 = replay_episode_noise(env, "evaluation", 1, 8, H)
    rng = np.random.default_rng(2)
    plan = rng.integers(0, 4, size=(H, env.config.n_assets))
    total, executed = simulate_intended(env, u, eps, d0, plan, H)
    env.begin_episode("evaluation", 1, 8)
    state = env.reset()
    gamma = env.config.gamma
    ref = 0.0
    for t in range(H):
        state, cost, _ = env.step(state, executed[t])
        ref += (gamma ** t) * cost
    assert total == pytest.approx(ref, rel=1e-9, abs=1e-3)

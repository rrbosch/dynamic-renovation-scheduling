"""Information-relaxation dual bound (agents/ga/info_relax.py + the penalty hook in
agents/clairvoyant.py).

  * the penalty has conditional mean zero under the env's OWN degradation steps
    (gamma_step / markov_degrade_step), for every free action, so the bound is
    valid (Brown, Smith & Sun 2010);
  * with an exact value function (a Markov asset whose reachable states are cell
    edges) the penalised perfect-information value equals the stochastic optimum on
    EVERY path — the zero-variance property of the ideal penalty;
  * lam = 0 and penalty=None leave perasset_dp and solve_clairvoyant bit-identical.
"""
from __future__ import annotations

import numpy as np
import pytest

from env.degradation import gamma_step, markov_degrade_step
from agents.clairvoyant import (asset_plan_cost, perasset_dp, replay_episode_noise,
                                simulate_intended, solve_clairvoyant)
from agents.ga.info_relax import Penalty, build_penalties, expected_perasset_dp

GAMMA = 0.985


def _gamma_params(d_fail=0.8, allow_repair=True):
    return dict(alpha0=0.8, beta=11.2, mu_h=1.0, sigma_h=0.0, delta=0.15, dt=0.5,
                d_fail=d_fail, eta_ren=0.05, eta_load=0.5, f=0.6, c_ren=1e7, c_rep=2e6,
                L=200.0, risk_base=2e4, allow_repair=allow_repair, allow_restrict=True,
                dynamics='gamma_wiener', K=10, hazard='uniform', ratio=1.0,
                geometric_ren=False)


def _markov_params(K=4, allow_repair=True, d_fail=1.0):
    return dict(alpha0=1.0, beta=4.0, mu_h=1.5, sigma_h=0.0, delta=0.1, dt=0.5,
                d_fail=d_fail, eta_ren=0.05, eta_load=0.5, f=0.6, c_ren=1e7, c_rep=4e6,
                L=200.0, risk_base=1e5, allow_repair=allow_repair, allow_restrict=True,
                dynamics='markov', K=K, hazard='geometric', ratio=8.0, geometric_ren=False)


def _env_next(p, d_post, ell_post, u):
    n = u.size
    one = np.ones(n)
    if p['dynamics'] == 'markov':
        return markov_degrade_step(np.full(n, d_post), p['alpha0'] * one, p['beta'] * one,
                                   np.full(n, ell_post), p['dt'], u, p['f'],
                                   n_states=p['K'], hazard=p['hazard'],
                                   hazard_ratio=p['ratio'])
    return gamma_step(np.full(n, d_post), p['alpha0'] * one, p['beta'] * one,
                      np.full(n, ell_post), p['dt'], u, p['f'])


@pytest.mark.parametrize("family", ['gamma', 'markov'])
def test_penalty_zero_mean_under_env_dynamics(family):
    p = _gamma_params() if family == 'gamma' else _markov_params(K=5, d_fail=0.8)
    H = 30
    edges, W = expected_perasset_dp(p, H, GAMMA, n_grid=64)
    pen = Penalty(p, edges, W, GAMMA, lam=1.0)
    rng = np.random.default_rng(7)
    nf = np.array([0, 3])
    t = 4
    # post-decision states: on/off grid, below/at/above d_fail, both latches
    for d_post in (0.0, 0.33, 0.6, 0.79, 0.8, 0.95):
        for ell in (0.0, 1.0):
            for r in (0.0, 1.0):
                vals = []
                for _ in range(40):
                    u = rng.random(2500)
                    d_next = _env_next(p, d_post, ell, u)
                    vals.append(pen(t, np.full(u.size, d_post), ell, r, d_next, nf))
                z = np.concatenate(vals)                       # (n, NF)
                scale = pen.gamma ** (t + 1) * max(1.0, np.abs(W[t + 1]).max())
                se = z.std(axis=0) / np.sqrt(z.shape[0]) + 1e-12 * scale
                assert np.all(np.abs(z.mean(axis=0)) < 4.5 * se), (d_post, ell, r)


@pytest.mark.parametrize("family", ['gamma', 'markov'])
def test_next_probs_are_distributions(family):
    p = _gamma_params() if family == 'gamma' else _markov_params(K=5)
    edges, W = expected_perasset_dp(p, 6, GAMMA, n_grid=32)
    pen = Penalty(p, edges, W, GAMMA)
    for ell in (0.0, 1.0):
        P = pen.next_probs(np.linspace(0, 1, 23), ell)
        assert np.all(P >= -1e-15)
        assert np.allclose(P.sum(axis=1), 1.0, atol=1e-12)


def test_ideal_penalty_is_tight_on_every_path():
    """No repair (so every reachable condition is a k/K cell edge): the cell DP is the
    exact stochastic DP, V̂ = V*, and the penalised PI value is V*(x0) pathwise."""
    p = _markov_params(K=4, allow_repair=False)
    H = 24
    edges, W = expected_perasset_dp(p, H, GAMMA, n_grid=16)
    pen = Penalty(p, edges, W, GAMMA, lam=1.0)
    rng = np.random.default_rng(3)
    for d0 in (0.0, 0.25, 0.75):
        v_star = W[0, pen.bin_of(d0), 0, 0, 0]
        pis = []
        for _ in range(12):
            u = rng.random(H)
            eps = rng.standard_normal(H)
            plan, v_ir = perasset_dp(p, d0, u, eps, H, GAMMA, penalty=pen, return_value=True)
            assert v_ir == pytest.approx(v_star, rel=1e-9)
            exact = asset_plan_cost(p, d0, plan, u, eps, GAMMA, penalty=pen)
            assert exact == pytest.approx(v_star, rel=1e-9)
        for _ in range(300):                                     # PI ≤ V* in expectation
            u, eps = rng.random(H), rng.standard_normal(H)
            pis.append(perasset_dp(p, d0, u, eps, H, GAMMA, return_value=True)[1])
        # (here information is worth little, PI ≈ V*: only the inequality is tested)
        assert np.mean(pis) <= v_star + 3 * np.std(pis) / np.sqrt(len(pis))


@pytest.mark.parametrize("family", ['gamma', 'markov'])
def test_lambda_zero_is_bit_identical(family):
    p = _gamma_params() if family == 'gamma' else _markov_params(K=5)
    H = 20
    edges, W = expected_perasset_dp(p, H, GAMMA, n_grid=32)
    pen0 = Penalty(p, edges, W, GAMMA, lam=0.0)
    rng = np.random.default_rng(11)
    u, eps = rng.random(H), rng.standard_normal(H)
    a_plain, v_plain = perasset_dp(p, 0.3, u, eps, H, GAMMA, return_value=True)
    a_pen, v_pen = perasset_dp(p, 0.3, u, eps, H, GAMMA, return_value=True, penalty=pen0)
    assert np.array_equal(a_plain, a_pen) and v_plain == v_pen
    assert (asset_plan_cost(p, 0.3, a_plain, u, eps, GAMMA)
            == asset_plan_cost(p, 0.3, a_plain, u, eps, GAMMA, penalty=pen0))


def test_gamma_penalty_reduces_pathwise_spread():
    """A good (not exact) V̂ on Gamma: the penalised PI values concentrate around the
    stochastic optimum, far tighter than the plain PI values."""
    p = _gamma_params()
    H = 40
    edges, W = expected_perasset_dp(p, H, GAMMA, n_grid=128)
    pen = Penalty(p, edges, W, GAMMA, lam=1.0)
    rng = np.random.default_rng(5)
    d0 = 0.2
    v_star = W[0, pen.bin_of(d0), 0, 0, 0]
    pi, ir = [], []
    for _ in range(40):
        u, eps = rng.random(H), rng.standard_normal(H)
        a, _ = perasset_dp(p, d0, u, eps, H, GAMMA, return_value=True)
        pi.append(asset_plan_cost(p, d0, a, u, eps, GAMMA))
        a, _ = perasset_dp(p, d0, u, eps, H, GAMMA, return_value=True, penalty=pen)
        ir.append(asset_plan_cost(p, d0, a, u, eps, GAMMA, penalty=pen))
    pi, ir = np.array(pi), np.array(ir)
    assert ir.std() < 0.5 * pi.std()
    # the cell DP (V̂) and the snapped inner grid are both approximate on Gamma
    assert np.mean(pi) <= np.mean(ir) <= v_star * 1.05


# ---------------------------------------------------------------------------
# joint solver
# ---------------------------------------------------------------------------

def _small_env(dynamics='markov'):
    from env.mdp import InfraEnv, EnvConfig
    from env.network import load_sioux_falls
    from env.tap import make_tap
    network = load_sioux_falls(n_assets=3)
    n = network.n_assets
    kw = dict(dynamics='markov', markov_n_states=5, markov_hazard='geometric',
              markov_hazard_ratio=8.0) if dynamics == 'markov' else {}
    cfg = EnvConfig(
        n_assets=n, gamma=GAMMA, mu_h=np.full(n, 1.5), sigma_h=np.zeros(n),
        delta_repair=0.1, alpha0=np.full(n, 1.0), beta=np.full(n, 4.0),
        c_ren=np.full(n, 1e7), c_rep=np.full(n, 4e6), asset_lengths_m=np.full(n, 200.0),
        risk_base=1e5, T=12, d_init=np.array([0.2, 0.4, 0.6]),
        restrict_degrad_multiplier=0.6, eta_load=0.5, **kw)
    return InfraEnv(network, make_tap(network, backend='null'), cfg, rng_seed=1)


@pytest.mark.parametrize("dynamics", ['markov', 'gamma_wiener'])
def test_solve_clairvoyant_penalised(dynamics):
    env = _small_env(dynamics)
    H = 20
    u, eps, d0 = replay_episode_noise(env, "evaluation", 0, 42, H)
    ub, ex, b = solve_clairvoyant(env, u, eps, d0, H)
    pen0 = build_penalties(env, H, 'netfree', lam=0.0, n_grid=32)
    ub0, ex0, b0 = solve_clairvoyant(env, u, eps, d0, H, penalties=pen0)
    assert ub0 == ub and np.array_equal(ex0, ex)
    assert b0['ir_inner'] == pytest.approx(ub) and b0['ir_penalty'] == 0.0
    pen = build_penalties(env, H, 'travel', lam=1.0, n_grid=32)
    ub1, ex1, b1 = solve_clairvoyant(env, u, eps, d0, H, penalties=pen)
    # the returned cost is the plan's exact unpenalised cost; ir_inner adds the penalty
    assert simulate_intended(env, u, eps, d0, ex1, H)[0] == pytest.approx(ub1)
    assert b1['ir_inner'] == pytest.approx(ub1 + b1['ir_penalty'])
    assert ub1 >= ub - 1e-6 * abs(ub)            # the PI plan is optimal for c alone


def test_agent_config_path_logs_ir_metrics():
    from experiments.configs import AgentConfig, _build_agent
    env = _small_env('markov')
    spec = {'agent_type': 'clairvoyant',
            'extra': {'use_dp': True, 'n_grid': 32, 'ir_penalty': 'travel', 'ir_lambda': 0.5}}
    agent = _build_agent(AgentConfig.from_dict(spec), env, 0)
    agent.on_episode_start('evaluation', 0, 42, env, 20)
    m = agent.step_metrics
    assert m['ir_lambda'] == 0.5
    assert m['ir_inner'] == pytest.approx(m['clairvoyant_cost'] + m['ir_penalty'])


@pytest.mark.parametrize("dynamics", ['markov', 'gamma_wiener'])
def test_multistart_inner_never_worse_than_single_start_or_pi_plan(dynamics):
    """2026-11-03: the penalised inner solve also runs BCD from the plain PI plan and every other start.
    ir_inner <= the single-start value (logged as ir_inner_single) and <= the PI plan's cost + penalty."""
    from agents.clairvoyant import _penalty_total
    env = _small_env(dynamics)
    H = 20
    u, eps, d0 = replay_episode_noise(env, "evaluation", 0, 42, H)
    ub, ex, _ = solve_clairvoyant(env, u, eps, d0, H)
    pen = build_penalties(env, H, 'travel', lam=1.0, n_grid=32)
    ub1, ex1, b1 = solve_clairvoyant(env, u, eps, d0, H, penalties=pen)
    assert b1['ir_inner'] <= b1['ir_inner_single'] + 1e-9 * abs(b1['ir_inner_single'])
    assert b1['ir_inner'] <= ub + _penalty_total(env, u, eps, d0, ex, pen) + 1e-6 * abs(ub)
    runs = dict(kv.split(':') for kv in b1['ir_start_objs'].split(';'))
    assert b1['ir_best_start'] in runs and float(runs[b1['ir_best_start']]) == pytest.approx(b1['ir_inner'])
    assert simulate_intended(env, u, eps, d0, ex1, H)[0] == pytest.approx(ub1)

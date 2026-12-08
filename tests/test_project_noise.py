"""Project-indexed renovation progress noise (synthesis paper D30).

  * the default stays calendar-indexed; under 'project' a project's duration does not
    depend on its start epoch, and the k-th project of an asset uses its own stream;
  * the clairvoyant's replay (simulate_intended, the per-asset stepper) reproduces
    env.step exactly under project noise;
  * the per-asset DP indexed by the project count is exact on the markov family (its
    value equals the returned plan's exact cost, also with a travel penalty and with
    the information-relaxation penalty) and no random plan beats it;
  * the penalised PI solve runs and its plan replays through the env.
"""
from __future__ import annotations

import numpy as np
import pytest

from env.mdp import EnvConfig, InfraEnv
from env.network import load_sioux_falls
from env.renovation import ProgressNoiseSource
from env.tap import make_tap
from agents.clairvoyant import (_asset_params, asset_plan_cost, perasset_dp,
                                replay_episode_noise, simulate_intended, solve_clairvoyant)


def _env(dynamics='markov', noise='project', sigma_h=0.3, n=3, T=40):
    network = load_sioux_falls(n_assets=n)
    n = network.n_assets
    kw = dict(markov_n_states=5, markov_hazard='geometric', markov_hazard_ratio=8.0) \
        if dynamics == 'markov' else {}
    cfg = EnvConfig(
        n_assets=n, gamma=0.985, mu_h=np.full(n, 0.6), sigma_h=np.full(n, sigma_h),
        delta_repair=0.1, alpha0=np.full(n, 1.0), beta=np.full(n, 4.0),
        c_ren=np.full(n, 1e7), c_rep=np.full(n, 4e6), asset_lengths_m=np.full(n, 200.0),
        risk_base=1e5, T=T, d_init=np.linspace(0.2, 0.6, n),
        restrict_degrad_multiplier=0.6, eta_load=0.5, dynamics=dynamics,
        markov_renovation='wiener', renovation_noise=noise, **kw)
    return InfraEnv(network, make_tap(network, backend='null'), cfg, rng_seed=1)


def _closed_epochs(env, plan, episode=0):
    """Run ``plan`` through env.step; return the per-asset list of renovation lengths
    (epochs with h_post > 0 per project) and the discounted cost."""
    n = env.config.n_assets
    env.begin_episode("evaluation", episode, 7)
    state = env.reset()
    runs = [[] for _ in range(n)]
    total, disc = 0.0, 1.0
    for t in range(plan.shape[0]):
        feas = env.feasible_actions(state)
        a = np.where(feas[np.arange(n), plan[t]], plan[t], 0)
        for i in range(n):
            if a[i] == InfraEnv.ACTION_RENOVATE:
                runs[i].append(0)
            if a[i] == InfraEnv.ACTION_RENOVATE or state.h[i] > 0:
                runs[i][-1] += 1
        state, c, _ = env.step(state, a)
        total += disc * c
        disc *= env.config.gamma
    return runs, total


def test_default_is_calendar():
    assert EnvConfig.__dataclass_fields__['renovation_noise'].default == 'calendar'
    env = _env(noise='calendar')
    _, eps, _ = replay_episode_noise(env, "evaluation", 0, 7, 10)
    assert isinstance(eps, np.ndarray)
    with pytest.raises(ValueError):
        _env(noise='bogus').begin_episode("evaluation", 0, 7)


@pytest.mark.parametrize('dynamics', ['markov', 'gamma_wiener'])
def test_project_duration_does_not_depend_on_start(dynamics):
    H = 40
    durs = {}
    for start in (0, 3, 11):
        env = _env(dynamics, 'project', sigma_h=0.5)
        plan = np.zeros((H, env.config.n_assets), dtype=int)
        plan[start, 0] = InfraEnv.ACTION_RENOVATE
        plan[start + 15, 0] = InfraEnv.ACTION_RENOVATE
        runs, _ = _closed_epochs(env, plan)
        durs[start] = runs[0]
    assert durs[0] == durs[3] == durs[11]
    # the same start epochs under calendar noise give start-dependent durations
    cal = set()
    for start in range(0, 12):
        env = _env(dynamics, 'calendar', sigma_h=0.5)
        plan = np.zeros((H, env.config.n_assets), dtype=int)
        plan[start, 0] = InfraEnv.ACTION_RENOVATE
        cal.add(_closed_epochs(env, plan)[0][0][0])
    assert len(cal) > 1


@pytest.mark.parametrize('dynamics', ['markov', 'gamma_wiener'])
def test_replay_matches_env_under_project_noise(dynamics):
    env = _env(dynamics, 'project', sigma_h=0.4)
    H = env.config.T
    rng = np.random.default_rng(3)
    plan = rng.choice(4, size=(H, env.config.n_assets), p=[0.6, 0.2, 0.1, 0.1])
    _, cost_env = _closed_epochs(env, plan)
    u, eps, d0 = replay_episode_noise(env, "evaluation", 0, 7, H)
    assert isinstance(eps, ProgressNoiseSource)
    cost, executed = simulate_intended(env, u, eps, d0, plan, H)
    assert cost == pytest.approx(cost_env, rel=1e-12)
    _, cost_exec = _closed_epochs(env, executed)
    assert cost_exec == pytest.approx(cost_env, rel=1e-12)


def test_project_dp_is_exact_and_optimal_markov():
    from agents.ga.info_relax import build_penalties
    env = _env('markov', 'project', sigma_h=0.4)
    cfg = env.config
    H = cfg.T
    u, eps, d0 = replay_episode_noise(env, "evaluation", 2, 7, H)
    rng = np.random.default_rng(1)
    pen = build_penalties(env, H, 'netfree', lam=1.0, n_grid=32)
    for i in range(cfg.n_assets):
        p = _asset_params(cfg, i)
        tp = np.vstack([np.zeros(H), rng.uniform(0, 2e5, H), rng.uniform(0, 6e5, H)])
        for penalty in (None, pen[i]):
            plan, v = perasset_dp(p, float(d0[i]), u[:, i], eps[:, i], H, cfg.gamma,
                                  travel_penalty=tp, return_value=True, penalty=penalty)
            exact = asset_plan_cost(p, float(d0[i]), plan, u[:, i], eps[:, i], cfg.gamma,
                                    travel_penalty=tp, penalty=penalty)
            assert v == pytest.approx(exact, rel=1e-9)
            for _ in range(200):
                alt = rng.choice(4, size=H, p=[0.7, 0.1, 0.1, 0.1])
                c = asset_plan_cost(p, float(d0[i]), alt, u[:, i], eps[:, i], cfg.gamma,
                                    travel_penalty=tp, penalty=penalty)
                assert c >= exact - 1e-6 * abs(exact)


def test_penalised_pi_under_project_noise():
    from agents.ga.info_relax import build_penalties
    env = _env('markov', 'project', sigma_h=0.4, n=3, T=24)
    H = 24
    u, eps, d0 = replay_episode_noise(env, "evaluation", 0, 7, H)
    ub, ex, b = solve_clairvoyant(env, u, eps, d0, H)
    assert _closed_epochs(env, ex)[1] == pytest.approx(ub, rel=1e-12)
    assert b['lb'] <= ub + 1e-6
    ub1, ex1, b1 = solve_clairvoyant(env, u, eps, d0, H,
                                     penalties=build_penalties(env, H, 'travel', 1.0, 32))
    assert simulate_intended(env, u, eps, d0, ex1, H)[0] == pytest.approx(ub1)
    assert b1['ir_inner'] == pytest.approx(ub1 + b1['ir_penalty'])


def test_set_state_refuses_project_noise():
    env = _env(noise='project')
    with pytest.raises(NotImplementedError):
        env.set_state(env.reset(), 3)

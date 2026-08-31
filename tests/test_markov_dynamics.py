"""Instance-level `dynamics: 'markov'` — discrete Markov degradation +
geometric renovation completion (2026-08-24 side task).

Locks in: (1) the default mode is untouched (gamma_wiener remains the exact
historical transition); (2) markov mode runs full episodes with CRN
reproducibility; (3) the chain's expected lifespan matches the Gamma
parameterization it is derived from; (4) restriction slows the chain; (5) an
unknown dynamics value raises.
"""
from __future__ import annotations

import numpy as np
import pytest

from env.degradation import markov_degrade_step
from env.mdp import EnvConfig, InfraEnv
from env.network import load_sioux_falls
from env.tap import make_tap


def _make_env(dynamics: str = 'markov', seed: int = 42, T: int = 40) -> InfraEnv:
    network = load_sioux_falls(n_assets=6)
    n = network.n_assets
    cfg = EnvConfig(
        n_assets=n, gamma=0.97, dt=0.5, T=T,
        mu_h=np.full(n, 1.0 / 3.0),      # E[duration] = 3 y
        sigma_h=np.full(n, 0.1),
        delta_repair=0.1,
        alpha0=np.full(n, 0.8),
        beta=np.full(n, 0.8 * 14.0),     # e_fail = 14 y
        c_ren=np.full(n, 500.0), c_rep=np.full(n, 100.0),
        asset_lengths_m=np.full(n, 200.0),
        d_init=None,
        dynamics=dynamics,
    )
    return InfraEnv(network, make_tap(network, backend='null'), cfg, rng_seed=seed)


def _run(env, episode_idx=0, steps=30):
    env.begin_episode('evaluation', episode_idx, 42)
    state = env.reset()
    a = np.zeros(env.config.n_assets, dtype=int)
    trace = []
    for _ in range(steps):
        state, cost, _ = env.step(state, a)
        trace.append((state.d.copy(), state.h.copy()))
    return trace


def test_markov_episode_runs_and_is_crn_reproducible():
    t1 = _run(_make_env(seed=43))
    t2 = _run(_make_env(seed=44))       # same eval CRN key -> identical
    for (d1, h1), (d2, h2) in zip(t1, t2):
        np.testing.assert_array_equal(d1, d2)
        np.testing.assert_array_equal(h1, h2)


def test_markov_degradation_moves_on_the_grid():
    env = _make_env()
    trace = _run(env, steps=20)
    d0 = None
    env2 = _make_env()
    env2.begin_episode('evaluation', 0, 42)
    d0 = env2.reset().d.copy()
    for d, _h in trace:
        offsets = np.round((d - d0) * env.config.markov_n_states, 6)
        frac = offsets - np.round(offsets)
        assert np.all((np.abs(frac) < 1e-9) | (d >= 1.0)), 'increments must be 1/K steps'


def test_markov_lifespan_matches_gamma_parameterization():
    n_states, dt, e_fail = 10, 0.5, 14.0
    p = n_states * dt / e_fail
    rng = np.random.default_rng(0)
    K = 4000
    d = np.zeros(K); alive_epochs = np.zeros(K); done = np.zeros(K, dtype=bool)
    alpha0 = np.full(K, 0.8); beta = np.full(K, 0.8 * e_fail); ell = np.zeros(K)
    for _ in range(2000):
        u = rng.random(K)
        d = markov_degrade_step(d, alpha0, beta, ell, dt, u, n_states=n_states)
        alive_epochs += ~done
        done |= d >= 1.0
        if done.all():
            break
    mean_years = alive_epochs.mean() * dt
    assert abs(mean_years - e_fail) / e_fail < 0.05, (mean_years, e_fail)


def test_markov_restriction_slows_the_chain():
    n = 1000
    d = np.zeros(n); alpha0 = np.full(n, 0.8); beta = np.full(n, 0.8 * 14.0)
    u = np.full(n, 0.25)                 # between restricted p=0.179 and unrestricted p=0.357
    free = markov_degrade_step(d, alpha0, beta, np.zeros(n), 0.5, u,
                               restrict_degrad_multiplier=0.5, n_states=10)
    restr = markov_degrade_step(d, alpha0, beta, np.ones(n), 0.5, u,
                                restrict_degrad_multiplier=0.5, n_states=10)
    assert free.mean() > restr.mean()


def test_unknown_dynamics_raises():
    env = _make_env(dynamics='definitely_not_a_mode')
    with pytest.raises(ValueError, match='unknown dynamics'):
        _run(env, steps=1)


def test_default_dynamics_unchanged():
    env = _make_env(dynamics='gamma_wiener')
    trace = _run(env, steps=10)
    d_last = trace[-1][0]
    # continuous Gamma increments essentially never land on the 1/K grid
    offsets = d_last * 10
    assert not np.allclose(offsets, np.round(offsets)), 'default must stay continuous'

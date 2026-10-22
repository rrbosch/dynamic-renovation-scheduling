"""Markov degradation as a per-state hazard table (2026-09-26 refactor,
synthesis paper D18).

Locks in: (1) the legacy 'uniform' and 'escalating' hazards are reproduced
BIT-FOR-BIT by the table path (on-grid steps) and to ulp precision for the
blended off-grid continuation; (2) 'geometric' with ratio 2^(K-1) equals the
escalating ladder and ratio 1 equals uniform; (3) the clamp + recalibration
preserves the expected lifetime for every feasible K and refuses infeasible
ones; (4) the env step, the clairvoyant stepper and the GA planner read the
same hazard for the new family.
"""
from __future__ import annotations

import numpy as np
import pytest

from env.degradation import (MARKOV_HAZARDS, markov_degrade_step, markov_hazard_at,
                             markov_hazard_table)

E_FAIL, DT = 14.0, 0.5


def _legacy_step(d, alpha0, beta, ell, dt, u, f, K, hazard, det_blend=0.0):
    """Verbatim copy of the pre-refactor hazard arithmetic (reference)."""
    e_fail = beta / alpha0
    if hazard == 'uniform':
        p = K * dt / e_fail
    else:
        x = (2.0 - 2.0 ** (1 - K)) * dt / e_fail
        if det_blend > 0.0:
            p = x * 2.0 ** np.minimum(d * K, K - 1)
        else:
            y = np.clip(np.round(d * K), 0, K - 1)
            p = x * 2.0 ** y
    p = (1.0 - (1.0 - f) * ell) * p
    pc = np.minimum(p, 1.0)
    advance = u < pc
    if det_blend > 0.0:
        inc = (det_blend * pc + (1.0 - det_blend) * advance) * (1.0 / K)
    else:
        inc = advance * (1.0 / K)
    d_new = np.minimum(1.0, d + inc)
    return np.where(d_new >= 1.0 - 1e-9, 1.0, d_new)


@pytest.mark.parametrize('hazard', ['uniform', 'escalating'])
@pytest.mark.parametrize('K', [4, 10])
def test_legacy_hazards_bit_identical_on_grid(hazard, K):
    rng = np.random.default_rng(1)
    n = 400
    alpha0 = np.full(n, 0.8)
    beta = rng.uniform(8.0, 16.0, n) * 0.8            # per-asset e_fail in [8, 16]
    d = rng.integers(0, K + 1, n) / K
    d[:20] = np.array([0.9, 0.65, 0.15, 0.4] * 5)     # off-grid (post-repair) values
    ell = (rng.random(n) < 0.5).astype(float)
    u = rng.random(n)
    new = markov_degrade_step(d, alpha0, beta, ell, DT, u, restrict_degrad_multiplier=0.9,
                              n_states=K, hazard=hazard)
    ref = _legacy_step(d, alpha0, beta, ell, DT, u, 0.9, K, hazard)
    np.testing.assert_array_equal(new, ref)


@pytest.mark.parametrize('blend', [0.3, 1.0])
def test_legacy_escalating_blended_continuation_matches(blend):
    rng = np.random.default_rng(2)
    n = 300
    alpha0 = np.full(n, 0.8); beta = np.full(n, 0.8 * E_FAIL)
    d = rng.uniform(0.0, 1.0, n); ell = np.zeros(n); u = rng.random(n)
    new = markov_degrade_step(d, alpha0, beta, ell, DT, u, n_states=4,
                              hazard='escalating', det_blend=blend)
    ref = _legacy_step(d, alpha0, beta, ell, DT, u, 0.5, 4, 'escalating', det_blend=blend)
    np.testing.assert_allclose(new, ref, rtol=0, atol=1e-15)


def test_geometric_reduces_to_the_legacy_shapes():
    K = 4
    esc = markov_hazard_table(K, DT, E_FAIL, 'escalating')
    geo = markov_hazard_table(K, DT, E_FAIL, 'geometric', ratio=2.0 ** (K - 1))
    np.testing.assert_allclose(geo, esc, rtol=1e-12)
    uni = markov_hazard_table(K, DT, E_FAIL, 'uniform')
    geo1 = markov_hazard_table(K, DT, E_FAIL, 'geometric', ratio=1.0)
    np.testing.assert_allclose(geo1, uni, rtol=1e-12)
    # endpoints are p(0) and p(1) of the normalized-condition curve
    assert geo[0] == pytest.approx(esc[0]) and geo[-1] == pytest.approx(8 * esc[0])


@pytest.mark.parametrize('K,ratio', [(4, 8.0), (8, 8.0), (12, 8.0), (20, 8.0), (28, 8.0),
                                     (20, 1.0), (10, 30.0)])
def test_geometric_calibration_and_clamp(K, ratio):
    tab = markov_hazard_table(K, DT, E_FAIL, 'geometric', ratio=ratio)
    assert tab.shape == (K,)
    assert np.all(tab > 0.0) and np.all(tab <= 1.0)
    assert np.all(np.diff(tab) >= -1e-15)                        # monotone in the state
    life = DT * np.sum(1.0 / tab)
    assert life == pytest.approx(E_FAIL, rel=1e-9)              # lifetime preserved
    unclamped_top = (DT * np.sum(ratio ** (-np.arange(K) / max(K - 1, 1))) / E_FAIL) * ratio
    if unclamped_top > 1.0:
        assert tab[-1] == 1.0                                    # clamp bound
    else:
        np.testing.assert_allclose(tab[-1] / tab[0], ratio, rtol=1e-12)
    if K == 28:
        np.testing.assert_allclose(tab, 1.0)                     # deterministic endpoint


def test_geometric_refuses_infeasible_and_bad_inputs():
    with pytest.raises(ValueError, match='infeasible'):
        markov_hazard_table(30, DT, E_FAIL, 'geometric', ratio=8.0)
    with pytest.raises(ValueError, match='ratio'):
        markov_hazard_table(4, DT, E_FAIL, 'geometric', ratio=0.0)
    with pytest.raises(ValueError, match='unknown markov hazard'):
        markov_hazard_table(4, DT, E_FAIL, 'exponential')
    assert set(MARKOV_HAZARDS) == {'uniform', 'escalating', 'geometric'}


def test_hazard_at_broadcasts_and_interpolates():
    tab = markov_hazard_table(4, DT, np.array([E_FAIL, 7.0]), 'geometric', ratio=8.0)   # (2, 4)
    d = np.array([[0.0, 0.25], [0.5, 0.75], [1.0, 0.9]])                                # (3, 2)
    p = markov_hazard_at(tab, d, 4)
    assert p.shape == (3, 2)
    assert p[0, 0] == tab[0, 0] and p[1, 1] == tab[1, 3] and p[2, 0] == tab[0, 3]
    # continuous: exact at grid points, geometric in between, capped at the last state
    pc = markov_hazard_at(tab, np.array([[0.5, 0.375], [0.99, 1.0]]), 4, continuous=True)
    assert pc[0, 0] == pytest.approx(tab[0, 2])
    assert pc[0, 1] == pytest.approx(tab[1, 1] * (tab[1, 2] / tab[1, 1]) ** 0.5)
    assert pc[1, 0] == pytest.approx(tab[0, 3]) and pc[1, 1] == pytest.approx(tab[1, 3])


def test_geometric_lifespan_in_env_matches_calibration():
    K, ratio = 12, 8.0
    rng = np.random.default_rng(0)
    n = 4000
    d = np.zeros(n); alive = np.zeros(n); done = np.zeros(n, dtype=bool)
    alpha0 = np.full(n, 0.8); beta = np.full(n, 0.8 * E_FAIL); ell = np.zeros(n)
    for _ in range(4000):
        d = markov_degrade_step(d, alpha0, beta, ell, DT, rng.random(n), n_states=K,
                                hazard='geometric', hazard_ratio=ratio)
        alive += ~done
        done |= d >= 1.0
        if done.all():
            break
    life = alive * DT
    assert abs(life.mean() - E_FAIL) / E_FAIL < 0.03
    # more states = less variability (the D18 knob)
    d = np.zeros(n); alive4 = np.zeros(n); done = np.zeros(n, dtype=bool)
    for _ in range(4000):
        d = markov_degrade_step(d, alpha0, beta, ell, DT, rng.random(n), n_states=4,
                                hazard='geometric', hazard_ratio=ratio)
        alive4 += ~done
        done |= d >= 1.0
        if done.all():
            break
    assert life.std() < (alive4 * DT).std()


def test_three_consumers_share_the_geometric_hazard():
    """env step, clairvoyant stepper, GA Dynamics: one table."""
    from env.mdp import EnvConfig, InfraEnv
    from env.network import load_sioux_falls
    from env.tap import make_tap
    from agents.clairvoyant import _asset_params, _markov_pc
    from agents.ga.scenarios import Dynamics
    network = load_sioux_falls(n_assets=4)
    K, ratio = 8, 6.0
    cfg = EnvConfig(n_assets=4, gamma=0.985, mu_h=np.full(4, 0.6), sigma_h=np.zeros(4),
                    delta_repair=0.1, alpha0=np.full(4, 0.8),
                    beta=np.array([11.2, 8.0, 16.0, 11.2]), c_ren=np.full(4, 500.0),
                    c_rep=np.full(4, 250.0), asset_lengths_m=np.full(4, 200.0),
                    restrict_degrad_multiplier=0.9, T=8, dt=DT, dynamics='markov',
                    markov_n_states=K, markov_hazard='geometric', markov_hazard_ratio=ratio)
    env = InfraEnv(network, make_tap(network, backend='null'), cfg)
    d = np.array([0.0, 0.375, 0.75, 0.875])
    ell = np.array([0.0, 1.0, 0.0, 1.0])
    # env: probe the clamped hazard through the step with u just below / above
    tab = markov_hazard_table(K, DT, cfg.beta / cfg.alpha0, 'geometric', ratio)   # (4, K)
    pc_ref = np.minimum(1.0, (1.0 - 0.1 * ell) * markov_hazard_at(tab, d, K))
    u_lo = np.minimum(pc_ref - 1e-12, 1.0 - 1e-12)
    adv = markov_degrade_step(d, cfg.alpha0, cfg.beta, ell, DT, u_lo, 0.9, K, 'geometric',
                              hazard_ratio=ratio) > d
    assert adv.all()
    u_hi = pc_ref + 1e-12
    stay = markov_degrade_step(d, cfg.alpha0, cfg.beta, ell, DT, u_hi, 0.9, K, 'geometric',
                               hazard_ratio=ratio) == d
    assert np.all(stay | (pc_ref >= 1.0))
    # clairvoyant per-asset hazard
    for i in range(4):
        p = _asset_params(cfg, i)
        assert p['ratio'] == ratio
        assert float(_markov_pc(p, d[i], ell[i])) == pytest.approx(pc_ref[i])
    # GA planner dynamics
    dyn = Dynamics.from_config(cfg)
    np.testing.assert_allclose(dyn.markov_pc(d, ell), pc_ref, rtol=1e-12)

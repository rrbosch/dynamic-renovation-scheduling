"""Decision #15 (2026-09-29): per-asset, closure-anchored, floored risk base.

r_i = max(risk_base, R_i / (L_i dt K(K+1)/2)), R_i = c_ren_i + C_close_i /(mu_h_i dt),
K = 4 y / dt. Four years of holding asset i failed then costs >= one renovation of
it; cheap-to-close assets keep the scalar. Threaded through EnvConfig.risk_rate(),
the env cost, the heuristics, the GA simulator and the clairvoyant parameters.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.mdp import EnvConfig, InfraEnv, State, closure_anchored_risk_base  # noqa: E402


def _cfg(n=3, per_asset=None, **kw):
    z = np.ones(n)
    base = dict(n_assets=n, gamma=0.985, mu_h=0.4 * z, sigma_h=0.0 * z, delta_repair=0.1,
                alpha0=0.8 * z, beta=11.2 * z, c_ren=np.array([30e6, 40e6, 50e6]),
                c_rep=np.array([15e6, 20e6, 25e6]), asset_lengths_m=np.array([600., 800., 1000.]),
                T=20, dt=0.5, risk_base=10_000.0, risk_base_per_asset=per_asset)
    base.update(kw)
    return EnvConfig(**base)


def test_risk_rate_scalar_and_per_asset():
    c = _cfg()
    assert np.array_equal(c.risk_rate(), np.full(3, 10_000.0))
    c2 = _cfg(per_asset=np.array([10_000.0, 2e6, 10_000.0]))
    assert np.array_equal(c2.risk_rate(), [10_000.0, 2e6, 10_000.0])
    with pytest.raises(ValueError):
        _cfg(per_asset=np.array([1.0, 2.0])).risk_rate()


def test_closure_anchored_rule_math_and_floor():
    """Hub (expensive closure) is lifted so that K=8 epochs of holding equal one
    renovation; cheap asset keeps the floor; formula ingredients are returned."""
    class _Env:
        config = _cfg()
    c_close = np.array([1e6, 5e9, 0.0])            # € per epoch, single closure
    r, info = closure_anchored_risk_base(_Env(), k_years=4.0, single_closure_cost=c_close)
    cfg = _Env.config
    K = 8
    dur = 1.0 / (cfg.mu_h * cfg.dt)                 # 5 epochs
    R = cfg.c_ren + c_close * dur
    r_star = R / (cfg.asset_lengths_m * cfg.dt * (K * (K + 1) / 2))
    assert info['k_epochs'] == K and info['floor'] == 10_000.0
    assert np.allclose(info['r_star'], r_star)
    # hub: lifted; cumulative 4-year hold == one renovation
    hold = sum(r[1] * n * cfg.asset_lengths_m[1] * cfg.dt for n in range(1, K + 1))
    assert r[1] > 10_000.0 and np.isclose(hold, R[1])
    # ordinary + zero-closure assets: floor (their r_star is below 10,000)
    assert r[0] == 10_000.0 and r[2] == 10_000.0
    assert info['n_lifted'] == 1
    # floor override
    r2, _ = closure_anchored_risk_base(_Env(), k_years=4.0, floor=0.0, single_closure_cost=c_close)
    assert np.allclose(r2, r_star)


def test_env_cost_uses_per_asset_rate_and_is_bitwise_scalar_when_constant():
    from env.network import load_sioux_falls
    from env.tap import NullTAP
    net = load_sioux_falls()
    n = 3
    base = _cfg()
    per = _cfg(per_asset=np.array([10_000.0, 10_000.0, 10_000.0]))
    lifted = _cfg(per_asset=np.array([10_000.0, 3e6, 10_000.0]))
    d = np.array([1.0, 1.0, 0.2]); h = np.zeros(n); ell = np.zeros(n); rr = np.zeros(n)
    nf = np.array([3.0, 3.0, 0.0])
    st = State(d, h, ell, rr, nf)
    act = np.zeros(n, dtype=int)
    outs = []
    for cfg in (base, per, lifted):
        env = InfraEnv(net, NullTAP(), cfg, rng_seed=0)
        flows = np.zeros(net.n_edges); caps = np.ones(net.n_edges)
        outs.append(env._compute_cost(st, act, flows, caps, s_post=None))
    assert outs[0] == outs[1]                                       # constant array == scalar
    exp_lifted = 0.5 * (10_000.0 * 3 * 600.0 + 3e6 * 3 * 800.0)
    assert np.isclose(outs[2][3], exp_lifted) and np.isclose(outs[0][3], 0.5 * 10_000.0 * 3 * 1400.0)


def test_clairvoyant_and_ga_and_heuristic_read_per_asset():
    from agents.clairvoyant import _asset_params
    cfg = _cfg(per_asset=np.array([10_000.0, 3e6, 10_000.0]))
    assert _asset_params(cfg, 1)['risk_base'] == 3e6
    assert _asset_params(cfg, 0)['risk_base'] == 10_000.0
    from agents.heuristics import ValueDensityAgent
    ag = ValueDensityAgent(env_config=cfg)
    st = State(np.array([1.0, 1.0, 0.1]), np.zeros(3), np.zeros(3), np.zeros(3), np.array([2.0, 2.0, 0.0]))
    a = ag.act(st)
    assert a.shape == (3,)


@pytest.mark.slow
def test_apply_risk_rule_on_exp3_ana20_copy(tmp_path):
    """The script reproduces the instance's stored rule, is idempotent, and on the
    decision-#16 artery instance no asset is lifted by more than 10x (the gateway
    hubs, lifted 680-6,800x before #16, are no longer candidates); configs.py
    loads the array into EnvConfig."""
    src = ROOT / 'instances' / 'instance_exp3_ana20.json'
    dst = ROOT / 'instances' / '_risk_rule_test_ana20.json'
    shutil.copy(src, dst)
    try:
        from experiments.apply_risk_rule import apply
        inst0 = json.loads(dst.read_text())
        stored = np.array(inst0.pop('risk_base_per_asset')); inst0.pop('risk_rule', None)
        dst.write_text(json.dumps(inst0))
        s1 = apply(dst, k_years=4.0)
        inst = json.loads(dst.read_text())
        r = np.array(inst['risk_base_per_asset'])
        assert r.shape == (20,) and r.min() == 10_000.0
        assert np.allclose(r, stored, rtol=1e-6)               # reproduces the committed rule
        assert 0 < len(s1['lifted_assets']) and r.max() < 10 * 10_000.0   # arteries only (#16)
        assert inst['risk_rule']['kind'] == 'closure_anchored_floored'
        assert inst['comments']['candidate_set']['n_freeway_bridges'] == 14
        s2 = apply(dst, k_years=4.0)
        assert s2 == s1 and np.array_equal(np.array(json.loads(dst.read_text())['risk_base_per_asset']), r)
        from experiments.apply_risk_rule import build_env
        env, _ = build_env(dst, tap_backend='null')
        assert np.array_equal(env.config.risk_rate(), r)
    finally:
        dst.unlink(missing_ok=True)

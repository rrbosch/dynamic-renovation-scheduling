"""Instance acceptance audit (experiments/instance_audit.py, 2026-10-12): the
checks must FIRE on the flawed exp3 instances (zone-splitting pairs, the travel
spikes they cause) and pass on a cleaned copy; the parameter, risk-rule,
reference-policy and clairvoyant-gap checks run end to end."""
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

from experiments import instance_audit as ia   # noqa: E402

ANA40 = ROOT / 'instances' / 'instance_exp3_ana40.json'
ANA20 = ROOT / 'instances' / 'instance_exp3_ana20.json'
_PER_ASSET = ('d_init', 'alpha0', 'beta', 'mu_h', 'sigma_h', 'asset_lengths_m', 'c_ren', 'c_rep',
              'asset_links', 'risk_base_per_asset')


def _need(p):
    if not p.exists():
        pytest.skip(f'{p.name} missing')


def _drop_assets(inst: dict, drop: set[int]) -> dict:
    """Copy of an instance without the given assets (per-asset arrays sliced)."""
    out = json.loads(json.dumps(inst))
    keep = [i for i in range(inst['n_assets']) if i not in drop]
    for k in _PER_ASSET:
        v = out.get(k)
        if isinstance(v, list) and len(v) == inst['n_assets']:
            out[k] = [v[i] for i in keep]
    out['n_assets'] = len(keep)
    return out


def _checks(rep):
    return {c['check']: c for c in rep.checks}


def test_structural_fires_on_ana40_and_passes_on_cleaned_copy(tmp_path):
    _need(ANA40)
    rep = ia.structural_audit(ANA40)
    c = _checks(rep)
    assert c['C1 pair zone cut']['status'] == 'FAIL'
    assert c['C1 pair zone cut']['value'] == [(10, 13), (18, 30), (26, 33)]
    assert c['C1 single-asset zone cut']['status'] == 'PASS'
    assert all(c[k]['status'] == 'PASS' for k in c if k.startswith('C2'))
    assert rep.worst == 'FAIL'
    inst = json.loads(ANA40.read_text())
    clean = _drop_assets(inst, {13, 30, 33})
    p = tmp_path / 'instance_exp3_ana40_clean.json'
    p.write_text(json.dumps(clean))
    rep2 = ia.structural_audit(p)
    assert _checks(rep2)['C1 pair zone cut']['status'] == 'PASS'
    assert rep2.worst in ('PASS', 'WARN')


def test_structural_parameter_checks_fire_on_bad_parameters(tmp_path):
    _need(ANA20)
    inst = json.loads(ANA20.read_text())
    bad = json.loads(json.dumps(inst))
    n = bad['n_assets']
    bad['beta'] = [b * 100 for b in bad['beta']]       # assets never fail within the horizon
    bad['mu_h'] = [m / 100 for m in bad['mu_h']]        # renovations never finish
    bad.pop('risk_base_per_asset'); bad.pop('risk_rule', None)
    p = tmp_path / 'instance_exp3_bad.json'
    p.write_text(json.dumps(bad))
    c = _checks(ia.structural_audit(p))
    assert c['C2 every asset fails in horizon']['status'] == 'FAIL'
    assert c['C2 renovation duration']['status'] == 'FAIL'
    assert c['C2 risk rule present']['status'] == 'FAIL'
    assert c['C2 expected concurrency']['status'] in ('PASS', 'WARN', 'FAIL')


def test_all_exp3_instances_report_their_pairs():
    expect = {'ana20': 1, 'ana40': 3, 'ana80': 4, 'ana150': 13}
    for name, k in expect.items():
        p = ROOT / 'instances' / f'instance_exp3_{name}.json'
        if not p.exists():
            continue
        c = _checks(ia.structural_audit(p))
        assert len(c['C1 pair zone cut']['value']) == k, name


def test_pricing_and_rollout_audit_ana40_detects_spikes(tmp_path):
    """The reactive heuristic on ana40 hits the (26,33) pair: the spike check must FAIL,
    the risk rule must be reproduced, do-nothing must be worse than reactive."""
    _need(ANA40)
    from experiments.apply_risk_rule import build_env
    env, inst = build_env(ANA40, tap_backend='fast')
    rep = ia.Report('ana40')
    ct_ren, ct_res = ia.pricing_audit(env, inst, rep)
    c = _checks(rep)
    assert c['C4 risk rule reproduced']['status'] == 'PASS'
    assert c['C4 abandonment never pays']['status'] == 'PASS'
    assert c['C3 hub criterion (max q)']['status'] in ('PASS', 'WARN')
    assert len(ct_ren) == 40 and (ct_ren >= 0).all()
    ia.rollout_audit(env, inst, rep, ct_ren, ct_res, n_episodes=1, seed=42, tap_gap=0.02)
    c = _checks(rep)
    assert c['C5 travel spikes (synergy)']['status'] == 'FAIL'
    assert rep.facts['travel_spikes'] and max(s[2] for s in rep.facts['travel_spikes']) > 1e10
    assert c['C5 do-nothing / reactive']['value'] > 1.0
    assert c['C6 clairvoyant gap']['status'] == 'SKIP'
    assert 'C7 TAP seconds per step' in c
    d = rep.to_dict()
    assert d['worst'] == 'FAIL' and json.dumps(d, default=str)


def test_clairvoyant_gap_on_sf20_null_tap(tmp_path):
    """C6 end to end on a cheap env (null TAP: travel 0, so the gap is maintenance/risk
    scheduling only): the perfect-information plan beats renovate-at-0.8."""
    from experiments.apply_risk_rule import build_env
    sf = ROOT / 'instances' / 'instance_sf20.json'
    _need(sf)
    env, inst = build_env(sf, tap_backend='null')
    rep = ia.Report('sf20')
    n = env.config.n_assets
    out = ia.rollout_audit(env, inst, rep, np.zeros(n), np.zeros(n), n_episodes=1, seed=42,
                           clairvoyant_seconds=30.0, tap_gap=None)
    c = _checks(rep)
    assert c['C6 clairvoyant gap']['status'] in ('PASS', 'WARN', 'FAIL')
    assert out['clairvoyant'][0]['disc_total'] <= out['reactive'][0]['disc_total'] * 1.001
    assert c['C5 do-nothing / reactive']['value'] > 1.0
    assert 'shares_travel_maint_risk' in rep.facts['reactive']


def test_cli_structural_all_exp3_exit_code():
    import subprocess
    if not ANA20.exists():
        pytest.skip('exp3 instances missing')
    r = subprocess.run([sys.executable, 'experiments/instance_audit.py', str(ANA20), '--structural',
                        '--out', str(ROOT / 'results' / '_instance_audit_test')],
                       cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 1                      # ana20 has the (10,13) pair -> FAIL
    assert 'C1 pair zone cut' in r.stdout and '[(10, 13)]' in r.stdout
    out = ROOT / 'results' / '_instance_audit_test' / 'instance_exp3_ana20.json'
    assert out.exists() and json.loads(out.read_text())['worst'] == 'FAIL'
    shutil.rmtree(out.parent, ignore_errors=True)

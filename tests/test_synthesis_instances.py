"""Synthesis-paper instance ladders (configs/gen_synthesis_instances.py).

Locks in: the gamma calibration hits mean == e_fail and CV == target on the
epoch grid; the markov state counts for the e_fail = 14 base are the documented
ladder; generated twins differ from the base ONLY in the degradation block; the
ladder members differ from each other only in that block; every file builds an
environment through the standard loader.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from configs.gen_synthesis_instances import (CV_TARGETS, HAZARD_RATIO, build_ladder,
                                             calibrate_gamma, choose_markov_states,
                                             gamma_lifespan_stats, generate,
                                             markov_lifespan_cv)

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'instances' / 'instance_exp3_ana20.json'
DEGRADATION_KEYS = {'alpha0', 'beta', 'dynamics', 'markov_hazard', 'markov_n_states',
                    'markov_hazard_ratio', 'instance_id', 'comments'}


@pytest.mark.parametrize('cv_t', CV_TARGETS)
def test_gamma_calibration_hits_mean_and_cv(cv_t):
    a0, b, mean, cv = calibrate_gamma(cv_t, 14.0, 0.5)
    assert mean == pytest.approx(14.0, abs=1e-6)
    assert cv == pytest.approx(cv_t, abs=1e-6)
    m2, c2 = gamma_lifespan_stats(a0, b, 0.5, 14.0)
    assert (m2, c2) == pytest.approx((mean, cv))
    assert 0.0 < a0 and 0.0 < b


def test_gamma_base_parameters_reproduce_the_drift():
    # the Exp-3 base (alpha0 0.8, beta 11.2) has CV 0.28 but a 14.9 y discrete mean:
    # the reason the ladder calibrates mean and CV jointly.
    mean, cv = gamma_lifespan_stats(0.8, 11.2, 0.5, 14.0)
    assert 14.8 < mean < 14.95 and 0.27 < cv < 0.29


def test_markov_state_ladder_for_e_fail_14():
    picks = {cv_t: choose_markov_states(cv_t, 14.0, 0.5)[0] for cv_t in CV_TARGETS}
    # documented ladder (ratio 8, e_fail 14 y, dt 0.5): CVs 0.509 / 0.298 / 0.193 / 0.093 / 0.041
    assert picks == {0.5: 5, 0.3: 11, 0.2: 17, 0.1: 24, 0.05: 27}
    for cv_t, K in picks.items():
        cv = markov_lifespan_cv(K, 14.0, 0.5)
        assert abs(cv - cv_t) <= 0.0105                      # coarsest at the 0.05 rung
        # the pick is the nearest integer: both neighbours are farther away
        for Kn in (K - 1, K + 1):
            if 2 <= Kn <= 28:
                assert abs(markov_lifespan_cv(Kn, 14.0, 0.5) - cv_t) >= abs(cv - cv_t) - 1e-12
    assert markov_lifespan_cv(28, 14.0, 0.5) == 0.0          # deterministic endpoint


def test_ladder_members_identical_outside_the_degradation_block():
    base = json.loads(BASE.read_text(encoding='utf8'))
    ladder = build_ladder(base, BASE.name)
    assert len(ladder) == 2 * len(CV_TARGETS)
    for stem, inst in ladder.items():
        for k in base:
            if k in DEGRADATION_KEYS:
                continue
            assert inst[k] == base[k], (stem, k)
        assert inst['d_init'] == base['d_init']                # shared, unsnapped
        assert 'det_blend' not in inst or inst['det_blend'] == 0.0
        s = inst['comments']['synthesis']
        if inst['dynamics'] == 'markov':
            assert inst['markov_hazard'] == 'geometric'
            assert inst['markov_hazard_ratio'] == HAZARD_RATIO
            assert inst['alpha0'] == base['alpha0'] and inst['beta'] == base['beta']
            assert s['achieved_mean_lifespan_years'] == pytest.approx(14.0)
        else:
            assert s['achieved_mean_lifespan_years'] == pytest.approx(14.0, abs=1e-6)
            assert s['achieved_cv'] == pytest.approx(s['target_cv'], abs=1e-6)


def test_ladder_copies_the_per_asset_cost_model():
    # decision #15 fields are degradation-independent: every rung carries the base's values
    base = json.loads(BASE.read_text(encoding='utf8'))
    n = int(base['n_assets'])
    base['risk_base_per_asset'] = [10_000.0 + 1_000.0 * i for i in range(n)]
    base['risk_rule'] = {'kind': 'closure_anchored_floored', 'k_years': 4.0}
    for stem, inst in build_ladder(base, BASE.name, base_sha256='x').items():
        assert inst['risk_base_per_asset'] == base['risk_base_per_asset'], stem
        assert inst['risk_rule'] == base['risk_rule'], stem
        s = inst['comments']['synthesis']
        assert s['cost_model'].startswith('per-asset') and s['base_sha256'] == 'x'


def test_batch_event_thresholds_sit_just_below_their_grid_state():
    # a threshold above (K - n)/K would silently disable the top rung on grid states
    import math
    from configs.gen_synthesis_batch import LADDER, ga_arms, instances
    ladder = json.loads(LADDER.read_text(encoding='utf8'))
    for inst in instances():
        arms = dict(ga_arms(inst, ladder, 172_800))
        assert len(arms) == 17
        for n in (1, 2, 3):
            ex = arms[f'E{n}_eq']
            K = round(1.0 / ex['reopt_event_band'])
            theta = ex['reopt_event_threshold']
            assert (K - n - 1) / K < theta <= (K - n) / K
            assert K - math.ceil(theta * K - 1e-9) == n          # states above theta
        assert arms['S']['init_frac'] == 1.0 and arms['P5_pr']['reopt_every'] == 5


def test_generated_files_build_environments(tmp_path):
    from experiments.configs import ExperimentConfig, build_experiment
    written = generate(tmp_path, sizes=(20,), verbose=False)
    assert len(written) == 2 * len(CV_TARGETS)
    for p in written[:2] + written[-2:]:                      # coarsest and finest rungs
        cfg = ExperimentConfig.from_json(json.dumps({
            'network': 'anaheim', 'tap_backend': 'null', 'seed': 1,
            'run_name': f'_syn_test/{p.stem}', 'instance': str(p),
            'agent': {'agent_type': 'reactive'},
            'training': {'n_episodes': 1, 'n_eval_episodes': 1, 'eval_seed': 42, 'n_workers': 1},
        }))
        env, agent, trainer = build_experiment(cfg)
        assert env.config.det_blend == 0.0
        inst = json.loads(p.read_text(encoding='utf8'))
        if inst['dynamics'] == 'markov':
            assert env.config.markov_hazard == 'geometric'
            assert env.config.markov_n_states == inst['markov_n_states']
        else:
            assert env.config.alpha0[0] == pytest.approx(inst['alpha0'][0])


def test_sample_size_uses_paired_differences():
    # episode noise is huge but shared (CRN): the paired SD, not the cost SD, sets n
    from experiments.syn1_sample_size import assess, recommend
    rng = np.random.default_rng(0)
    common = rng.normal(0.0, 5e9, 16)                                # degradation noise
    s = {k: 20e9 + common[k] for k in range(16)}
    arm = {k: 19e9 + common[k] + rng.normal(0.0, 0.1e9) for k in range(16)}   # -1 B, small paired sd
    worse = {k: 19.5e9 + common[k] + rng.normal(0.0, 0.1e9) for k in range(16)}
    r = assess({'S': s, 'P5_eq': arm, 'P1_eq': worse}, rel=0.01)
    by = {x['arm']: x for x in r['arms']}
    assert by['P5_eq']['mean_diff'] == pytest.approx(-1e9, rel=0.1)
    assert by['P5_eq']['sd_diff'] < 0.2e9 < r['sd_cost_S']
    assert r['n_sign_median'] <= 16 and recommend(r) == 16
    assert r['top2']['best'] == 'P5_eq' and r['top2']['n_sign'] <= 16
    noisy = {k: 19.9e9 + common[k] + rng.normal(0.0, 2e9) for k in range(16)}    # needs more
    r2 = assess({'S': s, 'X': noisy}, rel=0.01)
    assert r2['n_precision_median'] > 16 and recommend(r2, max_episodes=64) > 16

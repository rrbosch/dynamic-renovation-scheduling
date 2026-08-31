"""Fidelity annealing for the surrogate-DCL oracle (2026-08-24): the exact-
promotion threshold decays per policy-iteration round,
z_round = max(promote_min, promote_initial * promote_decay**round), so the
oracle transitions from ~pure-F2 (round 0) to exact-on-recurring-configs.
Config keys live under training.travel_surrogate; configs.py attaches them to
the SurrogateTravel; DCLTrainer applies the decay at each round start."""
from __future__ import annotations

import json

import pytest

from experiments.configs import ExperimentConfig, build_experiment


def _anneal_cfg(**ts_extra):
    ts = {'enabled': True, 'min_labels': 100, 'refit_every': 100,
          'label_every_episodes': 10, 'label_top_y': 5, 'fallback': 'additive',
          'feature_set': 'engineered', 'target_transform': 'symlog', **ts_extra}
    return {'network': 'sioux_falls', 'tap_backend': 'null', 'seed': 42,
            'instance': 'instances/instance_sf20.json',
            'run_name': '_test/anneal',
            'training': {'time_budget': 1, 'n_eval_episodes': 1, 'n_workers': 1,
                         'travel_surrogate': ts},
            'agent': {'agent_type': 'dcl',
                      'extra': {'n_rounds': 2, 'samples_per_round': 10,
                                'rollout_horizon': 5, 'n_rollouts': 2,
                                'policy_type': 'xgboost',
                                'action_search': 'sequential'}}}


def test_anneal_params_reach_the_surrogate():
    cfg = _anneal_cfg(promote_initial=100, promote_decay=0.5, promote_min=1)
    env, agent, tr = build_experiment(ExperimentConfig.from_json(json.dumps(cfg)))
    ts = tr.travel_surrogate
    assert ts.promote_initial == 100 and ts.promote_decay == 0.5 and ts.promote_min == 1
    zs = [max(ts.promote_min, int(round(ts.promote_initial * ts.promote_decay ** r)))
          for r in range(8)]
    assert zs == [100, 50, 25, 12, 6, 3, 2, 1]


def test_anneal_defaults_off():
    env, agent, tr = build_experiment(
        ExperimentConfig.from_json(json.dumps(_anneal_cfg())))
    assert tr.travel_surrogate.promote_initial is None   # annealing inert


def test_unknown_surrogate_key_still_rejected():
    with pytest.raises(ValueError, match='Unknown key'):
        build_experiment(ExperimentConfig.from_json(
            json.dumps(_anneal_cfg(promote_intial=100))))   # typo'd key

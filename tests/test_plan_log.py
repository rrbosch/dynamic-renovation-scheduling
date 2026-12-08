"""Plan-revision log (GAConfig.plan_log, 2026-11-13): every round's plan as a diff in agent_metrics.csv.

(a) encode/apply round trip on random plans; (b) end to end through Trainer.evaluate: the plans rebuilt from
agent_metrics.csv must reproduce the executed actions at every round epoch (plan row t0, feasibility-masked),
and plan_log=False must leave the metrics unchanged.
"""
from __future__ import annotations

import csv
import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest

from agents.ga.plan_log import COLUMN, apply_diff, encode_diff, plans_from_metrics

ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / 'configs' / 'syn3_bcn20_gamma_cv50_GA1.json'


def test_encode_apply_roundtrip():
    rng = np.random.default_rng(0)
    plan = np.zeros((188, 20), np.uint8)
    for t0 in range(0, 188, 7):
        new = plan.copy()
        new[t0:] = (rng.random((188 - t0, 20)) < 0.05) * rng.integers(1, 4, size=(188 - t0, 20))
        d = encode_diff(plan, new, t0)
        rebuilt = plan.copy()
        apply_diff(rebuilt, d)
        assert (rebuilt[t0:] == new[t0:]).all() and (rebuilt[:t0] == plan[:t0]).all()
        plan = new
    assert encode_diff(plan, plan, 5) == ''


def _run(plan_log: bool):
    from experiments.configs import ExperimentConfig, build_experiment
    raw = json.loads(CFG.read_text(encoding='utf8'))
    raw['tap_backend'] = 'null'
    raw['run_name'] = f'_test/plan_log_{uuid.uuid4().hex[:8]}'
    raw['training'] = {**raw.get('training', {}), 'n_workers': 1, 'n_eval_episodes': 1, 'final_eval_episodes': 1}
    raw['agent']['extra'].update(init_plan_path='', budget_mode='generations', init_generations=2,
                                 reopt_generations=1, n_constructive_seeds=1, plan_log=plan_log)
    env, agent, trainer = build_experiment(ExperimentConfig.from_json(json.dumps(raw)))
    trainer.evaluate(1, save_episodes=True)
    return ROOT / 'results' / raw['run_name'], env


@pytest.mark.skipif(not CFG.exists(), reason='syn3 configs not generated')
def test_plans_rebuilt_from_metrics_match_executed_actions():
    run_dir, env = _run(True)
    try:
        plans = plans_from_metrics(run_dir / 'agent_metrics.csv', 0, horizon=188, n_assets=env.config.n_assets)
        assert 0 in plans and len(plans) > 150                       # a round (nearly) every epoch
        acts = {}
        with open(run_dir / 'eval_episodes.csv', newline='') as f:
            for r in csv.DictReader(f):
                acts[int(r['t'])] = (np.array([int(float(r[f'a_{i}'])) for i in range(env.config.n_assets)]),
                                     np.array([float(r[f'h_{i}']) for i in range(env.config.n_assets)]),
                                     np.array([float(r[f'r_{i}']) for i in range(env.config.n_assets)]),
                                     np.array([float(r[f'ell_{i}']) for i in range(env.config.n_assets)]))
        for t0, plan in plans.items():
            a, h, rr, ell = acts[t0]
            want = plan[t0].astype(int)
            feas = np.ones_like(want, bool)                          # env.feasible_actions, from the logged state
            feas &= ~((want == 1) & ((h > 0) | (rr > 0)))
            feas &= ~((want == 2) & (h > 0))
            feas &= ~((want == 3) & ((h > 0) | (ell > 0)))
            assert (a == np.where(feas, want, 0)).all(), f'round {t0}: executed != plan row'
        with open(run_dir / 'agent_metrics.csv', newline='') as f:
            n_bytes = sum(len(r[COLUMN]) for r in csv.DictReader(f))
        assert n_bytes < 200_000                                     # diff text per episode stays small
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


@pytest.mark.skipif(not CFG.exists(), reason='syn3 configs not generated')
def test_plan_log_off_writes_no_column():
    run_dir, _ = _run(False)
    try:
        with open(run_dir / 'agent_metrics.csv', newline='') as f:
            assert COLUMN not in next(csv.reader(f))
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
